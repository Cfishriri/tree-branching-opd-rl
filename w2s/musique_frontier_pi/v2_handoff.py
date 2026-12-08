"""Verified four-holder pidfd handoff under the inherited UUID locks."""
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import sys
import time

from .data import dump, read
from .supervisor import ROOT, idle, inventory, now, require, stop
from .v2_config import HOLDER_PIDS

ALIASES = ('msqv2-g1pr', 'msqv2-g3a', 'msqv2-g3b', 'msqv2-g3c')


def set_worker_title(slot):
    import ctypes

    alias = ALIASES[slot]
    require(os.environ['ADOPD_PROCESS_ALIAS'] == alias, 'unexpected V2 worker alias')
    require(ctypes.CDLL(None).prctl(15, alias.encode(), 0, 0, 0) == 0, 'V2 PR_SET_NAME failed')


def parent(pid):
    fields = Path(f'/proc/{pid}/stat').read_bytes().rsplit(b')', 1)[1].split()
    return int(fields[1])


def handoff(run, stack, cfg, *, allow_signals=True):
    import fcntl

    if not allow_signals:
        rows = read(run / 'inherited_inventory.json')
        locks = list(map(int, os.environ['ADOPD_INHERITED_LOCKS'].split(',')))
        require(len(rows) == len(locks) == 4 and tuple(r['uuid'] for r in rows) == tuple(cfg['gpu_uuids']),
                'Inherited GPU UUIDs differ from staging')
        for row, fd in zip(rows, locks):
            path = ROOT / 'deployment/locks' / f'{row["uuid"]}.lock'
            a, b = os.fstat(fd), path.stat()
            require((a.st_dev, a.st_ino) == (b.st_dev, b.st_ino), 'Invalid inherited UUID lock')
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stack.callback(os.close, fd)
            require(idle(row, allow_signals=False, holder_pids=row['verified_holders']), 'Unsafe V2 inventory')
        stop(run)
        dump(run / 'gpu_handoff.json', dict(after=rows, signaled_pids=[], started_beijing=now()))
        return rows, locks

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
    from musique_frontier_pi_watcher import holders, identity, pidfd_api, ray_active, snapshot

    before = inventory()
    uuids = tuple(row['uuid'] for row in before)
    require(uuids == tuple(cfg['gpu_uuids']), 'GPU UUIDs do not match staging')
    dump(run / 'gpu_inspection.json', dict(rows=before))
    locks = []
    for uuid in uuids:
        path = ROOT / 'deployment/locks' / f'{uuid}.lock'
        require(path.resolve() == path, f'unsafe lock path: {path}')
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(fd)
    deadline = time.monotonic() + 15
    stop(run)
    rows = snapshot(uuids, deadline)
    admitted = holders(rows)
    require(admitted is not None and len(admitted) == 4 and all(len(row.apps) == 1 for row in rows) and
            all((uuid, pid) in admitted for uuid, pid in zip(uuids, HOLDER_PIDS)), 'unexpected holder set or GPU activity')
    require(all(p[1] == cfg['holder_start_ticks'][str(p[0])] and parent(p[0]) == 1 for p in admitted.values()),
            'holder lifetime or parent changed')
    open_pidfd, send = pidfd_api()
    require(open_pidfd is not None, 'pidfd unavailable')
    signaled = []
    with ExitStack() as descriptors:
        refs = {}
        for p in admitted.values():
            fd = open_pidfd(p[0])
            descriptors.callback(os.close, fd)
            require(identity(p[0]) == p, 'holder identity changed after opening pidfd')
            refs[p[0]] = fd
        for pid in HOLDER_PIDS:
            stop(run)
            current = snapshot(uuids, deadline)
            require(not ray_active(cfg['protected_ray']) and all(r.util == 0 and r.mib <= 4096 for r in current),
                    'compute activity appeared during holder handoff')
            for row in current:
                for app in row.apps:
                    expected = admitted.get((row.uuid, app.pid))
                    require(expected is not None and app.mib is not None and app.mib <= 2500 and
                            (app.identity == expected or (app.pid in signaled and app.identity is None)),
                            'unexpected compute process during holder handoff')
            expected = next(proc for proc in admitted.values() if proc[0] == pid)
            require(identity(pid) == expected and parent(pid) == 1, 'holder changed before signal')
            stop(run)
            send(refs[pid], signal.SIGTERM)
            signaled.append(pid)
            print(f'{now()} SIGTERM verified holder {pid}', flush=True)
    while time.monotonic() < deadline:
        stop(run)
        after = inventory()
        require(tuple(r['uuid'] for r in after) == uuids and all(set(r['pids']) <= set(signaled) for r in after),
                'external compute appeared after holder release')
        if all(idle(row) for row in after):
            dump(run / 'gpu_handoff.json', dict(before=before, after=after, signaled_pids=signaled, started_beijing=now()))
            return after, locks
        time.sleep(.2)
    raise TimeoutError('verified holders did not clear in 15 seconds')
