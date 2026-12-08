"""CPU-only admission watcher for the frozen MuSiQue four-GPU release."""

import argparse
from contextlib import ExitStack, contextmanager
import csv
import ctypes
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import errno
import json
import os
from pathlib import Path
import posixpath
import re
import signal
import socket
import subprocess
import time


ROOT = Path('/root/data2/w2s_mvp')
PYTHON = ROOT / '.venv-agentic/bin/python'
HOST = 'cs-c58a3-afbe0-server'
HOLDER = b'/root/data-y/zhangminyu/OPRD/jspace/merge/hold_gpus.py'
BEIJING = timezone(timedelta(hours=8))
POLL_SECONDS, WAIT_SECONDS, CLEAR_SECONDS = 15, 24 * 60 * 60, 15
MEMORY_LIMIT, HOLDER_LIMIT = 4096, 2500


class Stopped(Exception):
    pass


def now():
    return datetime.now(BEIJING).isoformat(timespec='seconds')


def stop(run):
    if os.path.lexists(run / 'STOP'):
        raise Stopped


def write(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(path)


def stat_start(path):
    # The comm field can contain spaces and parentheses; fields after its final ')' are fixed.
    fields = path.read_bytes().rsplit(b')', 1)[1].split()
    return int(fields[19]) if fields[0] not in (b'Z', b'X') else None


def identity(pid):
    proc = Path('/proc') / str(pid)
    try:
        start = stat_start(proc / 'stat')
        argv = tuple((proc / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0'))
        return (pid, start, argv) if start is not None and start == stat_start(proc / 'stat') else None
    except (OSError, ValueError, IndexError):
        return None


def is_holder(proc):
    if proc is None:
        return False
    argv = proc[2]
    # Only the two expected Python invocations, never a path in Ray's arguments or a substring.
    return (len(argv) in (2, 3) and posixpath.basename(argv[0]) == b'python3'
            and (len(argv) == 2 or argv[1] == b'-u') and posixpath.normpath(argv[-1]) == HOLDER)


@dataclass(frozen=True)
class App:
    pid: int
    name: str
    mib: int | None
    identity: tuple | None


@dataclass(frozen=True)
class GPU:
    index: int
    uuid: str
    util: int
    mib: int
    apps: tuple


def query(fields, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('inventory deadline expired')
    result = subprocess.check_output(['nvidia-smi', fields, '--format=csv,noheader,nounits'],
                                     text=True, timeout=min(5, remaining))
    return [[item.strip() for item in row] for row in csv.reader(result.splitlines()) if row]


def snapshot(uuids, deadline):
    apps = {uuid: [] for uuid in uuids}
    identities = {}
    for uuid, raw_pid, name, memory in query('--query-compute-apps=gpu_uuid,pid,process_name,used_memory', deadline):
        pid = int(raw_pid)
        if pid not in identities:
            identities[pid] = identity(pid)
        if uuid in apps:
            apps[uuid].append(App(pid, name, int(memory) if memory.isdecimal() else None, identities[pid]))
    rows = sorted((GPU(int(idx), uuid, int(util), int(memory), tuple(apps[uuid]))
                   for idx, uuid, util, memory in query('--query-gpu=index,uuid,utilization.gpu,memory.used', deadline)
                   if uuid in apps), key=lambda gpu: gpu.index)
    if tuple(gpu.uuid for gpu in rows) != uuids or any(not 0 <= g.util <= 100 or g.mib < 0 for g in rows):
        raise RuntimeError('missing, reordered, or invalid target GPUs')
    return rows


def holders(rows):
    """None means unsafe; an empty dict means all devices are clean with no holders."""
    found = {}
    for gpu in rows:
        if gpu.util != 0:
            return None
        for app in gpu.apps:
            if (app.pid <= 1 or app.mib is None or not 0 <= app.mib <= HOLDER_LIMIT
                    or not is_holder(app.identity) or app.identity[0] != app.pid):
                return None
            found[(gpu.uuid, app.pid)] = app.identity
        if gpu.mib > MEMORY_LIMIT and gpu.mib > sum(app.mib for app in gpu.apps):
            return None
    return found


@contextmanager
def locked(uuids):
    import fcntl

    with ExitStack() as stack:
        for uuid in uuids:
            path = ROOT / 'deployment' / 'locks' / f'{uuid}.lock'
            if path.resolve() != path:
                raise RuntimeError(f'unsafe lock path: {path}')
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def pidfd_api():
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        open_fd, send = libc.pidfd_open, libc.pidfd_send_signal
    except AttributeError:
        if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
            return os.pidfd_open, signal.pidfd_send_signal
        return None, None
    open_fd.argtypes, open_fd.restype = (ctypes.c_int, ctypes.c_uint), ctypes.c_int
    send.argtypes, send.restype = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint), ctypes.c_int

    def check(result):
        if result == -1:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        return result

    return lambda pid: check(open_fd(pid, 0)), lambda fd, sig: check(send(fd, sig, None, 0))


def terminate(expected):
    pid = expected[0]
    open_fd, send = pidfd_api()
    if open_fd is not None:
        try:
            with ExitStack() as stack:
                fd = open_fd(pid)
                stack.callback(os.close, fd)
                if identity(pid) != expected:
                    raise RuntimeError(f'holder PID {pid} changed before pidfd signal')
                send(fd, signal.SIGTERM)
            return
        except OSError as exc:
            if exc.errno != errno.ENOSYS:
                raise
    if identity(pid) != expected:
        raise RuntimeError(f'holder PID {pid} changed before fallback signal')
    os.kill(pid, signal.SIGTERM)


def ray_active(protected_ray):
    for pid, started in protected_ray.items():
        try:
            if stat_start(Path('/proc') / pid / 'stat') == started:
                return True
        except FileNotFoundError:
            continue
    return False


def clear(run, uuids, admitted, signaled, wait_deadline, protected_ray):
    def refresh():
        stop(run)
        if ray_active(protected_ray):
            raise RuntimeError('protected Ray process present at handoff')
        rows = snapshot(uuids, deadline)
        settling = False
        for gpu in rows:
            for app in gpu.apps:
                expected = admitted.get((gpu.uuid, app.pid))
                if expected is None or app.mib is None or not 0 <= app.mib <= HOLDER_LIMIT:
                    raise RuntimeError('unverified compute process appeared at handoff')
                if app.identity != expected:
                    if app.pid in signaled and app.identity is None:
                        settling = True  # NVML can still list a context after /proc has gone.
                    else:
                        raise RuntimeError('holder identity changed at handoff')
        current = holders(rows)
        if settling or (current is None and signaled):
            return rows, None
        if current is None:
            raise RuntimeError('GPU activity changed at handoff')
        return rows, current

    def pause():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('holders did not clear before the handoff deadline')
        time.sleep(min(0.25, remaining))

    with locked(uuids):
        deadline = min(wait_deadline, time.monotonic() + CLEAR_SECONDS)
        for pid in sorted({pid for _, pid in admitted}):
            _, current = refresh()
            while current is None:
                pause()
                _, current = refresh()
            expected = next((proc for (_, p), proc in current.items() if p == pid), None)
            if expected is not None:
                stop(run)
                terminate(expected)
                signaled.append(pid)
                print(f'{now()} SIGTERM verified holder pid={pid} start_time={expected[1]}', flush=True)
        while True:
            rows, current = refresh()
            if current == {} and all(gpu.mib <= MEMORY_LIMIT for gpu in rows):
                return
            pause()


def release_for(run):
    return ROOT / 'releases' / run.name.replace('_watch_', '_')


def config_for(run):
    config = run / 'config.json'
    cfg = json.loads(config.read_text(encoding='utf-8'))
    if cfg['retry'] is not False or Path(cfg['release']) != release_for(run) or Path(cfg['run']) != run:
        raise RuntimeError('unsafe run config')
    return cfg


def launch(run):
    cfg = config_for(run)
    release = Path(cfg['release'])
    entry = release / 'scripts/musique_frontier_pi_4gpu.py'
    cfg['started_beijing'] = now()
    write(run / 'config.json', cfg)
    stop(run)
    with (run / 'supervisor.log').open('xb') as output:
        return subprocess.Popen([str(PYTHON), str(entry), str(run)], cwd=release,
                                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                start_new_session=True)


def watch(run, uuids):
    clean, clean_at, rows, signaled = 0, None, [], []
    deadline = time.monotonic() + WAIT_SECONDS

    def status(name, **fields):
        gpu = [dict(index=g.index, uuid=g.uuid, util=g.util, used_mib=g.mib,
                    apps=[dict(pid=a.pid, name=a.name, used_mib=a.mib) for a in g.apps]) for g in rows]
        write(run / 'watcher_status.json', dict(status=name, at=now(), pid=os.getpid(), retry=False,
                    consecutive_clean_polls=clean, signaled_pids=signaled, gpus=gpu, **fields))
        print(f'{now()} {name} clean={clean} ' + ' '.join(
            f'{g.index}:{g.util}%/{g.mib}MiB/{",".join(str(a.pid) for a in g.apps)}' for g in rows), flush=True)

    try:
        protected_ray = config_for(run)['protected_ray']
        while time.monotonic() < deadline:
            stop(run)
            error = None
            try:
                rows = snapshot(uuids, deadline)
                admitted = None if ray_active(protected_ray) else holders(rows)
            except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as exc:
                rows, admitted, error = [], None, repr(exc)
            observed = time.monotonic()
            stop(run)
            if observed >= deadline:
                break
            if admitted is None:
                clean, clean_at = 0, None
                status('waiting_for_external_compute' if error is None else 'inventory_unavailable', error=error)
            else:
                if clean_at is None or observed - clean_at >= POLL_SECONDS:
                    clean, clean_at = clean + 1, observed
                if clean >= 2:
                    status('clearing_holders')
                    config_for(run)
                    clear(run, uuids, admitted, signaled, deadline, protected_ray)
                    stop(run)
                    supervisor = launch(run)
                    status('supervisor_started', supervisor_pid=supervisor.pid)
                    code = supervisor.wait()
                    if code != 0:
                        if os.path.lexists(run / 'STOP') and not (run / 'first_failure.json').exists():
                            raise Stopped
                        raise RuntimeError(f'supervisor exited with code {code}')
                    if (run / 'first_failure.json').exists():
                        raise RuntimeError('supervisor recorded a failure')
                    status('supervisor_completed', supervisor_pid=supervisor.pid)
                    return 0
                status('waiting_for_second_clean_poll')
            time.sleep(max(0, min(POLL_SECONDS, deadline - time.monotonic())))
        stop(run)
        status('wait_timeout')
        return 0
    except Stopped:
        status('stopped_by_user')
        return 0
    except Exception as exc:
        failure = run / 'first_failure.json'
        if not failure.exists():
            write(failure, dict(error=repr(exc), at=now(), retry=False, signaled_pids=signaled))
        status('failed', error=repr(exc))
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('uuids', nargs=4)
    args = parser.parse_args()
    if (socket.gethostname() != HOST or args.run.resolve() != args.run or args.run.parent != ROOT / 'runs'
            or not re.fullmatch(r'musique_frontier_pi_2seed_watch_\d{8}_\d{6}', args.run.name)
            or not args.run.is_dir() or len(set(args.uuids)) != 4
            or any(not re.fullmatch(r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', uuid) for uuid in args.uuids)):
        parser.error('invalid host, fresh run path or GPU UUIDs')
    if (args.run / 'watcher_status.json').exists() or (args.run / 'first_failure.json').exists():
        parser.error('refusing to reuse a previously attempted watcher run')
    return watch(args.run, tuple(args.uuids))


if __name__ == '__main__':
    raise SystemExit(main())
