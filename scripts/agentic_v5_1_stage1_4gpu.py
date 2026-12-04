#!/usr/bin/env python3
"""Detached, one-shot V5.1 Stage 1 handoff and four-GPU supervisor."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

from w2s.agentic.data_manifest import digest as file_sha
from w2s.agentic_v5_stage0.handoff import command, idle, inventory, process_identity
from w2s.agentic_v5_1.protocol import (CAP, PROTOCOL_SHA, ROOT, SEED, STAGE1_DEPTHS, STAGE1_ROSTER,
                                     STAGE1_ROSTER_SHA, require, stage1_roster, write_json)
from w2s.gpu_queue import lock_file

RELEASE = Path(__file__).resolve().parents[1]
PYTHON = ROOT / '.venv-agentic/bin/python-agentic-v4-opd'
HOLDERS = (53782, 53783, 53784, 53785)
HOLDER_SCRIPT = '/root/data-y/zhangminyu/OPRD/jspace/merge/hold_gpus.py'
M, B, R = 'M_action_OPD', 'B_shallow_GRPO', 'B_root_GRPO'
U, S = 'valid_unseen', 'valid_seen'
TRAIN = {M: (0, 1), B: (2,), R: (3,)}
EVAL_ORDER = {0: ((M, U),), 1: ((M, S),), 2: ((B, U), (B, S), (R, U), (R, S)),
              3: ((B, S), (R, U), (R, S))}
STOP_SIGNAL = False
BEIJING = timezone(timedelta(hours=8))


def now():
    return datetime.now(BEIJING).isoformat(timespec='seconds')


def a800_inventory(uuids=None):
    import pynvml as nv

    nv.nvmlInit()
    try:
        rows = sorted(inventory(uuids), key=lambda row: row['index'])
        require(({r['index'] for r in rows} == set(range(4)) and len(rows) == 4) if uuids is None
                else {r['uuid'] for r in rows} == set(uuids) and len(rows) == len(uuids), 'GPU inventory')
        for row in rows:
            handle = nv.nvmlDeviceGetHandleByUUID(row['uuid'])
            name = nv.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode('ascii')
            require('A800' in name and
                    nv.nvmlDeviceGetMemoryInfo(handle).total >= 79 * 2**30, f'A800 80GB required: {row}')
        return rows
    finally:
        nv.nvmlShutdown()


def read(path):
    return json.loads(path.read_bytes())


def stop_signal(*_):
    global STOP_SIGNAL
    STOP_SIGNAL = True


def check_stop(run):
    if STOP_SIGNAL or (run / 'STOP').exists():
        raise InterruptedError('V5.1 Stage 1 STOP requested')


def eval_jobs(free_slots, trained, started):
    for slot in sorted(free_slots):
        for job in EVAL_ORDER[slot]:
            if job[0] in trained and job not in started:
                yield slot, job
                break


def verify_holders(rows, identities):
    require(len(rows) == len(HOLDERS) and all(
        row['index'] == slot and row['compute_pids'] == [pid] and row['util_percent'] == 0
        and (identity := identities.get(pid)) is not None and identity[0] == 1
        for slot, (row, pid) in enumerate(zip(rows, HOLDERS))), f'holder GPU admission mismatch: {rows}')


def pidfd_api():
    if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
        return os.pidfd_open, signal.pidfd_send_signal

    # Some production Python builds omit these wrappers even on pidfd-capable hosts.
    import ctypes as c

    libc = c.CDLL(None, use_errno=True)
    open_fd, send_signal = libc.pidfd_open, libc.pidfd_send_signal
    open_fd.argtypes, open_fd.restype = (c.c_int, c.c_uint), c.c_int
    send_signal.argtypes, send_signal.restype = (c.c_int, c.c_int, c.c_void_p, c.c_uint), c.c_int

    def checked(result):
        if result == -1:
            errno = c.get_errno()
            raise OSError(errno, os.strerror(errno))
        return result

    return (lambda pid: checked(open_fd(pid, 0)),
            lambda fd, sig: checked(send_signal(fd, sig, None, 0)))


def release_holders(run, uuids, stack):
    # pidfds ensure the four signals cannot land on recycled numeric PIDs.
    before = a800_inventory(uuids)
    originals = {pid: process_identity(pid) for pid in HOLDERS}
    verify_holders(before, originals)
    pidfd_open, pidfd_send_signal = pidfd_api()
    fds = {}
    for pid in HOLDERS:
        fd = fds[pid] = pidfd_open(pid)
        stack.callback(os.close, fd)
    for pid in HOLDERS:
        require(process_identity(pid) == originals[pid] and HOLDER_SCRIPT in command(pid),
                f'holder identity mismatch: {pid}')
        pidfd_send_signal(fds[pid], 0)
    before = a800_inventory(uuids)
    identities = {pid: process_identity(pid) for pid in HOLDERS}
    verify_holders(before, identities)
    require(identities == originals, 'holder identity changed before SIGTERM')
    check_stop(run)
    term_at = now()
    start = time.monotonic()
    for fd in fds.values():
        pidfd_send_signal(fd, signal.SIGTERM)
    while True:
        rows = a800_inventory(uuids)
        probed = time.monotonic()
        require(not {pid for row in rows for pid in row['compute_pids']} - set(HOLDERS),
                f'external compute appeared during handoff: {rows}')
        require(probed - start <= 5, f'holder release exceeded 5 seconds: {rows}')
        if all(map(idle, rows)):
            return before, rows, term_at, probed, probed - start
        check_stop(run)
        time.sleep(.02)


def launch_worker(run, operation, arm, split, uuids, locks):
    check_stop(run)
    require(all(map(idle, a800_inventory(uuids))), f'GPU no longer idle: {uuids}')
    fds = [locks[uuid].fileno() for uuid in uuids]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(uuids), V51_PARENT=str(os.getpid()),
               V51_LOCK_FDS=json.dumps(dict(zip(uuids, fds))))
    log = run / f'{operation}_{arm}{"_" + split if split else ""}.log'
    args = [sys.executable, __file__, str(run), '--worker', operation, arm] + ([split] if split else [])
    with log.open('xb') as output:
        proc = subprocess.Popen(args, cwd=RELEASE, env=env, stdout=output, stderr=subprocess.STDOUT,
                                pass_fds=fds, start_new_session=True)
    return proc, dict(pid=proc.pid, operation=operation, arm=arm, split=split, gpu_uuids=uuids,
                      log=str(log), spawned_beijing=now())


def supervise(run):
    children, workers, trained, started, completed, released_pids = {}, [], set(), set(), set(), set()
    status_path = run / 'stage1_status.json'
    stage = 'admission'

    def status(state, **extra):
        write_json(status_path, dict(pid=os.getpid(), state=state, time_beijing=now(), retry=False,
                   workers=workers, trained=sorted(trained), completed_evals=sorted(completed), **extra))

    def spawn(operation, arm, split, slots):
        proc, item = launch_worker(run, operation, arm, split, [uuids[i] for i in slots], locks)
        children[proc] = (operation, arm, split, slots, item)
        workers.append(item)

    try:
        check_stop(run)
        staging = read(run / 'staging_receipt.json')
        require(staging['linux_pytest']['exit_code'] == staging['windows_pytest']['exit_code'] == 0
                and staging['release'] == str(RELEASE) and staging['run'] == str(run)
                and staging['release_manifest_sha'] == file_sha(RELEASE / 'SHA256.json')
                and file_sha(RELEASE / 'docs/AGENTIC_V5_1_PROTOCOL_20261204.md') == PROTOCOL_SHA,
                'immutable stage and test gate')
        roster, raw = stage1_roster()
        with (run / 'roster.json').open('xb') as handle:
            handle.write(raw)
        uuids = [row['uuid'] for row in a800_inventory()]
        launched = datetime.now(BEIJING)
        write_json(run / 'config.json', dict(experiment='V5.1', phase='Stage 1', release=str(RELEASE),
                   run=str(run), protocol_sha=PROTOCOL_SHA, roster_source=str(STAGE1_ROSTER),
                   roster_sha256=STAGE1_ROSTER_SHA, stream_sha=roster['stream_sha'], seed=SEED,
                   started_beijing=launched.isoformat(timespec='seconds'), gpu_uuids=uuids, arms=TRAIN,
                   depths={M: STAGE1_DEPTHS, B: STAGE1_DEPTHS, R: [0]}, train_gen_tokens_per_arm=CAP,
                   eval_batch_size=1, teacher='Qwen3-32B', student='Qwen3-8B', retry=False,
                   stage0_gate_override_by_user=True, online_teacher_node_gate=False))
        with ExitStack() as stack:
            locks = {}
            for uuid in uuids:
                handle = lock_file(ROOT / 'deployment/locks' / f'{uuid}.lock')
                require(handle is not None, f'GPU UUID lock held: {uuid}')
                locks[uuid] = stack.enter_context(handle)
            write_json(run / 'locks.json', dict(pid=os.getpid(), acquired_at_beijing=now(), locks=[
                dict(uuid=uuid, fd=handle.fileno(), inode=os.fstat(handle.fileno()).st_ino,
                     path=str(ROOT / 'deployment/locks' / f'{uuid}.lock')) for uuid, handle in locks.items()]))
            try:
                before, empty, term_at, ready_at, release_seconds = release_holders(run, uuids, stack)
                stage = 'training_and_eval'
                for arm, slots in TRAIN.items():
                    spawn('train', arm, None, slots)
                write_json(run / 'gpu_handoff.json', dict(before=before, idle=empty, SIGTERM_pids=HOLDERS,
                           term_at_beijing=term_at, seconds_to_idle=release_seconds,
                           seconds_from_idle_to_all_workers=time.monotonic() - ready_at, workers=workers))
                status('running')
                teardown_deadline = {}
                while len(completed) < 6:
                    check_stop(run)
                    changed = False
                    for proc, (operation, arm, split, slots, item) in list(children.items()):
                        rc = proc.poll()
                        if rc is None:
                            continue
                        item['exit_code'] = rc
                        require(rc == 0, f'worker {proc.pid} exited {rc}: {item["log"]}')
                        artifact = run / (f'{arm}_done.json' if operation == 'train' else f'{arm}_{split}.json')
                        require(artifact.is_file(), f'worker result missing: {artifact}')
                        (trained if operation == 'train' else completed).add(arm if operation == 'train' else (arm, split))
                        for slot in slots:
                            teardown_deadline[slot] = time.monotonic() + 5
                        released_pids.add(proc.pid)
                        del children[proc]
                        changed = True
                    busy = {slot for _, _, _, slots, _ in children.values() for slot in slots}
                    for slot, (arm, split) in eval_jobs(set(range(4)) - busy, trained, started):
                        row, = a800_inventory([uuids[slot]])
                        require(not set(row['compute_pids']) - released_pids, f'external GPU job before eval: {row}')
                        if not idle(row):
                            require(time.monotonic() < teardown_deadline[slot], f'GPU teardown timeout: {row}')
                            continue
                        spawn('eval', arm, split, (slot,))
                        started.add((arm, split))
                        changed = True
                    if changed:
                        status('running')
                    if len(completed) < 6:
                        time.sleep(.2)
                stage = 'summary'
                check_stop(run)
                from w2s.agentic_v5_1.phases import summarize
                summarize(run, auxiliary=True)
            finally:
                for proc in children:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                for proc in children:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
        status('complete', locks_released=True)
    except Exception as exc:
        interrupted = isinstance(exc, InterruptedError)
        detail = dict(stage=stage, error=repr(exc), traceback=traceback.format_exc(), retry=False,
                      time_beijing=now())
        if not interrupted:
            write_json(run / 'first_failure.json', detail)
        try:
            with (run / 'STOP').open('x', encoding='ascii') as marker:
                marker.write(f'{now()} {stage} {ascii(str(exc))}\n')
        except FileExistsError:
            pass
        status('stopped', locks_released=True, failure=detail)
        if not interrupted:
            raise


def worker(run, operation, arm, split=None):
    import fcntl
    import torch
    from w2s.agentic_v5_1 import phases

    uuids = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    fds = json.loads(os.environ['V51_LOCK_FDS'])
    require(arm in TRAIN and set(fds) == set(uuids) and os.getppid() == int(os.environ['V51_PARENT'])
            and len(uuids) == (len(TRAIN[arm]) if operation == 'train' else 1), 'worker UUID lock ownership')
    rows = a800_inventory(uuids)
    slots = tuple(row['index'] for row in rows)
    require((operation == 'train' and split is None and slots == TRAIN[arm])
            or (operation == 'eval' and len(slots) == 1 and (arm, split) in EVAL_ORDER[slots[0]]),
            'invalid worker GPU assignment')
    for uuid, fd in fds.items():
        actual = os.fstat(fd)
        expected = (ROOT / 'deployment/locks' / f'{uuid}.lock').stat()
        require((actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino), 'worker UUID lock inode')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check_stop(run)
    require(all(map(idle, a800_inventory(uuids))), 'worker startup GPU no longer idle')
    torch.cuda.init()
    require(torch.cuda.device_count() == len(uuids), 'worker CUDA isolation/device count')
    if operation == 'train':
        roster_path = run / 'roster.json'
        require(file_sha(roster_path) == STAGE1_ROSTER_SHA, 'worker roster integrity')
        roster = read(roster_path)
        if arm == M:
            phases.train_m(run, roster)
        else:
            phases.train(run, arm, roster)
    else:
        phases.eval_split(run, arm, (split,))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--worker', nargs='+')
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    require(socket.gethostname() == 'cs-c58a3-afbe0-server' and run == args.run
            and run.parent == ROOT / 'runs' and RELEASE == ROOT / 'releases' / run.name
            and run.name.startswith('v5_1_stage1_4gpu_') and Path(sys.executable) == PYTHON, 'Stage 1 path/host')
    if args.worker:
        worker(run, *args.worker)
    else:
        signal.signal(signal.SIGTERM, stop_signal)
        signal.signal(signal.SIGINT, stop_signal)
        owner = lock_file(run / 'supervisor.lock')
        require(owner is not None, 'Stage 1 supervisor lock held')
        with owner:
            require(not any((run / p).exists() for p in ('config.json', 'first_failure.json', 'stage1_status.json', 'STOP')),
                    'Stage 1 run cannot be retried')
            supervise(run)


if __name__ == '__main__':
    main()
