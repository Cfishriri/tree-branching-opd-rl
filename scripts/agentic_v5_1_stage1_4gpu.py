#!/usr/bin/env python3
"""Detached, one-shot V5.1 Stage 1 handoff and four-GPU supervisor."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

from w2s.agentic.data_manifest import digest as file_sha
from w2s.agentic_v5_stage0.handoff import command, idle, inventory, process_identity
from w2s.agentic_v5_1.protocol import (CAP, PROTOCOL_SHA, ROOT, SEED, STAGE1_DEPTHS,
                                     STAGE1_ROSTER_SHA, STAGE1_STREAM_SHA, require, write_json)
from w2s.gpu_queue import lock_file

RELEASE = Path(__file__).resolve().parents[1]
PYTHON = ROOT / '.venv-agentic/bin/python-agentic-v4-opd'
HOLDERS = (1542, 1682, 1748, 1814)
HOLDER_SCRIPT = '/root/data-y/zhangminyu/OPRD/jspace/merge/hold_gpus.py'
M, B, R = 'M_action_OPD', 'B_shallow_GRPO', 'B_root_GRPO'
U, S = 'valid_unseen', 'valid_seen'
TRAIN = {M: (0, 1), B: (2,), R: (3,)}
SPLITS = (U, S)
OPERATIONS = {M: 'train', B: 'eval_only', R: 'train'}
REUSE_SOURCE = ROOT / 'runs/v5_1_stage1_4gpu_20261204_132801'
CALIBRATION_LAMBDA = 0.004129167622252351
REUSE_SHA256 = {
    'calibration.json': 'db2e84e38170c5ab2e9162c5371634d8d4ceba30e3793ef0516397737cb5d1cb',
    'roster.json': STAGE1_ROSTER_SHA,
    f'{B}_done.json': 'c9fa40ab98d8610e1d85ac460cbed8d1e2033fe64206b2978d4eb6e4fa36ea3d',
    f'{B}/final_adapter/adapter_config.json': '34355e471b34177a6dc3255c769d54e9c23910516df3ee2a50c62483355715d0',
    f'{B}/final_adapter/adapter_model.safetensors': 'd9abb2d58c4c50efd4d57ec0f68dd3029910329af700f383394c5c67dedb064a',
    f'{B}/final_adapter/README.md': '160cddb76684d0d77e141ed0f7b08079fcbcfc055979004fc02fb19b0adaf8a3',
    'STOP': '8c3846dd495e3213c703158b29fa9c4f1be2c4bcaf8c55fcad1be4164053fc86',
}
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


def intake_reuse(run, source, hashes):
    require(source == source.resolve(strict=True) and source != run, 'historical source path')
    adapter = Path(B) / 'final_adapter'
    done = f'{B}_done.json'
    for relative, expected in hashes.items():
        src = source / relative
        require(src.is_file() and src == src.resolve(strict=True), f'historical file path: {relative}')
        target = run / relative
        if relative != 'STOP':
            target.parent.mkdir(parents=True, exist_ok=True)
            with src.open('rb') as reader, target.open('xb') as output:
                shutil.copyfileobj(reader, output)
        else:
            target = src
        require(file_sha(target) == expected, f'historical SHA-256 mismatch: {relative}')

    roster = read(run / 'roster.json')
    cal = read(run / 'calibration.json')
    record = read(run / done)
    require(cal['lambda_init'] == CALIBRATION_LAMBDA and cal['self_floor'] == 0.0
            and cal['causal_tail'] == {'student': 0.0, 'teacher': 0.0} and cal['pristine_lora_B'] is True
            and cal['adapter_sha256_before'] == cal['adapter_sha256_after']
            and not cal['fallback'] and cal['teacher_decode_tokens'] == 0, 'historical calibration')
    adapter_hashes = {Path(p).name: sha for p, sha in hashes.items() if Path(p).parent == adapter}
    require(roster['stream_sha'] == record['stream_sha'] == STAGE1_STREAM_SHA
            and record['arm'] == B and record['train_gen_tokens'] == CAP and record['remaining'] == 0
            and record['complete_forests'] == 26 and record['updates'] == 6
            and Path(record['adapter']) == source / adapter and record['adapter_sha256'] == adapter_hashes,
            'historical shallow training ledger')
    write_json(run / done, dict(record, adapter=str(run / adapter)))
    write_json(run / 'reused_artifacts.json', dict(source=str(source), historical_sha256=hashes,
               rebased_done_sha256=file_sha(run / done)))
    return roster


def verify_holders(rows, identities):
    require(len(rows) == len(HOLDERS) and all(
        row['index'] == slot and row['compute_pids'] == [pid] and row['util_percent'] == 0
        and (identity := identities.get(pid)) is not None and identity[0] == 1
        for slot, (row, pid) in enumerate(zip(rows, HOLDERS))), f'holder GPU admission mismatch: {rows}')


def pidfd_api():
    # The production interpreter can omit wrappers on a pidfd-capable host.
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
    require(identities == originals and all(HOLDER_SCRIPT in command(pid) for pid in HOLDERS),
            'holder identity changed before SIGTERM')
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


def launch_worker(run, arm, uuids, locks):
    check_stop(run)
    operation = OPERATIONS[arm]
    fds = [locks[uuid].fileno() for uuid in uuids]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(uuids), V51_PARENT=str(os.getpid()),
               V51_LOCK_FDS=json.dumps(dict(zip(uuids, fds))))
    log = run / f'{operation}_{arm}.log'
    args = [sys.executable, __file__, str(run), '--worker', operation, arm]
    with log.open('xb') as output:
        proc = subprocess.Popen(args, cwd=RELEASE, env=env, stdout=output, stderr=subprocess.STDOUT,
                                pass_fds=fds, start_new_session=True)
    return proc, dict(pid=proc.pid, operation=operation, arm=arm, splits=SPLITS, gpu_uuids=uuids,
                      log=str(log), spawned_beijing=now())


def supervise(run):
    children, workers, trained, completed = {}, [], set(), set()
    status_path = run / 'stage1_status.json'
    stage = 'admission'

    def status(state, **extra):
        write_json(status_path, dict(pid=os.getpid(), state=state, time_beijing=now(), retry=False,
                   workers=workers, trained=sorted(trained), completed_evals=sorted(completed), **extra))

    def failure(exc):
        detail = dict(stage=stage, error=repr(exc), traceback=traceback.format_exc(), retry=False,
                      time_beijing=now())
        if not isinstance(exc, InterruptedError) and not (run / 'first_failure.json').exists():
            write_json(run / 'first_failure.json', detail)
        return detail

    try:
        check_stop(run)
        staging = read(run / 'staging_receipt.json')
        require(staging['linux_pytest']['exit_code'] == staging['windows_pytest']['exit_code'] == 0
                and staging['release'] == str(RELEASE) and staging['run'] == str(run)
                and staging['release_manifest_sha'] == file_sha(RELEASE / 'SHA256.json')
                and file_sha(RELEASE / 'docs/AGENTIC_V5_1_PROTOCOL_20261204.md') == PROTOCOL_SHA,
                'immutable stage and test gate')
        roster = intake_reuse(run, REUSE_SOURCE, REUSE_SHA256)
        trained.add(B)
        uuids = [row['uuid'] for row in a800_inventory()]
        write_json(run / 'config.json', dict(experiment='V5.1', phase='Stage 1', release=str(RELEASE),
                   run=str(run), protocol_sha=PROTOCOL_SHA, roster_source=str(REUSE_SOURCE / 'roster.json'),
                   roster_sha256=STAGE1_ROSTER_SHA, stream_sha=roster['stream_sha'], seed=SEED,
                   started_beijing=now(), gpu_uuids=uuids, arms=TRAIN, operations=OPERATIONS,
                   depths={M: STAGE1_DEPTHS, B: STAGE1_DEPTHS, R: [0]}, train_gen_tokens_per_arm=CAP,
                   eval_splits=SPLITS, eval_batch_size=1, teacher='Qwen3-32B', student='Qwen3-8B', retry=False,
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
                    proc, item = launch_worker(run, arm, [uuids[i] for i in slots], locks)
                    children[proc] = item
                    workers.append(item)
                write_json(run / 'gpu_handoff.json', dict(before=before, idle=empty, SIGTERM_pids=HOLDERS,
                           term_at_beijing=term_at, seconds_to_idle=release_seconds,
                           seconds_from_idle_to_all_workers=time.monotonic() - ready_at, workers=workers))
                status('running')
                auxiliary_failure = None
                while children:
                    check_stop(run)
                    changed = False
                    for proc, item in list(children.items()):
                        rc = proc.poll()
                        if rc is None:
                            continue
                        del children[proc]
                        item['exit_code'] = rc
                        arm = item['arm']
                        try:
                            require(rc == 0, f'worker {proc.pid} exited {rc}: {item["log"]}')
                            require((run / f'{arm}_done.json').is_file(), f'worker training ledger missing: {arm}')
                            trained.add(arm)
                            for split in SPLITS:
                                record = read(run / f'{arm}_{split}.json')
                                require(record['pid'] == proc.pid, f'worker eval PID mismatch: {arm} {split}')
                                completed.add((arm, split))
                        except Exception as exc:
                            if arm != R:
                                raise
                            auxiliary_failure = exc
                            failure(exc)
                        changed = True
                    if changed:
                        status('running', auxiliary_failed=auxiliary_failure is not None)
                    if children:
                        time.sleep(.2)
                stage = 'summary'
                check_stop(run)
                from w2s.agentic_v5_1.phases import summarize
                summarize(run, auxiliary=auxiliary_failure is None)
                if auxiliary_failure is not None:
                    stage = 'training_and_eval'
                    raise auxiliary_failure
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
        detail = failure(exc)
        try:
            with (run / 'STOP').open('x', encoding='ascii') as marker:
                marker.write(f'{now()} {stage} {ascii(str(exc))}\n')
        except FileExistsError:
            pass
        status('stopped', locks_released=True, failure=detail)
        if not interrupted:
            raise


def worker(run, operation, arm):
    import fcntl
    import torch
    from w2s.agentic_v5_1 import phases

    uuids = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    fds = json.loads(os.environ['V51_LOCK_FDS'])
    config = read(run / 'config.json')
    require(OPERATIONS.get(arm) == operation and set(fds) == set(uuids)
            and uuids == [config['gpu_uuids'][i] for i in TRAIN[arm]]
            and os.getppid() == int(os.environ['V51_PARENT']), 'worker UUID lock ownership and assignment')
    for uuid, fd in fds.items():
        actual = os.fstat(fd)
        expected = (ROOT / 'deployment/locks' / f'{uuid}.lock').stat()
        require((actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino), 'worker UUID lock inode')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check_stop(run)
    torch.cuda.init()
    require(torch.cuda.device_count() == len(uuids), 'worker CUDA isolation/device count')
    if operation == 'train':
        roster_path = run / 'roster.json'
        require(file_sha(roster_path) == STAGE1_ROSTER_SHA, 'worker roster integrity')
        if arm == M:
            require(file_sha(run / 'calibration.json') == REUSE_SHA256['calibration.json'],
                    'worker calibration integrity')
        phases.train(run, arm, read(roster_path), eval_splits=SPLITS)
    else:
        phases.eval_split(run, arm, SPLITS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--worker', nargs=2)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    require(socket.gethostname() == 'cs-c58a3-afbe0-server' and run == args.run
            and run.parent == ROOT / 'runs' and RELEASE == ROOT / 'releases' / run.name
            and run.name.startswith('v5_1_stage1_4gpu_resident_') and Path(sys.executable) == PYTHON, 'Stage 1 path/host')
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
