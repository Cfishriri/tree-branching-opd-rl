#!/usr/bin/env python3
"""Detached V5.1 supervisor. One process owns both UUID locks for the relay."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from itertools import combinations
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from w2s.agentic.data_manifest import digest as file_sha
from w2s.agentic_v5_stage0.handoff import idle, inventory
from w2s.agentic_v5_1.protocol import CAP, DEPTHS, PROTOCOL_SHA, ROOT, SEED, UUIDS, freeze, next_phase, require, write_json
from w2s.agentic_v5_1.resume import initial_phase, intake_phase1, stable_idle_uuids
from w2s.gpu_queue import lock_file

BEIJING = timezone(timedelta(hours=8))
RELEASE = Path(__file__).resolve().parents[1]
POLL_SECONDS = 10
QUEUE_SECONDS = 24 * 60 * 60
STOP_SIGNAL = False
M = 'M_action_OPD'
B = 'B_shallow_GRPO'
JOBS = {
    'rollout': [('rollout', '0', (0,)), ('rollout', '1', (1,))],
    'score': [('score', '0', (0,)), ('score', '1', (1,))],
    'calibration': [('calibration', 'both', (0, 1))],
    'opd': [('train', M, (0, 1))],
    'baseline_and_eval': [('train', B, (0,)), ('eval', M, (1,))],
    'baseline_eval': [('eval', 'valid_unseen', (0,)), ('eval', 'valid_seen', (1,))],
}


def now():
    return datetime.now(BEIJING).isoformat(timespec='seconds')


def validate_paths(run):
    require(run.parent == ROOT / 'runs' and RELEASE.parent == ROOT / 'releases'
            and run.name == RELEASE.name and run.name.startswith('v5_1_32b8b_'), 'unexpected V5.1 release/run path')
    require(Path(sys.executable) == ROOT / '.venv-agentic/bin/python-agentic-v4-opd', 'unexpected Python environment')


def a800_inventory(uuids=None):
    import pynvml as nv

    nv.nvmlInit()
    try:
        rows = inventory(uuids)
        expected = set(range(4)) if uuids is None else set(uuids)
        actual = {r['index'] if uuids is None else r['uuid'] for r in rows}
        require(actual == expected and len(rows) == len(expected), 'unexpected GPU inventory')
        for row in rows:
            name = nv.nvmlDeviceGetName(nv.nvmlDeviceGetHandleByUUID(row['uuid']))
            if isinstance(name, bytes):
                name = name.decode('ascii')
            require(row['index'] in range(4) and 'A800' in name, f'unexpected GPU identity {row}')
        return sorted(rows, key=lambda row: row['index'])
    finally:
        nv.nvmlShutdown()


def gpu_gate(run, uuids, *, previous_pids=()):
    end = time.monotonic() + (15 if previous_pids else 0)
    while True:
        stop_requested(run)
        rows = a800_inventory(uuids)
        if all(map(idle, rows)):
            return rows
        external = {pid for row in rows for pid in row['compute_pids']
                    if pid not in previous_pids or Path(f'/proc/{pid}').exists()}
        if external or time.monotonic() >= end:
            raise RuntimeError(f'NVML idle gate: {rows}; external_pids={sorted(external)}')
        time.sleep(.25)


def lock_pair(stack, uuids):
    with ExitStack() as attempt:
        locks = []
        for uuid in uuids:
            handle = lock_file(ROOT / 'deployment/locks' / f'{uuid}.lock')
            if handle is None:
                return None
            locks.append(attempt.enter_context(handle))
        stack.enter_context(attempt.pop_all())
        return locks


def wait_for_pair(run, stack, deadline, deadline_beijing):
    streaks = {}
    while time.monotonic() < deadline:
        stop_requested(run)
        rows = a800_inventory()
        stable = stable_idle_uuids(rows, streaks, time.monotonic())
        for uuids in combinations(stable, 2):
            if time.monotonic() >= deadline:
                break
            stop_requested(run)
            locks = lock_pair(stack, uuids)
            if locks is not None:
                return uuids, locks
        status(run, 'waiting_for_2_gpus', status='waiting', queue_deadline_beijing=deadline_beijing,
               inventory=rows, stable_uuids=stable, poll_seconds=POLL_SECONDS,
               gpu_locks_held=[], supervisor_gpu_mib=0)
        time.sleep(max(0, min(POLL_SECONDS, deadline - time.monotonic())))
    stop_requested(run)
    return None


def status(run, phase, **values):
    write_json(run / 'relay_status.json', dict(phase=phase, pid=os.getpid(), time_beijing=now(), retry=False,
                                             stage0_gate_override_by_user=True, **values))


def stop_requested(run):
    if STOP_SIGNAL or (run / 'STOP').exists():
        raise InterruptedError('V5.1 STOP requested')


def phase_workers(run, phase, uuids, locks, *, previous_pids=()):
    gpu_gate(run, uuids, previous_pids=previous_pids)
    children = {}
    progress = []
    try:
        for operation, part, slots in JOBS[phase]:
            visible = [uuids[i] for i in slots]
            fds = [locks[i].fileno() for i in slots]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(visible), PYTHONPATH=str(RELEASE),
                       PYTHONUNBUFFERED='1', V51_PARENT=str(os.getpid()),
                       V51_LOCK_FDS=json.dumps(dict(zip(visible, fds))))
            log = run / f'{phase}_{part}.log'
            with log.open('xb') as output:
                gpu_gate(run, visible)
                proc = subprocess.Popen([sys.executable, __file__, str(run), '--worker', operation, part],
                    cwd=RELEASE, env=env, stdout=output, stderr=subprocess.STDOUT, pass_fds=fds)
            children[proc] = log
            progress.append(dict(pid=proc.pid, operation=operation, part=part, uuids=visible, log=str(log)))
        status(run, phase, workers=progress, gpu_uuids=uuids)
        while children:
            stop_requested(run)
            for worker, log in list(children.items()):
                rc = worker.poll()
                if rc is not None:
                    require(rc == 0, f'worker {worker.pid} exited {rc}: {log.name}')
                    del children[worker]
            if children:
                time.sleep(.5)
    finally:
        live = [worker for worker in children if worker.poll() is None]
        for worker in live:
            worker.terminate()
        for worker in live:
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
    return [item['pid'] for item in progress]


def supervise(run):
    phase = 'intake'
    resume = run.name.startswith('v5_1_32b8b_resume_')
    started = datetime.now(BEIJING)
    deadline = time.monotonic() + QUEUE_SECONDS
    deadline_beijing = (started + timedelta(seconds=QUEUE_SECONDS)).isoformat(timespec='seconds')
    try:
        stop_requested(run)
        protocol_path = RELEASE / 'docs/AGENTIC_V5_1_PROTOCOL_20261204.md'
        if resume:
            require(file_sha(protocol_path) == PROTOCOL_SHA, 'roster_integrity: protocol hash')
            roster = intake_phase1(run, stop=lambda: stop_requested(run))
        else:
            roster = freeze(run, protocol_path, RELEASE / 'inputs/v5_roster.json')
        config = dict(experiment='V5.1', protocol_sha=PROTOCOL_SHA, seed=SEED,
            gpu_uuids=[] if resume else UUIDS, release=str(RELEASE), run=str(run), teacher='Qwen3-32B', student='Qwen3-8B',
            action_limit=50, max_new_tokens=96, prompt_cap=7840, rollout_batch_cap=16,
            temperature=.8, depths=DEPTHS, train_gen_tokens_per_arm=CAP, teacher_decode_tokens=0,
            online_teacher_node_gate=False, stage0_gate_override_by_user=True, retry=False,
            started_beijing=started.isoformat(timespec='seconds'), resume_phase1=resume)
        if resume:
            config.update(queue_deadline_beijing=deadline_beijing, phase2_minutes=[15, 20], stage1_hours=[4, 7])
        write_json(run / 'config.json', config)

        with ExitStack() as stack:
            if resume:
                phase = 'waiting_for_2_gpus'
                admission = wait_for_pair(run, stack, deadline, deadline_beijing)
                if admission is None:
                    status(run, 'queue_timeout', status='queue_timeout', queue_deadline_beijing=deadline_beijing,
                           locks_released=True, supervisor_gpu_mib=0)
                    return
                uuids, locks = admission
            else:
                uuids = UUIDS
                gpu_gate(run, uuids)
                locks = lock_pair(stack, uuids)
                require(locks is not None, 'GPU pair lock held')
            phase = initial_phase(resume=resume)
            admitted = datetime.now(BEIJING)
            lock_rows = [dict(uuid=uuid, path=str(ROOT / 'deployment/locks' / f'{uuid}.lock'), fd=handle.fileno(),
                              inode=os.fstat(handle.fileno()).st_ino) for uuid, handle in zip(uuids, locks)]
            write_json(run / 'locks.json', dict(pid=os.getpid(), acquired_at_beijing=now(), locks=lock_rows,
                                               inventory=gpu_gate(run, uuids), retry=False))
            if resume:
                eta = lambda **delta: (admitted + timedelta(**delta)).isoformat(timespec='seconds')
                config.update(gpu_uuids=uuids, dispatched_beijing=admitted.isoformat(timespec='seconds'),
                              stage0_estimated_finish_beijing=[eta(minutes=15), eta(minutes=20)],
                              stage1_estimated_finish_beijing=[eta(hours=4, minutes=15), eta(hours=7, minutes=20)])
                write_json(run / 'config.json', config)
            previous_pids = []
            while phase is not None:
                stop_requested(run)
                verdict = None
                if phase == 'summary':
                    from w2s.agentic_v5_1.phases import summarize
                    status(run, phase)
                    summarize(run)
                else:
                    previous_pids = phase_workers(run, phase, uuids, locks, previous_pids=previous_pids)
                    if phase == 'calibration':
                        from w2s.agentic_v5_1.phases import report_stage0
                        verdict = report_stage0(run, roster)
                upcoming = next_phase(phase, verdict=verdict)
                if phase == 'calibration':
                    require(upcoming == 'opd', 'hard Stage 0 gate rejected continuation')
                phase = upcoming
        status(run, 'complete', summary=str(run / 'stage1_summary.json'), locks_released=True)
    except InterruptedError as exc:
        try:
            with (run / 'STOP').open('x', encoding='utf-8') as marker:
                marker.write(f'{now()} {phase} {exc}\n')
        except FileExistsError:
            pass
        status(run, 'stopped', status='stopped', stopped_phase=phase, reason=str(exc), locks_released=True)
    except Exception as exc:
        detail = dict(phase=phase, error=repr(exc), traceback=traceback.format_exc(), retry=False, time_beijing=now())
        if not (run / 'first_failure.json').exists():
            write_json(run / 'first_failure.json', detail)
        if not (run / 'stage0_verdict.json').exists():
            reason = 'roster_integrity' if 'roster_integrity' in str(exc) else 'hard_engineering_or_numerical_failure'
            write_json(run / 'stage0_report.json', dict(hard_checks_pass=False, failure=detail,
                       partial_artifacts=sorted(p.name for p in run.iterdir())))
            write_json(run / 'stage0_verdict.json', dict(verdict='STOP', hard_checks_pass=False, reason_codes=[reason],
                                                        endpoint=None, denominators={}, calibration=None, retry=False))
        try:
            with (run / 'STOP').open('x', encoding='utf-8') as marker:
                marker.write(f'{now()} {phase} {exc}\n')
        except FileExistsError:
            pass
        status(run, 'stopped', failure=detail, locks_released=True)
        raise


def worker(run, operation, part):
    import fcntl
    import torch
    from w2s.agentic_v5_1 import phases

    uuids = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    fds = json.loads(os.environ['V51_LOCK_FDS'])
    require(len(uuids) == len(fds) in (1, 2) and set(uuids) == fds.keys()
            and os.getppid() == int(os.environ['V51_PARENT']), 'GPU lock parent')
    require(all(uuid.startswith('GPU-') and uuid == Path(uuid).name for uuid in uuids), 'GPU lock UUID')
    for uuid, fd in fds.items():
        named = (ROOT / 'deployment/locks' / f'{uuid}.lock').stat()
        actual = os.fstat(fd)
        require((actual.st_dev, actual.st_ino) == (named.st_dev, named.st_ino), 'GPU lock inode')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop_requested(run)
    gpu_gate(run, uuids)
    torch.cuda.init()
    require(torch.cuda.device_count() == len(uuids), 'CUDA isolation/device count')
    roster = phases.read(run / 'roster.json') if operation in ('rollout', 'calibration', 'train') else None
    if operation == 'rollout':
        phases.rollout(run, int(part), roster)
    elif operation == 'score':
        phases.score(run, int(part))
    elif operation == 'calibration':
        phases.calibration(run, roster)
    elif operation == 'train':
        phases.train(run, part, roster)
    else:
        require(operation == 'eval', 'unexpected worker operation')
        if part == M:
            phases.eval_split(run, M, ('valid_unseen', 'valid_seen'))
        else:
            phases.eval_split(run, B, (part,))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--worker', nargs=2)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    validate_paths(run)
    if args.worker:
        worker(run, *args.worker)
    else:
        signal.signal(signal.SIGTERM, stop_signal)
        signal.signal(signal.SIGINT, stop_signal)
        owner = lock_file(run / 'relay_owner.lock')
        require(owner is not None, 'V5.1 relay already running')
        with owner:
            require(not (run / 'config.json').exists() and not (run / 'first_failure.json').exists(),
                    'existing V5.1 run cannot be retried')
            supervise(run)


def stop_signal(*_):
    global STOP_SIGNAL
    STOP_SIGNAL = True


if __name__ == '__main__':
    main()
