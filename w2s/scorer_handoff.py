"""One-shot replacement of a preloaded serial scorer after labeling completes."""
import argparse
from contextlib import ExitStack
import datetime as dt
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from .gpu_queue import atomic_json, is_idle, lock_file, query_gpus


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def boundary_state(plan):
    """Accept only the deliberate output-reservation failure, never other failures."""
    reserved = Path(plan['reserved_output'])
    marker = read_json(reserved / 'BATCH_HANDOFF.json')
    if marker.get('replacement_output') != plan['output']:
        raise RuntimeError('Missing or mismatched output reservation')
    labels = read_json(Path(plan['labels']) / 'status.json')
    pipeline = read_json(Path(plan['old_pipeline']) / 'status.json')
    queue = read_json(Path(plan['old_queue']) / 'state.json')
    expected_error = str(FileExistsError(17, 'File exists', str(reserved)))
    if pipeline.get('status') == 'failed':
        if pipeline.get('phase') != 'scorer' or pipeline.get('error') != expected_error:
            raise RuntimeError('Original pipeline failed for a different reason: ' + str(pipeline))
        if labels.get('status') != 'completed':
            raise RuntimeError('Boundary failure without completed labels')
        jobs = queue.get('jobs', [])
        if queue.get('status') == 'failed' and len(jobs) == 1 and jobs[0].get('returncode') == 1:
            return 'ready'
    elif pipeline.get('status') not in ['running', None]:
        raise RuntimeError('Unexpected original pipeline state: ' + str(pipeline))
    if labels.get('status') == 'failed':
        raise RuntimeError('Label collection failed; replacement will not run')
    return 'waiting_for_labels_and_boundary'


def run(plan, state_dir, poll=10):
    root = Path(plan['project_root']).resolve()
    if socket.gethostname() != plan['hostname'] or root != Path('/root/data2/w2s_mvp'):
        raise RuntimeError('Unexpected server or project root')
    for name in ['reserved_output', 'output', 'labels', 'old_pipeline', 'old_queue', 'working_dir']:
        if not Path(plan[name]).resolve().is_relative_to(root):
            raise ValueError('Path outside project root: ' + name)
    state_dir = Path(state_dir).resolve()
    if not state_dir.is_relative_to(root):
        raise ValueError('State directory outside project root')
    state_dir.mkdir(exist_ok=False)
    state = dict(status='waiting', pid=os.getpid(), gpu_uuid=plan['gpu_uuid'],
                 output=plan['output'], intentional_replacement=True,
                 original_pipeline=plan['old_pipeline'])

    def save(**values):
        state.update(values, updated_at=dt.datetime.now(dt.timezone.utc).isoformat())
        atomic_json(state_dir / 'status.json', state)

    try:
        with ExitStack() as stack:
            unique = lock_file(root / 'deployment/locks/scorer_handoff.lock')
            if unique is None:
                raise RuntimeError('Another scorer handoff already exists')
            stack.enter_context(unique)
            save()
            deadline = time.monotonic() + 24 * 3600
            while True:
                if (state_dir / 'STOP').exists():
                    save(status='stopped')
                    return 1
                if time.monotonic() > deadline:
                    raise TimeoutError('Handoff did not become ready within 24 hours')
                phase = boundary_state(plan)
                save(phase=phase)
                if phase == 'ready':
                    break
                if not Path('/proc/' + str(plan['old_worker_pid'])).exists():
                    # Give the supervisor one poll to record the worker exit.
                    time.sleep(poll)
                    if boundary_state(plan) != 'ready':
                        raise RuntimeError('Original worker disappeared without expected boundary state')
                    break
                time.sleep(poll)
            while True:
                if (state_dir / 'STOP').exists():
                    save(status='stopped')
                    return 1
                if time.monotonic() > deadline:
                    raise TimeoutError('Reserved GPU did not become available within 24 hours')
                with ExitStack() as attempt:
                    queue_lock = lock_file(root / 'deployment/locks/queue.lock')
                    if queue_lock is not None:
                        attempt.enter_context(queue_lock)
                        gpu_lock = lock_file(root / ('deployment/locks/' + plan['gpu_uuid'] + '.lock'))
                        if gpu_lock is not None:
                            attempt.enter_context(gpu_lock)
                            snapshot = {g['uuid']: g for g in query_gpus()}
                            if plan['gpu_uuid'] in snapshot and is_idle(snapshot[plan['gpu_uuid']]):
                                stack.enter_context(attempt.pop_all())
                                break
                save(phase='waiting_for_released_locks_and_idle_gpu')
                time.sleep(poll)
            if Path(plan['output']).exists():
                raise FileExistsError(plan['output'])
            with (state_dir / 'scorer.log').open('x') as log:
                child = subprocess.Popen(plan['argv'], cwd=plan['working_dir'],
                    env=dict(os.environ, **plan['env'], CUDA_VISIBLE_DEVICES=plan['gpu_uuid']),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(queue_lock.fileno(), gpu_lock.fileno()))
            save(status='running', phase='batched_scorer', child_pid=child.pid,
                 started_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                 preliminary_runtime_hours=[1, 4],
                 estimate_note='Includes loading, bounded batch benchmark, fit, and evaluation; revise after preflight',
                 estimated_finish_beijing=[(dt.datetime.now(dt.timezone(dt.timedelta(hours=8))) +
                     dt.timedelta(hours=hours)).isoformat() for hours in [1, 4]])
            while child.poll() is None:
                save(scorer=read_json(Path(plan['output']) / 'status.json'))
                time.sleep(poll)
            result = read_json(Path(plan['output']) / 'status.json')
            if child.returncode != 0 or result.get('status') != 'completed':
                raise RuntimeError('Scorer failed; no automatic retry. Return code: ' + str(child.returncode))
            if not all((Path(plan['output']) / 'best' / name).is_file()
                       for name in ['head.pt', 'adapter_model.safetensors']):
                raise RuntimeError('Missing scorer checkpoint files')
            save(status='completed', scorer=result, returncode=child.returncode)
            return 0
    except Exception as error:
        save(status='failed', error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(read_json(args.plan), args.state_dir))
