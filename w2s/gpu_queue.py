"""Run a prepared experiment queue only after >600 seconds of observed GPU idle."""
import argparse
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from monitor.remote_probe import parse_gpus


def query_gpus():
    xml = subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True, timeout=8)
    indices = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
                                       '--format=csv,noheader'], text=True, timeout=8)
    return parse_gpus(xml, indices)


def is_idle(gpu):
    values = [gpu.get(k) for k in ['used_mib', 'free_mib', 'util_percent']]
    return (gpu.get('processes_known') is True and not gpu.get('processes')
            and all(v is not None and math.isfinite(v) for v in values)
            and 0 <= values[0] <= 256 and values[1] >= 24576 and 0 <= values[2] <= 2)


class IdleGate:
    def __init__(self, seconds=600, poll=15):
        self.seconds, self.max_gap = seconds, poll * 2 + 5
        self.since = {}
        self.last = None

    def reset(self):
        self.since.clear()
        self.last = None

    def observe(self, gpus, now):
        if self.last is not None and (now - self.last > self.max_gap or now < self.last):
            self.reset()
        self.last = now
        self.since = {g['uuid']: self.since.get(g['uuid'], now) for g in gpus if is_idle(g)}
        for gpu in gpus:
            gpu['idle_seconds'] = round(now - self.since[gpu['uuid']], 1) if gpu['uuid'] in self.since else 0
        return [g for g in gpus if g['uuid'] in self.since and now - self.since[g['uuid']] > self.seconds]


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def lock_file(path):
    import fcntl
    handle = path.open('a+')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def validate_job(job):
    output = Path(job['output'])
    status = json.loads((output / 'status.json').read_text())
    if status.get('status') != 'completed' or status.get('rollout_tokens') != job['tokens']:
        raise ValueError('Job did not finish the exact training-token budget')
    if job.get('require_update') and status.get('updates', 0) <= 0:
        raise ValueError('Preflight had no actual optimizer update; pilot remains blocked')
    with (output / 'metrics.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or int(rows[-1]['rollout_tokens']) != job['tokens']:
        raise ValueError('Missing final metrics')
    if any(not math.isfinite(float(row['accuracy'])) for row in rows):
        raise ValueError('Non-finite accuracy')
    if any(int(r['total_generated_tokens']) != int(r['rollout_tokens']) + int(r['eval_tokens']) for r in rows):
        raise ValueError('Evaluation and training token accounting mismatch')
    previous, branched = 0, False
    for line in (output / 'train.jsonl').open():
        entry = json.loads(line)
        used = sum(entry['completion_lengths']) - sum(entry['train_starts']) + entry.get('untrained_main_tokens', 0)
        if used != entry['rollout_tokens'] - previous:
            raise ValueError('Branch token accounting mismatch')
        previous = entry['rollout_tokens']
        branched |= bool(entry.get('selected'))
        if not math.isfinite(float(entry['loss'])) or not math.isfinite(float(entry['grad_norm'])):
            raise ValueError('Non-finite training metrics')
    if previous != job['tokens']:
        raise ValueError('Training log does not reach budget')
    if job['method'] in ['weak', 'learned'] and (not branched or int(rows[-1]['weak_forward_tokens']) <= 0):
        raise ValueError('Weak scorer or branching never executed')
    return {'updates': status['updates'], 'accuracy': float(rows[-1]['accuracy']),
            'peak_cuda_gb': float(rows[-1]['peak_cuda_gb'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--idle-seconds', type=float, default=600)
    parser.add_argument('--poll-seconds', type=float, default=15)
    parser.add_argument('--start-now', action='store_true',
                        help='Explicit manual authorization: first job skips idle duration, never idle checks')
    args = parser.parse_args()
    if args.idle_seconds < 600 or not 1 <= args.poll_seconds <= 60:
        parser.error('Production queue requires idle-seconds >=600 and poll-seconds in [1,60]')
    plan = json.loads(args.manifest.read_text())
    root, state_dir = Path(plan['working_dir']), args.state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    locks = root / 'deployment/locks'
    locks.mkdir(parents=True, exist_ok=True)
    queue_lock = lock_file(locks / 'queue.lock')
    if queue_lock is None:
        raise RuntimeError('Another queue or inherited experiment worker owns the queue lock')
    state_path = state_dir / 'state.json'
    if state_path.exists():
        queue_lock.close()
        raise RuntimeError('State directory already exists; inspect it before explicitly creating a new queue')
    state = {'status': 'waiting', 'pid': os.getpid(), 'idle_seconds_required': args.idle_seconds,
             'manual_immediate_first_job': args.start_now,
             'poll_seconds': args.poll_seconds, 'jobs': [dict(j, status='pending') for j in plan['jobs']],
             'gpus': [], 'active_job': None, 'postprocess': 'pending'}
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def stop_requested():
        return stopping or (state_dir / 'STOP').exists()

    def save(event=None):
        state['updated_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
        atomic_json(state_path, state)
        if event:
            with (state_dir / 'events.jsonl').open('a') as f:
                f.write(json.dumps({'time': state['updated_at'], **event}) + '\n')
            print(json.dumps({'time': state['updated_at'], **event}), flush=True)

    gate = IdleGate(args.idle_seconds, args.poll_seconds)

    def eligible_gpus(gpus, job):
        eligible = gate.observe(gpus, time.monotonic())
        if args.start_now and job is state['jobs'][0]:
            return [gpu for gpu in gpus if is_idle(gpu)]
        return eligible

    save({'event': 'queue_started', 'jobs': len(state['jobs'])})
    try:
        for job in state['jobs']:
            while True:
                if stop_requested():
                    state['status'] = 'stopped'
                    save({'event': 'queue_stopped'})
                    return 0
                try:
                    gpus = query_gpus()
                    eligible = eligible_gpus(gpus, job)
                    state.update(status='waiting', gpus=gpus, error=None)
                    save()
                except Exception as error:
                    gate.reset()
                    state.update(status='waiting', gpus=[], error=str(error))
                    save({'event': 'gpu_query_failed', 'error': str(error)})
                    time.sleep(args.poll_seconds)
                    continue
                claimed = None
                for gpu in eligible:
                    handle = lock_file(locks / (gpu['uuid'] + '.lock'))
                    if handle is not None:
                        claimed = gpu, handle
                        break
                if claimed is None:
                    time.sleep(args.poll_seconds)
                    continue
                gpu, gpu_lock = claimed
                try:
                    # Second full observation after acquiring our advisory lock.
                    try:
                        latest = eligible_gpus(query_gpus(), job)
                    except Exception as error:
                        gate.reset()
                        state.update(gpus=[], error=str(error))
                        save({'event': 'final_check_failed', 'error': str(error)})
                        time.sleep(args.poll_seconds)
                        continue
                    if not any(g['uuid'] == gpu['uuid'] for g in latest) or stop_requested():
                        continue
                    if Path(job['output']).exists():
                        raise FileExistsError('Refusing to overwrite job output: ' + job['output'])
                    state['active_job'] = job['name']
                    state['status'] = job['status'] = 'starting'
                    state['gpus'] = []
                    job.update(gpu_uuid=gpu['uuid'], gpu_index=gpu['index'],
                               started_at=dt.datetime.now(dt.timezone.utc).isoformat())
                    save({'event': 'launch_checked', 'job': job['name'], 'gpu': gpu['uuid'],
                          'idle_observed_seconds': gpu['idle_seconds']})
                    env = dict(os.environ, **plan.get('env', {}), CUDA_VISIBLE_DEVICES=gpu['uuid'])
                    with (state_dir / (job['name'] + '.log')).open('x') as log:
                        process = subprocess.Popen(job['argv'], cwd=root, env=env, stdin=subprocess.DEVNULL,
                                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                                   pass_fds=(queue_lock.fileno(), gpu_lock.fileno()))
                        job['pid'] = process.pid
                        state['status'] = job['status'] = 'running'
                        save({'event': 'job_started', 'job': job['name'], 'pid': process.pid})
                        while process.poll() is None:
                            state['status'] = 'stopping_after_job' if stop_requested() else 'running'
                            save()
                            time.sleep(min(args.poll_seconds, 5))
                        job['returncode'] = process.returncode
                    if process.returncode:
                        raise RuntimeError('Job exited with code ' + str(process.returncode))
                    job['validation'] = validate_job(job)
                    job['status'] = 'completed'
                    state['active_job'] = None
                    gate.reset()  # Every next GPU process must earn a fresh >10-minute window.
                    save({'event': 'job_completed', 'job': job['name'], **job['validation']})
                    break
                finally:
                    gpu_lock.close()
        if stop_requested():
            state['status'] = 'stopped'
        else:
            state['status'] = 'plotting'
            save()
            with (state_dir / 'plot.log').open('w') as log:
                subprocess.run(plan['postprocess'], cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
            state.update(status='completed', postprocess='completed')
        save({'event': state['status']})
        return 0
    except Exception as error:
        state.update(status='failed', error=str(error))
        if state['active_job']:
            job['status'] = 'failed'
        save({'event': 'queue_failed', 'error': str(error)})
        raise
    finally:
        queue_lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
