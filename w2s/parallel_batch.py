"""Explicitly authorized bounded parallel batch; one worker per idle GPU."""
import argparse
from contextlib import ExitStack
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .gpu_queue import atomic_json, is_idle, lock_file, query_gpus, validate_job


def validate_labels(job):
    output = Path(job['output'])
    status = json.loads((output / 'status.json').read_text())
    questions = [json.loads(line) for line in (output / 'questions.jsonl').read_text().splitlines()]
    nodes = [json.loads(line) for line in (output / 'nodes.jsonl').read_text().splitlines()]
    assert status['status'] == 'completed' and len(questions) == status['questions'] == 64
    assert len(nodes) == status['nodes'] and nodes
    assert len({q['example_id'] for q in questions}) == 64
    assert sum(q['split'] == 'validation' for q in questions) == 16
    assert sum(q['generated_tokens'] for q in questions) == status['generated_tokens'] <= 557056
    for q in questions:
        selected = [n for n in nodes if n['example_id'] == q['example_id']]
        assert len(selected) == q['nodes_collected']
        assert q['generated_tokens'] == len(q['main_tokens']) + sum(n['labels']['branch_generated_tokens'] for n in selected)
        for n in selected:
            assert n['split'] == q['split'] and n['features']['prefix_tokens'] == q['main_tokens'][:n['features']['node']]
            rewards = [n['evidence']['main_reward']] + n['evidence']['branch_rewards']
            assert len(rewards) == 5
            assert n['labels']['mixed_group'] == int(min(rewards) < max(rewards))
            assert n['labels']['branch_generated_tokens'] == sum(map(len, n['evidence']['suffix_tokens']))
    return {k: status[k] for k in ['questions', 'nodes', 'mixed_groups', 'generated_tokens']}


def run(plan, state_dir, poll=5):
    root, state_dir = Path(plan['working_dir']), Path(state_dir)
    locks = Path(plan.get('lock_dir', root / 'deployment/locks'))
    locks.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        concurrent = plan.get('concurrent_admission', False)
        queue_lock = None
        if not concurrent:
            queue_lock = lock_file(locks / 'queue.lock')
            if queue_lock is None:
                raise RuntimeError('Another dispatcher/worker still holds the project lock')
            stack.enter_context(queue_lock)
        if plan.get('preflight'):
            validate_job(plan['preflight'])
        jobs = [dict(j, status='pending') for j in plan['jobs']]
        uuids = [j['gpu_uuid'] for j in jobs]
        if len(set(uuids)) != len(uuids):
            raise ValueError('Each job requires a distinct GPU UUID')
        for job in jobs:
            if Path(job['output']).exists():
                raise FileExistsError(job['output'])
        gpu_locks = {}
        for uuid in uuids:
            handle = lock_file(locks / (uuid + '.lock'))
            if handle is None:
                raise RuntimeError('GPU lock already owned: ' + uuid)
            gpu_locks[uuid] = stack.enter_context(handle)
        snapshot = {g['uuid']: g for g in query_gpus()}
        if not all(uuid in snapshot and is_idle(snapshot[uuid]) for uuid in uuids):
            raise RuntimeError('Assigned GPU is no longer idle')
        state_dir.mkdir(parents=True, exist_ok=False)
        state = dict(status='starting', pid=os.getpid(), jobs=jobs, simultaneous=True,
                     concurrent_admission=concurrent,
                     postprocess='pending', timing_note='Concurrent GPUs share host CPU, I/O and power conditions')
        stopping = False

        def stop(signum, frame):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

        def save():
            state['updated_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
            atomic_json(state_dir / 'state.json', state)

        save()
        running = []
        failed = False
        for job in jobs:
            if failed or stopping or (state_dir / 'STOP').exists():
                job['status'] = 'not_started'
                continue
            try:
                current = {g['uuid']: g for g in query_gpus()}
                if job['gpu_uuid'] not in current or not is_idle(current[job['gpu_uuid']]):
                    raise RuntimeError('Final GPU recheck vetoed launch')
                env = dict(os.environ, **plan['env'], CUDA_VISIBLE_DEVICES=job['gpu_uuid'])
                with (state_dir / (job['name'] + '.log')).open('x') as log:
                    child = subprocess.Popen(job['argv'], cwd=root, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                             pass_fds=tuple(h.fileno() for h in
                                                 [queue_lock, gpu_locks[job['gpu_uuid']]] if h is not None))
                job.update(status='running', pid=child.pid, started_at=dt.datetime.now(dt.timezone.utc).isoformat())
                running.append((job, child))
            except Exception as error:
                job.update(status='failed', error=str(error))
                failed = True
            save()
        state['status'] = 'running'
        save()
        while running:
            for job, child in list(running):
                if child.poll() is None:
                    continue
                job['returncode'] = child.returncode
                try:
                    if child.returncode:
                        raise RuntimeError('Worker exited with code ' + str(child.returncode))
                    if job.get('kind') == 'teachability':
                        from .teachability_pipeline import validate_pipeline
                        job['validation'] = validate_pipeline(job['output'])
                    elif job.get('kind') == 'mixed_probe':
                        from .mixed_node_probe import validate_probe
                        job['validation'] = validate_probe(job['output'])
                    else:
                        job['validation'] = validate_labels(job) if job.get('kind') == 'labels' else validate_job(job)
                    job['status'] = 'completed'
                except Exception as error:
                    failed = True
                    job.update(status='failed', error=str(error))
                job['finished_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
                running.remove((job, child))
            save()
            if running:
                time.sleep(poll)
        state['status'] = 'failed' if failed else 'stopped' if any(j['status'] == 'not_started' for j in jobs) else 'completed'
        pilots = [j for j in jobs if j.get('kind') not in ['labels', 'teachability', 'mixed_probe']]
        if pilots and all(j['status'] == 'completed' for j in pilots):
            try:
                with (state_dir / 'plot.log').open('w') as log:
                    subprocess.run(plan['postprocess'], cwd=root, env=dict(os.environ, **plan['env'], CUDA_VISIBLE_DEVICES=''),
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                state['postprocess'] = 'completed'
            except Exception as error:
                state.update(status='failed', postprocess='failed', error=str(error))
        save()
        return 0 if state['status'] == 'completed' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.manifest.read_text()), args.state_dir))
