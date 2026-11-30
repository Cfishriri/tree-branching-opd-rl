"""Run the one predeclared frozen G2 reserve extension; never train or retry."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def run(plan, *, local_test=False, poll_seconds=5, query=None):
    sys.path.insert(0, plan['code_dir'])
    from w2s import gate_queue as queue
    from scripts.g2_dual_handoff import terminate_worker
    root = queue.check_plan(plan, local_test=local_test)
    if len(plan['jobs']) != 2 or any(j['kind'] != 'g2_probe' for j in plan['jobs']):
        raise ValueError('Require exactly two frozen reserve shards')
    prior = queue.within(plan['prior_merged'], root / 'runs')
    prior_status = json.loads((prior / 'status.json').read_text(encoding='utf-8'))
    summary = prior_status['summary']
    if (prior_status['status'] != 'completed' or prior_status['gate_passed'] is not False
            or prior_status['gate_failures'] != ['question_macro_mixed_rate']
            or prior_status['questions'] != 128
            or not summary['mixed_cluster95'][0] < .15 < summary['mixed_cluster95'][1]):
        raise ValueError('Original result is not eligible for the predeclared boundary extension')
    if queue.digest(prior / 'status.json') != plan['prior_status_sha256']:
        raise ValueError('Original gate evidence changed')
    uuids = plan['gpu_uuids']
    if len(uuids) != 2 or len(set(uuids)) != 2:
        raise ValueError('Require two distinct GPUs')
    if not local_test:
        original_path = queue.within(plan['original_plan'], root / 'runs')
        if queue.digest(original_path) != plan['original_plan_sha256']:
            raise ValueError('Original launch plan changed')
        original = json.loads(original_path.read_text(encoding='utf-8'))
        if plan['code_dir'] != original['code_dir'] or plan['python'] != original['python']:
            raise ValueError('Original sampler/environment changed')
        model_assets = lambda p: sorted((a['path'], a['sha256']) for a in p['assets'] if a['role']=='model')
        if model_assets(plan) != model_assets(original):
            raise ValueError('Original model assets changed')
        for index, job in enumerate(plan['jobs']):
            for key, expected in {'--stage':'g2', '--partition':'g2_reserve',
                                  '--shard-index':str(index), '--shard-count':'2'}.items():
                if queue.unique_option(job['argv'], key) != expected:
                    raise ValueError('Reserve command contract mismatch')
            for key in ('--model','--data-manifest','--max-new-tokens','--seed'):
                if queue.unique_option(job['argv'],key) != queue.unique_option(original['jobs'][index]['argv'],key):
                    raise ValueError('Original sampling setting changed: '+key)
    lock = queue.queue_lock(root / 'deployment/locks/g2_boundary_extension.lock')
    if lock is None:
        raise RuntimeError('Another boundary extension supervisor owns the lock')
    processes, streams, previous = [], [], {}
    created = False
    stopped = [False]
    state_dir = Path(plan['state_dir'])
    started = time.perf_counter()
    state = dict(status='starting', pid=os.getpid(), formal_training_ready=False,
                 jobs=[dict(j, status='pending') for j in plan['jobs']])
    def save():
        state.update(updated_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                     wall_seconds=time.perf_counter()-started)
        queue.atomic_json(state_dir / 'state.json', state)
    try:
        state_dir.mkdir(parents=True, exist_ok=False)
        created = True
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda *_: stopped.__setitem__(0, True))
        query = query or queue.query_gpus
        save()
        for index, job in enumerate(state['jobs']):
            if stopped[0] or (state_dir/'STOP').exists():
                for process in processes:
                    terminate_worker(process)
                state['status'] = 'stopped'
                save()
                return 0
            if not local_test:
                gpu = next((g for g in query() if g['uuid'] == uuids[index]), None)
                if gpu is None or 'A800' not in gpu['name'] or not queue.is_idle(gpu):
                    raise RuntimeError('Assigned GPU is no longer idle')
            env = queue.execution_env(plan, root)
            env['CUDA_VISIBLE_DEVICES'] = uuids[index]
            stream = (state_dir / (job['name']+'.log')).open('x', encoding='utf-8')
            streams.append(stream)
            options = {'start_new_session':True} if os.name == 'posix' else {'creationflags':subprocess.CREATE_NO_WINDOW}
            process = subprocess.Popen(job['argv'], cwd=plan['code_dir'], env=env,
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, **options)
            processes.append(process)
            job.update(status='running', pid=process.pid, gpu_uuid=uuids[index], timing=queue.timing(job))
            state['status'] = 'running'
            save()
        while True:
            if stopped[0] or (state_dir / 'STOP').exists():
                for process in processes:
                    terminate_worker(process)
                state['status'] = 'stopped'
                save()
                return 0
            for job, process in zip(state['jobs'], processes):
                path = Path(job['output']) / 'status.json'
                code = process.poll()
                try:
                    status = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
                except PermissionError:
                    # Windows can briefly deny opening a file during atomic replacement.
                    if os.name != 'nt' or code is not None:
                        raise
                    status = {}
                job.update(worker_status=status.get('status'), questions=status.get('questions',0),
                           generated_tokens=status.get('generated_tokens',0))
                if code is not None:
                    job['returncode'] = code
                    if code != 0 or status.get('status') != 'completed':
                        raise RuntimeError('Reserve shard failed; no retry: '+job['name'])
                    job['status'] = 'completed'
            if all(j['status'] == 'completed' for j in state['jobs']):
                state['status'] = 'awaiting_extension_adjudication'
                save()
                return 0
            save()
            time.sleep(poll_seconds)
    except Exception as error:
        for process in processes:
            terminate_worker(process)
        state.update(status='failed', error=str(error))
        if created:
            save()
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        for stream in streams:
            stream.close()
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.manifest.read_text(encoding='utf-8'))
    if args.manifest.resolve() != Path(plan['run_dir']).resolve() / 'plan.json':
        parser.error('Require the prepared run plan.json')
    raise SystemExit(run(plan))
