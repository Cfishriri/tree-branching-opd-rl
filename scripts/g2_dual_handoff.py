"""Preload one G2 shard, then run two disjoint shards after successful G1."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dependencies(plan, local_test):
    root = Path(plan['working_dir']).resolve()
    code = Path(plan.get('code_dir', root)).resolve()
    if not local_test:
        if (root != Path('/root/blockdata/w2s_mvp')
                or socket.gethostname() != 'cs-d225a-8d1f2-server'
                or plan['server'] != dict(profile='old', hostname=socket.gethostname())
                or not code.is_relative_to(root / 'releases')):
            raise ValueError('Old-server identity/root/code binding mismatch')
        for source in (code / 'w2s/gate_queue.py', Path(__file__).resolve()):
            asset = next((a for a in plan['assets'] if a['path'] == str(source)
                          and a['role'] == 'code'), None)
            if (not source.is_relative_to(root) or not asset
                    or hashlib.sha256(source.read_bytes()).hexdigest() != asset['sha256']):
                raise ValueError('Supervisor/queue source hash mismatch')
        sys.path.insert(0, str(code))
    from w2s import gate_queue
    gate_queue.check_plan(plan, local_test=local_test)
    return root, gate_queue


def predecessor(plan, root, within):
    """A stopped original dispatcher and true G1 gate are both required."""
    path = within(plan['g1_state_file'], root / 'runs')
    state = read(path)
    if not (path.parent / 'STOP').is_file():
        raise ValueError('Original handoff requires STOP before claiming its G2')
    jobs = state['jobs']
    if [j['kind'] for j in jobs] != ['g1_probe', 'g2_probe']:
        raise ValueError('Unexpected original handoff stages')
    if jobs[1]['status'] != 'pending' or within(jobs[1]['output'], root / 'runs').exists():
        raise ValueError('Original G2 already claimed or produced outputs')
    g1 = jobs[0]
    status_path = within(Path(g1['output']) / 'status.json', root / 'runs')
    status = read(status_path) if status_path.exists() else {}
    if (state['status'] in ('failed', 'stopped_by_gate')
            or g1['status'] in ('failed', 'blocked_by_gate')
            or g1.get('returncode') not in (None, 0) or status.get('status') == 'failed'):
        return False, 'G1 failed; G2 will not generate'
    if g1['status'] == 'completed':
        if (type(g1.get('returncode')) is not int or g1['returncode'] != 0 or status.get('status') != 'completed'
                or status.get('gate_passed') is not True):
            return False, 'G1 completion/gate evidence is not accepted'
        if state['status'] == 'stopped':
            return True, None
        return False, None
    if g1['status'] != 'running' or state['status'] not in ('running', 'stopping_after_job'):
        return False, 'Original handoff cannot complete G1'
    return False, None


def audit_complete(plan, root, within):
    path = within(plan['audit_state_file'], root / 'runs')
    state = read(path)
    jobs = state['jobs']
    if [j['kind'] for j in jobs] != ['audit', 'g1_probe', 'g2_probe']:
        raise ValueError('Unexpected original audit queue stages')
    if not (path.parent / 'STOP').is_file():
        raise ValueError('Original audit queue must remain stopped')
    for job in jobs[1:]:
        if job['status'] != 'pending' or within(job['output'], root / 'runs').exists():
            raise ValueError('Original audit queue probes already claimed')
    status_path = within(plan['audit_status_file'], root / 'runs')
    if status_path != Path(jobs[0]['output']) / 'status.json':
        raise ValueError('Original audit status path mismatch')
    status = read(status_path)
    if (jobs[0]['status'] != 'completed' or type(jobs[0].get('returncode')) is not int or jobs[0]['returncode'] != 0
            or status.get('status') != 'completed'):
        return 'Original audit did not complete successfully'
    return None


def terminate_worker(process):
    if process.poll() is not None:
        return
    if os.name == 'posix':
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=10)


def run(plan, *, local_test=False, poll_seconds=5, query=None, merger=None):
    root, queue = dependencies(plan, local_test)
    uuids = plan['gpu_uuids']
    if (len(uuids) != 2 or len(set(uuids)) != 2
            or any(not re.fullmatch(r'GPU-[0-9a-fA-F-]+', uuid) for uuid in uuids)
            or [j['kind'] for j in plan['jobs']] != ['g2_probe', 'g2_probe']):
        raise ValueError('Require two G2 shards on distinct GPU UUIDs')
    state_dir = queue.within(plan['state_dir'], plan['run_dir'])
    merge_output = queue.within(plan.get('merge_output', str(Path(plan['run_dir']) / 'merged')), plan['run_dir'])
    if merge_output.exists() or merge_output == state_dir:
        raise FileExistsError('Refusing existing or colliding merge output')
    for job in plan['jobs']:
        output = Path(job['output']).resolve()
        if output == merge_output or output in merge_output.parents or merge_output in output.parents:
            raise ValueError('Merge and shard output directories overlap')
    if not local_test:
        for index, job in enumerate(plan['jobs']):
            argv = job['argv']
            expected = {'--stage': 'g2', '--partition': 'g2', '--shard-index': str(index),
                        '--shard-count': '2', '--wait-for-g1-state': str(Path(plan['g1_state_file']).resolve())}
            if any(queue.unique_option(argv, key) != value for key, value in expected.items()):
                raise ValueError('Shard command does not match handoff contract')
        for key in ('--model', '--data-manifest', '--max-new-tokens', '--seed'):
            if queue.unique_option(plan['jobs'][0]['argv'], key) != queue.unique_option(plan['jobs'][1]['argv'], key):
                raise ValueError('Shard configurations differ: ' + key)
    _, initial_reason = predecessor(plan, root, queue.within)
    initial_reason = initial_reason or audit_complete(plan, root, queue.within)
    locks = root / 'deployment/locks'
    locks.mkdir(parents=True, exist_ok=True)
    handle = queue.queue_lock(locks / 'dual_g2.lock')
    if handle is None:
        raise RuntimeError('Another dual G2 supervisor owns its lock')
    query = query or queue.query_gpus
    processes, logs, previous, stopping = {}, {}, {}, [False]
    started, released = time.perf_counter(), [None]
    try:
        state_dir.mkdir(parents=True, exist_ok=False)
        state = dict(status='starting', pid=os.getpid(), gpu_uuids=uuids,
                     jobs=[dict(j, status='pending') for j in plan['jobs']],
                     g1_ready=False, formal_training_ready=False, merge_output=str(merge_output))
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda *_: stopping.__setitem__(0, True))

        def save(event=None, **fields):
            state['updated_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
            state['wall_seconds'] = time.perf_counter() - started
            state['phase_timing_basis'] = 'Supervisor elapsed time includes loading and G1 waiting; generation phase starts at accepted G1 release.'
            if released[0] is not None:
                state['generation_phase_seconds'] = time.perf_counter() - released[0]
            queue.atomic_json(state_dir / 'state.json', state)
            if event:
                payload = dict(time=state['updated_at'], event=event, **fields)
                with (state_dir / 'events.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(payload, ensure_ascii=False) + '\n')
                print(json.dumps(payload, ensure_ascii=False), flush=True)

        def cancel_workers():
            for index, process in processes.items():
                terminate_worker(process)
                if state['jobs'][index]['status'] == 'running':
                    state['jobs'][index].update(status='cancelled', returncode=process.returncode)

        def block(reason):
            cancel_workers()
            state.update(status='stopped_by_gate', gate_reason=reason)
            save('stopped_by_gate', reason=reason)
            return 2

        def generation_estimate(job):
            reference = dict(job)
            reference.setdefault('estimate', dict(work_units=64, units_per_second_low=64/10800,
                units_per_second_high=64/3600,
                basis='Provisional two-shard G2 range 1-3 hours from release; revise after first measured groups.'))
            return queue.timing(reference)

        def accept_g1():
            if state['g1_ready']:
                return
            now = dt.datetime.now(dt.timezone.utc)
            released[0] = time.perf_counter()
            state.update(g1_ready=True, g1_released_at=now.isoformat(),
                         g1_released_at_beijing=now.astimezone(queue.BEIJING).isoformat())
            for job in state['jobs']:
                job['generation_estimate'] = generation_estimate(job)
                if 'preload_started_at' in job:
                    job['preload_and_g1_wait_seconds'] = (now - dt.datetime.fromisoformat(job['preload_started_at'])).total_seconds()
                if 'warm_wait_observed_at' in job:
                    job['observed_warm_wait_seconds'] = (now - dt.datetime.fromisoformat(job['warm_wait_observed_at'])).total_seconds()
            save('g1_passed_releasing_shards', estimates=[j['generation_estimate'] for j in state['jobs']])

        save('dual_handoff_started')
        if initial_reason:
            return block(initial_reason)
        while True:
            if stopping[0] or (state_dir / 'STOP').exists():
                cancel_workers()
                state['status'] = 'stopped'
                save('dual_handoff_stopped')
                return 0
            ready, reason = predecessor(plan, root, queue.within)
            reason = reason or audit_complete(plan, root, queue.within)
            if reason:
                return block(reason)
            if ready and not state['g1_ready']:
                accept_g1()
            gpus = query()
            state['gpus'] = gpus
            for index, job in enumerate(state['jobs']):
                if job['status'] == 'pending' and (index == 0 or ready):
                    gpu = next((g for g in gpus if g['uuid'] == uuids[index]), None)
                    if gpu is None or 'A800' not in gpu.get('name', '') or not queue.is_idle(gpu):
                        continue
                    # A previous worker can release CUDA before its queue polls
                    # the exit and releases the UUID lock. Keep waiting then.
                    admission = queue.queue_lock(locks / (uuids[index] + '.lock'))
                    if admission is None:
                        continue
                    admission.close()
                    if Path(job['output']).exists():
                        return block('Refusing existing shard output: ' + job['output'])
                    env = queue.execution_env(plan, root)
                    env['CUDA_VISIBLE_DEVICES'] = uuids[index]
                    now = dt.datetime.now(dt.timezone.utc)
                    job.update(status='running', gpu_uuid=uuids[index],
                               preload_started_at=now.isoformat(),
                               preload_started_at_beijing=now.astimezone(queue.BEIJING).isoformat(),
                               timing_note='Preload and G1 waiting precede generation; generation estimate starts at G1 release.')
                    options = {'start_new_session': True} if os.name == 'posix' else {'creationflags': subprocess.CREATE_NO_WINDOW}
                    logs[index] = (state_dir / (job['name'] + '.log')).open('x', encoding='utf-8')
                    processes[index] = subprocess.Popen(job['argv'], cwd=plan.get('code_dir', root), env=env,
                        stdin=subprocess.DEVNULL, stdout=logs[index], stderr=subprocess.STDOUT, **options)
                    job['pid'] = processes[index].pid
                    save('shard_started', shard_index=index, pid=job['pid'], gpu_uuid=uuids[index],
                         preload_started_at_beijing=job['preload_started_at_beijing'],
                         generation_estimate=job.get('generation_estimate'))
                if index not in processes or job['status'] != 'running':
                    continue
                status_path = Path(job['output']) / 'status.json'
                child_status = read(status_path) if status_path.exists() else {}
                if child_status.get('status') == 'waiting_for_g1' and 'warm_wait_observed_at' not in job:
                    job['warm_wait_observed_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
                    save('shard_warm_waiting', shard_index=index)
                if child_status.get('generated_tokens', 0) > 0 and 'first_tokens_observed_at' not in job:
                    if not ready:
                        # G1 can finish while query/load/status I/O is in progress.
                        ready, reason = predecessor(plan, root, queue.within)
                        reason = reason or audit_complete(plan, root, queue.within)
                        if reason or not ready:
                            return block(reason or 'Shard generated before original handoff released G1')
                        accept_g1()
                    job['first_tokens_observed_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
                    save('shard_generation_observed', shard_index=index)
                job['worker_status'] = child_status.get('status', 'starting')
                job['questions'] = child_status.get('questions', 0)
                job['generated_tokens'] = child_status.get('generated_tokens', 0)
                returncode = processes[index].poll()
                if returncode is None:
                    continue
                job['returncode'] = returncode
                if returncode != 0 or child_status.get('status') != 'completed':
                    job['status'] = 'failed'
                    return block('Shard exited or failed completion: ' + job['name'])
                job.update(status='completed', finished_at=dt.datetime.now(dt.timezone.utc).isoformat())
                save('shard_completed', shard_index=index)
            if all(job['status'] == 'completed' for job in state['jobs']):
                if not ready:
                    return block('Shards completed before G1 acceptance')
                if merger is None:
                    from w2s.hard_math_merge import merge
                    merger = merge
                state['status'] = 'merging'
                save('merge_started')
                merger([Path(job['output']) for job in state['jobs']], merge_output)
                combined = read(merge_output / 'status.json')
                state['merge_status'] = combined
                if combined.get('status') != 'completed' or combined.get('gate_passed') is not True:
                    return block('Merged G2 gate failed: ' + str(combined.get('gate_failures')))
                state['status'] = 'completed'
                save('completed')
                return 0
            state['status'] = 'running' if ready else 'waiting_for_g1_with_warm_shard'
            save()
            time.sleep(poll_seconds)
    except Exception as error:
        for process in processes.values():
            terminate_worker(process)
        if 'state' in locals():
            state.update(status='failed', error=str(error))
            save('dual_handoff_failed', error=str(error))
        raise
    finally:
        for log in logs.values():
            log.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--local-test', action='store_true')
    args = parser.parse_args()
    plan = read(args.manifest)
    if args.manifest.resolve() != Path(plan['run_dir']).resolve() / 'plan.json':
        parser.error('Manifest must be the prepared run plan.json')
    raise SystemExit(run(plan, local_test=args.local_test))
