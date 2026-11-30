"""Run frozen G1 on a second GPU, then admit G2 after the original audit."""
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
        if (root != Path('/root/blockdata/w2s_mvp') or socket.gethostname() != 'cs-d225a-8d1f2-server'
                or plan['server'] != dict(profile='old', hostname=socket.gethostname())
                or not code.is_relative_to(root / 'releases')):
            raise ValueError('Old-server identity/root/code binding mismatch')
        for source in (code / 'w2s/gate_queue.py', Path(__file__).resolve()):
            if not source.is_relative_to(root):
                raise ValueError('Supervisor source escapes old project root')
            asset = next((a for a in plan['assets'] if a['path'] == str(source) and a['role'] == 'code'), None)
            if not asset or hashlib.sha256(source.read_bytes()).hexdigest() != asset['sha256']:
                raise ValueError('Supervisor/queue source hash mismatch')
        sys.path.insert(0, str(code))
    from w2s import gate_queue
    gate_queue.check_plan(plan, local_test=local_test)
    return root, gate_queue


def original_audit(plan, root, within):
    state_path = within(plan['audit_state_file'], root / 'runs')
    state = read(state_path)
    if state_path != state_path.parent.parent / 'queue/state.json' or not (state_path.parent / 'STOP').is_file():
        raise ValueError('Original queue must have its STOP request')
    jobs = state['jobs']
    if len(jobs) != 3 or [j['kind'] for j in jobs] != ['audit', 'g1_probe', 'g2_probe']:
        raise ValueError('Unexpected original queue stages')
    for job in jobs[1:]:
        if job['status'] != 'pending' or within(job['output'], root / 'runs').exists():
            raise ValueError('Original probes already claimed or produced outputs')
    audit = jobs[0]
    status_path = within(plan['audit_status_file'], root / 'runs')
    if status_path != Path(audit['output']) / 'status.json':
        raise ValueError('Audit status path does not match original job')
    status = read(status_path) if status_path.exists() else {}
    if (audit['status'] in ('failed', 'blocked_by_gate') or state['status'] in ('failed', 'stopped_by_gate')
            or status.get('status') == 'failed' or audit.get('returncode') not in (None, 0)):
        return False, 'Original audit failed'
    if audit['status'] == 'completed':
        return (True, None) if audit.get('returncode') == 0 and status.get('status') == 'completed' else (False, 'Incomplete audit completion evidence')
    if state['status'] != 'stopping_after_job' or state.get('active_job') != audit['name']:
        return False, 'Original audit is no longer running'
    return False, None


def run(plan, *, local_test=False, poll_seconds=5):
    root, queue = dependencies(plan, local_test)
    if [j['kind'] for j in plan['jobs']] != ['g1_probe', 'g2_probe']:
        raise ValueError('Only one frozen G1 followed by G2 is admitted')
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]+', plan['gpu_uuid']):
        raise ValueError('Require one explicit GPU UUID')
    state_dir = queue.within(plan['state_dir'], plan['run_dir'])
    if state_dir == Path(plan['audit_state_file']).parent:
        raise ValueError('Supervisor cannot replace original queue state')
    _, initial_reason = original_audit(plan, root, queue.within)
    locks = root / 'deployment/locks'
    locks.mkdir(parents=True, exist_ok=True)
    handle = queue.queue_lock(locks / 'probe_handoff.lock')
    if handle is None:
        raise RuntimeError('Another probe handoff holds the lock')
    previous, stopping = {}, [False]
    try:
        state_dir.mkdir(parents=True, exist_ok=False)
        state = dict(status='starting', pid=os.getpid(), active_job=None,
                     gpu_uuid=plan['gpu_uuid'], jobs=[dict(j, status='pending') for j in plan['jobs']])
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda *_: stopping.__setitem__(0, True))

        def stopped():
            return stopping[0] or (state_dir / 'STOP').exists()

        def save(event=None, **fields):
            state['updated_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
            queue.atomic_json(state_dir / 'state.json', state)
            if event:
                record = dict(time=state['updated_at'], event=event, **fields)
                with (state_dir / 'events.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                print(json.dumps(record, ensure_ascii=False), flush=True)

        def block(reason):
            state.update(status='stopped_by_gate', active_job=None, gate_reason=reason)
            save('stopped_by_gate', reason=reason)
            return 2

        save('handoff_started')
        if initial_reason:
            return block(initial_reason)
        for index, job in enumerate(state['jobs']):
            if index:
                while not stopped():
                    ready, reason = original_audit(plan, root, queue.within)
                    if reason:
                        return block(reason)
                    if ready:
                        break
                    state['status'] = 'waiting_for_audit'
                    save()
                    time.sleep(poll_seconds)
            if stopped():
                state['status'] = 'stopped'
                save('handoff_stopped')
                return 0
            if Path(job['output']).exists():
                return block('Refusing existing output: ' + job['output'])
            env = queue.execution_env(plan, root)
            env['CUDA_VISIBLE_DEVICES'] = plan['gpu_uuid']
            job.update(status='running', timing=queue.timing(job))
            state.update(status='running', active_job=job['name'])
            options = {'start_new_session': True} if os.name == 'posix' else {'creationflags': subprocess.CREATE_NO_WINDOW}
            with (state_dir / (job['name'] + '.log')).open('x', encoding='utf-8') as log:
                process = subprocess.Popen(job['argv'], cwd=plan.get('code_dir', root), env=env,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **options)
                job['pid'] = process.pid
                save('job_started', job=job['name'], timing=job['timing'])
                while process.poll() is None:
                    state['status'] = 'stopping_after_job' if stopped() else 'running'
                    save()
                    time.sleep(poll_seconds)
                job['returncode'] = process.returncode
            if process.returncode != 0:
                job['status'] = 'failed'
                return block('Probe exited with code ' + str(process.returncode))
            _, reason = queue.validate_stage(job, False, True)
            if isinstance(reason, str):
                job['status'] = 'blocked_by_gate'
                return block(reason)
            job.update(status='completed', validation=reason, finished_at=dt.datetime.now(dt.timezone.utc).isoformat())
            state['active_job'] = None
            save('job_completed', job=job['name'])
        state['status'] = 'stopped' if stopped() else 'completed'
        save(state['status'])
        return 0
    except Exception as error:
        if 'state' in locals():
            state.update(status='failed', error=str(error))
            save('handoff_failed', error=str(error))
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--local-test', action='store_true')
    args = parser.parse_args()
    plan = read(args.manifest)
    if args.manifest.resolve() != Path(plan['run_dir']).resolve() / 'plan.json':
        parser.error('Manifest must be the prepared run plan.json')
    raise SystemExit(run(plan, local_test=args.local_test))
