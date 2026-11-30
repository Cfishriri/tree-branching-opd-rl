"""Stage-aware queue; every GPU job earns a fresh, strictly >600 s idle window."""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time

from .gpu_queue import IdleGate, atomic_json, is_idle, lock_file, query_gpus, validate_job


MODULES = {'audit': 'w2s.logprob_audit', 'g1_probe': 'w2s.hard_math_probe',
           'g2_probe': 'w2s.hard_math_probe', 'train': 'w2s.train'}
ROOTS = {'new': Path('/root/data2/w2s_mvp'), 'old': Path('/root/blockdata')}
BEIJING = dt.timezone(dt.timedelta(hours=8))
CACHE_PATHS = {'HF_HOME': 'cache/huggingface', 'HF_HUB_CACHE': 'cache/huggingface/hub',
               'TRANSFORMERS_CACHE': 'cache/huggingface/hub',
               'HF_DATASETS_CACHE': 'cache/huggingface/datasets', 'XDG_CACHE_HOME': 'cache',
               'MPLCONFIGDIR': 'cache/matplotlib', 'TORCH_HOME': 'cache/torch',
               'CUDA_CACHE_PATH': 'cache/cuda', 'PIP_CACHE_DIR': 'cache/pip',
               'TRITON_CACHE_DIR': 'cache/triton', 'TORCHINDUCTOR_CACHE_DIR': 'cache/torchinductor',
               'TMPDIR': 'tmp', 'TMP': 'tmp', 'TEMP': 'tmp',
               'PYTHONPYCACHEPREFIX': 'cache/pycache'}
ENV_KEYS = {'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE',
            'TOKENIZERS_PARALLELISM', 'PYTHONUNBUFFERED', 'OMP_NUM_THREADS'}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(part)
    return result.hexdigest()


def within(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f'Path escapes permitted root: {path}')
    return path


def queue_lock(path):
    """Use the existing flock on Linux, a nonblocking byte lock for Windows tests."""
    if os.name == 'posix':
        return lock_file(path)
    import msvcrt
    handle = Path(path).open('a+b')
    if handle.seek(0, 2) == 0:
        handle.write(b'0')
        handle.flush()
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        handle.close()
        return None
    return handle


def runtime_env(root, extra=None):
    extra = extra or {}
    if set(extra) - ENV_KEYS:
        raise ValueError('Unsupported environment overrides: ' + str(sorted(set(extra) - ENV_KEYS)))
    env = dict(os.environ)
    for key in list(env):
        if key.startswith('W2S_QUEUE_'):
            del env[key]
    env.update({key: str(value) for key, value in extra.items()})
    for key, relative in CACHE_PATHS.items():
        location = within(Path(root) / relative, root)
        location.mkdir(parents=True, exist_ok=True)
        env[key] = str(location)
    return env


def unique_option(argv, name):
    """Match argparse's two full spellings, reject duplicates and abbreviations."""
    values = []
    for i, arg in enumerate(argv):
        option, separator, value = arg.partition('=')
        if option.startswith('--') and option != name and name.startswith(option):
            raise ValueError('Abbreviated ' + name + ' is not allowed')
        if option == name:
            if not separator:
                if i + 1 == len(argv) or argv[i+1].startswith('--'):
                    raise ValueError('Missing value for ' + name)
                value = argv[i+1]
            values.append(value)
    if len(values) != 1 or not values[0]:
        raise ValueError('Exactly one ' + name + ' is required')
    return values[0]


def check_plan(plan, *, verify_hashes=True, local_test=False):
    """Fail closed before any GPU work; local-test plans cannot run as production."""
    if plan.get('schema_version') != 1 or plan.get('prepared') is not True:
        raise ValueError('A prepared schema_version=1 plan is required')
    if bool(plan.get('local_test')) != bool(local_test):
        raise ValueError('Production/local-test mode mismatch')
    root = Path(plan['working_dir']).resolve()
    if not root.is_dir():
        raise ValueError('Working directory does not exist')
    code_dir = within(plan.get('code_dir', root), root)
    if not code_dir.is_dir():
        raise ValueError('Code directory does not exist')
    if not local_test:
        server = plan['server']
        allowed = ROOTS.get(server.get('profile'))
        if os.name != 'posix' or allowed is None or (root != allowed and not (
                server['profile'] == 'old' and allowed in root.parents)):
            raise ValueError('Production server root/platform mismatch')
        if not server.get('hostname') or socket.gethostname() != server['hostname']:
            raise ValueError('Server identity mismatch')
        if code_dir != root and (root / 'releases' not in code_dir.parents):
            raise ValueError('Code must be at project root or in a named release')
        if Path(__file__).resolve().parents[1] != code_dir:
            raise ValueError('Running queue source does not match code_dir')
        executable = Path(os.path.abspath(plan.get('python', os.sys.executable)))
        if root not in executable.parents or not executable.is_file():
            raise ValueError('Queue requires the project Python environment')
    run = within(plan['run_dir'], root / 'runs')
    if run == root / 'runs':
        raise ValueError('A new named run directory is required')
    within(plan['state_dir'], run)
    if Path(plan['state_dir']).resolve() == run:
        raise ValueError('State directory must be a child of the new run')
    if set(plan.get('env', {})) - ENV_KEYS:
        raise ValueError('Unsupported environment overrides')
    g0 = plan['g0']
    g0_path = within(g0['path'], root)
    if verify_hashes and digest(g0_path) != g0['sha256']:
        raise ValueError('G0 report hash mismatch')
    report = json.loads(g0_path.read_text(encoding='utf-8'))
    if report.get('status') != 'passed':
        raise ValueError('G0 CPU acceptance report must have status=passed')
    if report.get('scope') == 'linux_server_frozen_probes_only' and any(j['kind'] == 'train' for j in plan['jobs']):
        raise ValueError('This Linux G0 report admits frozen probes only')
    assets = plan['assets']
    if not assets or not {'model', 'data'}.issubset({a['role'] for a in assets}):
        raise ValueError('Explicit model and data asset hashes are required')
    for asset in assets:
        if not re.fullmatch(r'[0-9a-f]{64}', asset.get('sha256', '')):
            raise ValueError('Invalid SHA256 in asset manifest')
        if verify_hashes and digest(asset['path']) != asset['sha256']:
            raise ValueError('Asset hash mismatch: ' + asset['path'])
    if not local_test:
        if not any(a['role'] == 'model' and str(a['path']).endswith('.safetensors') for a in assets):
            raise ValueError('Model manifest must include weight shards')
        expected_code = {str(code_dir / 'w2s' / f) for f in ('gate_queue.py', 'gpu_queue.py')}
        if not expected_code.issubset({a['path'] for a in assets if a['role'] == 'code'}):
            raise ValueError('Queue source hashes are required')
    jobs, names, outputs, last = plan['jobs'], set(), [], -1
    if not jobs:
        raise ValueError('Empty queue')
    for job in jobs:
        kind, name = job['kind'], job['name']
        if kind not in MODULES or not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in names:
            raise ValueError('Invalid/duplicate job name or kind')
        rank = list(MODULES).index(kind)
        if rank < last:
            raise ValueError('Stage order must be audit -> g1_probe -> g2_probe -> train')
        last = rank
        names.add(name)
        output = within(job['output'], run)
        state = Path(plan['state_dir']).resolve()
        if output in (run, state) or state in output.parents or output in state.parents:
            raise ValueError('Job output collides with queue state')
        if any(output == p or p in output.parents or output in p.parents for p in outputs):
            raise ValueError('Job output directories overlap')
        outputs.append(output)
        if output.exists():
            raise FileExistsError('Refusing existing job output: ' + str(output))
        argv = job['argv']
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv):
            raise ValueError('argv must be an explicit string array')
        if not local_test:
            if len(argv) < 3 or argv[1:3] != ['-m', MODULES[kind]]:
                raise ValueError('Job module does not match its kind')
            if Path(unique_option(argv, '--output')).resolve() != output:
                raise ValueError('argv output does not match declared output')
            # A venv interpreter may be a read-only symlink to system Python.
            # Its launch path must still be in this project's environment.
            executable = Path(os.path.abspath(argv[0]))
            if root not in executable.parents or not executable.is_file():
                raise ValueError('Use the Python executable in the project environment')
        if kind == 'train' and not any(j['kind'] == 'audit' for j in jobs):
            raise ValueError('Training requires an audit in this queue')
        timing(job)
    postprocess = plan.get('postprocess')
    if postprocess and (not isinstance(postprocess, list) or not all(isinstance(x, str) for x in postprocess)):
        raise ValueError('postprocess must be an argv array or empty')
    if postprocess and not local_test:
        if len(postprocess) < 3 or postprocess[1:3] != ['-m', 'w2s.plot']:
            raise ValueError('Production postprocess is restricted to w2s.plot')
        within(unique_option(postprocess, '--root'), run)
        executable = Path(os.path.abspath(postprocess[0]))
        if root not in executable.parents or not executable.is_file():
            raise ValueError('Use the Python executable in the project environment')
    return root


def execution_env(plan, root):
    env = runtime_env(root, plan.get('env'))
    env.update(PYTHONPATH=str(within(plan.get('code_dir', root), root)),
               PYTHONDONTWRITEBYTECODE='1')
    return env


def timing(job, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    result = {'started_at': now.isoformat(), 'started_at_beijing': now.astimezone(BEIJING).isoformat(),
              'timezone': 'Asia/Shanghai', 'queue_wait_included': False}
    estimate = job.get('estimate', {})
    if not estimate:
        return dict(result, estimate_status='pending_first_samples',
                    estimate_note='待首批样本估算', expected_finish_beijing=None)
    units, low, high = (estimate[k] for k in ('work_units', 'units_per_second_low', 'units_per_second_high'))
    overhead_low, overhead_high = estimate.get('overhead_seconds_low', 0), estimate.get('overhead_seconds_high', 0)
    values = [units, low, high, overhead_low, overhead_high]
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('Nonfinite timing estimate')
    if units <= 0 or not 0 < low <= high or not 0 <= overhead_low <= overhead_high or not estimate.get('basis'):
        raise ValueError('Invalid timing estimate or missing measured/reference basis')
    seconds = [overhead_low + units / high, overhead_high + units / low]
    return dict(result, estimate_status='reference_range', estimate_basis=estimate['basis'],
                estimated_runtime_seconds=seconds,
                expected_finish_beijing=[(now + dt.timedelta(seconds=s)).astimezone(BEIJING).isoformat() for s in seconds])


def validate_stage(job, audit_ready, allow_frozen):
    path = Path(job['output']) / 'status.json'
    status = json.loads(path.read_text(encoding='utf-8'))
    if status.get('status') != 'completed':
        raise ValueError('Job status is not completed')
    if job['kind'] == 'train':
        if not audit_ready:
            return audit_ready, 'Training blocked: audit formal_training_ready is not true'
        return audit_ready, validate_job(job)
    if job['kind'] == 'audit':
        ready = status.get('formal_training_ready') is True
        reason = None if ready or allow_frozen else 'Audit formal_training_ready is not true'
        return ready, reason
    if status.get('gate_passed') is not True:
        detail = status.get('gate_failures') or status.get('gate_reasons') or status.get('reason') or 'gate_passed missing or not true'
        return audit_ready, str(detail)
    return audit_ready, None


def run_queue(plan, *, local_test=False, idle_seconds=600, poll_seconds=15, start_now=False,
              query=None, clock=None, sleep=None):
    if not math.isfinite(idle_seconds) or idle_seconds < 600 or not 1 <= poll_seconds <= 60:
        raise ValueError('Require idle_seconds >=600 and poll_seconds in [1,60]')
    root = check_plan(plan, local_test=local_test)
    code_dir = within(plan.get('code_dir', root), root)
    query, clock, sleep = query or query_gpus, clock or time.monotonic, sleep or time.sleep
    state_dir = Path(plan['state_dir']).resolve()
    locks = within(root / 'deployment/locks', root)
    locks.mkdir(parents=True, exist_ok=True)
    supervisor_lock = queue_lock(locks / 'queue.lock')
    if supervisor_lock is None:
        raise RuntimeError('Another queue or its inherited worker owns queue.lock')
    try:
        state_dir.mkdir(parents=True, exist_ok=False)
    except Exception:
        supervisor_lock.close()
        raise
    state = dict(status='waiting', pid=os.getpid(), idle_seconds_required=idle_seconds,
                 poll_seconds=poll_seconds, manual_immediate_first_job=start_now,
                 formal_training_ready=False, active_job=None, gpus=[],
                 postprocess='pending' if plan.get('postprocess') else 'skipped',
                 jobs=[dict(job, status='pending') for job in plan['jobs']])
    stopping, previous_handlers = [False], {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, lambda *_: stopping.__setitem__(0, True))
    gate = IdleGate(idle_seconds, poll_seconds)

    def stop_requested():
        return stopping[0] or (state_dir / 'STOP').exists()

    def save(event=None, **fields):
        state['updated_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
        atomic_json(state_dir / 'state.json', state)
        if event:
            record = dict(time=state['updated_at'], event=event, **fields)
            with (state_dir / 'events.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(json.dumps(record, ensure_ascii=False), flush=True)

    def observe(first):
        gpus = query()
        eligible = gate.observe(gpus, clock())
        state['gpus'] = gpus
        if start_now and first:
            eligible = [g for g in gpus if is_idle(g)]
        if not local_test:
            pattern = r'\bA800\b' if plan['server']['profile'] == 'new' else r'\bA(?:100|800)\b'
            eligible = [g for g in eligible if re.search(pattern, g.get('name', ''))]
        return eligible

    current = None
    try:
        env_base = execution_env(plan, root)
        save('queue_started', jobs=len(state['jobs']), wait_note='排队时长未知；每个任务重新等待连续空闲 >600 秒')
        for index, current in enumerate(state['jobs']):
            if current['kind'] == 'train' and state['formal_training_ready'] is not True:
                current['status'] = 'blocked_by_gate'
                state.update(status='stopped_by_gate', gate_reason='Training blocked: audit formal_training_ready is not true')
                save('stopped_by_gate', job=current['name'], reason=state['gate_reason'])
                return 2
            while True:
                if stop_requested():
                    state['status'] = 'stopped'
                    save('queue_stopped')
                    return 0
                try:
                    eligible = observe(index == 0)
                    state.update(status='waiting', error=None)
                    save()
                except Exception as error:
                    gate.reset()
                    state.update(status='waiting', gpus=[], error=str(error))
                    save('gpu_query_failed', error=str(error))
                    sleep(poll_seconds)
                    continue
                claimed = None
                for gpu in eligible:
                    if not re.fullmatch(r'GPU-[A-Za-z0-9-]+', gpu['uuid']):
                        raise ValueError('Invalid GPU UUID')
                    handle = queue_lock(locks / (gpu['uuid'] + '.lock'))
                    if handle is not None:
                        claimed = gpu, handle
                        break
                if claimed is None:
                    sleep(poll_seconds)
                    continue
                gpu, handle = claimed
                try:
                    try:
                        latest = observe(index == 0)
                    except Exception as error:
                        gate.reset()
                        save('final_check_failed', error=str(error))
                        sleep(poll_seconds)
                        continue
                    confirmed = next((g for g in latest if g['uuid'] == gpu['uuid']), None)
                    if confirmed is None or stop_requested():
                        sleep(poll_seconds)
                        continue
                    output = within(current['output'], plan['run_dir'])
                    if output.exists():
                        raise FileExistsError('Refusing existing job output: ' + str(output))
                    current.update(gpu_uuid=gpu['uuid'], gpu_index=gpu['index'], timing=timing(current))
                    state.update(status='starting', active_job=current['name'])
                    current['status'] = 'starting'
                    save('launch_checked', job=current['name'], gpu=gpu['uuid'],
                         idle_observed_seconds=confirmed['idle_seconds'], timing=current['timing'])
                    env = dict(env_base, CUDA_VISIBLE_DEVICES=gpu['uuid'],
                               W2S_QUEUE_HELD_GPU_LOCK=gpu['uuid'],
                               W2S_QUEUE_HELD_GPU_LOCK_PATH=str(locks / (gpu['uuid'] + '.lock')),
                               W2S_QUEUE_LOCK_PROTOCOL='inherited-v1', W2S_QUEUE_PARENT_PID=str(os.getpid()))
                    spawn = dict(cwd=code_dir, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
                    if os.name == 'posix':
                        spawn['pass_fds'] = (supervisor_lock.fileno(), handle.fileno())
                        env.update(W2S_QUEUE_HELD_GPU_LOCK_FD=str(handle.fileno()),
                                   W2S_QUEUE_HELD_QUEUE_LOCK_FD=str(supervisor_lock.fileno()))
                    with (state_dir / (current['name'] + '.log')).open('x', encoding='utf-8') as log:
                        process = subprocess.Popen(current['argv'], stdout=log, stderr=subprocess.STDOUT, **spawn)
                        current.update(status='running', pid=process.pid)
                        state['status'] = 'running'
                        save('job_started', job=current['name'], pid=process.pid, gpu=gpu['uuid'], timing=current['timing'])
                        while process.poll() is None:
                            state['status'] = 'stopping_after_job' if stop_requested() else 'running'
                            save()
                            sleep(min(poll_seconds, 5))
                        current['returncode'] = process.returncode
                    if process.returncode != 0:
                        raise RuntimeError('Job exited with code ' + str(process.returncode))
                    ready, result = validate_stage(current, state['formal_training_ready'],
                                                   plan.get('allow_frozen_probes_after_failed_audit') is True)
                    state['formal_training_ready'] = ready
                    if isinstance(result, str):
                        current['status'] = 'blocked_by_gate'
                        state.update(status='stopped_by_gate', active_job=None, gate_reason=result)
                        save('stopped_by_gate', job=current['name'], reason=result)
                        return 2
                    current.update(status='completed', validation=result,
                                   finished_at=dt.datetime.now(dt.timezone.utc).isoformat())
                    state['active_job'] = None
                    gate.reset()
                    save('job_completed', job=current['name'], formal_training_ready=ready)
                    break
                finally:
                    handle.close()
        if stop_requested():
            state['status'] = 'stopped'
        else:
            if plan.get('postprocess'):
                state['status'] = 'postprocessing'
                save('postprocess_started')
                with (state_dir / 'postprocess.log').open('x') as log:
                    subprocess.run(plan['postprocess'], cwd=code_dir, env=dict(env_base, CUDA_VISIBLE_DEVICES=''),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
                state['postprocess'] = 'completed'
            state['status'] = 'completed'
        save(state['status'])
        return 0
    except Exception as error:
        state.update(status='failed', error=str(error))
        if current is not None and current['status'] in ('starting', 'running'):
            current['status'] = 'failed'
        save('queue_failed', error=str(error))
        raise
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        supervisor_lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--idle-seconds', type=float, default=600)
    parser.add_argument('--poll-seconds', type=float, default=15)
    parser.add_argument('--start-now', action='store_true', help='Explicit manual override for first job only; still checks idle and locks')
    parser.add_argument('--local-test', action='store_true', help='Only for prepared local-test plans; never accepts production plans')
    args = parser.parse_args()
    plan = json.loads(args.manifest.read_text(encoding='utf-8'))
    within(args.manifest, plan['run_dir'])
    return run_queue(plan, local_test=args.local_test, idle_seconds=args.idle_seconds,
                     poll_seconds=args.poll_seconds, start_now=args.start_now)


if __name__ == '__main__':
    raise SystemExit(main())
