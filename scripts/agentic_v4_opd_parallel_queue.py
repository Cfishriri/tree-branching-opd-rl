"""V4.1 continuation: reuse Stage 0 and run independent Stage 1 arms in parallel."""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time

from scripts import agentic_v4_opd_queue as serial
from w2s.gate_queue import BEIJING, ENV_KEYS, queue_lock, runtime_env, within
from w2s.gpu_queue import is_idle, query_gpus
from w2s.agentic_v4_opd.protocol import (Config, OFFICIAL_COUNTS, PROTOCOL_REVISION, PROTOCOL_VERSION, STAGE1_ARMS,
    atomic_json, digest, file_sha)

FULLRESP_ARMS = ('M2', 'B0', 'M1', 'B2', 'B1', 'B0m')
LAM012_ARMS = tuple(arm for arm in FULLRESP_ARMS if arm != 'B0')
NEW_HOST_ARMS = ('B2', 'B1', 'B0m')
LAM012_LOCK = 'queue_v41_lam012.lock'
FULLRESP_CODE = {'scripts/agentic_v4_opd_parallel_queue.py', *(
    'w2s/agentic_v4_opd/' + name + '.py' for name in ('protocol', 'opd_loss', 'trainer')), 'w2s/gpu_admission.py'}


def process_command(pid):
    """Return a live Linux process's argv; zombies no longer own GPU work."""
    base = Path('/proc') / str(pid)
    try:
        if base.joinpath('stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z':
            return None
        return [part.decode() for part in base.joinpath('cmdline').read_bytes().split(b'\0') if part]
    except FileNotFoundError:
        return None


def _pinned(path, sha):
    if not re.fullmatch(r'[0-9a-f]{64}', sha or '') or file_sha(path) != sha:
        raise ValueError('Frozen source evidence changed: ' + str(path))


def cross_host_assets(plan, source, root, source_run):
    """Check imported evidence against destination pins without opening games or weights."""
    old_host, old_root = serial.SERVERS[32186]
    if (plan['server'].get('ssh_port') != 34591 or source.get('working_dir') != old_root
            or source.get('server') != dict(hostname=old_host, ssh_port=32186)
            or Path(source['run_dir']).parent != Path(old_root) / 'runs'
            or Path(source['run_dir']).name != source_run.name):
        raise ValueError('Cross-host Stage 0 identity mismatch')
    imported = source_run.parent
    drain_file = imported / 'old_drain_status.json'
    _pinned(drain_file, plan.get('old_drain_status_sha256'))
    drain = serial.read(drain_file)
    if (drain.get('status') not in ('stopping_after_workers', 'stopped')
            or {job.get('arm') for job in drain.get('jobs', [])} != {'M2', 'M1'}):
        raise ValueError('Old queue must drain only M2 and M1')
    prior = within(plan['destination_asset_plan'], root / 'runs')
    _pinned(prior, plan.get('destination_asset_plan_sha256'))
    destination = serial.read(prior)
    for key in ('working_dir', 'manifest', 'actor_model', 'teacher_model', 'python', 'cpu_acceptance', 'server'):
        if destination.get(key) != plan.get(key):
            raise ValueError('Destination asset/identity changed: ' + key)
    if any(source.get(key) != plan.get(key) for key in ('actor_model', 'teacher_model')):
        raise ValueError('Cross-host model identity changed')
    old_manifest = imported / 'old_manifest.json'
    for metadata, path in ((source, old_manifest), (destination, Path(plan['manifest']))):
        _pinned(path, next(a['sha256'] for a in metadata['assets'] if a['path'] == metadata['manifest']))
    old_data, new_data = (serial.read(path) for path in (old_manifest, Path(plan['manifest'])))
    def inventory(metadata, data):
        data_root = Path(data['data_root'])
        model_roots = (Path(metadata['actor_model']), Path(metadata['teacher_model']))
        return {str(path.relative_to(data_root)) if path.is_relative_to(data_root) else str(path): asset['sha256']
            for asset in metadata['assets'] for path in (Path(asset['path']),)
            if any(path.is_relative_to(model) for model in model_roots)
            or path.is_relative_to(data_root) and path.suffix == '.tw-pddl'}
    def partition_counts(data):
        return {name: split['count'] for name, split in data['partitions'].items()}
    old_pins, new_pins = inventory(source, old_data), inventory(destination, new_data)
    if (partition_counts(old_data) != OFFICIAL_COUNTS or partition_counts(new_data) != OFFICIAL_COUNTS
            or old_pins != new_pins or sum(k.endswith('.tw-pddl') for k in new_pins) != sum(OFFICIAL_COUNTS.values())):
        raise ValueError('Cross-host games/models differ in the frozen inventory')
    if set(destination.get('stop_paths', [])) - set(plan.get('stop_paths', [])):
        raise ValueError('Destination STOP barriers must be inherited')
    old_code, new_code = Path(source['code_dir']), Path(destination['code_dir'])
    return old_code, [a for a in source['assets'] if Path(a['path']).is_relative_to(old_code)] + [
        a for a in destination['assets'] if not Path(a['path']).is_relative_to(new_code)]


def check_plan(plan, *, local_test=False):
    """Inherit the accepted source asset inventory without rehashing models/games."""
    if (plan.get('protocol') != PROTOCOL_VERSION or plan.get('schema_version') != 1
            or plan.get('auto_stage2') is not False or bool(plan.get('local_test', False)) != local_test):
        raise ValueError('Frozen V4 protocol, production mode and auto_stage2=false required')
    Config(**plan.get('config', {}))
    fullresp = 'arms' in plan
    cross_host = 'destination_asset_plan' in plan
    lock_name = plan.get('queue_lock_name', 'queue.lock')
    split_queue = lock_name == LAM012_LOCK
    arms = list(NEW_HOST_ARMS if cross_host else LAM012_ARMS if split_queue else FULLRESP_ARMS)
    if (lock_name not in ('queue.lock', LAM012_LOCK) or
            split_queue != ('source_b0_run' in plan) or split_queue and not fullresp):
        raise ValueError('Independent lock is reserved for the B0-reusing lam012 plan')
    if cross_host and (local_test or split_queue or plan.get('config', {}).get('opd_lambda') != .012
            or plan.get('config', {}).get('stage1_arm_budget_tokens') != 262144):
        raise ValueError('Cross-host continuation is reserved for the production lam012 partition')
    if (not local_test and not fullresp) or (fullresp and (
            plan.get('arms') != arms or not plan.get('source_init_eval_run'))):
        raise ValueError('Full-response continuation requires the ordered arms and accepted InitEval')
    if plan.get('stage1_arms') != (arms if split_queue or cross_host else list(STAGE1_ARMS)):
        raise ValueError('Frozen Stage 1 arm order required')
    root = Path(plan['working_dir']).resolve()
    code = within(plan['code_dir'], root)
    run = within(plan['run_dir'], root / 'runs')
    state = within(plan['state_dir'], run)
    source_run = within(plan['source_run'], root / 'runs')
    if (not root.is_dir() or not code.is_dir() or run == root / 'runs' or state == run
            or run == source_run or not Path(plan['python']).is_file()):
        raise ValueError('Independent run/state/release/Python paths required')
    source_path = source_run / 'frozen_plan.json'
    _pinned(source_path, plan.get('source_plan_sha256'))
    source = serial.read(source_path)
    if not cross_host and Path(source['run_dir']).resolve() != source_run:
        raise ValueError('Source run differs from source frozen plan')
    for key in ('working_dir', 'manifest', 'actor_model', 'teacher_model', 'python', 'cpu_acceptance', 'server'):
        if not cross_host and plan.get(key) != source.get(key):
            raise ValueError('Source experiment asset/identity changed: ' + key)
    expected_source_config = dict(plan['config'])
    if fullresp:
        if expected_source_config.pop('protocol_revision', None) != PROTOCOL_REVISION or expected_source_config.pop('opd_step_denom', None) != 50:
            raise ValueError('Explicit frozen full-response config required')
        expected_source_config.update(opd_lambda=0.01, opd_denom=4800, stage1_arm_budget_tokens=393216)
    if digest(expected_source_config) != digest(source['config']) or plan.get('env', {}) != source.get('env', {}):
        raise ValueError('Source configuration/environment changed')
    if source.get('protocol') != PROTOCOL_VERSION or source.get('auto_stage2') is not False:
        raise ValueError('Source protocol mismatch')
    if (set(plan.get('env', {})) - ENV_KEYS or plan.get('iteration_no_idle_wait') is not True
            or type(plan.get('max_parallel_gpus', 4)) is not int
            or not 1 <= plan.get('max_parallel_gpus', 4) <= 4):
        raise ValueError('Authorized iteration admission and one to four GPUs required')
    delay = plan.get('confirm_delay_seconds', 3)
    if type(delay) not in (int, float) or not math.isfinite(delay) or delay < (0 if local_test else 3):
        raise ValueError('Three-second locked GPU recheck required')
    if type(plan.get('predecessor_pid')) is not int or plan['predecessor_pid'] <= 0:
        raise ValueError('Exact predecessor PID required')
    for path in plan.get('stop_paths', []):
        within(path, root)
    inherited_stops = set() if cross_host else set(source.get('stop_paths', [])) | {
        str(source_run / 'STOP'), str(Path(source['state_dir']) / 'STOP')}
    if inherited_stops - set(plan.get('stop_paths', [])):
        raise ValueError('Source STOP barriers must be inherited')
    for name in ('stage0_status', 'stage0_report'):
        filename = 'status.json' if name == 'stage0_status' else 'stage0_report.json'
        _pinned(source_run / 'stage0_verify' / filename, plan.get('source_' + name + '_sha256'))
    old_code, source_assets = (cross_host_assets(plan, source, root, source_run) if cross_host
        else (within(source['code_dir'], root), source['assets']))
    inherited = {}
    for asset in source_assets:
        path = Path(asset['path']).resolve()
        target = code / path.relative_to(old_code) if path.is_relative_to(old_code) and str(path) != source.get('cpu_acceptance') else path
        if target in inherited:
            raise ValueError('Duplicate inherited asset pin')
        inherited[target] = asset['sha256']
    pins = {}
    for asset in plan['assets']:
        path = Path(asset['path']).resolve()
        if path in pins or not re.fullmatch(r'[0-9a-f]{64}', asset['sha256']):
            raise ValueError('Duplicate/invalid asset pin')
        pins[path] = asset['sha256']
    revised = {code / path for path in FULLRESP_CODE} if fullresp else set()
    if any(pins.get(path) != sha for path, sha in inherited.items() if path not in revised):
        raise ValueError('Accepted source asset inventory changed')
    new_receipt = within(plan['cpu_acceptance_fullresp'], run) if fullresp else None
    if any(path not in inherited and path != new_receipt and not path.is_relative_to(code) for path in pins):
        raise ValueError('New non-code asset requires separate acceptance')
    required = {code / 'scripts/agentic_v4_opd_parallel_queue.py'} | revised
    if fullresp:
        required.add(new_receipt)
        _pinned(new_receipt, pins.get(new_receipt))
        acceptance = serial.read(new_receipt)
        if acceptance.get('gate_passed') is not True or acceptance.get('platform') != ('linux' if not local_test else 'test') or acceptance.get('protocol_revision') != PROTOCOL_REVISION or acceptance.get('code_sha256') != {
                path: pins.get(code / path) for path in FULLRESP_CODE}:
            raise ValueError('Matching full-response CPU acceptance required')
    if not local_test:
        if os.name != 'posix':
            raise ValueError('Production requires Linux')
        serial.validate_identity(plan['server'], root, plan['allowed_gpu_uuids'], continuation=True)
        if root / 'releases' not in code.parents or Path(__file__).resolve() != code / 'scripts/agentic_v4_opd_parallel_queue.py':
            raise ValueError('Parallel queue must execute from its immutable named release')
        for key in ('working_dir', 'code_dir', 'run_dir', 'state_dir', 'source_run', 'manifest', 'python', 'cpu_acceptance'):
            if not Path(plan[key]).is_absolute():
                raise ValueError('Absolute production paths required')
        within(plan['python'], root)
        receipt = within(plan['cpu_acceptance'], root)
        if receipt not in inherited or serial.read(receipt).get('gate_passed') is not True or serial.read(receipt).get('platform') != 'linux':
            raise ValueError('Pinned source Linux CPU acceptance required')
        required.add(receipt)
    if required - pins.keys():
        raise ValueError('Unpinned continuation code/CPU receipt')
    # Only code and small data inventories are read. Game files and model weights
    # retain their accepted, immutable source pins and are not rescanned here.
    manifest = Path(plan['manifest']).resolve()
    targeted = {path: sha for path, sha in pins.items() if path.is_relative_to(code)
        or path == manifest or path.parent == manifest.parent and path.suffix == '.jsonl'
        or str(path) == plan.get('cpu_acceptance')}
    if plan.get('plan_file') and serial.read(plan['plan_file']) != plan:
        raise ValueError('Frozen plan differs')
    return root, source, targeted


def accepted_b0(plan, root):
    prior = within(plan['source_b0_run'], root / 'runs')
    if prior == Path(plan['run_dir']):
        raise ValueError('B0 must come from an independent run')
    frozen = prior / 'frozen_plan.json'
    _pinned(frozen, plan['source_b0_plan_sha256'])
    source = serial.read(frozen)
    same = ('working_dir', 'server', 'manifest', 'actor_model', 'source_plan_sha256',
        'source_init_eval_run', 'source_init_eval_sha256', 'python', 'env')
    if (source['run_dir'] != str(prior) or source.get('arms') != list(FULLRESP_ARMS)
            or source.get('queue_lock_name', 'queue.lock') != 'queue.lock'
            or any(source.get(k) != plan.get(k) for k in same)
            or digest(source['config']) != digest(dict(plan['config'], protocol_revision='fullresp-stepmean', opd_lambda=.10))):
        raise ValueError('B0 source differs beyond the OPD-only calibration')
    return prior, within(source['state_dir'], prior) / 'status.json', digest(source)


def b0_job(queue_status, plan_sha):
    jobs = [j for j in queue_status['jobs'] if j.get('stage') == 'stage1_arm' and j.get('arm') == 'B0']
    if (queue_status.get('plan_sha256') != plan_sha or len(jobs) != 1
            or jobs[0]['status'] not in ('running', 'completed')):
        raise ValueError('Expected one accepted, nonfailed B0 job')
    return jobs[0]


def reuse_b0(run, prior, b0):
    output = prior / 'stage1_B0'
    status, evaluation = (serial.read(output / name) for name in ('status.json', 'eval.json'))
    baseline = serial.read(run / 'init_eval/init_eval.json')
    if (b0.get('returncode') != 0 or status.get('status') != 'completed' or
            not 0 < status['train_gen_tokens'] <= Config().stage1_arm_budget_tokens or
            set(evaluation) != set(baseline) or any(
                [row['task_id'] for row in evaluation[split]['tasks']] != [row['task_id'] for row in baseline[split]['tasks']]
                for split in baseline)):
        raise ValueError('B0 completion evidence is incomplete')
    target = run / 'stage1_B0'
    target.mkdir(exist_ok=False)
    sha = {}
    for name in ('status.json', 'eval.json'):
        shutil.copyfile(output / name, target / name)
        sha[name] = file_sha(target / name)
    atomic_json(target / 'source_reference.json', dict(source_run=str(prior), job=b0, sha256=sha))


def accepted_init(plan, root, source):
    prior = within(plan['source_init_eval_run'], root / 'runs')
    if prior == Path(plan['run_dir']) or prior == Path(plan['source_run']):
        raise ValueError('Independent completed InitEval run required')
    predecessor = prior / 'frozen_plan.json'
    _pinned(predecessor, plan.get('source_init_eval_plan_sha256'))
    baseline = serial.read(predecessor)
    keys = ('protocol', 'actor_model', 'manifest', 'env', 'server', 'python')
    cross_host = 'destination_asset_plan' in plan
    expected_prior = str(Path(source['run_dir']).with_name(prior.name)) if cross_host else str(prior)
    expected_source = source['run_dir'] if cross_host else plan['source_run']
    if (baseline.get('run_dir') != expected_prior or baseline.get('source_run') != expected_source
            or baseline.get('code_dir') != source['code_dir'] or digest(baseline['config']) != digest(source['config'])
            or any(baseline.get(key) != source.get(key) for key in keys)):
        raise ValueError('InitEval identity differs from the accepted source')
    prior_state = (prior / 'queue_state' if cross_host else within(baseline['state_dir'], prior)) / 'status.json'
    _pinned(prior_state, plan.get('source_init_eval_queue_status_sha256'))
    state = serial.read(prior_state)
    jobs = state.get('jobs', [])
    if (state.get('status') != 'stopped' or state.get('plan_sha256') != digest(baseline)
            or len(jobs) != 1 or jobs[0].get('stage') != 'init_eval'
            or jobs[0].get('status') != 'completed' or jobs[0].get('returncode') != 0
            or not cross_host and set(baseline.get('stop_paths', [])) - set(plan.get('stop_paths', []))):
        raise ValueError('InitEval predecessor did not drain cleanly or its STOP paths are missing')
    init = prior / 'init_eval'
    _pinned(init / 'status.json', plan.get('source_init_eval_status_sha256'))
    _pinned(init / 'init_eval.json', plan.get('source_init_eval_sha256'))
    manifest = Path(plan['manifest'])
    manifest_data = serial.read(manifest)
    results = serial.read(init / 'init_eval.json')
    if set(results) != {'valid_unseen', 'valid_seen'} or serial.read(init / 'status.json').get('status') != 'completed':
        raise ValueError('Incomplete official InitEval')
    for split, row in results.items():
        tasks = row['tasks']
        task_list = within(manifest.parent / manifest_data['partitions'][split]['file'], manifest.parent)
        _pinned(task_list, manifest_data['partitions'][split]['tasks_sha256'])
        expected = [json.loads(line)['task_id'] for line in task_list.read_text(encoding='utf-8').splitlines()]
        count = OFFICIAL_COUNTS[split]
        if (row['count'] != count or len(tasks) != count or len(set(expected)) != count
                or [t['task_id'] for t in tasks] != expected or any(t['won'] not in (0, 1) for t in tasks)
                or not math.isclose(row['success_rate'], sum(t['won'] for t in tasks) / count)
                or not math.isfinite(row['elapsed_seconds']) or row['elapsed_seconds'] <= 0
                or row.get('evaluation') != 'pure_student_greedy_success@1' or row.get('retries') != 0
                or row['costs'].get('teacher_decode_tokens') != 0 or row['costs'].get('teacher_prefill_tokens') != 0):
            raise ValueError('Invalid official InitEval split: ' + split)
    return init, sum(row['elapsed_seconds'] for row in results.values())


def estimate(plan, report, *, arms, init_required, eval_seconds=None):
    speed = report.get('measured_tokens_per_second')
    if not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
        raise ValueError('Finite positive measured Stage 0 throughput required')
    workers = min(plan.get('max_parallel_gpus', 4), len(plan['allowed_gpu_uuids']))
    if eval_seconds is not None:
        budget = plan['config']['stage1_arm_budget_tokens']
        now = dt.datetime.now(BEIJING)
        per_arm = [budget / speed + 0.90 * eval_seconds + 120, budget / speed + 1.10 * eval_seconds + 300]
        scenarios = {}
        for cards in range(1, workers + 1):
            times = [math.ceil(arms / cards) * seconds for seconds in per_arm]
            scenarios[f'{cards}_gpu'] = dict(estimated_runtime_seconds=times,
                expected_finish_beijing=[(now + dt.timedelta(seconds=s)).isoformat() for s in times])
        return dict(experiment='V4.1 ' + plan['config']['protocol_revision'], timezone='Asia/Shanghai', started_at_beijing=now.isoformat(),
            gpu_workers_up_to=workers, actor_budget_per_arm=budget, stage0_reused=True, init_eval_reused=True,
            measured_train_tokens_per_second=speed, measured_init_eval_seconds=eval_seconds, scenarios=scenarios,
            queue_wait='unknown; excluded', basis='Stage 0 actor throughput, measured official InitEval ±10%, 2–5 min load/arm; rebase at actual first dispatch')
    per_arm = Config().stage1_arm_budget_tokens / speed
    eval_cap = 274 * Config().L * Config().max_new_tokens / speed
    waves = math.ceil(arms / workers)
    low = waves * (per_arm + .5 * eval_cap) + (0.5 * eval_cap if init_required else 0) + 600
    high = arms * (1.5 * per_arm + eval_cap) + (eval_cap if init_required else 0) + 1800
    now = dt.datetime.now(BEIJING)
    return dict(experiment='V4.1 InitEval → parallel Stage1', gpu_workers_up_to=workers,
        actor_budget_per_arm=393216, stage0_reused=True, timezone='Asia/Shanghai',
        started_at_beijing=now.isoformat(), estimated_runtime_seconds=[low, high],
        expected_finish_beijing=[(now + dt.timedelta(seconds=s)).isoformat() for s in (low, high)],
        queue_wait='unknown; excluded from run-time range',
        basis='Measured Stage 0 throughput; ideal available-GPU waves to serial/contention envelope; no linear speedup guarantee')


def run_queue(plan, *, local_test=False, query=None, sleep=None, popen=None,
              disk_usage=None, summarizer=None, process_info=None, lock=None, poll_seconds=15):
    root, source, targeted = check_plan(plan, local_test=local_test)
    if not 0 < poll_seconds <= 60:
        raise ValueError('Poll seconds in (0,60]')
    query, sleep = query or query_gpus, sleep or time.sleep
    popen, disk_usage = popen or subprocess.Popen, disk_usage or shutil.disk_usage
    summarizer, process_info, lock = summarizer or serial.stage1_summary, process_info or process_command, lock or queue_lock
    run, state_dir, source_run = map(Path, (plan['run_dir'], plan['state_dir'], plan['source_run']))
    cross_host = 'destination_asset_plan' in plan
    predecessor = None if cross_host else process_info(plan['predecessor_pid'])
    if predecessor and any(Path(arg).name in ('agentic_v4_opd_queue.py', 'agentic_v4_opd_parallel_queue.py')
            or arg in ('scripts.agentic_v4_opd_queue', 'scripts.agentic_v4_opd_parallel_queue') for arg in predecessor):
        raise RuntimeError('Source supervisor is still alive; no takeover')
    locks = root / 'deployment/locks'
    locks.mkdir(parents=True, exist_ok=True)
    queue_lock_name = plan.get('queue_lock_name', 'queue.lock')
    owner = lock(locks / queue_lock_name)
    if owner is None:
        raise RuntimeError('Existing queue owns lock; no takeover')
    state, running, handlers, stopping = {}, [], {}, [False]
    initialized = False
    holders = {row['uuid']: row for row in plan.get('holders', [])}
    if len(holders) != len(plan.get('holders', [])):
        owner.close()
        raise ValueError('Duplicate holder UUID')
    released = set()
    def save():
        atomic_json(state_dir / 'status.json', state)
    def stop():
        return stopping[0] or any(Path(p).exists() for p in (run/'STOP', state_dir/'STOP', *plan.get('stop_paths', [])))
    def release_holder(uuid):
        if uuid in released or uuid not in holders:
            return False
        row = holders[uuid]
        directory = within(row['run_dir'], root / 'runs')
        marker = within(row['release_marker'], directory)
        if marker != directory / 'RELEASE' or uuid not in plan['allowed_gpu_uuids']:
            raise ValueError('Holder release path/UUID differs')
        command = process_info(row['pid'])
        if command:
            status = serial.read(directory / 'status.json')
            if (status.get('pid') != row['pid'] or status.get('gpu_uuid') != uuid
                    or status.get('release_marker') != str(marker)
                    or not any(Path(arg).name == 'gpu_reservation.py' for arg in command)
                    or not any(command[i:i+2] == ['--run', str(directory)] for i in range(len(command)-1))):
                state.setdefault('holder_identity_mismatch', []).append(uuid)
                released.add(uuid)
                return False
            marker.touch(exist_ok=True)
            state.setdefault('released_holders', []).append(dict(uuid=uuid, pid=row['pid'], marker=str(marker)))
        released.add(uuid)
        return True
    def collect():
        failed = False
        for item in list(running):
            code = item['child'].poll()
            if code is None:
                continue
            job = item['job']
            try:
                status = serial.read(item['output'] / 'status.json')
                if code != 0 or status.get('status') != 'completed':
                    raise RuntimeError('Worker failed or incomplete; no automatic retry')
                if job['stage'] == 'init_eval':
                    serial.read(item['output'] / 'init_eval.json')
                job.update(status='completed', returncode=code)
            except Exception as exc:
                job.update(status='failed', returncode=code, error=str(exc))
                state.update(failure='Worker failed or incomplete; no automatic retry', retry=False)
                failed = True
            finally:
                item['log'].close()
                item['lock'].close()
                running.remove(item)
        return failed
    try:
        state_dir.mkdir(parents=True, exist_ok=False)
        initialized = True
        state.update(status='waiting', jobs=[], auto_stage2=False, plan_sha256=digest(plan),
            source_run=str(source_run), gpu_workers_up_to=min(plan.get('max_parallel_gpus', 4), len(plan['allowed_gpu_uuids'])))
        save()
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, lambda *_: stopping.__setitem__(0, True))
        status = serial.read(source_run / 'stage0_verify/status.json')
        report = serial.read(source_run / 'stage0_verify/stage0_report.json')
        if status.get('status') != 'completed' or report.get('gate_passed') is not True or report.get('causal_self_nonzero') is not True:
            state.update(status='halted_stage0', stage0_report=report, retry=False)
            save()
            return 1
        source_state_path = (source_run / 'queue_state' if cross_host else Path(source['state_dir'])) / 'status.json'
        if cross_host:
            _pinned(source_state_path, plan.get('source_stage0_queue_status_sha256'))
        source_state = serial.read(source_state_path)
        if source_state.get('status') != 'stopped' or source_state.get('plan_sha256') != digest(source) or not any(
                job.get('stage') == 'stage0_verify' and job.get('status') == 'completed' for job in source_state.get('jobs', [])):
            raise ValueError('Source queue has no successful frozen Stage 0 receipt')
        if any(source_run.glob('stage1_*')) or any(job.get('stage') == 'stage1_arm' for job in source_state.get('jobs', [])):
            raise ValueError('Source Stage 1 already started; no duplicate continuation')
        arms = plan.get('arms') or (list(STAGE1_ARMS) + (['C1'] if report.get('c1_vram_eligible') is True else []))
        b0_source = accepted_b0(plan, root) if 'source_b0_run' in plan else None
        if b0_source:
            b0_job(serial.read(b0_source[1]), b0_source[2])
        init, eval_seconds = accepted_init(plan, root, source) if 'arms' in plan else (source_run / 'init_eval', None)
        init_required = not init.exists()
        if not init_required:
            if serial.read(init / 'status.json').get('status') != 'completed':
                raise RuntimeError('Existing source InitEval incomplete; no automatic retry')
            for filename, field in (('status.json', 'source_init_eval_status_sha256'), ('init_eval.json', 'source_init_eval_sha256')):
                _pinned(init / filename, plan.get(field))
            (run / 'init_eval').mkdir(exist_ok=False)
            for filename in ('status.json', 'init_eval.json'):
                shutil.copyfile(init / filename, run / 'init_eval' / filename)
            atomic_json(run / 'init_eval/source_reference.json', dict(source_run=str(init.parent),
                status_sha256=plan['source_init_eval_status_sha256'], init_eval_sha256=plan['source_init_eval_sha256']))
            state['init_eval_reused'] = True
        state['timing'] = estimate(plan, report, arms=len(arms), init_required=init_required, eval_seconds=eval_seconds)
        print(json.dumps(state['timing'], ensure_ascii=False), flush=True)
        frozen = run / 'frozen_plan.json'
        if frozen.exists():
            raise FileExistsError('Continuation frozen plan already exists; no retry')
        atomic_json(frozen, plan)
        atomic_json(run / 'source_stage0_reference.json', dict(source_run=str(source_run),
            source_plan_sha256=plan['source_plan_sha256'], status_sha256=plan['source_stage0_status_sha256'],
            report_sha256=plan['source_stage0_report_sha256']))
        pending = [('init_eval', None)] if init_required else [('stage1_arm', arm) for arm in arms]
        init_pending = init_required
        while pending or running:
            collect()
            blocked = stop() or bool(state.get('failure'))
            if blocked:
                state['status'] = 'draining_after_failure' if state.get('failure') else 'stopping_after_workers'
                if stop():
                    for uuid in holders:
                        release_holder(uuid)
                save()
                if not running:
                    state['status'] = 'failed' if state.get('failure') else 'stopped'
                    save()
                    return 1 if state.get('failure') else 0
                sleep(min(5, poll_seconds))
                continue
            if init_pending and not pending and not running:
                init_pending = False
                pending = [('stage1_arm', arm) for arm in arms]
            capacity = (1 if init_pending else state['gpu_workers_up_to']) - len(running)
            dispatched = False
            if pending and capacity > 0:
                inventory = query()
                if len({gpu['uuid'] for gpu in inventory}) != len(inventory):
                    raise ValueError('Duplicate GPU inventory UUIDs')
                used = {item['job']['gpu_uuid'] for item in running}
                candidates = [gpu for gpu in inventory if gpu['uuid'] in plan['allowed_gpu_uuids']
                    and gpu['uuid'] not in used and is_idle(gpu) and gpu['free_mib'] >= 65536
                    and (local_test or 'A800' in gpu.get('name', ''))]
                slots = min(capacity, len(pending))
                admitted = []
                try:
                    for gpu in candidates:
                        if len(admitted) == slots:
                            break
                        if gpu['uuid'] in holders and process_info(holders[gpu['uuid']]['pid']):
                            continue
                        handle = lock(locks / (gpu['uuid'] + '.lock'))
                        if handle is not None:
                            admitted.append((gpu, handle))
                    shortage = slots - len(admitted)
                    for uuid in holders:
                        if shortage and uuid not in used and uuid not in released and release_holder(uuid):
                            shortage -= 1
                    if admitted:
                        for path, sha in targeted.items():
                            _pinned(path, sha)
                        free_bytes = serial.disk_gate(root, disk_usage)
                        if 'arms' in plan and free_bytes < math.ceil(3.3 * 2**30):
                            raise RuntimeError('Full-response continuation requires 3.3 GiB free')
                        sleep(plan.get('confirm_delay_seconds', 3))
                        latest = {gpu['uuid']: gpu for gpu in query()}
                        for gpu, handle in admitted:
                            collect()
                            if stop() or state.get('failure'):
                                break
                            fresh = latest.get(gpu['uuid'])
                            if fresh is None or not is_idle(fresh) or fresh['free_mib'] < 65536 or not local_test and 'A800' not in fresh.get('name', ''):
                                continue
                            stage, arm = pending[0]
                            name = 'stage1_' + arm if arm else stage
                            output = run / name
                            if output.exists():
                                raise FileExistsError('Stage output exists; no automatic retry')
                            env = runtime_env(root, plan.get('env'))
                            env.update(PYTHONPATH=plan['code_dir'], PYTHONDONTWRITEBYTECODE='1',
                                CUDA_VISIBLE_DEVICES=gpu['uuid'], W2S_QUEUE_LOCK_PROTOCOL='inherited-v1',
                                W2S_QUEUE_HELD_GPU_LOCK=gpu['uuid'], W2S_QUEUE_PARENT_PID=str(os.getpid()),
                                W2S_QUEUE_HELD_GPU_LOCK_PATH=str(locks / (gpu['uuid'] + '.lock')))
                            spawn = dict(cwd=plan['code_dir'], env=env, stdin=subprocess.DEVNULL, start_new_session=True)
                            if os.name == 'posix':
                                spawn['pass_fds'] = (owner.fileno(), handle.fileno())
                                if queue_lock_name != 'queue.lock':
                                    env['W2S_QUEUE_LOCK_NAME'] = queue_lock_name
                                env.update(W2S_QUEUE_HELD_GPU_LOCK_FD=str(handle.fileno()),
                                    W2S_QUEUE_HELD_QUEUE_LOCK_FD=str(owner.fileno()))
                            argv = [plan['python'], '-m', 'w2s.agentic_v4_opd.trainer', '--plan', str(frozen),
                                '--stage', stage, '--output', str(output)]
                            if arm:
                                argv.extend(['--arm', arm])
                            log = (run / (name + '.log')).open('x', encoding='utf-8')
                            try:
                                child = popen(argv, stdout=log, stderr=subprocess.STDOUT, **spawn)
                            except BaseException:
                                log.close()
                                raise
                            if 'arms' in plan and not state['jobs']:
                                state['timing'] = estimate(plan, report, arms=len(arms), init_required=False, eval_seconds=eval_seconds)
                            job = dict(stage=stage, arm=arm, pid=child.pid, gpu_uuid=gpu['uuid'],
                                admitted_free_bytes=free_bytes, status='running')
                            running.append(dict(child=child, lock=handle, log=log, output=output, job=job))
                            state['jobs'].append(job)
                            pending.pop(0)
                            state['status'] = 'running'
                            save()
                            dispatched = True
                finally:
                    for _, handle in admitted:
                        if not any(item['lock'] is handle for item in running):
                            handle.close()
            if not dispatched and (pending or running):
                save()
                sleep(min(5, poll_seconds))
        if state.get('failure'):
            raise RuntimeError(state['failure'])
        if stop():
            state['status'] = 'stopped'
            save()
            return 0
        if b0_source:
            prior, b0_state, b0_sha = b0_source
            while not stop():
                job = b0_job(serial.read(b0_state), b0_sha)
                if job['status'] == 'completed':
                    break
                if not process_info(job['pid']):
                    # The peer updates its receipt just after reaping the child.
                    sleep(min(5, poll_seconds))
                    job = b0_job(serial.read(b0_state), b0_sha)
                    if job['status'] != 'completed':
                        raise RuntimeError('B0 exited without a successful receipt')
                    break
                state['status'] = 'waiting_for_inherited_B0'
                save()
                sleep(min(5, poll_seconds))
            if stop():
                state['status'] = 'stopped'
                save()
                return 0
            reuse_b0(run, prior, job)
        if not cross_host:
            summarizer(run, list(FULLRESP_ARMS) if b0_source else arms)
        state.update(status='completed_partition' if cross_host else 'completed_screening', auto_stage2=False)
        save()
        return 0
    except Exception as exc:
        if state:
            state.update(status='failed_draining' if running else 'failed', error=type(exc).__name__ + ': ' + str(exc), retry=False)
            save()
        return 1
    finally:
        # Peers run to their natural exits; inherited GPU/global locks remain held.
        while running:
            collect()
            if running:
                sleep(min(5, poll_seconds))
        if initialized:
            if state.get('status') in ('completed_screening', 'stopped') or stop():
                for uuid in holders:
                    try:
                        release_holder(uuid)
                    except Exception as exc:
                        state.setdefault('holder_release_errors', []).append(str(exc))
            for row in state.get('released_holders', []):
                while True:
                    command = process_info(row['pid'])
                    directory = str(Path(row['marker']).parent)
                    if not command or not any(command[i:i+2] == ['--run', directory] for i in range(len(command)-1)):
                        break
                    sleep(min(5, poll_seconds))
            if state.get('status') == 'failed_draining':
                state['status'] = 'failed'
            save()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        owner.close()


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--local-test', action='store_true')
    args = parser.parse_args(argv)
    return run_queue(serial.read(args.plan), local_test=args.local_test)


if __name__ == '__main__':
    raise SystemExit(main())
