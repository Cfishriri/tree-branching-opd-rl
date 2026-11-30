"""Fail-closed four-stage ALFWorld supervisor with independent queue and shared GPU locks."""
import argparse
import copy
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
import threading
import time
import uuid

from w2s.agentic.cluster_claim import claim_run
from w2s.agentic.controllers import ARMS, BASELINES
from w2s.agentic.ledger import CostRateTable
from w2s.agentic.mve_runner import select_b_star
from w2s.gate_queue import (CACHE_PATHS, ENV_KEYS, digest, queue_lock, runtime_env,
                            timing, unique_option, within)
from w2s.gpu_queue import IdleGate, atomic_json, query_gpus


STAGES = ('preflight', 'dev_calibrate', 'seen_lock', 'sealed_test')
ROOTS = {'new': Path('/root/data2/w2s_mvp'), 'old': Path('/root/blockdata/w2s_mvp')}
BEIJING = dt.timezone(dt.timedelta(hours=8), 'Asia/Shanghai')
PATH_ENV = dict(CACHE_PATHS, ALFWORLD_DATA='data/alfworld',
                TEXTWORLD_CACHE='cache/textworld', NUMBA_CACHE_DIR='cache/numba',
                JOBLIB_TEMP_FOLDER='tmp/joblib', HF_ASSETS_CACHE='cache/huggingface/assets',
                HUGGINGFACE_HUB_CACHE='cache/huggingface/hub', VLLM_CACHE_ROOT='cache/vllm',
                WANDB_CACHE_DIR='cache/wandb', XDG_CONFIG_HOME='config',
                XDG_DATA_HOME='data', XDG_RUNTIME_DIR='tmp/runtime')
CHECK_FLAGS = ('determinism_verified', 'leakage_audit_passed', 'ledger_conserved', 'gate_passed')
REQUIRED_FILES = {'preflight': ('cost_rates.json', 'preflight_receipt.json'),
                  'dev_calibrate': ('dev_calibration.json',),
                  'seen_lock': ('locked_b_star.json',), 'sealed_test': ('summary.json',)}


def read(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object: ' + str(path))
    return value


def _number(value, label, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError('Invalid ' + label)
    return value


def _stage(job):
    stage = job.get('stage', job.get('kind'))
    if 'stage' in job and 'kind' in job and job['stage'] != job['kind']:
        raise ValueError('Job kind and stage disagree')
    return stage


def check_assets(plan):
    assets = plan.get('assets')
    if not isinstance(assets, list) or not assets:
        raise ValueError('Explicit pinned assets are required')
    pinned = set()
    for asset in assets:
        if not isinstance(asset, dict) or not re.fullmatch(r'[0-9a-f]{64}', asset.get('sha256', '')):
            raise ValueError('Invalid asset SHA-256')
        path = Path(asset['path'])
        if not path.is_absolute() or not path.is_file() or digest(path) != asset['sha256']:
            raise ValueError('Asset hash mismatch: ' + str(path))
        pinned.add(path.resolve())
    return pinned


def _required_production_assets(code, data_manifest, models):
    required = {code / 'scripts/agentic_mve_queue.py'}
    agentic_dir = code / 'w2s/agentic'
    required.update(p.resolve() for p in agentic_dir.glob('*.py'))
    if len(required) < 8:
        raise ValueError('Incomplete w2s/agentic module set in code_dir')
    required.add(data_manifest.resolve())
    manifest_doc = read(data_manifest)
    for item in manifest_doc.get('partitions', {}).values():
        required.add((data_manifest.parent / item['file']).resolve())
    for model_dir in models:
        resolved = model_dir.resolve()
        for name in ('config.json', 'tokenizer_config.json'):
            required.add((resolved / name).resolve())
        weight_anchor = resolved / 'model.safetensors.index.json'
        if not weight_anchor.is_file():
            weight_anchor = resolved / 'model.safetensors'
        required.add(weight_anchor.resolve())
    return required


def check_plan(plan, *, local_test=False):
    """Validate every launch path and asset before writing anything or querying a GPU."""
    if bool(plan.get('local_test', False)) != bool(local_test):
        raise ValueError('Production/local-test mode mismatch')
    if plan.get('schema_version', 1) != 1:
        raise ValueError('Unsupported plan schema_version')
    root_path = Path(plan['working_dir'])
    if not root_path.is_absolute() or not root_path.is_dir():
        raise ValueError('An existing absolute working_dir is required')
    root = root_path.resolve()
    cluster = plan.get('cluster_claim')
    if cluster is not None:
        if (not isinstance(cluster, dict) or cluster.get('experiment_id') != plan.get('experiment_id')
                or not isinstance(cluster.get('host'), str) or not cluster['host']
                or type(cluster.get('port')) is not int or not 1 <= cluster['port'] <= 65535
                or not isinstance(cluster.get('node_id'), str)
                or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', cluster['node_id'])):
            raise ValueError('Invalid cross-server experiment claim configuration')
        token = within(cluster['token_file'], root)
        if not token.is_file():
            raise ValueError('Missing project-local coordinator key')
    code = within(plan.get('code_dir', root), root)
    if not code.is_dir():
        raise ValueError('Code directory does not exist')
    if not local_test:
        server = plan['server']
        if (os.name != 'posix' or ROOTS.get(server.get('profile')) != root
                or root_path != root or socket.gethostname() != server.get('hostname')):
            raise ValueError('Production server identity, platform or project root mismatch')
        if code != root and root / 'releases' not in code.parents:
            raise ValueError('Code must be in the project root or a release')
        if Path(__file__).resolve() != code / 'scripts/agentic_mve_queue.py':
            raise ValueError('Running supervisor does not match code_dir')
    run = within(plan['run_dir'], root / 'runs')
    if run == root / 'runs':
        raise ValueError('A named run directory is required')
    state = within(plan['state_dir'], run)
    if state == run:
        raise ValueError('state_dir must be a child of run_dir')
    extra = plan.get('env', {})
    if not isinstance(extra, dict) or set(extra) - (ENV_KEYS | set(PATH_ENV)):
        raise ValueError('Unsupported environment overrides')
    for key, value in extra.items():
        if not isinstance(value, str):
            raise ValueError('Environment values must be strings')
        if key in PATH_ENV:
            if not Path(value).is_absolute():
                raise ValueError('Cache/data paths must be absolute: ' + key)
            within(value, root)
    # Validate defaults too: resolve() detects existing cache-directory symlinks.
    for key, relative in PATH_ENV.items():
        within(extra.get(key, root / relative), root)
    allowed = plan.get('allowed_gpu_uuids')
    if allowed is not None and (not isinstance(allowed, list) or not allowed
                               or any(not isinstance(u, str) or not re.fullmatch(r'GPU-[A-Za-z0-9-]+', u)
                                      for u in allowed)):
        raise ValueError('Invalid allowed_gpu_uuids')
    lock_name = plan.get('queue_lock_name', 'agentic_mve_queue.lock')
    if not isinstance(lock_name, str) or not re.fullmatch(r'agentic_mve_queue(?:_[A-Za-z0-9_-]{1,64})?\.lock', lock_name):
        raise ValueError('Invalid queue_lock_name')
    lane_tag = plan.get('lane_tag')
    if lane_tag is not None and (not isinstance(lane_tag, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', lane_tag)):
        raise ValueError('Invalid lane_tag')
    min_free = _number(plan.get('min_free_mib', 65536), 'min_free_mib', 1)
    if not local_test and min_free < 65536:
        raise ValueError('Production requires min_free_mib >= 65536')
    delay = _number(plan.get('confirm_delay_seconds', 0 if local_test else 3), 'confirm_delay_seconds')
    if not local_test and delay < 3:
        raise ValueError('Production confirmation window must be at least three seconds')
    if 'estimated_peak_gib' in plan:
        _number(plan['estimated_peak_gib'], 'estimated_peak_gib')
    jobs = plan.get('jobs')
    if not isinstance(jobs, list) or [_stage(j) for j in jobs] != list(STAGES):
        raise ValueError('Stage order must be preflight -> dev_calibrate -> seen_lock -> sealed_test')
    names, outputs = set(), []
    data_manifests, models = set(), set()
    for job in jobs:
        name = job.get('name')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in names:
            raise ValueError('Invalid or duplicate job name')
        names.add(name)
        output = within(job['output'], run)
        if (output in (run, state) or output in state.parents or state in output.parents
                or any(output == prior or output in prior.parents or prior in output.parents for prior in outputs)):
            raise ValueError('Job output directories overlap queue state or each other')
        if output.exists():
            raise FileExistsError('Refusing existing job output: ' + str(output))
        outputs.append(output)
        argv = job.get('argv')
        if (not isinstance(argv, list) or not argv
                or any(not isinstance(arg, str) or not arg or '\0' in arg for arg in argv)):
            raise ValueError('argv must be an explicit string array')
        if not local_test:
            if argv[1:3] != ['-m', 'w2s.agentic.mve_runner']:
                raise ValueError('Only w2s.agentic.mve_runner can be dispatched')
            executable = Path(os.path.abspath(argv[0]))
            if root not in executable.parents or not executable.is_file():
                raise ValueError('Use the project Python environment')
            if ('--smoke' in argv or any(arg == '--arms' or arg.startswith('--arms=') for arg in argv)
                    or Path(unique_option(argv, '--output')).resolve() != output
                    or unique_option(argv, '--stage') != _stage(job)):
                raise ValueError('Job stage/output mismatch, arms override or synthetic job in production')
            manifest = within(unique_option(argv, '--data-manifest'), root)
            if not manifest.is_file() or read(manifest).get('kind') != 'alfworld_tw_v1':
                raise ValueError('Production requires a real ALFWorld manifest')
            data_manifests.add(manifest)
            for option in ('--executor-model', '--controller-model'):
                model = Path(unique_option(argv, option))
                if not model.is_absolute() or not model.exists():
                    raise ValueError('Explicit existing model assets required')
                models.add(model)
        if 'estimated_peak_gib' in job:
            _number(job['estimated_peak_gib'], 'estimated_peak_gib')
        timing(job)
    pinned = check_assets(plan)
    if not local_test:
        if len(data_manifests) != 1:
            raise ValueError('All stages must share one frozen data manifest')
        cost = outputs[0] / 'cost_rates.json'
        for job in jobs[1:]:
            if Path(unique_option(job['argv'], '--cost-rates')).resolve() != cost:
                raise ValueError('Later stages must use this preflight cost calibration')
        if Path(unique_option(jobs[-1]['argv'], '--locked-config')).resolve() != outputs[2] / 'locked_b_star.json':
            raise ValueError('Sealed test must consume this seen_lock output')
        missing = _required_production_assets(code, next(iter(data_manifests)), models) - pinned
        if missing:
            raise ValueError('Unpinned production assets: ' + ', '.join(sorted(map(str, missing))[:5]))
    return root


def execution_env(plan, root):
    extra = plan.get('env', {})
    env = runtime_env(root, {key: value for key, value in extra.items() if key in ENV_KEYS})
    for key, relative in PATH_ENV.items():
        path = within(extra.get(key, root / relative), root)
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    for key, value in list(env.items()):
        if key not in PATH_ENV and (key.endswith(('_CACHE', '_CACHE_DIR', '_TMPDIR', '_TEMP_DIR'))
                                    or key.startswith('PIP_') and key.endswith('DIR')):
            if value:
                if not Path(value).is_absolute():
                    raise ValueError('Inherited cache/temp paths must be absolute: ' + key)
                within(value, root)
    env.update(PYTHONPATH=str(within(plan.get('code_dir', root), root)), PYTHONDONTWRITEBYTECODE='1')
    return env


def is_idle(gpu, min_free_mib=65536):
    values = [gpu.get(key) for key in ('used_mib', 'free_mib', 'util_percent')]
    return (gpu.get('processes_known') is True and gpu.get('processes') == []
            and all(type(v) in (int, float) and math.isfinite(v) for v in values)
            and 0 <= values[0] <= 256 and values[1] >= min_free_mib and 0 <= values[2] <= 2)


def required_free_gib(plan, job, measured_peak=None):
    peaks = [plan.get('estimated_peak_gib', 0), job.get('estimated_peak_gib', 0)]
    if measured_peak is not None:
        peaks.append(measured_peak)
    peak = max(_number(p, 'peak_reserved_cuda_gib') for p in peaks)
    return max(plan.get('min_free_mib', 65536) / 1024, peak + max(.20 * peak, 8.) if peak > 0 else 0)


def validate_stage(job, *, local_test=False):
    output = Path(job['output'])
    stage = _stage(job)
    status = read(within(output / 'status.json', output))
    if status.get('status') != 'completed' or status.get('stage') != stage:
        raise ValueError('Stage did not complete or status stage differs')
    for flag in CHECK_FLAGS:
        if status.get(flag) is not True:
            raise ValueError('Stage engineering gate failed: ' + flag)
    done, target = status.get('processed_episodes'), status.get('target_episodes')
    if type(done) is not int or type(target) is not int or target <= 0 or done != target:
        raise ValueError('Stage episode coverage incomplete')
    docs = {filename: read(within(output / filename, output))
            for filename in dict.fromkeys(('summary.json', 'manifest.json') + REQUIRED_FILES[stage])}
    episodes = within(output / 'episodes.jsonl', output)
    if not episodes.is_file():
        raise ValueError('Missing episodes.jsonl')
    manifest = docs['manifest.json']
    if not local_test or 'arms' in manifest:
        lines = [line for line in episodes.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not lines:
            raise ValueError('Empty episodes.jsonl')
        rows = [json.loads(line) for line in lines]
        if any(not isinstance(r, dict) for r in rows):
            raise ValueError('Malformed episode JSON record')
        if not local_test and manifest.get('arms_complete') is not True:
            raise ValueError('Stage did not run complete required arm set')
        arms = manifest.get('arms')
        if not isinstance(arms, list) or not arms:
            raise ValueError('Missing arms in stage manifest')
        data_manifest = read(Path(manifest['data_manifest']))
        expected_tasks = set()
        for part in manifest['partitions']:
            part_path = Path(manifest['data_manifest']).parent / data_manifest['partitions'][part]['file']
            for line in part_path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    expected_tasks.add(json.loads(line)['task_id'])
        expected_pairs = {(t, a) for t in expected_tasks for a in arms}
        actual_pairs = [(r.get('task_id'), r.get('arm')) for r in rows]
        if len(rows) != target or len(actual_pairs) != len(set(actual_pairs)) or set(actual_pairs) != expected_pairs:
            raise ValueError('Raw episode ledger does not match expected task x arm grid')
        if any(r.get('ledger_conserved') is not True or r.get('leakage_audit_passed') is not True for r in rows):
            raise ValueError('Episode-level conservation or leakage audit failed')
        if stage == 'preflight':
            CostRateTable.from_json(output / 'cost_rates.json', require_measured=not local_test)
        elif stage == 'dev_calibrate':
            cal = docs['dev_calibration.json']
            if set(cal.get('arms', ())) != set(ARMS) or not re.fullmatch(r'[0-9a-f]{64}', cal.get('config_sha256', '')):
                raise ValueError('Incomplete dev_calibration.json')
        elif stage == 'seen_lock':
            locked = docs['locked_b_star.json']
            scores = locked.get('valid_seen_scores', {})
            if (set(scores) != set(BASELINES) or select_b_star(scores) != locked.get('selected_b_star')
                    or not re.fullmatch(r'[0-9a-f]{64}', locked.get('lock_sha256', ''))):
                raise ValueError('Invalid or inconsistent locked_b_star.json')
        elif stage == 'sealed_test':
            summary = docs['summary.json']
            for level in ('valid_unseen', 'train_sealed', 'combined_confirmatory'):
                sec = summary.get(level, {})
                table = sec.get('paired_table', {})
                p_val = sec.get('mcnemar_p_value')
                if (set(table) != {'both_success', 'dynamic_only', 'b_star_only', 'both_fail'}
                        or sum(table.values()) <= 0 or type(p_val) not in (int, float) or not 0 <= p_val <= 1):
                    raise ValueError(f'Incomplete confirmatory summary at {level}')
    if stage == 'preflight':
        _number(status.get('mean_episode_seconds'), 'mean_episode_seconds', 1e-12)
        _number(status.get('peak_reserved_cuda_gib'), 'peak_reserved_cuda_gib')
    return status


def _episode_count(job):
    for key in ('target_episodes', 'episodes', 'expected_episodes'):
        if key in job:
            count = job[key]
            if type(count) is not int or count <= 0:
                raise ValueError('Invalid target episode estimate')
            return count
    if 'estimate' in job and job['estimate'].get('work_units'):
        return _number(job['estimate']['work_units'], 'work_units', 1)
    argv = job['argv']
    try:
        manifest = read(unique_option(argv, '--data-manifest'))
        counts = {p: value['count'] for p, value in manifest['partitions'].items()}
        if _stage(job) == 'dev_calibrate':
            return 7 * counts['train_dev']
        if _stage(job) == 'seen_lock':
            return 5 * counts['valid_seen']
        if _stage(job) == 'sealed_test':
            # The frozen baseline may coincide with a reference arm.
            locked = Path(unique_option(argv, '--locked-config'))
            arms = {'llm_dynamic', 'single_react', 'independent_retry'}
            arms.add(read(locked)['selected_b_star'] if locked.exists() else 'b_star')
            return len(arms) * (counts['valid_unseen'] + counts['train_sealed'])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    defaults = {'preflight': 36, 'dev_calibrate': 420, 'seen_lock': 700, 'sealed_test': 1736}
    return defaults[_stage(job)]


def revise_estimates(jobs, status):
    mean = status['mean_episode_seconds']
    estimates = {}
    for job in jobs:
        episodes = _episode_count(job)
        overhead_low = job.get('estimate', {}).get('overhead_seconds_low', 0)
        overhead_high = job.get('estimate', {}).get('overhead_seconds_high', 0)
        low, high = .75 * episodes * mean + overhead_low, 1.5 * episodes * mean + overhead_high
        estimates[job['name']] = dict(stage=_stage(job), target_episodes=episodes,
            mean_episode_seconds=mean, estimated_runtime_seconds=[low, high],
            basis='measured preflight mean_episode_seconds; 0.75x–1.50x runtime range; model loading overhead separately declared',
            queue_wait_included=False, timezone='Asia/Shanghai',
            peak_reserved_cuda_gib=status['peak_reserved_cuda_gib'])
    return estimates


def _launch_timing(job, revised):
    now = dt.datetime.now(dt.timezone.utc)
    if revised is None:
        return timing(job, now)
    result = dict(revised, started_at=now.isoformat(), started_at_beijing=now.astimezone(BEIJING).isoformat(),
                  estimate_status='preflight_revised_range')
    result['expected_finish_beijing'] = [(now + dt.timedelta(seconds=s)).astimezone(BEIJING).isoformat()
                                         for s in revised['estimated_runtime_seconds']]
    return result


def run_queue(plan, *, local_test=False, idle_seconds=600, poll_seconds=15, start_now=False,
              query=None, clock=None, sleep=None):
    _number(idle_seconds, 'idle_seconds')
    _number(poll_seconds, 'poll_seconds', 1e-9)
    immediate_ok = bool(local_test or plan.get('authorized_immediate_first_stage') is True)
    if not local_test and (idle_seconds < 600 or not 1 <= poll_seconds <= 60 or (start_now and not immediate_ok)):
        raise ValueError('Production requires idle_seconds >=600, poll_seconds in [1,60] and forbids unauthorized --start-now')
    plan = copy.deepcopy(plan)
    root = check_plan(plan, local_test=local_test)
    query, clock, sleep = query or query_gpus, clock or time.monotonic, sleep or time.sleep
    run, state_dir = Path(plan['run_dir']).resolve(), Path(plan['state_dir']).resolve()
    locks = within(root / 'deployment/locks', root)
    locks.mkdir(parents=True, exist_ok=True)
    lock_name = plan.get('queue_lock_name', 'agentic_mve_queue.lock')
    owner = queue_lock(locks / lock_name)
    if owner is None:
        raise RuntimeError('Another agentic supervisor owns ' + lock_name)
    previous_handlers = {}
    current = None
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        if any((state_dir / name).exists() for name in ('state.json', 'events.jsonl')):
            raise FileExistsError('Refusing existing queue state; failed runs are never retried')
        state = dict(status='waiting', pid=os.getpid(), active_job=None,
                     run_attempt_id=uuid.uuid4().hex,
                     idle_seconds_required=idle_seconds, poll_seconds=poll_seconds,
                     manual_immediate_first_job=start_now, revised_estimates={},
                     jobs=[dict(job, stage=_stage(job), status='pending') for job in plan['jobs']], gpus=[])
        stopping = [False]
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, lambda *_: stopping.__setitem__(0, True))
        gate = IdleGate(idle_seconds, poll_seconds)
        measured_peak = None
        measured_allocated = None

        def stop_requested():
            stopping[0] = stopping[0] or (run / 'STOP').exists() or (state_dir / 'STOP').exists()
            return stopping[0]

        def save(event=None, **fields):
            state['updated_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
            atomic_json(state_dir / 'state.json', state)
            if event:
                record = dict(time=state['updated_at'], event=event, **fields)
                with (state_dir / 'events.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                print(json.dumps(record, ensure_ascii=True), flush=True)

        def stop():
            state.update(status='stopped', active_job=None)
            save('queue_stopped')
            return 0

        def observe():
            # IdleGate supplies continuous-observation/gap semantics; filter with our
            # stricter 64-GiB/process-list/A800 requirements before feeding the gate.
            gpus = copy.deepcopy(query())
            if not isinstance(gpus, list):
                raise ValueError('GPU query did not return a list')
            state['gpus'] = gpus
            candidates = []
            for gpu in gpus:
                uuid = gpu.get('uuid')
                if not isinstance(uuid, str) or not re.fullmatch(r'GPU-[A-Za-z0-9-]+', uuid):
                    raise ValueError('Invalid GPU UUID')
                if not re.search(r'\bA800\b', gpu.get('name') or ''):
                    continue
                if plan.get('allowed_gpu_uuids') is not None and uuid not in plan['allowed_gpu_uuids']:
                    continue
                if is_idle(gpu, plan.get('min_free_mib', 65536)):
                    candidates.append(gpu)
            if len({g['uuid'] for g in gpus}) != len(gpus):
                raise ValueError('Duplicate GPU UUID in query')
            eligible = gate.observe(candidates, clock())
            return candidates, eligible

        save('queue_started', queue_wait='unknown; fresh continuous idle window for every stage')
        try:
            if stop_requested():
                return stop()
            env_base = execution_env(plan, root)
            for index, current in enumerate(state['jobs']):
                while True:
                    if stop_requested():
                        return stop()
                    candidates, eligible = observe()
                    if start_now and index == 0:
                        eligible = candidates
                    state.update(status='waiting', error=None)
                    save()
                    selected = None
                    for gpu in eligible:
                        handle = queue_lock(locks / (gpu['uuid'] + '.lock'))
                        if handle is not None:
                            selected = gpu, handle
                            break
                    if selected is None:
                        sleep(poll_seconds)
                        continue
                    t0, handle = selected
                    try:
                        if stop_requested():
                            return stop()
                        required = required_free_gib(plan, current, measured_peak)
                        if t0['free_mib'] / 1024 < required:
                            raise ValueError('GPU safety margin insufficient at t0: requires ' + str(required) + ' GiB')
                        sleep(plan.get('confirm_delay_seconds', 0 if local_test else 3))
                        confirmed, _ = observe()
                        t1 = next((gpu for gpu in confirmed if gpu['uuid'] == t0['uuid']), None)
                        if stop_requested():
                            return stop()
                        if t1 is None:
                            raise ValueError('GPU admission failed at t1: external processes or idle metrics changed')
                        if t1['free_mib'] / 1024 < required:
                            raise ValueError('GPU safety margin insufficient at t1: requires ' + str(required) + ' GiB')
                        check_assets(plan)
                        output = within(current['output'], run)
                        if output.exists():
                            raise FileExistsError('Job output appeared while waiting: ' + str(output))
                        for filename in ('admission_receipt_' + current['name'] + '.json',
                                         'admission_' + current['name'] + '.json'):
                            if (state_dir / filename).exists():
                                raise FileExistsError('Refusing existing admission receipt')
                        if index == 0 and plan.get('cluster_claim') is not None:
                            grant = claim_run(plan['cluster_claim'], state['run_attempt_id'], run)
                            state['cluster_owner'] = grant['owner']
                            if grant['acquired'] is not True:
                                state.update(status='claimed_on_peer', active_job=None)
                                save('claimed_on_peer', owner=grant['owner'])
                                return 0
                            save('cluster_claim_acquired', owner=grant['owner'])
                        peak = max(plan.get('estimated_peak_gib', 0), current.get('estimated_peak_gib', 0), measured_peak or 0)
                        receipt = dict(server_hostname=socket.gethostname(), project_root=str(root),
                            ssh_port=plan.get('server', {}).get('ssh_port'),
                            release_id=Path(plan.get('code_dir', root)).name, run_id=run.name,
                            gpu_uuid=t0['uuid'], gpu_uuids=[t0['uuid']], cuda_visible_devices=t0['uuid'],
                            owner_pid=os.getpid(), lock_path=str(locks / (t0['uuid'] + '.lock')),
                            memory_total_mib=t1.get('total_mib'), memory_free_t0_mib=t0['free_mib'],
                            memory_free_t1_mib=t1['free_mib'], required_free_gib=required,
                            preflight_peak_reserved=measured_peak, peak_baseline_gib=peak,
                            safety_margin_gib=max(.2 * peak, 8.) if peak else None,
                            unowned_processes_t0=t0['processes'], unowned_processes_t1=t1['processes'],
                            unowned_processes_before=t0['processes'], unowned_processes_after=t1['processes'],
                            observation_t0=t0, observation_t1=t1,
                            preflight_peak_allocated=measured_allocated,
                            preflight_returncode=state['jobs'][0].get('returncode'),
                            budget_all_in=plan.get('budget_all_in'), budget_actor_only=plan.get('budget_actor_only'),
                            max_env_steps=plan.get('max_env_steps'), max_branches=plan.get('max_branches'),
                            plan_sha256=hashlib.sha256(json.dumps(plan, sort_keys=True).encode('utf-8')).hexdigest(),
                            assets=plan['assets'], admission_decision='PASS',
                            cluster_owner=state.get('cluster_owner'),
                            confirm_delay_seconds=plan.get('confirm_delay_seconds', 0 if local_test else 3))
                        for prefix in ('admission_receipt_', 'admission_'):
                            atomic_json(state_dir / (prefix + current['name'] + '.json'), receipt)
                        current.update(gpu_uuid=t0['uuid'], timing=_launch_timing(current, state['revised_estimates'].get(current['name'])))
                        current.update(started_at_beijing=current['timing']['started_at_beijing'],
                                       expected_finish_beijing=current['timing']['expected_finish_beijing'])
                        current['status'] = 'starting'
                        state.update(status='starting', active_job=current['name'])
                        save('launch_checked', job=current['name'], gpu_uuid=t0['uuid'], timing=current['timing'])
                        if stop_requested():
                            current['status'] = 'pending'
                            return stop()
                        env = dict(env_base, CUDA_VISIBLE_DEVICES=t0['uuid'],
                            W2S_QUEUE_HELD_GPU_LOCK=t0['uuid'],
                            W2S_QUEUE_HELD_GPU_LOCK_PATH=str(locks / (t0['uuid'] + '.lock')),
                            W2S_QUEUE_LOCK_PROTOCOL='inherited-v1', W2S_QUEUE_PARENT_PID=str(os.getpid()))
                        spawn = dict(cwd=plan.get('code_dir', root), env=env, stdin=subprocess.DEVNULL,
                                     start_new_session=True)
                        if os.name == 'posix':
                            spawn['pass_fds'] = (owner.fileno(), handle.fileno())
                            env.update(W2S_QUEUE_HELD_GPU_LOCK_FD=str(handle.fileno()),
                                       W2S_QUEUE_HELD_QUEUE_LOCK_FD=str(owner.fileno()))
                        with (state_dir / (current['name'] + '.log')).open('x', encoding='utf-8') as log:
                            child = subprocess.Popen(current['argv'], stdout=log, stderr=subprocess.STDOUT, **spawn)
                            current.update(status='running', pid=child.pid)
                            state['status'] = 'running'
                            save('job_started', job=current['name'], gpu_uuid=t0['uuid'], timing=current['timing'])
                            while child.poll() is None:
                                state['status'] = 'stopping_after_job' if stop_requested() else 'running'
                                save()
                                sleep(min(poll_seconds, 5))
                            current['returncode'] = child.returncode
                        if child.returncode != 0:
                            raise RuntimeError('Job exited with code ' + str(child.returncode) + '; no automatic retry')
                        try:
                            status = validate_stage(current, local_test=local_test)
                        except (OSError, ValueError, KeyError, TypeError) as error:
                            current['status'] = 'blocked_by_gate'
                            state.update(status='stopped_by_gate', active_job=None, gate_reason=str(error))
                            save('stopped_by_gate', job=current['name'], reason=str(error))
                            return 2
                        check_assets(plan)
                        current.update(status='completed', validation=status,
                                       finished_at=dt.datetime.now(dt.timezone.utc).isoformat())
                        state['active_job'] = None
                        if index == 0:
                            measured_peak = status['peak_reserved_cuda_gib']
                            measured_allocated = status.get('peak_cuda_gib')
                            state['peak_reserved_cuda_gib'] = measured_peak
                            state['revised_estimates'] = revise_estimates(state['jobs'][1:], status)
                        gate.reset()
                        save('job_completed', job=current['name'])
                        if stop_requested():
                            return stop()
                        break
                    finally:
                        handle.close()
            state.update(status='completed', active_job=None)
            save('queue_completed')
            return 0
        except Exception as error:
            state.update(status='failed', error=str(error))
            if current is not None:
                current['status'] = 'failed'
            save('queue_failed', error=str(error))
            return 1
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        owner.close()


# Keep the familiar entry point used by the other standalone queue scripts.
run = run_queue


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--idle-seconds', type=float, default=600)
    parser.add_argument('--poll-seconds', type=float, default=15)
    parser.add_argument('--start-now', action='store_true')
    parser.add_argument('--local-test', action='store_true')
    args = parser.parse_args(argv)
    plan = read(args.plan)
    within(args.plan, plan['run_dir'])
    return run_queue(plan, local_test=args.local_test, idle_seconds=args.idle_seconds,
                     poll_seconds=args.poll_seconds, start_now=args.start_now)


if __name__ == '__main__':
    raise SystemExit(main())
