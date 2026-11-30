"""CPU acceptance for the agentic manifest, fail-closed queue and monitor labels."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time
import threading

import pytest

from monitor import remote_probe
from scripts import agentic_mve_queue as queue
from w2s.agentic import data_manifest as data
from w2s.agentic import cluster_claim as cluster


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def load_partitions(directory):
    manifest = queue.read(directory / 'alfworld_manifest.json')
    rows = {name: [json.loads(line) for line in (directory / item['file']).read_text(encoding='utf-8').splitlines()]
            for name, item in manifest['partitions'].items()}
    return manifest, rows


def real_tree(root, *, scenes=9, version='2.1.1'):
    for split in ('train', 'valid_seen', 'valid_unseen'):
        for scene in range(scenes if split == 'train' else 2):
            for task in data.TASK_TYPES:
                path = root / 'json_2.1.1' / split / (task + '-Apple-None-CounterTop-' + str(201 + scene)) / 'trial_0' / 'game.tw-pddl'
                path.parent.mkdir(parents=True, exist_ok=True)
                marker = 'in/on' if version == '2.1.1' else 'in_receptacle'
                path.write_text(f'{marker}\n{split} {scene} {task}', encoding='utf-8')


def test_smoke_cli_determinism_and_schema(tmp_path):
    outputs = [tmp_path / 'one', tmp_path / 'two']
    for output in outputs:
        result = subprocess.run([sys.executable, '-m', 'w2s.agentic.data_manifest', '--smoke', '--output-dir', str(output)],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
    manifest, rows = load_partitions(outputs[0])
    assert manifest['schema_version'] == 1 and manifest['kind'] == 'synthetic_smoke_v1'
    assert manifest['task_types'] == list(data.TASK_TYPES)
    assert {p: len(r) for p, r in rows.items()} == dict(train_smoke=6, train_dev=12, valid_seen=12, valid_unseen=12, train_sealed=12)
    for partition, records in rows.items():
        assert data.digest(outputs[0] / (partition + '.jsonl')) == manifest['partitions'][partition]['sha256']
        assert (outputs[0] / (partition + '.jsonl')).read_bytes() == (outputs[1] / (partition + '.jsonl')).read_bytes()
        assert {r['task_type'] for r in records} == set(data.TASK_TYPES)
        assert all(r['partition'] == partition and r['game_file'].startswith('synthetic://') for r in records)
    assert (outputs[0] / 'alfworld_manifest.json').read_bytes() == (outputs[1] / 'alfworld_manifest.json').read_bytes()
    with pytest.raises(FileExistsError):
        data.build_manifest(output_dir=outputs[0], smoke=True)


@pytest.mark.parametrize('version', ['2.1.1', '2.1.3'])
def test_real_manifest_stratification_isolation_hashes_and_grammar(tmp_path, version):
    root = tmp_path / 'data'
    real_tree(root, version=version)
    output = tmp_path / 'manifest'
    data.build_manifest(root, output, train_smoke=12, train_dev=12, train_sealed=12)
    manifest, rows = load_partitions(output)
    assert manifest['grammar_version'] == version
    assert manifest['group_isolation_mode'] == 'scene_group'
    assert manifest['kind'] == 'alfworld_tw_v1'
    groups, ids, hashes = set(), set(), set()
    for partition in data.PARTITIONS:
        records = rows[partition]
        assert len(records) == 12
        assert all(sum(r['task_type'] == task for r in records) == 2 for task in data.TASK_TYPES)
        assert manifest['partitions'][partition]['sha256'] == data.digest(output / (partition + '.jsonl'))
        for record in records:
            assert record['game_sha256'] == data.digest(record['game_file'])
            assert record['task_id'] not in ids and record['game_sha256'] not in hashes
            ids.add(record['task_id']); hashes.add(record['game_sha256'])
        if partition in data.TRAIN_PARTITIONS:
            these = {r['scene_group'] for r in records}
            assert not groups & these
            groups.update(these)
    other = tmp_path / 'repeat'
    data.build_manifest(root, other, train_smoke=12, train_dev=12, train_sealed=12)
    assert queue.read(other / 'alfworld_manifest.json') == manifest
    assert (other / 'train_dev.jsonl').read_bytes() == (output / 'train_dev.jsonl').read_bytes()


def test_scene_group_fallback_is_explicit_and_trial_disjoint(tmp_path):
    root = tmp_path / 'data'
    real_tree(root, scenes=1)
    train = root / 'json_2.1.1/train'
    for original in list(train.rglob('game.tw-pddl')):
        for i in range(1, 4):
            path = original.parent.parent / ('trial_' + str(i)) / original.name
            path.parent.mkdir()
            path.write_text(original.read_text(encoding='utf-8') + str(i), encoding='utf-8')
    output = tmp_path / 'out'
    data.build_manifest(root, output, train_smoke=6, train_dev=6, train_sealed=6)
    manifest, rows = load_partitions(output)
    assert manifest['group_isolation_mode'] == 'trial_id'
    assert manifest['group_isolation_reason']
    groups = set()
    for part in data.TRAIN_PARTITIONS:
        assert len(rows[part]) == 6
        these = {r['isolation_group'] for r in rows[part]}
        assert not groups & these
        groups |= these
        assert all(r['scene_group'] == '201' for r in rows[part])


def test_manifest_rejects_duplicate_evaluation_game_and_missing_split(tmp_path):
    root = tmp_path / 'data'
    real_tree(root)
    first = next((root / 'json_2.1.1/valid_seen').rglob('game.tw-pddl'))
    second = next((root / 'json_2.1.1/valid_unseen').rglob('game.tw-pddl'))
    second.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match='game_sha256'):
        data.build_manifest(root, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()
    with pytest.raises(ValueError, match='Missing ALFWorld split'):
        data.build_manifest(tmp_path / 'missing', tmp_path / 'out2')


def test_floorplan_and_object_group_parsing(tmp_path):
    base = tmp_path
    task = data.TASK_TYPES[0]
    path = base / task / 'FloorPlan301' / 'trial_x' / 'game.tw-pddl'
    assert data._identity(path, base) == (task, '301', task + '/FloorPlan301/trial_x')
    path = base / (task + '-Apple-None-Bowl') / 'trial_x' / 'game.tw-pddl'
    assert data._identity(path, base)[1] == 'objects:Apple-None-Bowl'


# These workers really run in CPU subprocesses, creating every stage's contract outputs.
WORKER = r'''
import json, os, pathlib, sys, time
output, stage, mode, stop = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4])
output.mkdir(parents=True, exist_ok=False)
(output / 'env.json').write_text(json.dumps({k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'HF_HOME', 'TMPDIR', 'ALFWORLD_DATA', 'PIP_CACHE_DIR']}))
(output / 'started').write_text('once')
if mode == 'exit':
    sys.exit(7)
if mode == 'stop':
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text('stop after current')
    time.sleep(.15)
status = dict(status='completed', stage=stage, processed_episodes=6, target_episodes=6,
    determinism_verified=True, leakage_audit_passed=True, ledger_conserved=True, gate_passed=True,
    mean_episode_seconds=.1, peak_reserved_cuda_gib=60.0)
if mode.startswith('bad:'):
    status[mode.split(':', 1)[1]] = False
if mode == 'short':
    status['processed_episodes'] = 5
(output / 'status.json').write_text(json.dumps(status))
for name in ['summary.json', 'manifest.json']:
    (output / name).write_text('{}')
(output / 'episodes.jsonl').write_text('{}\\n')
files = dict(preflight=['cost_rates.json','preflight_receipt.json'], dev_calibrate=['dev_calibration.json'],
    seen_lock=['locked_b_star.json'], sealed_test=['summary.json'])
for name in files[stage]:
    if mode != 'missing':
        (output / name).write_text(json.dumps(dict(selected_b_star='entropy_branch')))
(output / 'naturally_finished').write_text('yes')
'''


@pytest.fixture
def plan(tmp_path):
    root = tmp_path / 'project'
    run = root / 'runs/acceptance'
    run.mkdir(parents=True)
    asset = root / 'asset.txt'
    asset.write_text('frozen asset', encoding='utf-8')
    result = dict(schema_version=1, local_test=True, working_dir=str(root), code_dir=str(root),
        run_dir=str(run), state_dir=str(run / 'queue'), server=dict(profile='new', hostname='local-test'),
        assets=[dict(path=str(asset), sha256=data.digest(asset), role='data')], confirm_delay_seconds=0,
        estimated_peak_gib=60, jobs=[])
    for stage in queue.STAGES:
        output = run / stage
        result['jobs'].append(dict(name=stage, stage=stage, output=str(output), target_episodes=6,
            argv=[sys.executable, '-c', WORKER, str(output), stage, 'ok', str(run / 'STOP')]))
    return result


def gpu(**updates):
    result = dict(uuid='GPU-test', name='NVIDIA A800-SXM4-80GB', index=0,
                  used_mib=0, free_mib=80 * 1024, total_mib=80 * 1024, util_percent=0,
                  processes_known=True, processes=[])
    result.update(updates)
    return result


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, .001)
        # Yield to real CPU workers while advancing GPU-idle time deterministically.
        time.sleep(.005)


def execute(plan, query=None, **kwargs):
    clock = Clock()
    return queue.run_queue(plan, local_test=True, idle_seconds=.01, poll_seconds=.02,
                           query=query or (lambda: [gpu()]), clock=clock, sleep=clock.sleep, **kwargs)


def state(plan):
    return queue.read(Path(plan['state_dir']) / 'state.json')


def test_real_four_stage_cpu_subprocesses_receipts_estimates_and_environment(plan):
    assert execute(plan, start_now=True) == 0
    result = state(plan)
    assert result['status'] == 'completed'
    assert all(j['status'] == 'completed' and j['returncode'] == 0 for j in result['jobs'])
    assert set(result['revised_estimates']) == set(queue.STAGES[1:])
    assert result['peak_reserved_cuda_gib'] == 60
    for job in result['jobs']:
        receipt = queue.read(Path(plan['state_dir']) / ('admission_' + job['name'] + '.json'))
        assert receipt == queue.read(Path(plan['state_dir']) / ('admission_receipt_' + job['name'] + '.json'))
        assert receipt['required_free_gib'] == 72 and receipt['admission_decision'] == 'PASS'
        assert receipt['unowned_processes_t0'] == receipt['unowned_processes_t1'] == []
        assert receipt['memory_free_t0_mib'] == receipt['memory_free_t1_mib'] == 81920
        assert job['started_at_beijing'].endswith('+08:00')
        env = queue.read(Path(job['output']) / 'env.json')
        assert env.pop('CUDA_VISIBLE_DEVICES') == 'GPU-test'
        assert all(Path(value).is_relative_to(Path(plan['working_dir'])) for value in env.values())
        if job['name'] != 'preflight':
            assert job['timing']['estimated_runtime_seconds'] == pytest.approx([.45, .9])
            assert all(value.endswith('+08:00') for value in job['expected_finish_beijing'])
    with pytest.raises(FileExistsError):
        execute(plan)


def test_t1_external_process_intrusion_blocks_without_launch_or_retry(plan):
    calls = []
    def query():
        calls.append(1)
        return [gpu()] if len(calls) == 1 else [gpu(processes=[dict(pid=999, name='external')])]
    assert execute(plan, query=query, start_now=True) == 1
    assert len(calls) == 2
    assert state(plan)['status'] == 'failed' and 't1' in state(plan)['error']
    assert not Path(plan['jobs'][0]['output']).exists()


def enable_cluster(plan):
    token = Path(plan['working_dir']) / 'token'
    token.write_text('a' * 64, encoding='ascii')
    plan['experiment_id'] = 'shared-experiment'
    plan['cluster_claim'] = dict(host='127.0.0.1', port=19586, token_file=str(token),
        node_id='test-node', experiment_id=plan['experiment_id'])


def test_cluster_denial_never_launches_or_writes_admission_receipt(plan, monkeypatch):
    enable_cluster(plan)
    monkeypatch.setattr(queue, 'claim_run', lambda *a: dict(acquired=False, owner=dict(node_id='peer')))
    assert execute(plan, start_now=True) == 0
    assert state(plan)['status'] == 'claimed_on_peer'
    assert not Path(plan['jobs'][0]['output']).exists()
    assert not list(Path(plan['state_dir']).glob('admission*'))


def test_cluster_failure_never_launches_and_grant_covers_all_four_stages(plan, monkeypatch):
    enable_cluster(plan)
    attempts = []
    def unavailable(*args):
        attempts.append(args)
        raise OSError('coordinator unavailable')
    monkeypatch.setattr(queue, 'claim_run', unavailable)
    assert execute(plan, start_now=True) == 1
    assert len(attempts) == 1 and not Path(plan['jobs'][0]['output']).exists()


def test_cluster_claim_occurs_once_after_final_gpu_check(plan, monkeypatch):
    enable_cluster(plan)
    attempts = []
    observations = []
    def claim(*args):
        assert len(observations) >= 2
        attempts.append(args)
        return dict(acquired=True, owner=dict(node_id='test-node', attempt_id=args[1]))
    monkeypatch.setattr(queue, 'claim_run', claim)
    def query():
        observations.append(1)
        return [gpu()]
    assert execute(plan, query=query, start_now=True) == 0
    assert state(plan)['status'] == 'completed' and len(attempts) == 1


def test_real_two_queues_and_socket_authority_launch_exactly_one_four_stage_run(plan):
    root = Path(plan['working_dir'])
    peer_root = root.parent / 'peer-project'
    peer = json.loads(json.dumps(plan).replace(str(root).replace('\\', '\\\\'),
                                             str(peer_root).replace('\\', '\\\\')))
    Path(peer['run_dir']).mkdir(parents=True)
    (peer_root / 'asset.txt').write_bytes((root / 'asset.txt').read_bytes())
    store = cluster.ClaimAuthority(root.parent / 'authority', 'shared-experiment')
    with cluster.ClaimServer(('127.0.0.1', 0), store, b'a' * 64) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        barrier = threading.Barrier(2)
        def run(item):
            index, config = item
            enable_cluster(config)
            config['cluster_claim'].update(port=server.server_address[1], node_id='node-' + str(index))
            barrier.wait(timeout=10)
            return execute(config, query=lambda: [gpu(uuid='GPU-test-' + str(index))], start_now=True)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                assert list(pool.map(run, enumerate([plan, peer]))) == [0, 0]
            results = [state(p) for p in (plan, peer)]
            assert sorted(r['status'] for r in results) == ['claimed_on_peer', 'completed']
            assert sum(Path(j['output'], 'started').exists() for p in (plan, peer) for j in p['jobs']) == 4
            loser = (plan, peer)[next(i for i, r in enumerate(results) if r['status'] == 'claimed_on_peer')]
            assert not list(Path(loser['state_dir']).glob('admission*'))
            assert store.status()['owner']['attempt_id'] in [r['run_attempt_id'] for r in results]
        finally:
            server.shutdown()
            thread.join(timeout=3)


@pytest.mark.parametrize('peak,free,required', [(60, 71 * 1024, 72), (20, 27 * 1024, 28)])
def test_memory_safety_margin_uses_max_twenty_percent_or_eight_gib(plan, peak, free, required):
    plan.update(estimated_peak_gib=peak, min_free_mib=1)
    assert queue.required_free_gib(plan, plan['jobs'][0]) == required
    assert execute(plan, query=lambda: [gpu(free_mib=free)], start_now=True) == 1
    assert state(plan)['status'] == 'failed'
    assert 'safety margin' in state(plan)['error']
    assert not Path(plan['jobs'][0]['output']).exists()


def test_t1_memory_drop_blocks(plan):
    snapshots = iter([[gpu()], [gpu(free_mib=70 * 1024)]])
    assert execute(plan, query=lambda: next(snapshots), start_now=True) == 1
    assert 't1' in state(plan)['error']


def test_preflight_peak_revises_safety_gate_for_next_stage(plan):
    plan['estimated_peak_gib'] = 10
    calls = 0
    def query():
        nonlocal calls
        calls += 1
        return [gpu(free_mib=(80 if calls <= 2 else 70) * 1024)]
    assert execute(plan, query=query, start_now=True) == 1
    result = state(plan)
    assert result['jobs'][0]['status'] == 'completed'
    assert '72' in result['error'] and not Path(plan['jobs'][1]['output']).exists()


def test_nonzero_exit_never_retries(plan):
    plan['jobs'][0]['argv'][-2] = 'exit'
    assert execute(plan, start_now=True) == 1
    result = state(plan)
    assert result['jobs'][0]['returncode'] == 7
    assert result['jobs'][0]['status'] == result['status'] == 'failed'
    events = [json.loads(line) for line in (Path(plan['state_dir']) / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
    assert sum(event['event'] == 'job_started' for event in events) == 1
    assert not Path(plan['jobs'][1]['output']).exists()


@pytest.mark.parametrize('flag', list(queue.CHECK_FLAGS) + ['status'])
def test_false_engineering_gate_stops_queue_nonzero(plan, flag):
    plan['jobs'][0]['argv'][-2] = 'bad:' + flag
    assert execute(plan, start_now=True) == 2
    assert state(plan)['status'] == 'stopped_by_gate'
    assert not Path(plan['jobs'][1]['output']).exists()


@pytest.mark.parametrize('mode', ['missing', 'short'])
def test_missing_stage_artifact_or_incomplete_coverage_blocks(plan, mode):
    plan['jobs'][0]['argv'][-2] = mode
    assert execute(plan, start_now=True) == 2
    assert state(plan)['status'] == 'stopped_by_gate'


@pytest.mark.parametrize('location', ['run_dir', 'state_dir'])
def test_preexisting_stop_barrier_is_preserved(plan, location):
    barrier = Path(plan[location]) / 'STOP'
    barrier.parent.mkdir(parents=True, exist_ok=True)
    barrier.write_text('preserve me', encoding='utf-8')
    assert execute(plan, query=lambda: pytest.fail('STOP must precede GPU query')) == 0
    assert state(plan)['status'] == 'stopped'
    assert barrier.read_text(encoding='utf-8') == 'preserve me'


@pytest.mark.parametrize('location', ['run_dir', 'state_dir'])
def test_stop_during_worker_waits_for_natural_completion(plan, location):
    plan['jobs'][0]['argv'][-2] = 'stop'
    plan['jobs'][0]['argv'][-1] = str(Path(plan[location]) / 'STOP')
    assert execute(plan, start_now=True) == 0
    result = state(plan)
    assert result['status'] == 'stopped' and result['jobs'][0]['status'] == 'completed'
    assert (Path(plan['jobs'][0]['output']) / 'naturally_finished').is_file()
    assert not Path(plan['jobs'][1]['output']).exists()


def test_asset_hash_tamper_blocks_before_writes_or_query(plan):
    Path(plan['assets'][0]['path']).write_text('tampered', encoding='utf-8')
    with pytest.raises(ValueError, match='Asset hash mismatch'):
        execute(plan, query=lambda: pytest.fail('Assets must be checked before querying GPU'))
    assert not Path(plan['state_dir']).exists()


def test_assets_rechecked_after_idle_observation(plan):
    def query():
        Path(plan['assets'][0]['path']).write_text('tampered', encoding='utf-8')
        return [gpu()]
    assert execute(plan, query=query, start_now=True) == 1
    assert 'Asset hash mismatch' in state(plan)['error']
    assert not Path(plan['jobs'][0]['output']).exists()


def test_independent_supervisor_lock_does_not_touch_old_locks_or_stop(plan):
    root = Path(plan['working_dir'])
    locks = root / 'deployment/locks'
    locks.mkdir(parents=True)
    old_stop = root / 'runs/old/STOP'
    old_stop.parent.mkdir()
    old_stop.write_text('legacy stop', encoding='utf-8')
    old = queue.queue_lock(locks / 'queue.lock')
    reward = queue.queue_lock(locks / 'reward_ablation_queue.lock')
    try:
        assert execute(plan, start_now=True) == 0
        assert old_stop.read_text(encoding='utf-8') == 'legacy stop'
    finally:
        old.close(); reward.close()


def test_shared_gpu_lock_prevents_dispatch(plan):
    locks = Path(plan['working_dir']) / 'deployment/locks'
    locks.mkdir(parents=True)
    held = queue.queue_lock(locks / 'GPU-test.lock')
    try:
        observations = 0
        def query():
            nonlocal observations
            observations += 1
            if observations == 2:
                (Path(plan['run_dir']) / 'STOP').write_text('stop waiting', encoding='utf-8')
            return [gpu()]
        assert execute(plan, query=query, start_now=True) == 0
        assert not Path(plan['jobs'][0]['output']).exists()
    finally:
        held.close()


@pytest.mark.parametrize('updates', [dict(processes_known=False), dict(processes=None), dict(processes=[{'pid': 1}]),
    dict(used_mib=257), dict(util_percent=3), dict(free_mib=65535), dict(free_mib=float('nan'))])
def test_idle_is_fail_closed(updates):
    assert not queue.is_idle(gpu(**updates))


def test_start_now_does_not_bypass_a800_uuid_or_idle_checks(plan):
    plan['allowed_gpu_uuids'] = ['GPU-allowed']
    observations = 0
    def query():
        nonlocal observations
        observations += 1
        if observations == 2:
            (Path(plan['run_dir']) / 'STOP').write_text('stop', encoding='utf-8')
        return [gpu(), gpu(uuid='GPU-allowed', name='NVIDIA A100'),
                gpu(uuid='GPU-busy', processes=[dict(pid=99)])]
    assert execute(plan, query=query, start_now=True) == 0
    assert not Path(plan['jobs'][0]['output']).exists()


@pytest.mark.parametrize('mutation', ['root', 'cache', 'order', 'overlap', 'mode'])
def test_plan_paths_order_and_mode_fail_closed(plan, mutation, tmp_path):
    if mutation == 'root':
        plan['state_dir'] = str(tmp_path / 'outside')
    elif mutation == 'cache':
        plan['env'] = dict(ALFWORLD_DATA=str(tmp_path / 'outside'))
    elif mutation == 'order':
        plan['jobs'].reverse()
    elif mutation == 'overlap':
        plan['jobs'][0]['output'] = plan['state_dir']
    else:
        plan['local_test'] = False
    with pytest.raises(ValueError):
        queue.check_plan(plan, local_test=True)


def test_strict_idle_window_gap_and_busy_snapshot_reset():
    gate = queue.IdleGate(600, 15)
    assert gate.observe([gpu()], 0) == []
    for now in range(15, 601, 15):
        assert gate.observe([gpu()], now) == []
    assert gate.observe([gpu()], 615)
    assert not gate.observe([gpu()], 700)  # stale query gap loses the earned window
    assert not gate.observe([], 715)
    assert not gate.observe([gpu()], 730)
    assert gate.since['GPU-test'] == 730


def test_gpu_query_failure_fails_once_without_retry(plan):
    calls = 0
    def query():
        nonlocal calls
        calls += 1
        raise OSError('nvidia-smi unavailable')
    assert execute(plan, query=query, start_now=True) == 1
    assert calls == 1 and state(plan)['status'] == 'failed'


def test_stop_intent_latches_even_when_barrier_is_removed(plan):
    plan['jobs'][0]['argv'][-2] = 'stop'
    clock = Clock()
    observed = False
    def sleep(seconds):
        nonlocal observed
        clock.sleep(seconds)
        path = Path(plan['state_dir']) / 'state.json'
        if path.exists() and queue.read(path)['status'] == 'stopping_after_job':
            observed = True
            barrier = Path(plan['run_dir']) / 'STOP'
            if barrier.exists():
                barrier.unlink()
    assert queue.run_queue(plan, local_test=True, idle_seconds=.01, poll_seconds=.02, start_now=True,
                           query=lambda: [gpu()], clock=clock, sleep=sleep) == 0
    assert observed and state(plan)['status'] == 'stopped'
    assert not Path(plan['jobs'][1]['output']).exists()


def test_inherited_unrecognized_cache_escape_fails_closed(plan, tmp_path, monkeypatch):
    monkeypatch.setenv('CUSTOM_MODEL_CACHE_DIR', str(tmp_path / 'outside'))
    assert execute(plan, start_now=True) == 1
    assert 'Path escapes' in state(plan)['error']
    assert not Path(plan['jobs'][0]['output']).exists()


def test_production_server_check_cannot_be_bypassed_by_local_path(plan):
    plan['local_test'] = False
    with pytest.raises(ValueError, match='Production server'):
        queue.check_plan(plan)


@pytest.mark.parametrize('status,expected', [('running', ''), ('loading', '加载 '), ('completed', '已完成 '), ('failed', '失败 ')])
def test_agentic_monitor_progress_and_statuses(tmp_path, status, expected):
    write_json(tmp_path / 'status.json', dict(status=status, stage='preflight', processed_episodes=3, target_episodes=6,
                                             error='secret-error'))
    args = ['python', '-m', 'w2s.agentic.mve_runner', '--stage', 'preflight', '--output', str(tmp_path)]
    assert remote_probe.agentic_task_label(args) == 'W2S agentic:preflight ' + expected + '3/6'
    assert remote_probe.agentic_task_label(['--stage=preflight', '--output=' + str(tmp_path)]) == 'W2S agentic:preflight ' + expected + '3/6'


@pytest.mark.parametrize('value', [[], {}, {'stage': 'preflight', 'processed_episodes': True, 'target_episodes': 6},
                                     {'stage': 'preflight', 'processed_episodes': 7, 'target_episodes': 6}])
def test_agentic_monitor_corrupt_status_never_discloses_contents(tmp_path, value):
    write_json(tmp_path / 'status.json', value)
    assert remote_probe.agentic_task_label(['--stage', 'preflight', '--output', str(tmp_path)]) == 'W2S agentic:preflight'


def test_agentic_monitor_task_and_queue_whitelist(tmp_path, monkeypatch):
    proc = tmp_path / 'proc/123'
    proc.mkdir(parents=True)
    output = tmp_path / 'out'
    write_json(output / 'status.json', dict(stage='seen_lock', status='running', processed_episodes=2, target_episodes=8))
    args = ['python', '-m', 'w2s.agentic.mve_runner', '--stage', 'seen_lock', '--output', str(output)]
    (proc / 'cmdline').write_bytes(('\0'.join(args) + '\0').encode())
    original = type(tmp_path)
    fake_proc = tmp_path / 'proc'
    monkeypatch.setattr(remote_probe.pathlib, 'Path', lambda value: fake_proc if value == '/proc' else original(value))
    assert remote_probe.task_label(123) == 'W2S agentic:seen_lock 2/8'
    path = tmp_path / 'plan.json'
    write_json(path, dict(state_dir=str(tmp_path / 'state')))
    write_json(tmp_path / 'state/state.json', dict(status='running', active_job='seen_lock', jobs=[
        dict(name='preflight', status='completed'), dict(name='seen_lock', status='running')]))
    args = ['python', '-m', 'scripts.agentic_mve_queue', '--plan', str(path)]
    (proc / 'cmdline').write_bytes(('\0'.join(args) + '\0').encode())
    expected = 'W2S Agentic队列（运行）：已完成 1/2；当前：seen_lock'
    assert remote_probe.agentic_queue_label(args) == expected
    assert remote_probe.queue_notes() == [expected]
    args[2] = 'other.agentic_mve_queue'
    (proc / 'cmdline').write_bytes(('\0'.join(args) + '\0').encode())
    assert remote_probe.queue_notes() == []
    (tmp_path / 'state/state.json').write_text('{', encoding='utf-8')
    assert remote_probe.agentic_queue_label(args) == ''


def test_r7_manifest_quota_underfill_triggers_trial_fallback(tmp_path):
    import random
    rng = random.Random(0)
    root = tmp_path / 'skewed'
    for split in ('train', 'valid_seen', 'valid_unseen'):
        for scene in range(16 if split == 'train' else 2):
            for task in data.TASK_TYPES:
                n_trials = rng.randrange(1, 10) if split == 'train' else 2
                for tr in range(n_trials):
                    p = root / 'json_2.1.1' / split / f'{task}-Apple-None-CounterTop-{201 + scene}' / f'trial_{tr}' / 'game.tw-pddl'
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(f'in/on\n{split} {scene} {task} {tr}', encoding='utf-8')
    m = data.build_manifest(root, tmp_path / 'manifest_out', train_smoke=12, train_dev=60, train_sealed=300)
    assert m['partitions']['train_smoke']['count'] == 12
    assert m['partitions']['train_dev']['count'] == 60
    assert m['partitions']['train_sealed']['count'] == 300


def test_r1_r5_r11_queue_deep_validation_and_production_guards(plan, tmp_path):
    with pytest.raises(ValueError, match='forbids unauthorized --start-now'):
        queue.run_queue(plan, local_test=False, idle_seconds=600, poll_seconds=15, start_now=True)
    # Per-lane queue_lock_name and monitor lane_tag
    plan['queue_lock_name'] = 'agentic_mve_queue_actor_only.lock'
    plan['lane_tag'] = 'actor_only'
    queue.check_plan(plan, local_test=True)
    p_path = tmp_path / 'lane_plan.json'
    write_json(p_path, dict(state_dir=str(tmp_path / 'lane_state'), lane_tag='actor_only'))
    write_json(tmp_path / 'lane_state/state.json', dict(status='running', active_job='preflight',
               jobs=[dict(name='preflight', status='running')]))
    assert remote_probe.agentic_queue_label(['--plan', str(p_path)]) == 'W2S Agentic队列[actor_only]（运行）：已完成 0/1；当前：preflight'
    # Deep validation rejects incomplete episodes when manifest declares arms
    out = tmp_path / 'stage_out'
    out.mkdir()
    m_dir = tmp_path / 'm'
    data.build_manifest(output_dir=m_dir, smoke=True)
    write_json(out / 'status.json', dict(status='completed', stage='preflight', processed_episodes=18, target_episodes=18,
               determinism_verified=True, leakage_audit_passed=True, ledger_conserved=True, gate_passed=True,
               mean_episode_seconds=0.1, peak_reserved_cuda_gib=1.0))
    write_json(out / 'manifest.json', dict(arms=['single_react', 'fixed_branch', 'llm_dynamic'],
               arms_complete=True, data_manifest=str(m_dir / 'alfworld_manifest.json'), partitions=['train_smoke']))
    write_json(out / 'summary.json', {})
    write_json(out / 'cost_rates.json', dict(executor={'prefill': 1, 'cached': 0.1, 'decode': 2},
               controller={'prefill': 1, 'cached': 0.1, 'decode': 2}, source='synthetic_analytical'))
    write_json(out / 'preflight_receipt.json', {})
    (out / 'episodes.jsonl').write_text('{"task_id":"x","arm":"single_react"}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='task x arm grid'):
        queue.validate_stage({'stage': 'preflight', 'output': str(out)}, local_test=True)
