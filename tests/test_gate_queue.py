import datetime as dt
import json
import os
from pathlib import Path
import sys
import time

import pytest

from scripts.prepare_hard_math_queue import prepare
from scripts.start_hard_math_queue import start
from w2s import gate_queue as queue


def gpu(uuid='GPU-a', index=0, **changes):
    result = dict(index=index, uuid=uuid, name='NVIDIA A800-SXM4-80GB', used_mib=0,
                  free_mib=81000, util_percent=0, processes=[], processes_known=True)
    result.update(changes)
    return result


@pytest.fixture
def factory(tmp_path):
    child = tmp_path / 'child.py'
    child.write_text('''import json,os,pathlib,sys,time
p=pathlib.Path(sys.argv[1]); payload=json.loads(sys.argv[2])
if payload.pop("exit_code",0): sys.exit(7)
p.mkdir(parents=True,exist_ok=False)
time.sleep(0.02)
payload["lock_uuid"]=os.environ.get("W2S_QUEUE_HELD_GPU_LOCK")
payload["cuda"]=os.environ.get("CUDA_VISIBLE_DEVICES")
payload["cache"]=os.environ.get("HF_HOME")
payload["cwd"]=os.getcwd()
payload["pythonpath"]=os.environ.get("PYTHONPATH")
if os.name=="posix":
    fd=int(os.environ["W2S_QUEUE_HELD_GPU_LOCK_FD"])
    payload["same_inode"]=os.fstat(fd).st_ino==os.stat(os.environ["W2S_QUEUE_HELD_GPU_LOCK_PATH"]).st_ino
p.joinpath("status.json").write_text(json.dumps(payload))
if "rollout_tokens" in payload:
    p.joinpath("metrics.csv").write_text("rollout_tokens,eval_tokens,total_generated_tokens,accuracy,weak_forward_tokens,peak_cuda_gb\\n10,2,12,0.5,3,0\\n")
    p.joinpath("train.jsonl").write_text(json.dumps(dict(completion_lengths=[6,8],train_starts=[0,4],rollout_tokens=10,loss=0.1,grad_norm=0.2,selected=[4]))+"\\n")
''', encoding='utf-8')
    report = tmp_path / 'g0.json'
    report.write_text('{"status":"passed"}')
    asset = tmp_path / 'asset.bin'
    asset.write_bytes(b'fixture-model-and-data')

    def build(kinds, *, allow=True, estimates=False, payloads=None):
        jobs = []
        for i, kind in enumerate(kinds):
            payload = {'status': 'completed', 'gate_passed': True, 'formal_training_ready': True}
            if kind == 'train':
                payload.update(rollout_tokens=10, updates=1)
            if payloads:
                payload.update(payloads[i])
            job = dict(name=f'job{i}', kind=kind, output=f'job{i}',
                       argv=['{python}', str(child), '{output}', json.dumps(payload)])
            if kind == 'train':
                job.update(tokens=10, method='weak', require_update=True)
            if estimates:
                job['estimate'] = dict(work_units=100, units_per_second_low=1, units_per_second_high=2,
                                       overhead_seconds_low=10, overhead_seconds_high=20, basis='fixture benchmark')
            jobs.append(job)
        spec = dict(g0={'path': str(report)}, assets=[dict(path=str(asset), sha256=queue.digest(asset), role=r)
                                                    for r in ('model', 'data')], jobs=jobs,
                    allow_frozen_probes_after_failed_audit=allow)
        path = prepare(spec, tmp_path, 'run', local_test=True)
        return json.loads(path.read_text(encoding='utf-8')), spec
    return build


def execute(plan, query=None, start_now=False, on_sleep=None):
    clock = [0.]

    def sleep(seconds):
        clock[0] += seconds
        if on_sleep:
            on_sleep(clock[0])
        time.sleep(.003)

    result = queue.run_queue(plan, local_test=True, query=query or (lambda: [gpu()]),
                             clock=lambda: clock[0], sleep=sleep, start_now=start_now)
    state = json.loads((Path(plan['state_dir']) / 'state.json').read_text(encoding='utf-8'))
    events = [json.loads(line) for line in (Path(plan['state_dir']) / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
    return result, state, events, clock[0]


def test_strict_600_seconds_and_reset():
    gate = queue.IdleGate(600, 15)
    for now in range(0, 601, 15):
        assert gate.observe([gpu()], now) == []
    assert gate.observe([gpu()], 615)
    gate.reset()
    assert not gate.observe([gpu()], 616)


@pytest.mark.parametrize('bad', [False, None, 1, 'true'])
def test_probe_gate_stops_following_stage(factory, bad):
    plan, _ = factory(['g1_probe', 'g2_probe'], payloads=[{'gate_passed': bad}, {}])
    result, state, _, elapsed = execute(plan)
    assert result == 2 and state['status'] == 'stopped_by_gate'
    assert state['jobs'][1]['status'] == 'pending'
    assert not Path(plan['jobs'][1]['output']).exists()
    assert elapsed > 600


def test_probe_missing_gate_is_not_pass(factory):
    plan, _ = factory(['g1_probe'])
    argv = plan['jobs'][0]['argv']
    payload = json.loads(argv[-1])
    del payload['gate_passed']
    argv[-1] = json.dumps(payload)
    assert execute(plan)[0] == 2


@pytest.mark.parametrize('allow', [False, True])
def test_failed_audit_allows_only_configured_frozen_probes(factory, allow):
    plan, _ = factory(['audit', 'g1_probe', 'g2_probe', 'train'], allow=allow,
                      payloads=[{'formal_training_ready': False}, {}, {}, {}])
    result, state, events, elapsed = execute(plan)
    assert result == 2 and state['status'] == 'stopped_by_gate'
    assert state['formal_training_ready'] is False
    launched = [event for event in events if event['event'] == 'job_started']
    assert len(launched) == (3 if allow else 1)
    assert not Path(plan['jobs'][-1]['output']).exists()
    if allow:
        assert elapsed > 1800  # every task earns a new full idle window


def test_passed_audit_real_child_train_and_optional_postprocess(factory):
    plan, _ = factory(['audit', 'g1_probe', 'g2_probe', 'train'], estimates=True)
    result, state, events, _ = execute(plan)
    assert result == 0 and state['status'] == 'completed'
    assert state['postprocess'] == 'skipped'
    assert state['jobs'][-1]['validation']['updates'] == 1
    for job in state['jobs']:
        status = json.loads((Path(job['output']) / 'status.json').read_text(encoding='utf-8'))
        assert status['lock_uuid'] == status['cuda'] == 'GPU-a'
        if os.name == 'posix':
            assert status['same_inode'] is True
        assert Path(status['cache']).is_relative_to(Path(plan['working_dir']))
        assert job['timing']['timezone'] == 'Asia/Shanghai'
        assert len(job['timing']['expected_finish_beijing']) == 2
    assert sum(e['event'] == 'launch_checked' for e in events) == 4


@pytest.mark.parametrize('payload', [{'exit_code': 7}, {'status': 'failed'}])
def test_child_failure_is_not_retried(factory, payload):
    plan, _ = factory(['g1_probe', 'g2_probe'], payloads=[payload, {}])
    with pytest.raises((ValueError, RuntimeError)):
        execute(plan)
    state = json.loads((Path(plan['state_dir']) / 'state.json').read_text(encoding='utf-8'))
    assert state['status'] == 'failed'
    assert state['jobs'][1]['status'] == 'pending'


def test_first_available_gpu_and_final_recheck(factory):
    plan, _ = factory(['g1_probe'])
    calls = [0]

    def query():
        calls[0] += 1
        # First claim loses eligibility on final check; a later attempt succeeds on GPU b.
        if calls[0] == 43:
            return [gpu(processes=[{'pid': 123}]), gpu('GPU-b', 1)]
        return [gpu(), gpu('GPU-b', 1)]

    _, state, events, _ = execute(plan, query=query)
    assert state['jobs'][0]['gpu_uuid'] == 'GPU-b'
    assert len([e for e in events if e['event'] == 'job_started']) == 1


def test_gpu_lock_exclusion_and_release(tmp_path):
    first = queue.queue_lock(tmp_path / 'GPU-a.lock')
    assert first is not None
    try:
        assert queue.queue_lock(tmp_path / 'GPU-a.lock') is None
    finally:
        first.close()
    second = queue.queue_lock(tmp_path / 'GPU-a.lock')
    assert second is not None
    second.close()


def test_busy_locked_gpu_skipped(factory):
    plan, _ = factory(['g1_probe'])
    locks = Path(plan['working_dir']) / 'deployment/locks'
    locks.mkdir(parents=True)
    handle = queue.queue_lock(locks / 'GPU-a.lock')
    try:
        _, state, _, _ = execute(plan, query=lambda: [gpu(), gpu('GPU-b', 1)])
        assert state['jobs'][0]['gpu_uuid'] == 'GPU-b'
    finally:
        handle.close()


def test_existing_output_and_state_refused(factory):
    plan, _ = factory(['g1_probe'])
    output = Path(plan['jobs'][0]['output'])
    output.mkdir()
    sentinel = output / 'keep.txt'
    sentinel.write_text('unchanged')
    with pytest.raises(FileExistsError):
        execute(plan)
    assert sentinel.read_text() == 'unchanged'


def test_existing_run_refused_and_g0_hash_rechecked(factory):
    plan, spec = factory(['g1_probe'])
    with pytest.raises(FileExistsError):
        prepare(spec, plan['working_dir'], 'run', local_test=True)
    Path(plan['g0']['path']).write_text('{"status":"failed"}')
    with pytest.raises(ValueError, match='G0'):
        execute(plan)


def test_bad_asset_hash_does_not_create_run(factory):
    plan, spec = factory(['g1_probe'])
    spec['assets'][0]['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='hash mismatch'):
        prepare(spec, plan['working_dir'], 'bad', local_test=True)
    assert not (Path(plan['working_dir']) / 'runs/bad').exists()


def test_path_escape_env_override_and_production_mode_blocked(factory):
    plan, _ = factory(['g1_probe'])
    with pytest.raises(ValueError, match='mode mismatch'):
        queue.check_plan(plan)
    plan['jobs'][0]['output'] = str(Path(plan['working_dir']) / 'outside')
    with pytest.raises(ValueError, match='escapes'):
        queue.check_plan(plan, local_test=True)
    with pytest.raises(ValueError, match='environment'):
        queue.runtime_env(plan['working_dir'], {'TMPDIR': '/elsewhere'})


def test_state_directory_not_overwritten(factory):
    plan, _ = factory(['g1_probe'])
    state = Path(plan['state_dir'])
    state.mkdir()
    (state / 'keep').write_text('preserve')
    with pytest.raises(FileExistsError):
        execute(plan)
    assert (state / 'keep').read_text() == 'preserve'
    handle = queue.queue_lock(Path(plan['working_dir']) / 'deployment/locks/queue.lock')
    assert handle is not None
    handle.close()


def test_manual_first_job_never_ignores_busy_gpu(factory):
    plan, _ = factory(['g1_probe', 'g2_probe'])
    polls = [0]

    def query():
        polls[0] += 1
        return [gpu(processes=[{'pid': 1}])] if polls[0] <= 3 else [gpu()]

    _, state, _, elapsed = execute(plan, query=query, start_now=True)
    assert state['manual_immediate_first_job'] is True and elapsed > 645


def test_stop_does_not_launch_next_child(factory):
    plan, _ = factory(['g1_probe', 'g2_probe'])

    def on_sleep(_):
        state = Path(plan['state_dir']) / 'state.json'
        if state.exists() and json.loads(state.read_text(encoding='utf-8'))['status'] == 'running':
            (state.parent / 'STOP').touch()

    _, state, _, _ = execute(plan, on_sleep=on_sleep)
    assert state['status'] == 'stopped'
    assert state['jobs'][0]['status'] == 'completed'
    assert not Path(plan['jobs'][1]['output']).exists()


def test_timing_reference_and_unknown():
    instant = dt.datetime(2026, 11, 25, 12, tzinfo=dt.timezone.utc)
    assert queue.timing({}, instant)['estimate_note'] == '待首批样本估算'
    result = queue.timing({'estimate': dict(work_units=100, units_per_second_low=1,
                          units_per_second_high=2, overhead_seconds_low=10,
                          overhead_seconds_high=20, basis='measured')}, instant)
    assert result['estimated_runtime_seconds'] == [60, 120]
    assert result['expected_finish_beijing'][0] == '2026-11-25T20:01:00+08:00'
    with pytest.raises(ValueError):
        queue.timing({'estimate': dict(work_units=100, units_per_second_low=0, units_per_second_high=2)})


def test_production_idle_floor(factory):
    plan, _ = factory(['g1_probe'])
    with pytest.raises(ValueError, match='>=600'):
        queue.run_queue(plan, local_test=True, idle_seconds=599)


def test_launcher_owns_receipt_runner_owns_state(factory, monkeypatch):
    plan, _ = factory(['g1_probe'])
    manifest = Path(plan['run_dir']) / 'plan.json'
    launches = []

    class Process:
        pid = 1234

    def spawn(argv, **kwargs):
        launches.append((argv, kwargs))
        return Process()

    monkeypatch.setattr('scripts.start_hard_math_queue.subprocess.Popen', spawn)
    record = start(manifest, local_test=True)
    assert record['submitted_pid'] == 1234
    assert not Path(plan['state_dir']).exists()
    assert '--start-now' not in launches[0][0]
    assert launches[0][1]['env']['TMPDIR'].startswith(plan['working_dir'])
    with pytest.raises(FileExistsError):
        start(manifest, local_test=True)
    assert len(launches) == 1


def test_g0_failed_rejects_before_run_creation(factory):
    plan, spec = factory(['g1_probe'])
    Path(spec['g0']['path']).write_text('{"status":"failed"}')
    with pytest.raises(ValueError, match='G0 CPU acceptance'):
        prepare(spec, plan['working_dir'], 'other', local_test=True)
    assert not (Path(plan['working_dir']) / 'runs/other').exists()


def test_postprocess_runs_only_after_pass(factory):
    plan, _ = factory(['g1_probe'])
    result = Path(plan['run_dir']) / 'post.txt'
    plan['postprocess'] = [sys.executable, '-c',
                           'from pathlib import Path; Path(__import__("sys").argv[1]).write_text("done")', str(result)]
    _, state, _, _ = execute(plan)
    assert state['postprocess'] == 'completed'
    assert result.read_text() == 'done'


def test_query_error_and_gap_reset_timer(factory):
    plan, _ = factory(['g1_probe'])
    calls = [0]

    def query():
        calls[0] += 1
        if calls[0] == 20:
            raise RuntimeError('temporary query failure')
        return [gpu()]

    _, _, events, elapsed = execute(plan, query=query)
    assert elapsed >= 915
    assert any(e['event'] == 'gpu_query_failed' for e in events)


def test_existing_queue_lock_blocks_all_dispatch(factory):
    plan, _ = factory(['g1_probe'])
    locks = Path(plan['working_dir']) / 'deployment/locks'
    locks.mkdir(parents=True)
    handle = queue.queue_lock(locks / 'queue.lock')
    try:
        with pytest.raises(RuntimeError, match='owns queue.lock'):
            execute(plan)
        assert not Path(plan['state_dir']).exists()
    finally:
        handle.close()


def test_plan_rejects_backward_stages_and_overlapping_outputs(factory):
    plan, _ = factory(['g1_probe', 'g2_probe'])
    plan['jobs'].reverse()
    with pytest.raises(ValueError, match='Stage order'):
        queue.check_plan(plan, local_test=True)
    plan['jobs'].reverse()
    plan['jobs'][1]['output'] = str(Path(plan['jobs'][0]['output']) / 'nested')
    with pytest.raises(ValueError, match='overlap'):
        queue.check_plan(plan, local_test=True)


@pytest.mark.parametrize('argv', [
    ['--output', '/safe', '--output=/escape'],
    ['--output=/safe', '--output', '/escape'],
    ['--output', '/safe', '--out=/escape'],
    ['--outp', '/escape'], ['--output'], ['--output='],
])
def test_output_option_ambiguity_rejected(argv):
    with pytest.raises(ValueError):
        queue.unique_option(argv, '--output')


@pytest.mark.parametrize('argv', [['--output', '/safe'], ['--output=/safe']])
def test_full_output_option_spellings(argv):
    assert queue.unique_option(argv, '--output') == '/safe'


@pytest.mark.parametrize('value', [None, 1, 'true'])
def test_audit_readiness_requires_literal_true(factory, value):
    plan, _ = factory(['audit', 'train'], payloads=[{'formal_training_ready': value}, {}])
    if value is None:
        payload = json.loads(plan['jobs'][0]['argv'][-1])
        del payload['formal_training_ready']
        plan['jobs'][0]['argv'][-1] = json.dumps(payload)
    _, state, _, _ = execute(plan)
    assert state['formal_training_ready'] is False
    assert not Path(plan['jobs'][1]['output']).exists()


def test_release_code_dir_bound_for_real_child_and_launcher(factory, monkeypatch):
    plan, spec = factory(['g1_probe'])
    root = Path(plan['working_dir'])
    release = root / 'releases' / 'v2'
    (release / 'w2s').mkdir(parents=True)
    source = release / 'w2s' / 'gate_queue.py'
    source.write_text('# immutable test source')
    spec['code_dir'] = str(release)
    manifest = prepare(spec, root, 'release_run', local_test=True)
    plan = json.loads(manifest.read_text(encoding='utf-8'))
    assert any(a['path'] == str(source) and a['sha256'] == queue.digest(source) for a in plan['assets'])
    launches = []
    monkeypatch.setattr('scripts.start_hard_math_queue.subprocess.Popen',
                        lambda argv, **kwargs: launches.append(kwargs) or type('Process', (), {'pid': 12})())
    start(manifest, local_test=True)
    assert Path(launches[0]['cwd']) == release
    assert launches[0]['env']['PYTHONPATH'] == str(release)
    monkeypatch.undo()
    _, state, _, _ = execute(plan)
    child = json.loads((Path(state['jobs'][0]['output']) / 'status.json').read_text())
    assert Path(child['cwd']) == release
    assert child['pythonpath'] == str(release)
    assert Path(child['cache']).is_relative_to(root)
    assert (root / 'deployment/locks/queue.lock').is_file()


def test_code_dir_escape_missing_and_hash_change_refused(factory):
    plan, spec = factory(['g1_probe'])
    root = Path(plan['working_dir'])
    spec['code_dir'] = str(root.parent)
    with pytest.raises(ValueError, match='escapes'):
        prepare(spec, root, 'escape', local_test=True)
    spec['code_dir'] = str(root / 'releases/missing')
    with pytest.raises(ValueError, match='Code directory'):
        prepare(spec, root, 'missing', local_test=True)
    release = root / 'releases/v1'
    (release / 'w2s').mkdir(parents=True)
    source = release / 'w2s/gate_queue.py'
    source.write_text('original')
    spec['code_dir'] = str(release)
    manifest = prepare(spec, root, 'changed', local_test=True)
    plan = json.loads(manifest.read_text(encoding='utf-8'))
    source.write_text('changed')
    with pytest.raises(ValueError, match='Asset hash mismatch'):
        queue.check_plan(plan, local_test=True)


def test_frozen_only_g0_cannot_be_reused_for_training(factory):
    plan, spec = factory(['audit', 'train'])
    report = Path(spec['g0']['path'])
    report.write_text(json.dumps(dict(status='passed', scope='linux_server_frozen_probes_only')))
    with pytest.raises(ValueError, match='frozen probes only'):
        prepare(spec, plan['working_dir'], 'no_training', local_test=True)
    assert not (Path(plan['working_dir']) / 'runs/no_training').exists()
