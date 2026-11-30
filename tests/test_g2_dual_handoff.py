import json
from pathlib import Path
import time

import pytest

from scripts import g2_dual_handoff
from scripts.g2_dual_handoff import run
from scripts.prepare_hard_math_queue import prepare
from w2s.gate_queue import atomic_json, digest, queue_lock


@pytest.fixture
def fixture(tmp_path):
    original = tmp_path / 'runs/original_audit'
    (original / 'queue').mkdir(parents=True)
    (original / 'queue/STOP').touch()
    (original / 'audit').mkdir()
    audit_status = original / 'audit/status.json'
    atomic_json(audit_status, dict(status='completed', formal_training_ready=False))
    audit_state = original / 'queue/state.json'
    atomic_json(audit_state, dict(status='stopped', jobs=[
        dict(kind='audit', status='completed', returncode=0, output=str(original / 'audit')),
        *[dict(kind=s+'_probe', status='pending', output=str(original / s)) for s in ('g1', 'g2')]]))
    old = tmp_path / 'runs/gpu1_handoff'
    (old / 'queue').mkdir(parents=True)
    (old / 'queue/STOP').touch()
    (old / 'g1').mkdir()
    g1_status = old / 'g1/status.json'
    atomic_json(g1_status, dict(status='running', gate_passed=False))
    old_state = old / 'queue/state.json'
    atomic_json(old_state, dict(status='stopping_after_job', jobs=[
        dict(kind='g1_probe', status='running', output=str(old / 'g1')),
        dict(kind='g2_probe', status='pending', output=str(old / 'g2'))]))
    report = tmp_path / 'g0.json'
    atomic_json(report, dict(status='passed', scope='linux_server_frozen_probes_only'))
    asset = tmp_path / 'asset'
    asset.write_text('fixture')
    child = tmp_path / 'child.py'
    child.write_text('''import json,os,pathlib,sys,time
p=pathlib.Path(sys.argv[1]); p.mkdir()
s=pathlib.Path(sys.argv[2])
def save(value):
 q=p/'status.json.tmp'; q.write_text(json.dumps(value)); q.replace(p/'status.json')
value=dict(status='waiting_for_g1',questions=0,generated_tokens=0,
 inherited=[k for k in os.environ if k.startswith('W2S_QUEUE_')],gpu=os.environ['CUDA_VISIBLE_DEVICES'])
save(value)
while json.loads(s.read_text())['status']!='stopped': time.sleep(.005)
if sys.argv[3]=='fail': raise SystemExit(7)
time.sleep(.02)
value.update(status='completed',questions=64,generated_tokens=64,gate_passed=False,
 gate_failures=['partial_shard_requires_merge']); save(value)
''', encoding='utf-8')
    jobs = [dict(name='shard'+str(i), kind='g2_probe', output='shard'+str(i),
                 argv=['{python}', str(child), '{output}', str(old_state), 'ok']) for i in range(2)]
    spec = dict(g0=dict(path=str(report)),
                assets=[dict(path=str(asset), sha256=digest(asset), role=r) for r in ('model', 'data')],
                jobs=jobs)
    path = prepare(spec, tmp_path, 'dual', local_test=True)
    plan = json.loads(path.read_text())
    plan.update(g1_state_file=str(old_state), audit_state_file=str(audit_state),
                audit_status_file=str(audit_status), gpu_uuids=['GPU-abcd-0000', 'GPU-abcd-1111'])

    def finish(gate=True):
        data = json.loads(old_state.read_text())
        data['status'] = 'stopped'
        data['jobs'][0].update(status='completed', returncode=0)
        atomic_json(g1_status, dict(status='completed', gate_passed=gate))
        atomic_json(old_state, data)

    def query():
        return [dict(uuid=u, name='A800', used_mib=0, free_mib=80000,
                     util_percent=0, processes_known=True, processes=[]) for u in plan['gpu_uuids']]

    def merger(paths, output):
        assert len(paths) == 2
        assert all(json.loads((p / 'status.json').read_text())['status'] == 'completed' for p in paths)
        output.mkdir()
        atomic_json(output / 'status.json', dict(status='completed', gate_passed=True, gate_failures=[]))

    return dict(plan=plan, old_state=old_state, g1_status=g1_status, audit_state=audit_state,
                audit_status=audit_status, finish=finish, query=query, merger=merger, root=tmp_path)


def state(fixture):
    return json.loads((Path(fixture['plan']['state_dir']) / 'state.json').read_text())


def test_real_workers_preload_then_parallel_and_clear_inherited(fixture, monkeypatch):
    plan = fixture['plan']
    monkeypatch.setenv('W2S_QUEUE_HELD_GPU_LOCK', 'forged')
    observed = []
    def query():
        first = Path(plan['jobs'][0]['output']) / 'status.json'
        if first.exists() and not observed:
            assert not Path(plan['jobs'][1]['output']).exists()
            assert json.loads(first.read_text())['generated_tokens'] == 0
            observed.append('preloaded_before_gate')
            fixture['finish']()
        return fixture['query']()
    assert run(plan, local_test=True, poll_seconds=.01, query=query, merger=fixture['merger']) == 0
    result = state(fixture)
    assert result['status'] == 'completed' and observed
    for i, job in enumerate(result['jobs']):
        payload = json.loads((Path(job['output']) / 'status.json').read_text())
        assert payload['inherited'] == [] and payload['gpu'] == plan['gpu_uuids'][i]
        assert 'preload_started_at' in job and 'generation_estimate' in job
    assert result['merge_status']['gate_passed'] is True
    assert result['generation_phase_seconds'] >= 0
    assert result['wall_seconds'] >= result['generation_phase_seconds']


def test_g1_finishes_during_gpu_query_does_not_falsely_block(fixture):
    plan = fixture['plan']
    finished = []
    def query():
        first = Path(plan['jobs'][0]['output']) / 'status.json'
        if first.exists() and not finished:
            fixture['finish']()
            deadline = time.monotonic() + 2
            while json.loads(first.read_text())['status'] != 'completed' and time.monotonic() < deadline:
                time.sleep(.005)
            assert json.loads(first.read_text())['generated_tokens'] > 0
            finished.append(True)
        return fixture['query']()
    assert run(plan, local_test=True, poll_seconds=.01, query=query, merger=fixture['merger']) == 0
    assert state(fixture)['status'] == 'completed' and finished


@pytest.mark.parametrize('gate', [False, None, 1, 'true'])
def test_g1_gate_blocks_all_generation(fixture, gate):
    fixture['finish'](gate)
    assert run(fixture['plan'], local_test=True, poll_seconds=.01,
               query=fixture['query'], merger=fixture['merger']) == 2
    assert state(fixture)['status'] == 'stopped_by_gate'
    assert not Path(fixture['plan']['jobs'][0]['output']).exists()


def test_g1_failure_cancels_only_our_warm_child(fixture):
    plan = fixture['plan']
    def query():
        first = Path(plan['jobs'][0]['output']) / 'status.json'
        if first.exists():
            source = json.loads(fixture['old_state'].read_text())
            source.update(status='stopped_by_gate')
            source['jobs'][0].update(status='blocked_by_gate', returncode=0)
            atomic_json(fixture['old_state'], source)
        return fixture['query']()
    assert run(plan, local_test=True, poll_seconds=.01, query=query, merger=fixture['merger']) == 2
    result = state(fixture)
    assert result['status'] == 'stopped_by_gate'
    assert result['jobs'][0]['status'] == 'cancelled'
    assert not Path(plan['jobs'][1]['output']).exists()
    assert json.loads(fixture['old_state'].read_text())['status'] == 'stopped_by_gate'


def test_busy_gpu_waits_before_preload_and_stop_cancels(fixture):
    calls = []
    plan = fixture['plan']
    def query():
        calls.append(1)
        gpus = fixture['query']()
        if len(calls) == 1:
            assert not Path(plan['jobs'][0]['output']).exists()
            gpus[0].update(used_mib=2000, util_percent=60)
        elif (Path(plan['jobs'][0]['output']) / 'status.json').exists():
            (Path(plan['state_dir']) / 'STOP').touch()
        return gpus
    assert run(plan, local_test=True, poll_seconds=.01, query=query, merger=fixture['merger']) == 0
    assert len(calls) >= 3 and state(fixture)['status'] == 'stopped'
    assert state(fixture)['jobs'][0]['status'] == 'cancelled'
    assert not Path(plan['jobs'][1]['output']).exists()


def test_idle_gpu_with_held_uuid_lock_waits_then_dispatches_once(fixture, monkeypatch):
    fixture['finish']()
    plan = fixture['plan']
    locks = fixture['root'] / 'deployment/locks'
    locks.mkdir(parents=True)
    held = [queue_lock(locks / (plan['gpu_uuids'][0] + '.lock'))]
    assert held[0] is not None
    polls, dispatched = [], []
    real_popen = g2_dual_handoff.subprocess.Popen
    def popen(argv, **kwargs):
        dispatched.append(argv[2])
        return real_popen(argv, **kwargs)
    monkeypatch.setattr(g2_dual_handoff.subprocess, 'Popen', popen)
    def query():
        polls.append(True)
        if len(polls) == 2:
            assert not Path(plan['jobs'][0]['output']).exists()
            assert plan['jobs'][0]['output'] not in dispatched
            held[0].close()
            held[0] = None
        return fixture['query']()
    try:
        assert run(plan, local_test=True, poll_seconds=.01, query=query, merger=fixture['merger']) == 0
    finally:
        if held[0] is not None:
            held[0].close()
    assert len(polls) >= 2
    assert dispatched.count(plan['jobs'][0]['output']) == 1
    assert dispatched.count(plan['jobs'][1]['output']) == 1
    assert state(fixture)['status'] == 'completed'


def test_audit_failure_blocks_preload(fixture):
    atomic_json(fixture['audit_status'], dict(status='failed'))
    assert run(fixture['plan'], local_test=True, query=fixture['query']) == 2
    assert not Path(fixture['plan']['jobs'][0]['output']).exists()


def test_original_g2_claim_refused(fixture):
    source = json.loads(fixture['old_state'].read_text())
    source['jobs'][1]['status'] = 'running'
    atomic_json(fixture['old_state'], source)
    with pytest.raises(ValueError, match='already claimed'):
        run(fixture['plan'], local_test=True, query=fixture['query'])


def test_requires_old_dispatcher_stop(fixture):
    fixture['old_state'].with_name('STOP').unlink()
    with pytest.raises(ValueError, match='requires STOP'):
        run(fixture['plan'], local_test=True, query=fixture['query'])


def test_existing_output_not_overwritten(fixture):
    output = Path(fixture['plan']['jobs'][0]['output'])
    output.mkdir()
    (output / 'keep').write_text('preserved')
    with pytest.raises(FileExistsError):
        run(fixture['plan'], local_test=True, query=fixture['query'])
    assert (output / 'keep').read_text() == 'preserved'


def test_supervisor_lock_exclusion(fixture):
    locks = fixture['root'] / 'deployment/locks'
    locks.mkdir(parents=True)
    handle = queue_lock(locks / 'dual_g2.lock')
    assert handle is not None
    try:
        with pytest.raises(RuntimeError, match='supervisor owns'):
            run(fixture['plan'], local_test=True, query=fixture['query'])
    finally:
        handle.close()


def test_merge_gate_false_blocks_after_shard_completion(fixture):
    fixture['finish']()
    def merger(paths, output):
        output.mkdir()
        atomic_json(output / 'status.json', dict(status='completed', gate_passed=False, gate_failures=['mixed_rate']))
    assert run(fixture['plan'], local_test=True, poll_seconds=.01, query=fixture['query'], merger=merger) == 2
    assert state(fixture)['status'] == 'stopped_by_gate'
    assert all(j['status'] == 'completed' for j in state(fixture)['jobs'])


def test_worker_exit_failure_never_retries_or_merges(fixture):
    fixture['finish']()
    fixture['plan']['jobs'][0]['argv'][-1] = 'fail'
    assert run(fixture['plan'], local_test=True, poll_seconds=.01,
               query=fixture['query'], merger=fixture['merger']) == 2
    assert state(fixture)['jobs'][0]['returncode'] == 7
    assert not (Path(fixture['plan']['run_dir']) / 'merged').exists()
