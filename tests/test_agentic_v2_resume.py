import json
from pathlib import Path

import pytest

from test_agentic_v2_pipeline import frozen, gpu, queue_plan
from scripts import agentic_v2_queue as queue
from scripts.agentic_v2_resume import ManualDevGate, run_dev_resume
from w2s.agentic.mve_runner import main


@pytest.fixture
def passed_preflight(queue_plan):
    stage = Path(queue_plan['run_dir'])/'preflight_v2'
    assert main(['--stage', 'preflight_v2', '--data-manifest', queue_plan['data_manifest'],
                 '--output', str(stage/'shard_0'), '--smoke']) == 0
    manifest, subsets = queue.load_v2_tasks(queue_plan['data_manifest'])
    queue.merge_stage(stage, 'preflight_v2', manifest, subsets, 1)
    return queue_plan


def test_manual_dev_exempts_duration_only_and_confirm_waits_again():
    gate = ManualDevGate(600, 15, gpu_uuids=['GPU-a', 'GPU-b'])
    assert gate.observe([gpu('GPU-a')], 0) == []
    selected = gate.observe([gpu('GPU-a'), gpu('GPU-b'), gpu('GPU-c')], 10)
    assert [g['uuid'] for g in selected] == ['GPU-a', 'GPU-b']
    assert selected[1]['idle_seconds'] == 0
    gate.reset()
    assert gate.observe([gpu('GPU-a'), gpu('GPU-b')], 20) == []
    assert len(gate.observe([gpu('GPU-a'), gpu('GPU-b')], 621)) == 0  # stale observation cannot qualify


def test_resume_two_shards_exact_coverage_and_confirm_barrier(passed_preflight):
    assert run_dev_resume(passed_preflight, ['GPU-a', 'GPU-b'], local_test=True,
        idle_seconds=.15, poll_seconds=.01, query=lambda:[gpu('GPU-a'), gpu('GPU-b')]) == 0
    run = Path(passed_preflight['run_dir'])
    state = json.loads((run/'state/status.json').read_text(encoding='utf-8'))
    assert state['status'] == 'completed'
    assert [j['stage'] for j in state['jobs']] == ['dev_v2']*2 + ['confirm_v2']*2
    manifests = [json.loads((run/f'dev_v2/shard_{i}/manifest.json').read_text(encoding='utf-8')) for i in range(2)]
    left, right = [set(m['unit_ids']) for m in manifests]
    assert len(left) == len(right) == 84 and not left & right and len(left | right) == 168
    for stage in ('dev_v2', 'confirm_v2'):
        status = json.loads((run/stage/'status.json').read_text(encoding='utf-8'))
        assert status['gate_passed']
        receipt = json.loads((run/stage/'admission_0.json').read_text(encoding='utf-8'))
        assert (receipt['t0']['idle_seconds'] <= .15) if stage == 'dev_v2' else (receipt['t0']['idle_seconds'] > .15)


def test_resume_rejects_one_worker_if_another_uuid_is_locked(passed_preflight, monkeypatch):
    original = queue.queue_lock
    monkeypatch.setattr(queue, 'queue_lock', lambda path: None if path.name == 'GPU-b.lock' else original(path))
    assert run_dev_resume(passed_preflight, ['GPU-a', 'GPU-b'], local_test=True,
        idle_seconds=0, poll_seconds=.01, query=lambda:[gpu('GPU-a'), gpu('GPU-b')],
        popen=lambda *a, **kw:pytest.fail('One shard must never launch')) == 1
    state = json.loads((Path(passed_preflight['state_dir'])/'status.json').read_text(encoding='utf-8'))
    assert state['status'] == 'failed' and 'exactly two' in state['error']


def test_resume_rejects_failed_preflight_before_any_worker(passed_preflight):
    path = Path(passed_preflight['run_dir'])/'preflight_v2/status.json'
    status = json.loads(path.read_text(encoding='utf-8')); status['gate_passed'] = False
    path.write_text(json.dumps(status))
    with pytest.raises(ValueError, match='Previous V2 stage gate'):
        run_dev_resume(passed_preflight, ['GPU-a', 'GPU-b'], local_test=True,
            query=lambda:pytest.fail('Failed preflight must stop before admission'))


def test_resume_retains_stop_without_dispatch(passed_preflight):
    stop = Path(passed_preflight['run_dir'])/'STOP'
    stop.write_text('retained barrier')
    assert run_dev_resume(passed_preflight, ['GPU-a', 'GPU-b'], local_test=True,
        query=lambda:pytest.fail('STOP must prevent query')) == 0
    assert stop.read_text() == 'retained barrier'
