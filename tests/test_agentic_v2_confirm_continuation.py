import json
import os
from pathlib import Path
import subprocess

import pytest

from test_agentic_v2_pipeline import frozen, gpu, queue_plan
from test_agentic_v2_resume import passed_preflight
from scripts import agentic_v2_queue as queue
from scripts.agentic_v2_resume import run_dev_resume
from scripts.agentic_v2_confirm_continuation import run_confirm_continuation


@pytest.fixture
def continuation(passed_preflight):
    source_plan = dict(passed_preflight, auto_confirm=False)
    assert run_dev_resume(source_plan, ['GPU-a', 'GPU-b'], local_test=True,
        idle_seconds=0, poll_seconds=.01, query=lambda:[gpu('GPU-a'), gpu('GPU-b')]) == 0
    source = Path(source_plan['run_dir'])
    (source/'plan.json').write_text(json.dumps(source_plan), encoding='utf-8')
    status_path = Path(source_plan['state_dir'])/'status.json'
    status = json.loads(status_path.read_text()); status['status'] = 'stopped'
    status_path.write_text(json.dumps(status))
    run = source.parent/'confirm_continuation'; run.mkdir()
    if os.name == 'nt':
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(run/'dev_v2'), str(source/'dev_v2')],
                       check=True, capture_output=True)
    else:
        (run/'dev_v2').symlink_to(source/'dev_v2', target_is_directory=True)
    plan = dict(source_plan, run_dir=str(run), state_dir=str(run/'state'), auto_confirm=True,
        iteration_no_idle_wait=True, stop_paths=[str(source/'STOP'), str(status_path.parent/'STOP')],
        continuation=dict(source_run=str(source), source_identity=dict(pid=123, start_ticks='1', cmdline_sha256='a'*64)))
    return plan, source


def test_only_confirm_immediate_after_audited_dev_handoff(continuation):
    plan, source = continuation
    assert run_confirm_continuation(plan, local_test=True, identity=lambda pid:None,
        idle_seconds=600, clock=lambda:0, poll_seconds=.01,
        query=lambda:[gpu('GPU-a'), gpu('GPU-b')]) == 0
    run = Path(plan['run_dir'])
    state = json.loads((run/'state/status.json').read_text())
    assert state['status'] == 'completed' and state['iteration_no_idle_wait'] is True
    assert [job['stage'] for job in state['jobs']] == ['confirm_v2']*2
    assert not (run/'preflight_v2').exists() and not (source/'confirm_v2').exists()
    admission = json.loads((run/'confirm_v2/admission_0.json').read_text())
    assert admission['iteration_no_idle_wait'] is True and admission['t0']['idle_seconds'] == 0
    assert json.loads((run/'confirm_v2/status.json').read_text())['processed_episodes'] == 900


@pytest.mark.parametrize('problem', ['failed', 'disappeared', 'identity', 'tampered_dev'])
def test_bad_source_never_dispatches(continuation, problem):
    plan, source = continuation
    identity = lambda pid:None
    status_path = source/'state/status.json'
    status = json.loads(status_path.read_text())
    if problem in ('failed', 'disappeared'):
        status['status'] = 'failed' if problem == 'failed' else 'running'
        status_path.write_text(json.dumps(status))
    elif problem == 'identity':
        identity = lambda pid:dict(plan['continuation']['source_identity'], start_ticks='2')
    else:
        ledger = source/'dev_v2/shard_0/episodes.jsonl'
        rows = [json.loads(line) for line in ledger.read_text().splitlines()]
        rows[0]['cost']['executor_prefill'] += 1
        ledger.write_text(''.join(json.dumps(row)+chr(10) for row in rows))
    assert run_confirm_continuation(plan, local_test=True, identity=identity,
        query=lambda:pytest.fail('Invalid source must never reach GPU admission')) == 1
    assert not (Path(plan['run_dir'])/'confirm_v2').exists()


def test_source_stop_during_handoff_is_retained(continuation):
    plan, source = continuation
    (source/'STOP').write_text('user stop')
    assert run_confirm_continuation(plan, local_test=True,
        identity=lambda pid:pytest.fail('STOP must precede polling')) == 0
    assert (source/'STOP').read_text() == 'user stop'
    assert not Path(plan['state_dir']).exists()


def test_cannot_drop_source_stop_barrier(continuation):
    plan, _ = continuation
    plan['stop_paths'] = []
    with pytest.raises(ValueError, match='retain every source STOP'):
        run_confirm_continuation(plan, local_test=True)


def test_waits_for_source_and_inherited_lock_then_preserves_queue_stop(continuation, monkeypatch):
    plan, _ = continuation
    observed = []; sleeps = []; acquisitions = []
    def identity(pid):
        observed.append(pid)
        return plan['continuation']['source_identity'] if len(observed) == 1 else None
    original_lock = queue.queue_lock
    def lock(path):
        acquisitions.append(str(path))
        return None if len(acquisitions) == 1 else original_lock(path)
    def run(*args, **kwargs):
        assert len(sleeps) == 2 and len(acquisitions) == 2
        state = Path(plan['state_dir']); state.mkdir()
        (state/'status.json').write_text(json.dumps(dict(status='stopped')))
        return 0
    monkeypatch.setattr(queue, 'queue_lock', lock)
    monkeypatch.setattr(queue, 'run_queue', run)
    assert run_confirm_continuation(plan, local_test=True, identity=identity,
        sleep=lambda seconds:sleeps.append(seconds), poll_seconds=.01) == 0
    state = json.loads((Path(plan['run_dir'])/'handoff/status.json').read_text())
    assert state['status'] == 'stopped'


def test_source_stop_while_still_waiting_exits(continuation):
    plan, source = continuation
    assert run_confirm_continuation(plan, local_test=True,
        identity=lambda pid:plan['continuation']['source_identity'],
        sleep=lambda seconds:(source/'STOP').write_text('stop during handoff')) == 0
    assert not Path(plan['state_dir']).exists()


def test_queue_admission_exception_is_failed_without_retry(continuation, monkeypatch):
    plan, _ = continuation
    calls = []
    def failed(*args, **kwargs):
        calls.append(1)
        raise RuntimeError('queue owner race')
    monkeypatch.setattr(queue, 'run_queue', failed)
    assert run_confirm_continuation(plan, local_test=True, identity=lambda pid:None) == 1
    state = json.loads((Path(plan['run_dir'])/'handoff/status.json').read_text())
    assert calls == [1] and state['status'] == 'failed' and 'queue owner race' in state['error']
