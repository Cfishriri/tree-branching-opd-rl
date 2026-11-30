import json
import os
import sys
import time

import pytest

from w2s.gpu_queue import IdleGate, is_idle, lock_file, validate_job


def gpu(**updates):
    result = dict(index=0, uuid='GPU-a', used_mib=0, free_mib=81000,
                  util_percent=0, processes=[], processes_known=True)
    result.update(updates)
    return result


def test_strict_ten_minute_boundary():
    gate = IdleGate()
    for seconds in range(0, 601, 15):
        assert not gate.observe([gpu()], seconds)
    assert gate.observe([gpu()], 615)[0]['idle_seconds'] == 615


@pytest.mark.parametrize('update', [
    {'processes': [{'pid': 123}]}, {'used_mib': 257}, {'util_percent': 3},
    {'util_percent': None}, {'processes_known': False}, {'free_mib': 24000},
    {'util_percent': float('nan')},
])
def test_brief_activity_or_unknown_resets_timer(update):
    gate = IdleGate()
    for t in range(0, 601, 15):
        gate.observe([gpu()], t)
    assert not gate.observe([gpu(**update)], 610)
    assert not gate.observe([gpu()], 615)
    assert gate.since['GPU-a'] == 615


def test_long_gap_query_failure_and_gpu_replacement_reset():
    gate = IdleGate()
    for t in range(0, 601, 15):
        gate.observe([gpu()], t)
    assert not gate.observe([gpu()], 650)
    gate.reset()
    assert not gate.observe([gpu()], 665)
    assert not gate.observe([gpu(uuid='GPU-b')], 680)
    assert gate.since == {'GPU-b': 680}


def test_final_recheck_can_revoke_eligibility():
    gate = IdleGate()
    for t in range(0, 601, 15):
        gate.observe([gpu()], t)
    assert gate.observe([gpu()], 615)
    assert not gate.observe([gpu(processes=[{'pid': 1}])], 616)
    assert gate.since == {}


def test_gpus_keep_independent_idle_windows():
    gate = IdleGate()
    for t in range(0, 616, 15):
        ready = gate.observe([gpu(), gpu(index=1, uuid='GPU-b', util_percent=99)], t)
    assert [g['uuid'] for g in ready] == ['GPU-a']


@pytest.mark.skipif(os.name != 'posix', reason='Linux advisory locks')
def test_duplicate_queue_lock_is_rejected(tmp_path):
    first = lock_file(tmp_path / 'queue.lock')
    try:
        assert first is not None
        assert lock_file(tmp_path / 'queue.lock') is None
    finally:
        first.close()
    again = lock_file(tmp_path / 'queue.lock')
    assert again is not None
    again.close()


def write_job(tmp_path, updates=1):
    (tmp_path / 'status.json').write_text(json.dumps({'status': 'completed', 'rollout_tokens': 10, 'updates': updates}))
    (tmp_path / 'metrics.csv').write_text('rollout_tokens,eval_tokens,total_generated_tokens,accuracy,weak_forward_tokens,peak_cuda_gb\n10,2,12,0.5,3,9\n')
    entry = dict(completion_lengths=[6,8], train_starts=[0,4], rollout_tokens=10,
                 loss=0.1, grad_norm=0.2, selected=[4])
    (tmp_path / 'train.jsonl').write_text(json.dumps(entry) + '\n')
    return dict(output=str(tmp_path), tokens=10, require_update=True, method='weak')


def test_preflight_requires_real_update(tmp_path):
    job = write_job(tmp_path, updates=0)
    with pytest.raises(ValueError, match='optimizer update'):
        validate_job(job)


def test_validation_checks_exact_budget_and_branches(tmp_path):
    job = write_job(tmp_path)
    assert validate_job(job)['updates'] == 1
    (tmp_path / 'train.jsonl').write_text(json.dumps(dict(completion_lengths=[6,8], train_starts=[0,0],
        rollout_tokens=10, loss=0.1, grad_norm=0.2, selected=[4])) + '\n')
    with pytest.raises(ValueError, match='accounting'):
        validate_job(job)


@pytest.mark.skipif(os.name != 'posix', reason='Real Linux subprocess and flock integration')
@pytest.mark.parametrize('fail', [False, True])
@pytest.mark.parametrize('start_now', [False, True])
def test_dispatch_waits_then_runs_or_stops_on_failure(tmp_path, monkeypatch, fail, start_now):
    import w2s.gpu_queue as queue
    clock = [0.0]
    real_sleep, real_popen = time.sleep, queue.subprocess.Popen
    launches = []

    def sleep(seconds):
        clock[0] += seconds
        real_sleep(0.005)

    def spawn(*args, **kwargs):
        launches.append(clock[0])
        assert clock[0] >= 45 if start_now else clock[0] > 600
        return real_popen(*args, **kwargs)

    output = tmp_path / 'job'
    child = tmp_path / 'child.py'
    child.write_text(
        'import json,pathlib,sys\n'
        f'if {fail!r}: sys.exit(7)\n'
        'p=pathlib.Path(sys.argv[1]);p.mkdir()\n'
        'p.joinpath("status.json").write_text(json.dumps(dict(status="completed",rollout_tokens=10,updates=1)))\n'
        'p.joinpath("metrics.csv").write_text("rollout_tokens,eval_tokens,total_generated_tokens,accuracy,weak_forward_tokens,peak_cuda_gb\\n10,2,12,0.5,3,0\\n")\n'
        'p.joinpath("train.jsonl").write_text(json.dumps(dict(completion_lengths=[6,8],train_starts=[0,4],rollout_tokens=10,loss=0.1,grad_norm=0.2,selected=[4]))+"\\n")\n'
    )
    job = dict(name='test', method='weak', tokens=10, require_update=True, output=str(output),
               argv=[sys.executable, str(child), str(output)])
    manifest = tmp_path / 'plan.json'
    manifest.write_text(json.dumps(dict(working_dir=str(tmp_path), jobs=[job],
                                        postprocess=[sys.executable, '-c', 'pass'])))
    # Manual start must still wait while another GPU process exists.
    monkeypatch.setattr(queue, 'query_gpus', lambda: [gpu(processes=[{'pid': 123}])]
                        if start_now and clock[0] < 45 else [gpu()])
    monkeypatch.setattr(queue.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(queue.time, 'sleep', sleep)
    monkeypatch.setattr(queue.subprocess, 'Popen', spawn)
    monkeypatch.setattr(queue.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(sys, 'argv', ['gpu_queue', '--manifest', str(manifest), '--state-dir', str(tmp_path / 'state')]
                        + (['--start-now'] if start_now else []))
    if fail:
        with pytest.raises(RuntimeError, match='code 7'):
            queue.main()
    else:
        assert queue.main() == 0
    result = json.loads((tmp_path / 'state/state.json').read_text())
    assert result['status'] == ('failed' if fail else 'completed')
    assert result['jobs'][0]['status'] == ('failed' if fail else 'completed')
    assert launches[0] == (45 if start_now else 615)
