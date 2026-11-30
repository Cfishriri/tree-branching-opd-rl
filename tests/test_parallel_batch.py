import json
import os
from pathlib import Path
import sys

import pytest

import w2s.parallel_batch as batch


pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Linux subprocess inherited flock')


def gpu(index, busy=False):
    return dict(index=index, uuid=f'GPU-{index}', processes_known=True,
                processes=[dict(pid=12)] if busy else [], used_mib=0, free_mib=81000, util_percent=0)


def plan(tmp_path, fail=False):
    script = tmp_path / 'child.py'
    script.write_text(
        'import json,os,pathlib,sys,time\n'
        'p=pathlib.Path(sys.argv[1]);p.mkdir()\n'
        'p.joinpath("device").write_text(os.environ["CUDA_VISIBLE_DEVICES"])\n'
        'time.sleep(0.1)\n'
        'if sys.argv[2]=="fail": sys.exit(7)\n'
        'p.joinpath("status.json").write_text(json.dumps(dict(status="completed",rollout_tokens=10,updates=1)))\n'
        'p.joinpath("metrics.csv").write_text("rollout_tokens,eval_tokens,total_generated_tokens,accuracy,weak_forward_tokens,peak_cuda_gb\\n10,2,12,0.5,3,0\\n")\n'
        'p.joinpath("train.jsonl").write_text(json.dumps(dict(completion_lengths=[6,8],train_starts=[0,4],rollout_tokens=10,loss=0.1,grad_norm=0.2,selected=[4]))+"\\n")\n'
    )
    jobs = [dict(name=f'job{i}', method='weak', tokens=10, require_update=True,
                 output=str(tmp_path / f'job{i}'), gpu_uuid=f'GPU-{i}',
                 argv=[sys.executable, str(script), str(tmp_path / f'job{i}'), 'fail' if fail and i == 1 else 'ok']) for i in range(2)]
    return dict(working_dir=str(tmp_path), jobs=jobs, env={}, postprocess=[sys.executable, '-c', 'pass'])


@pytest.mark.parametrize('fail', [False, True])
def test_parallel_workers_use_distinct_devices_and_failures_are_recorded(tmp_path, monkeypatch, fail):
    monkeypatch.setattr(batch, 'query_gpus', lambda: [gpu(0), gpu(1)])
    monkeypatch.setattr(batch.signal, 'signal', lambda *args: None)
    assert batch.run(plan(tmp_path, fail), tmp_path / 'state', poll=0.01) == int(fail)
    state = json.loads((tmp_path / 'state/state.json').read_text())
    assert state['status'] == ('failed' if fail else 'completed')
    assert state['jobs'][0]['status'] == 'completed'
    assert state['jobs'][1]['status'] == ('failed' if fail else 'completed')
    for i in range(2):
        assert (tmp_path / f'job{i}/device').read_text() == f'GPU-{i}'


def test_busy_gpu_prevents_any_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, 'query_gpus', lambda: [gpu(0), gpu(1, busy=True)])
    with pytest.raises(RuntimeError, match='no longer idle'):
        batch.run(plan(tmp_path), tmp_path / 'state')
    assert not (tmp_path / 'job0').exists()
    assert not (tmp_path / 'job1').exists()


def test_final_gpu_recheck_blocks_one_job_but_reaps_started_worker(tmp_path, monkeypatch):
    observations = iter([[gpu(0), gpu(1)], [gpu(0), gpu(1)], [gpu(0), gpu(1, busy=True)]])
    monkeypatch.setattr(batch, 'query_gpus', lambda: next(observations))
    monkeypatch.setattr(batch.signal, 'signal', lambda *args: None)
    assert batch.run(plan(tmp_path), tmp_path / 'state', poll=0.01) == 1
    state = json.loads((tmp_path / 'state/state.json').read_text())
    assert state['jobs'][0]['status'] == 'completed'
    assert state['jobs'][1]['status'] == 'failed'
    assert not (tmp_path / 'job1').exists()


def test_explicit_concurrent_admission_keeps_gpu_locks_and_default_global_exclusion(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, 'query_gpus', lambda: [gpu(0), gpu(1)])
    monkeypatch.setattr(batch.signal, 'signal', lambda *args: None)
    prepared = plan(tmp_path)
    locks = tmp_path / 'deployment/locks'
    locks.mkdir(parents=True)
    with batch.lock_file(locks / 'queue.lock'):
        with pytest.raises(RuntimeError, match='project lock'):
            batch.run(prepared, tmp_path / 'default')
        prepared['concurrent_admission'] = True
        with batch.lock_file(locks / 'GPU-0.lock'):
            with pytest.raises(RuntimeError, match='GPU lock already owned'):
                batch.run(prepared, tmp_path / 'same_gpu')
        assert batch.run(prepared, tmp_path / 'concurrent', poll=.01) == 0
    assert json.loads((tmp_path / 'concurrent/state.json').read_text())['concurrent_admission'] is True
