import csv
import json
from pathlib import Path
import sys

import pytest

from scripts import reward_ablation_queue as module
from w2s.gate_queue import queue_lock


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def dependency(root,name,state='completed'):
    control=root/'runs/old/control'/name
    output=root/'runs/old/arms'/name
    write(control/'state.json',dict(status=state,returncode=0))
    validation=dict(training_path_validated=True,probability_audit_passed=True,finite_gradients=True,
        audit_tokens=8,max_logp_delta=.0001,max_abs_logp_p99=.0001,initial_clip_fraction=0)
    ledger=dict(rollout_tokens=8,eval_tokens=4)
    write(output/'status.json',dict(status='completed',rollout_tokens=8,updates=1,ledger=ledger,validation=validation))
    write(output/'manifest.json',dict(ledger=ledger,generated_tokens=8,optimizer_updates=1))
    with (output/'metrics.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['rollout_tokens','eval_tokens','total_generated_tokens','accuracy'])
        writer.writeheader();writer.writerow(dict(rollout_tokens=8,eval_tokens=2,total_generated_tokens=10,accuracy=.5))
    (output/'train.jsonl').write_text(json.dumps(dict(rollout_tokens=8,updated=True,loss=.1,grad_norm=.2))+chr(10))
    write(output/'final_test.json',dict(generated_tokens=2,eval_n=2,accuracy=.5))
    rows=[dict(example_id=str(i),tokens=[1],verification=dict(reward=float(i))) for i in range(2)]
    (output/'final_test.jsonl').write_text(chr(10).join(json.dumps(r) for r in rows)+chr(10))
    return dict(name=name,control=str(control),output=str(output),expected_tokens=8,final_eval_n=2)


@pytest.fixture
def plan(tmp_path):
    code=tmp_path/'releases/trial';code.mkdir(parents=True)
    run=tmp_path/'runs/trial';output=run/'result'
    worker=code/'worker.py'
    worker.write_text('''import json,os,sys
from pathlib import Path
p=Path(sys.argv[1]);p.mkdir(parents=True)
if len(sys.argv)>2:raise SystemExit(7)
arms={a:dict(charged_training_generated_tokens=8,accuracy=.5,accuracy_delta=0.,evaluation_questions=2,
 records=[dict(outcomes=[dict(id='a',correct=0.),dict(id='b',correct=1.)])]) for a in
 ('proxy','proxy_mixed','proxy_grad','proxy_both','static_random')}
summary=dict(no_controller_training=True,common_training_generated_tokens=8,per_arm=arms,n_blocks=1,
 costs=dict(reference=dict(rollout_tokens=4),candidate_collection=dict(rollout_tokens=8),
 evaluation=dict(eval_tokens=4),actual_total_generated_tokens=16))
(p/'status.json').write_text(json.dumps(dict(status='completed',blocks_completed=1,gpu=os.environ['CUDA_VISIBLE_DEVICES'])))
(p/'summary.json').write_text(json.dumps(summary))
''')
    return dict(working_dir=str(tmp_path),code_dir=str(code),run_dir=str(run),control=str(run/'control'),assets=[],
        dependencies=[dependency(tmp_path,'grpo'),dependency(tmp_path,'utility')],
        job=dict(argv=[sys.executable,str(worker),str(output)],output=str(output),gpu_uuids=['GPU-abcd']))


def idle():
    return dict(uuid='GPU-abcd',name='A800',used_mib=0,free_mib=80000,util_percent=0,processes_known=True,processes=[])


def run(plan,**kwargs):
    return module.run(plan,local_test=True,poll_seconds=.005,query=kwargs.get('query',lambda:[idle()]))


def test_both_complete_launch_real_child_and_validate(plan):
    assert run(plan)==0
    state=module.read(Path(plan['control'])/'state.json')
    assert state['status']=='completed' and state['returncode']==0
    assert len(state['dependencies'])==2 and state['timing']['timezone']=='Asia/Shanghai'
    assert module.read(Path(plan['job']['output'])/'status.json')['gpu']=='GPU-abcd'
    with pytest.raises(FileExistsError):run(plan)


def test_waits_for_both_receipts_before_querying_gpu(plan,monkeypatch):
    second=Path(plan['dependencies'][1]['control'])/'state.json'
    write(second,dict(status='running'))
    def complete(_):write(second,dict(status='completed',returncode=0))
    monkeypatch.setattr(module.time,'sleep',complete)
    def query():
        assert module.read(second)['status']=='completed'
        return [idle()]
    assert run(plan,query=query)==0


@pytest.mark.parametrize('change',['exit','count','missing','raw_count','accuracy'])
def test_bad_dependency_blocks_new_child(plan,change):
    dep=plan['dependencies'][0];output=Path(dep['output'])
    if change=='exit':write(Path(dep['control'])/'state.json',dict(status='failed',returncode=7))
    elif change=='count':write(output/'final_test.json',dict(eval_n=1,generated_tokens=2,accuracy=.5))
    elif change=='missing':(output/'final_test.json').unlink()
    elif change=='raw_count':(output/'final_test.jsonl').write_text('')
    else:write(output/'final_test.json',dict(eval_n=2,generated_tokens=2,accuracy=1.))
    with pytest.raises((ValueError,FileNotFoundError)):run(plan)
    assert not Path(plan['job']['output']).exists()


def test_stop_prevents_dispatch_and_busy_gpu_does_not_launch(plan):
    run_dir=Path(plan['run_dir']);run_dir.mkdir(parents=True)
    def busy():
        (run_dir/'STOP').touch()
        return [dict(idle(),used_mib=10000)]
    assert run(plan,query=busy)==0
    assert module.read(Path(plan['control'])/'state.json')['status']=='stopped'
    assert not Path(plan['job']['output']).exists()


def test_gpu_lock_is_respected(plan):
    root=Path(plan['working_dir']);locks=root/'deployment/locks';locks.mkdir(parents=True)
    handle=queue_lock(locks/'GPU-abcd.lock')
    calls=[]
    def query():
        calls.append(1)
        if len(calls)>1:(Path(plan['run_dir'])/'STOP').touch()
        return [idle()]
    try:assert run(plan,query=query)==0
    finally:handle.close()
    assert not Path(plan['job']['output']).exists()


def test_worker_exit_failure_is_not_retried(plan):
    plan['job']['argv'].append('fail')
    with pytest.raises(RuntimeError,match='no automatic retry'):run(plan)
    state=module.read(Path(plan['control'])/'state.json')
    assert state['status']=='failed' and state['returncode']==7


def test_pinned_asset_change_blocks_dispatch(plan,tmp_path):
    path=tmp_path/'input';path.write_text('new')
    plan['assets']=[dict(path=str(path),sha256='0'*64)]
    with pytest.raises(ValueError,match='changed'):run(plan)
    assert not Path(plan['job']['output']).exists()
