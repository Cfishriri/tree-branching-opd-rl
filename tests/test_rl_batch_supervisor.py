import json
from pathlib import Path
import sys

import pytest

from scripts import rl_batch_supervisor as module


def idle():
    return dict(uuid='GPU-abcd',name='A800',used_mib=0,free_mib=80000,util_percent=0,
                processes_known=True,processes=[])


@pytest.fixture
def plan(tmp_path):
    code=tmp_path/'releases/rl_v1';code.mkdir(parents=True)
    run=tmp_path/'runs/rl_v1'
    child=code/'child.py'
    child.write_text(r'''import csv,json,os,sys
from pathlib import Path
p=Path(sys.argv[1]);p.mkdir()
mode=sys.argv[2]
if mode=='fail':raise SystemExit(7)
n=7 if mode=='wrong_budget' else 8
updates=0 if mode=='zero_updates' else 1
ledger=dict(rollout_tokens=n,eval_tokens=5 if mode=='final_test' else 2)
validation=dict(training_path_validated=bool(updates),probability_audit_passed=True,finite_gradients=True,
 audit_tokens=8,max_logp_delta=.0001,max_abs_logp_p99=.0001,initial_clip_fraction=0)
if mode.startswith('bad_'):validation[mode[4:]]=False
(p/'status.json').write_text(json.dumps(dict(status='completed',rollout_tokens=n,updates=updates,
 ledger=ledger,validation=validation,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
 inherited=[k for k in os.environ if k.startswith('W2S_QUEUE_')])) ,encoding='utf-8')
(p/'manifest.json').write_text(json.dumps(dict(ledger=ledger,generated_tokens=n,optimizer_updates=updates)),encoding='utf-8')
with (p/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=['rollout_tokens','eval_tokens','total_generated_tokens','accuracy'])
 w.writeheader();w.writerow(dict(rollout_tokens=n,eval_tokens=2,total_generated_tokens=n+2,accuracy=.5))
(p/'train.jsonl').write_text(json.dumps(dict(rollout_tokens=n,updated=bool(updates),loss=.2,grad_norm=.1))+'\n',encoding='utf-8')
if mode=='final_test':(p/'final_test.json').write_text(json.dumps(dict(generated_tokens=3)),encoding='utf-8')
''',encoding='utf-8')
    return dict(working_dir=str(tmp_path),code_dir=str(code),run_dir=str(run),assets=[],
        jobs=[dict(lane=0,kind='preflight',name='preflight',gpu_uuid='GPU-abcd',
            output=str(run/'preflight'),control=str(run/'preflight_control'),expected_tokens=8,
            argv=[sys.executable,str(child),str(run/'preflight'),'ok'])])


def run(plan,**kwargs):
    return module.run(plan,0,local_test=True,query=kwargs.pop('query',lambda:[idle()]),
                      poll_seconds=.01,**kwargs)


def receipt(plan):
    return module.read(Path(plan['jobs'][0]['control'])/'state.json')


def test_real_child_success_exact_budget_and_cleared_inheritance(plan,monkeypatch):
    monkeypatch.setenv('W2S_QUEUE_HELD_GPU_LOCK','wrong')
    assert run(plan)==0
    result=receipt(plan)
    assert result['returncode']==0 and result['status']=='completed'
    assert result['validation']['updates']==1 and result['timing']['timezone']=='Asia/Shanghai'
    worker=module.read(Path(plan['jobs'][0]['output'])/'status.json')
    assert worker['gpu']=='GPU-abcd' and worker['inherited']==[]
    with pytest.raises(FileExistsError):run(plan)


def test_real_exit_failure_is_not_retried(plan):
    plan['jobs'][0]['argv'][-1]='fail'
    with pytest.raises(RuntimeError,match='exited 7; no retry'):run(plan)
    result=receipt(plan)
    assert result['returncode']==7 and result['status']=='failed'


def test_exact_budget_failure_stops_lane(plan):
    plan['jobs'][0]['argv'][-1]='wrong_budget'
    with pytest.raises(ValueError,match='exact training token budget'):run(plan)
    assert receipt(plan)['status']=='failed'


def test_zero_update_preflight_is_inconclusive(plan):
    plan['jobs'][0]['argv'][-1]='zero_updates'
    assert run(plan)==2
    assert receipt(plan)['status']=='inconclusive'


@pytest.mark.parametrize('field',['probability_audit_passed','finite_gradients','audit_tokens'])
def test_missing_numerical_evidence_rejects_child(plan,field):
    plan['jobs'][0]['argv'][-1]='bad_'+field
    with pytest.raises(ValueError,match='evidence did not pass'):run(plan)
    assert receipt(plan)['status']=='failed'


def test_final_sealed_evaluation_tokens_are_accounted_separately(plan):
    plan['jobs'][0]['argv'][-1]='final_test'
    assert run(plan)==0
    assert receipt(plan)['validation']['eval_tokens']==5


def test_successful_preflight_releases_next_real_child(plan,monkeypatch):
    from w2s import hard_math_rl_plot
    plotted=[]
    monkeypatch.setattr(hard_math_rl_plot,'plot',lambda path:plotted.append(path) or path/'plots')
    first=plan['jobs'][0]
    second=dict(first,name='train',kind='train',
        control=str(Path(plan['run_dir'])/'train_control'),output=str(Path(plan['run_dir'])/'train'),
        dependency=dict(control=first['control']))
    second['argv']=[*first['argv'][:2],second['output'],'ok']
    plan['jobs'].append(second)
    assert run(plan)==0
    following=module.read(Path(second['control'])/'state.json')
    assert following['status']=='completed' and following['returncode']==0
    assert following['child_pid']!=receipt(plan)['child_pid']
    assert plotted==[Path(second['output'])]


def test_failed_dependency_prevents_dispatch(plan):
    dependency=Path(plan['run_dir']).parent/'prior/control';dependency.mkdir(parents=True)
    module.atomic_json(dependency/'state.json',dict(status='failed',returncode=7))
    plan['jobs'][0]['dependency']=dict(control=str(dependency))
    assert run(plan)==2
    result=receipt(plan)
    assert result['status']=='stopped_by_dependency' and 'child_pid' not in result
    assert not Path(plan['jobs'][0]['output']).exists()


def test_missing_numerical_dependency_evidence_does_not_pass(plan):
    dependency=Path(plan['run_dir']).parent/'prior/control';dependency.mkdir(parents=True)
    module.atomic_json(dependency/'state.json',dict(status='completed',returncode=0,validation=dict(updates=1)))
    plan['jobs'][0]['dependency']=dict(control=str(dependency))
    assert run(plan)==2
    assert receipt(plan)['status']=='stopped_by_dependency'


def test_busy_gpu_waits_until_actual_idle(plan):
    samples=[]
    def query():
        samples.append(1)
        gpu=idle()
        if len(samples)==1:gpu.update(used_mib=20000,processes=[dict(pid=123)])
        return [gpu]
    assert run(plan,query=query)==0
    assert len(samples)==2 and receipt(plan)['queue_wait_seconds']>.005
    events=(Path(plan['run_dir'])/'lane0/events.jsonl').read_text(encoding='utf-8')
    assert 'waiting_idle' in events


def test_held_gpu_uuid_lock_waits_then_dispatches(plan,monkeypatch):
    original=module.queue_lock;calls=[]
    def lock(path):
        calls.append(str(path))
        return None if len(calls)==1 else original(path)
    monkeypatch.setattr(module,'queue_lock',lock)
    assert run(plan)==0 and len(calls)==2


def test_existing_output_is_never_overwritten(plan):
    out=Path(plan['jobs'][0]['output']);out.mkdir(parents=True)
    (out/'keep').write_text('original')
    with pytest.raises(FileExistsError):run(plan)
    assert (out/'keep').read_text()=='original'


def test_hash_mismatch_blocks_real_child(plan,tmp_path):
    asset=tmp_path/'asset';asset.write_text('data')
    plan['assets']=[dict(path=str(asset),sha256='0'*64)]
    with pytest.raises(ValueError,match='hash mismatch'):run(plan)
    assert 'child_pid' not in receipt(plan)


def test_stop_file_prevents_first_job(plan):
    Path(plan['run_dir']).mkdir(parents=True)
    (Path(plan['run_dir'])/'STOP').touch()
    assert run(plan)==0
    assert not Path(plan['jobs'][0]['output']).exists()
