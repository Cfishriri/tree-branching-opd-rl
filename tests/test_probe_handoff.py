import json
import os
from pathlib import Path
import sys

import pytest

from scripts.prepare_hard_math_queue import prepare
from scripts.probe_handoff import run
from w2s.gate_queue import digest


@pytest.fixture
def plan_factory(tmp_path):
    report = tmp_path / 'g0.json'
    report.write_text('{"status":"passed"}')
    asset = tmp_path / 'asset'
    asset.write_bytes(b'fixture')
    original = tmp_path / 'runs/original'
    (original / 'queue').mkdir(parents=True)
    (original / 'queue/STOP').touch()
    (original / 'audit').mkdir()
    audit_status = original / 'audit/status.json'
    state_path = original / 'queue/state.json'
    child = tmp_path / 'child.py'
    child.write_text('''import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); p.mkdir()
status=dict(status='completed',gate_passed=json.loads(sys.argv[2]),
    inherited=[k for k in os.environ if k.startswith('W2S_QUEUE_')],cuda=os.environ['CUDA_VISIBLE_DEVICES'])
(p/'status.json').write_text(json.dumps(status))
if len(sys.argv)>3:
 s=pathlib.Path(sys.argv[3]); state=json.loads(s.read_text()); state['status']='stopped'; state['active_job']=None
 failed=len(sys.argv)>5 and sys.argv[5]=='failed'
 state['jobs'][0].update(status='failed' if failed else 'completed',returncode=7 if failed else 0); s.write_text(json.dumps(state))
 pathlib.Path(sys.argv[4]).write_text(json.dumps(dict(status='failed' if failed else 'completed',formal_training_ready=False)))
''')

    def build(g1=True, audit='completed', complete_during_g1=False):
        jobs = [dict(name='audit', kind='audit', output=str(original / 'audit'),
                     status=audit, returncode=0 if audit == 'completed' else None),
                *[dict(name=stage, kind=stage+'_probe', status='pending', output=str(original / stage)) for stage in ('g1','g2')]]
        state_path.write_text(json.dumps(dict(status='stopped' if audit == 'completed' else 'stopping_after_job',
            active_job=None if audit == 'completed' else 'audit', jobs=jobs)))
        audit_status.write_text(json.dumps(dict(status=audit, formal_training_ready=False)))
        commands=[]
        for stage, passed in [('g1',g1),('g2',True)]:
            argv=['{python}',str(child),'{output}',json.dumps(passed)]
            if stage == 'g1' and complete_during_g1:
                argv += [str(state_path),str(audit_status)]
                if complete_during_g1 == 'failed':
                    argv.append('failed')
            commands.append(dict(name=stage,kind=stage+'_probe',output=stage,argv=argv))
        spec=dict(g0=dict(path=str(report)),assets=[dict(path=str(asset),sha256=digest(asset),role=r) for r in ('model','data')],jobs=commands)
        path=prepare(spec,tmp_path,'handoff',local_test=True)
        plan=json.loads(path.read_text(encoding='utf-8'))
        plan.update(gpu_uuid='GPU-deadbeef-1234',audit_state_file=str(state_path),audit_status_file=str(audit_status))
        return plan
    return build


def state(plan):
    return json.loads((Path(plan['state_dir'])/'state.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('gate',[False,None,1,'true'])
def test_g1_gate_prevents_g2(plan_factory,gate):
    plan=plan_factory(g1=gate)
    assert run(plan,local_test=True,poll_seconds=.01)==2
    assert state(plan)['status']=='stopped_by_gate'
    assert not Path(plan['jobs'][1]['output']).exists()


def test_real_dispatch_clears_inheritance_and_allows_frozen_audit(plan_factory,monkeypatch):
    plan=plan_factory(audit='running',complete_during_g1=True)
    monkeypatch.setenv('W2S_QUEUE_HELD_GPU_LOCK','forged')
    assert run(plan,local_test=True,poll_seconds=.01)==0
    assert state(plan)['status']=='completed'
    for job in plan['jobs']:
        payload=json.loads((Path(job['output'])/'status.json').read_text())
        assert payload['inherited']==[] and payload['cuda']==plan['gpu_uuid']


def test_audit_failure_prevents_dispatch(plan_factory):
    plan=plan_factory(audit='failed')
    assert run(plan,local_test=True,poll_seconds=.01)==2
    assert state(plan)['status']=='stopped_by_gate'
    assert not Path(plan['jobs'][0]['output']).exists()


def test_audit_failure_during_g1_prevents_g2(plan_factory):
    plan=plan_factory(audit='running',complete_during_g1='failed')
    assert run(plan,local_test=True,poll_seconds=.01)==2
    assert state(plan)['jobs'][0]['status']=='completed'
    assert state(plan)['status']=='stopped_by_gate'
    assert not Path(plan['jobs'][1]['output']).exists()


def test_original_probe_claim_prevents_dispatch(plan_factory):
    plan=plan_factory()
    source=Path(plan['audit_state_file'])
    original=json.loads(source.read_text()); original['jobs'][1]['status']='running'
    source.write_text(json.dumps(original))
    with pytest.raises(ValueError,match='already claimed'):
        run(plan,local_test=True,poll_seconds=.01)


def test_existing_handoff_output_refused(plan_factory):
    plan=plan_factory()
    Path(plan['jobs'][0]['output']).mkdir()
    with pytest.raises(FileExistsError):
        run(plan,local_test=True,poll_seconds=.01)
