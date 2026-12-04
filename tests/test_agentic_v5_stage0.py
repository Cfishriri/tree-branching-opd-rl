import hashlib
from contextlib import ExitStack
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from w2s.agentic_v5_stage0.analyze import (SETS, bootstrap, evaluate, fit_lock, verdict)
from w2s.agentic_v5_stage0.features import flags_for, input_plan, response_masks, z_features
from w2s.agentic_v5_stage0.roster import CHECKSUMS, h, list_sha, load_roster
from w2s.agentic_v5_stage0.runner import partition_work
from w2s.agentic_v5_stage0 import handoff, runner

queue_spec = spec_from_file_location('stage0_queue_test_target', Path('scripts/agentic_v5_stage0_queue.py').resolve())
queue = module_from_spec(queue_spec)
queue_spec.loader.exec_module(queue)


def test_roster_checksum():
    exclusions = Path('w2s/agentic_v5_stage0/excluded_45.txt').read_text().splitlines()
    assert len(set(exclusions)) == 45 and list_sha(exclusions) == CHECKSUMS['excluded']
    assert h('scene', 0, 'x') == hashlib.sha256(b'[20261203,"scene",0,"x"]').hexdigest()
    if os.environ.get('V5_REAL_ROSTER'):
        roster = load_roster()
        assert roster['checksums'] == CHECKSUMS
        assert len(roster['fit']) == 48 and len(roster['heldout']) == 72
        assert sum(r['greedy'] for r in roster['heldout']) == 36
        assert sum(r['shadow'] for r in roster['fit']) == 12
        assert sum(200 - 3*r['depth'] for r in roster['fit'] + roster['heldout']) == 21192
        owners = partition_work(roster,2,'digest')['owners']
        assert len(owners) == 120 and set(owners.values()) == {1,2}
        assert all(owners[row['task_id']] == 1 for row in roster['fit'] if row['depth'] == 0)


def test_spans_causal_flags_and_lag():
    pieces = {1:'Thought:',2:' ',3:'wait',4:'\nAction: ',5:'look',6:'\nignored',0:''}
    class Tokenizer:
        all_special_ids = [0]
        def decode(self, raw, skip_special_tokens=True):
            return ''.join(pieces[token] for token in raw)
    def action(text):
        hit = re.search(r'(?m)^Action: (.+)', text)
        return hit.span(1) if hit else None
    raw = [1,2,3,4,5,6,0]
    _, masks, audit = response_masks(Tokenizer(), raw, {0}, action)
    assert masks == dict(Action=[4], Full=[2,4], Thought=[2])
    assert audit['strict_format'] and audit['special'] == 1 and audit['format'] == 4
    previous = dict(parsed=True, prompt_ids=[7,8,9], raw_ids=raw, masks=masks, positions=list(range(10)))
    seq, rows, lag = input_plan([2,6],previous)
    assert seq == [[2,6], [7,8,9]+raw] and rows == [(0,1), (1,4), (1,6)] and lag == [2,4]
    assert input_plan([2,6],dict(previous,parsed=False)) == ([[2,6]],[(0,1)],[])
    obs, triples = {'root'}, set()
    a = flags_for('ROOT','Look','  Nothing happens.',True,False,obs,triples)
    b = flags_for('root','look','nothing happens.',False,True,obs,triples)
    assert z_features(2,[a,b]) == dict(d=2,remaining=48,is_root=0,parse_failures=1,
                                         invalid_or_no_effect=2,obs_repeats=1,action_obs_cycles=1)


def rows(split):
    arms = []
    for index in range(16):
        label = index % 2
        x = {k: float(index % 4) for k in SETS['full']}
        x.update(H_S_action_lag=None, H_S_entry=float(index), D_entry=float(label))
        arms.append(dict(task_id=f'{split}{index}', split=split, scene_group=str(index//2), task_type=str(index%2),
                         depth=index%6,group=True,y_mix=label,K=2*label,v=.25*label,first_progress=[1,0,1,0],
                         rewards=[label,0,label,0],scores=[[{'k':0,'purposes':['3B'],
                              **{s:dict(count=1,mean=.02,self_mean=0,direction=float(i%2==0))
                                 for s in ('Action','Full')}}] for i in range(4)],features=x))
    return arms


def test_fit_lock_unseal_bootstrap_and_verdict(tmp_path):
    fit, held = rows('fit'), rows('heldout')
    with pytest.raises(ValueError, match='label isolation'):
        fit_lock(tmp_path, fit+held, {'Action':.2}, 'roster')
    lock = fit_lock(tmp_path,fit,{'Action':.2},'roster')
    assert lock['span'] == 'Action' and lock['fit_sufficient'] and lock['feasible'] and len(lock['models']) == 6
    with pytest.raises(ValueError,match='fit already locked'):
        fit_lock(tmp_path,fit,{'Action':.2},'roster')
    shadow = dict(teacher_gpu_ms=1,trigger=.5,saving=.6,retention=.9,ratio=1.1)
    result = evaluate(tmp_path,held,fit,shadow,'roster')
    assert result['verdict']=='STOP' and 'insufficient_heldout_class' in result['reason_codes']
    assert json.loads((tmp_path/'heldout_report.json').read_bytes())['intervals']['brier']['usable'] == 2000
    with pytest.raises(ValueError, match='already unsealed'):
        evaluate(tmp_path,held,fit,shadow,'roster')
    gate = dict(heldout_trigger=.5,delta_auc=.09,delta_brier=.02,interval=[.001,.04],rmse_pass=True)
    values = dict(winners=5,mixed=12,nonmixed=12,lock=lock,span={'veto':False},shadow=shadow,teacher=gate)
    assert verdict(**values)['verdict'] == 'GO_STAGE1'
    assert verdict(**{**values,'shadow':{**shadow,'ratio':1.6}})['verdict'] == 'MODIFY_TEACHER_OR_LAYOUT'
    assert verdict(**{**values,'teacher':{**gate,'delta_auc':None}})['verdict'] == 'MODIFY_CHEAP_GATE_OPD'
    y = np.array([r['y_mix'] for r in held])
    assert bootstrap(held,y,np.full(len(y),.5),y*.8+.1,draws=16)['brier']['interval'] == pytest.approx([.24,.24])


EMPTY_A800 = dict(used_mib=767, free_mib=81153, util_percent=0, compute_pids=[])


def test_behavior_audit_option_a(tmp_path):
    import torch
    from w2s.agentic_v5_stage0.probe import audit

    # Last sampled token is EOS. A cache-free tail error is not a ratio-path error.
    raw = [1]*7 + [0]
    behavior = [-1.]*7 + [-5.]
    old = torch.tensor(behavior, dtype=torch.float64)
    measured = old.clone()
    measured[-1] += .3
    forced, grad = old.clone(), old.clone().requires_grad_()

    def project(rows, temperature=1.):
        return torch.stack([row.expand(2) for row in rows])

    actor = SimpleNamespace(gather=lambda seq,rows: measured, project=project,
                            cached=lambda prompt,ids: (ids,forced), grad_cached=lambda response: grad*1)
    models = SimpleNamespace(student=actor, teacher=actor, guard=SimpleNamespace(run=tmp_path,phase=lambda *a:None),
                             tokenizer=SimpleNamespace(encode=lambda cmd,**k: [int(cmd)]))
    response = dict(prompt_ids=[2], raw_ids=raw, behavior=behavior)
    def run():
        return audit(models,response,['2','3'])

    with torch.no_grad():
        report = run()
    assert json.loads((tmp_path/'behavior_audit.json').read_bytes()) == report
    assert report['cachefree_mean'] == pytest.approx(.3/8) and report['cachefree_p99'] == pytest.approx(.3)
    assert report['worst_id'] == 0 and report['worst_position'] == 7 and report['worst_actor_p_lt_0_01']
    assert (report['worst_actor_logprob'],report['worst_cachefree_logprob']) == pytest.approx((-5.,-4.7))
    assert report['grad_cached_requires_grad'] and report['grad_cached_max'] == report['forced_cached_max'] == 0.
    for scores,delta in ((measured,.36),(measured,.06),(forced,1e-8),(grad,1.1e-4)):
        with torch.no_grad():
            scores.copy_(old)
            if delta == .06:
                scores.add_(delta)
            else:
                scores[-1] += delta
        with pytest.raises(ValueError,match='cached/uncached behavior audit'):
            run()
        with torch.no_grad():
            scores.copy_(old)
    grad = grad.detach()
    with pytest.raises(ValueError,match='gradient-bearing'):
        run()
    grad = grad[:-1].requires_grad_()
    with pytest.raises(ValueError,match='coverage'):
        run()
    grad = torch.full_like(old,float('nan'),requires_grad=True)
    with pytest.raises(ValueError,match='nonfinite'):
        run()
    response['behavior'] = behavior[:-1]
    with pytest.raises(ValueError,match='coverage'):
        run()


def test_a800_idle_uses_nvml_baseline():
    assert handoff.idle(EMPTY_A800)
    assert all(not handoff.idle(dict(EMPTY_A800, **change)) for change in (
        dict(compute_pids=[12]), dict(util_percent=1), dict(free_mib=65535), dict(used_mib=4097)))


def test_release_only_after_preflight_and_take_both_flocks(tmp_path, monkeypatch):
    uuids = [f'GPU-{i}' for i in range(4)]
    holders = {uuid:dict(pid=i+20,watcher_pid=10,start_ticks=i+60,uuid=uuid,marker=str(tmp_path/f'RELEASE{i}'))
               for i,uuid in enumerate(uuids)}
    markers = [Path(h['marker']) for h in holders.values()]
    cpu = SimpleNamespace(spec=dict(uuids=uuids[:2],holders={u:holders[u] for u in uuids[:2]}))
    watcher = dict(historical_stop_paths_honored=[], stop_path=tmp_path/'watcher_STOP',
                   global_release_path=tmp_path/'watcher_RELEASE', deadline_beijing='2099-01-01T00:00:00+08:00')

    def fail(*args):
        raise ValueError('preflight failed')

    monkeypatch.setattr(runner,'startup_preflight',fail)
    with ExitStack() as stack, pytest.raises(ValueError,match='preflight failed'):
        runner.prepare_pair(tmp_path,watcher,1,stack)
    assert not any(marker.exists() for marker in markers)

    lock_dir = tmp_path/'deployment/locks'
    lock_dir.mkdir(parents=True)
    real_lock = handoff.lock_file
    if os.name == 'nt':
        real_lock = lambda path: path.open('a+')  # Linux uses actual POSIX flock below.
    occupied = [real_lock(lock_dir/f'{uuid}.lock') for uuid in uuids[:2]]

    def inventory(assigned):
        assert assigned == uuids[:2]
        return [dict(EMPTY_A800,uuid=u,compute_pids=[] if markers[i].exists() else [holders[u]['pid']])
                for i,u in enumerate(assigned)]

    def identity(pid):
        i = pid-20
        if occupied[i].closed:
            return None
        if markers[i].exists():
            occupied[i].close()
        return (10,i+60)

    def claim(path):
        assert all(h.closed for h in occupied)
        return real_lock(path)

    monkeypatch.setattr(runner,'startup_preflight',lambda *args: cpu)
    monkeypatch.setattr(handoff,'ROOT',tmp_path)
    monkeypatch.setattr(handoff,'watcher_state',lambda _: (True,{}))
    monkeypatch.setattr(handoff,'owned',lambda row,*_: holders[row['uuid']])
    monkeypatch.setattr(handoff,'inventory',inventory)
    monkeypatch.setattr(handoff,'process_identity',identity)
    monkeypatch.setattr(handoff,'lock_file',claim)
    with ExitStack() as stack:
        assert runner.prepare_pair(tmp_path,watcher,1,stack) is cpu
        assert [marker.exists() for marker in markers] == [True,True,False,False]
        if os.name != 'nt':
            assert all(real_lock(lock_dir/f'{uuid}.lock') is None for uuid in uuids[:2])
    for uuid in uuids[:2]:
        with real_lock(lock_dir/f'{uuid}.lock'):
            pass


def test_supervisor_never_claims_pair2_while_pair1_pending_or_failed(tmp_path,monkeypatch):
    watcher = dict(historical_stop_paths_honored=[])
    (tmp_path/'roster.json').touch()
    monkeypatch.setattr(queue,'MODEL_PATHS',[tmp_path,tmp_path])
    monkeypatch.setattr(queue.shutil,'disk_usage',lambda _: SimpleNamespace(free=10*2**30))
    monkeypatch.setattr(queue,'lock_file',lambda p: p.open('a+'))
    monkeypatch.setattr(queue.time,'sleep',lambda _: None)
    admission = queue.Admission(tmp_path,watcher)
    all_rows = [dict(uuid=f'GPU-{i}') for i in range(4)]
    markers = [tmp_path/f'RELEASE{i}' for i in range(4)]
    held = {r['uuid']:dict(marker=str(markers[i]),pid=i+20,watcher_pid=10) for i,r in enumerate(all_rows)}
    with ExitStack() as stack:
        primary, slot = admission.claim(1,all_rows[:2],held,'roster-sha',stack)
        assert admission.claimed_uuids == set(primary) and not slot.closed
        assert set(json.loads((tmp_path/'pair1_handoff.json').read_bytes())['holders']) == set(primary)
        assert not any(marker.exists() for marker in markers)
        monkeypatch.setattr(admission,'observe',lambda: pytest.fail('unexpected pair2 observation'))

        class FailedBoot:
            returncode = None
            polls = iter([None, None, 1])

            def poll(self):
                self.returncode = next(self.polls)
                return self.returncode

            def wait(self):
                return self.returncode

        assert queue.monitor_workers(tmp_path,watcher,lambda *a,**k:None,admission,{},'sha',FailedBoot(),None) == 1
    assert not any(marker.exists() for marker in markers)
    assert not (tmp_path/'pair2_handoff.json').exists()
