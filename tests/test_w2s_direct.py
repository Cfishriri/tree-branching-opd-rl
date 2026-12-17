from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_w2s_delta import tiny
from scripts import w2s_direct_queue as queue
from w2s.w2s_delta import engine
from w2s.w2s_delta.common import atomic, read
from w2s.w2s_pilot import direct as d, direct_report as report
from w2s.w2s_pilot import direct_probe as probe
from w2s.w2s_pilot.report import summary


def test_full_batch_and_seed(monkeypatch):
    assert (d.QUESTIONS,d.REPS,d.CAP,d.STEPS)==(64,4,2048,300)
    assert d.MAX_TOKENS==157286400 and d.MARKS==(40,100,200,300)
    rows = [dict(id=i,text=str(i)) for i in range(19200)]
    monkeypatch.setattr(d,'paired',lambda c,s:(([1,int(s)],[1]),([1,int(s)],[1])))
    seen = []
    def gen(ids,seeds):
        assert len(ids)==len(set(seeds))==256
        assert [x[1] for x in ids]==[i for i in range(19136,19200) for _ in range(4)]
        seen.append(seeds)
        return [[2]]*len(ids)
    group,samples = d.rollout(rows,299,None,gen)
    assert len(group)==64 and len(samples)==256 and samples[0][-1]==[2]
    d.rollout(rows,299,None,gen)
    assert seen[0]==seen[1]
    with pytest.raises(ValueError):
        d.rollout(rows[:-1]+[dict(rows[-1],gold='answer')],299,None,gen)
    with pytest.raises(ValueError):
        d.rollout(rows[:-1]+[rows[-2]],299,None,gen)


@pytest.mark.parametrize('role',['D','CR','CA','B'])
def test_single_update_and_schedule(monkeypatch,role):
    models,c,samples,actions,maps = tiny()
    student = models[-1]
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad])
    ledger = dict(step=14,alpha=1.,tokens=engine.BUDGET*3)
    calls = []
    old = engine.losses
    def losses(*args):
        calls.append('loss')
        return old(*args)
    opt.register_step_post_hook(lambda *_:calls.append('step'))
    monkeypatch.setattr(engine,'losses',losses)
    monkeypatch.setattr(engine,'pack',lambda xs:([r] for r in xs))
    m = engine.update(models,c,samples,actions,role,maps,1.,ledger,opt,total_steps=d.STEPS)
    assert calls==['loss','loss','step'] and m['grad']>0 and m['lr']==pytest.approx(1e-5)
    assert (m['kl'] is None)==(role=='B')
    ledger['step'] = 299
    assert engine.update(models,c,samples,actions,role,maps,1.,ledger,opt,total_steps=300)['lr']==pytest.approx(1e-6)


def test_hot_update_no_accumulation():
    student = tiny()[0][-1].eval()
    dest = deepcopy(student).merge_and_unload().eval()
    def load(weights):
        loaded = set()
        for name,t in weights:
            dest.get_parameter(name).copy_(t)
            loaded.add(d.packed(name))
        return loaded
    dest.load_weights = load
    llm = SimpleNamespace(apply_model=lambda fn:[fn(dest)],llm_engine=SimpleNamespace(has_unfinished_requests=lambda:False))
    ids = torch.tensor([[1,3,5,7]])
    for shift in (.12,-.06):
        with torch.no_grad():
            for name,p in student.named_parameters():
                if 'lora_B' in name:
                    p.fill_(shift)
        assert d.sync_policy(llm,student)==28
        torch.testing.assert_close(dest(ids).logits,student(ids).logits,atol=1e-5,rtol=1e-5)
        expected = deepcopy(student).merge_and_unload()
        for name,p in expected.named_parameters():
            torch.testing.assert_close(p,dest.get_parameter(name),atol=0,rtol=0)
    dest.load_weights = lambda weights:set()
    with pytest.raises(ValueError):
        d.sync_policy(llm,student)


def test_milestones_checkpoint_and_fixed_probe(tmp_path,monkeypatch):
    from transformers import Qwen3ForCausalLM
    models,c,samples,_,_ = tiny()
    original = Qwen3ForCausalLM(models[-1].config).eval().requires_grad_(False)
    original.config.save_pretrained(tmp_path/'base')
    original.name_or_path = str(tmp_path/'base')
    c.actions = {'S0':list(range(64)),'W0':list(range(64))}
    c.info = {'think_close_eos':{'S0':[60,61,2],'W0':[60,61,2]}}
    c.tok = {'S0':SimpleNamespace(eos_token_id=2)}
    rows = [dict(id=i,text=str(i)) for i in range(4)]
    monkeypatch.setattr(engine,'load',lambda k:deepcopy(original) if k=='S0' else models[int(k=='W+')])
    monkeypatch.setattr(d,'QUESTIONS',2)
    monkeypatch.setattr(d,'REPS',1)
    monkeypatch.setattr(d,'RUN',tmp_path)
    monkeypatch.setattr(d,'MARKS',(1,2))
    monkeypatch.setattr(d,'paired',lambda c,text:samples[int(text)%2][:2])
    monkeypatch.setattr(probe,'samples',lambda c:samples)
    monkeypatch.setattr(probe,'CACHE',tmp_path)
    atomic(tmp_path/'dev.json',rows[:2])
    trace = []
    def sync(llm,student):
        trace.append(('sync',sum(p.detach().abs().sum().item() for n,p in student.named_parameters() if 'lora_B' in n)))
    def generate(ids,seeds):
        trace.append(('generate',len(ids)))
        return [sample[-1] for sample in samples]
    monkeypatch.setattr(d,'sync_policy',sync)
    monkeypatch.setattr(d,'sampler',lambda *args:generate)
    for mark in d.MARKS:
        ledger = d.train_to(tmp_path,'D','abc',mark,rows,c,None)
        assert ledger['step']==mark and ledger['tokens']==7*mark
        latest = torch.load(tmp_path/'latest.pt',weights_only=True)
        snap = torch.load(tmp_path/f'ckpt_{mark}.pt',weights_only=True)
        assert set(snap)=={'adapter','ledger'} and latest['ledger']==snap['ledger']==ledger
        assert set(latest)=={'adapter','ledger','opt'} and latest['opt']['state']
        assert read(tmp_path/f'probe_{mark}.json')['summary']['0-2K']['n']==2
        assert (tmp_path/'updates'/f'{mark:03}.json').is_file()
    assert [r[0] for r in trace]==['sync','generate','sync']*2
    assert trace[2]==trace[3] and trace[2][1]>0 and trace[0][1]==0
    assert not list(tmp_path.rglob('*.part'))


def test_eval_resume_and_stop(tmp_path,monkeypatch):
    from w2s.w2s_pilot import jobs
    monkeypatch.setattr(d,'CACHE',tmp_path)
    monkeypatch.setattr(d,'RUN',tmp_path)
    monkeypatch.setattr(d,'PANELS',{'dev':65})
    monkeypatch.setattr(jobs,'request',lambda tok,row,rep,cap:(tok,row['id'],rep,cap))
    c = SimpleNamespace(tok={'W0':'weak','S0':'strong'})
    rows = [dict(id=str(i)) for i in range(65)]
    atomic(tmp_path/'dev.json',rows)
    calls = []
    def batch(path,group,req):
        calls.append(path)
        assert req==[('weak',r['id'],0,31744) for r in group]
        data = [dict(**r,rep=0,strict_correct=True,legacy_correct=True,tokens=15000,truncated=False) for r in group]
        atomic(path.with_suffix('.summary.json'),data)
        return data
    for _ in range(2):
        d.evaluate(tmp_path/'ref_Wp','W+',batch,c)
    assert len(calls)==2 and read(tmp_path/'ref_Wp/scores.json')['dev']['n']==65
    (tmp_path/'STOP').touch()
    with pytest.raises(InterruptedError):
        d.evaluate(tmp_path/'ref_Wp','W+',batch,c)


def test_lease_handoffs():
    stats = queue.simulate()
    assert stats['state']=='DONE' and stats['order']==list(d.JOBS) and stats['leases']==4
    assert stats['first_wave']==['D','CR','CA','B'] and stats['jobs']==4
    assert stats['staggered'] and stats['warning_only']
    assert all(len(t.encode())<=15 and '_end_' not in t for t in stats['titles'])
    for mod in (queue,d):
        assert 'dynamic_gpu_claims' not in Path(mod.__file__).read_text(encoding='utf8')


def test_resume_from_source_run(tmp_path,monkeypatch):
    src,run = tmp_path/'r01',tmp_path/'r02'
    monkeypatch.setattr(d,'SOURCE_RUN',src)
    monkeypatch.setattr(d,'SOURCE_SHA','oldsha')
    monkeypatch.setattr(d,'RUN',run)
    monkeypatch.setattr(queue,'RUN',run)
    monkeypatch.setattr(d,'PANELS',{'dev':1})
    student = tiny()[0][-1]
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=1e-5)
    with torch.no_grad():
        for name,p in student.named_parameters():
            if 'lora_B' in name:
                p.fill_(.25)
    (student(torch.tensor([[1,2]])).logits.sum()*0+sum(p.sum() for p in student.parameters() if p.requires_grad)).backward()
    opt.step()
    ledger = dict(step=116,tokens=60000000,alpha=1.1,seconds=50000.,marks=[40,100],sha='oldsha',role='CR')
    engine.save(src/'CR',student,opt,ledger)
    fresh = tiny()[0][-1]
    fresh_opt = torch.optim.AdamW([p for p in fresh.parameters() if p.requires_grad],lr=1e-5)
    restored = d.restore_arm(run/'CR',fresh,fresh_opt,'newsha','CR')
    assert restored['step']==116 and restored['sha']=='newsha' and restored['resumed_from']=='oldsha'
    assert (run/'CR/latest.pt').is_file() and fresh_opt.state
    for (na,pa),(nb,pb) in zip(student.named_parameters(),fresh.named_parameters()):
        if 'lora_' in na:
            torch.testing.assert_close(pa,pb)
    for rel in ('CR/eval_40','CR/eval_100'):
        atomic(src/rel/'scores.json',dict(dev=dict(n=1)))
        assert d.has_scores(rel)
    assert not d.has_scores('CR/eval_200')
    for rel in ('CR/eval_200','CR/eval_300'):
        atomic(run/rel/'scores.json',dict(dev=dict(n=1)))
    atomic(run/'CR/complete.json',dict(job='CR',sha='newsha'))
    assert queue.valid('CR','newsha')
    engine.save(src/'D',student,opt,dict(ledger,sha='badsha',role='D'))
    with pytest.raises(ValueError):
        d.restore_arm(run/'D',fresh,fresh_opt,'newsha','D')


def test_partial_and_paired_report(tmp_path):
    state = dict(sha='abc',state='RUNNING',jobs={})
    for arm,values in [('D',[0,0]),('CR',[0,1]),('S0',[1,0])]:
        rows = [dict(id=str(i),rep=0,strict_correct=v,legacy_correct=True,tokens=8193,truncated=False)
                for i,v in enumerate(values)]
        path = tmp_path/arm/'eval_40' if arm!='S0' else tmp_path/'ref_S0'
        atomic(path/'scores.json',dict(dev=summary(rows,d.EVAL_CAP)))
        report.refresh(tmp_path,state)
    r = read(tmp_path/'report.json')
    assert r['paired']['40']['CR-D']['dev']['pp']==50 and r['paired']['40']['CR-S0']['dev']['pp']==0
    assert r['marks']['40']['CR']['dev']['curve']['8192']==0
    assert not list(tmp_path.rglob('*.part')) and 'CR-D' in (tmp_path/'report.md').read_text()
