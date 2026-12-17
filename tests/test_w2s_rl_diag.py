from collections import Counter
from types import SimpleNamespace

import pytest

from scripts import w2s_rl_diag_queue as queue
from w2s.w2s_pilot import rd_data as data, rd_eval as ev, rd_rank as rank, rd_report as report


def test_blind_answer_and_collapse():
    for s in [r'\boxed{42}', 'Answer: 42', '42', r'\[\boxed{42}\]', '**Final answer:** $42$']:
        assert ev.semantic('42</think>\n'+s,False,'42')[0]
    for s in ['42', '42</think>unknown', '42</think>Answer: 4 or 42',
              r'42</think>\boxed{42} and \boxed{3}', '42</think>Answer: 42\n43',
              r'</think>Answer: 11 or \boxed{42}', '</think>\\boxed{42}\n1/2']:
        assert not ev.semantic(s,False,'42')[0]
    assert ev.extract('</think>.42')=='.42'
    assert not ev.semantic('</think>42',True,'42')[0]
    assert not ev.semantic('</think>9007199254740993',False,'9007199254740992')[0]
    assert ev.collapse(list(range(32))*64) and not ev.collapse(list(range(33))*64)
    assert not ev.collapse([1]*2047)


def test_split_and_near():
    rows = [dict(id=f'{s}:{i}',text=f'p-{s}-{i}',stratum=s) for s in data.QUOTAS for i in range(24)]
    pilot,sealed = data.split(rows)
    assert len(pilot)==128 and len(sealed)==len(rows)-128
    assert Counter(x['stratum'] for x in pilot)==data.QUOTAS
    assert Counter(x['stratum'] for x in pilot[:64])=={k:v//2 for k,v in data.QUOTAS.items()}
    assert not {r['id'] for r in sealed}.intersection(r['id'] for r in pilot)
    assert len({r['seed'] for r in pilot})==128 and data.split(rows[::-1])==(pilot,sealed)
    flagged = [dict(r,unused_pool_match=i%24>=16 or r['stratum']=='omni:3') for i,r in enumerate(rows)]
    selected,_ = data.split(flagged)
    assert Counter(r['stratum'] for r in selected if r['unused_pool_match'])=={'omni:3':8}
    t='How many different outcomes are there for this particular set of 37 dice?'
    assert data.clean([dict(id='a',text=t),dict(id='b',text=t+' Explain.')],[t])==[]


def test_immutable_prefix():
    r=dict(id='a',rep=0,prompt_token_ids=[1],output_token_ids=[2]*15360,finish_reason='length')
    x=ev.resume(r)
    assert x['prefix']==r['output_token_ids'] and x['cap']-len(x['prefix'])==16384
    out=SimpleNamespace(token_ids=[3,4],finish_reason='stop')
    result=SimpleNamespace(prompt_token_ids=[1]+[2]*15360,outputs=[out])
    from w2s.w2s_pilot.backend import unpack
    assert unpack(x,result,SimpleNamespace(eos_token_id=4),{2,3,4})['output_token_ids']==[2]*15360+[3,4]
    with pytest.raises(ValueError):
        ev.resume(dict(r,output_token_ids=[2]))


def test_prefix_and_equal_question_weight():
    tok=SimpleNamespace(decode=lambda x,**kw: ''.join(map(chr,x)))
    for bad in ['</think>',r'\boxed{3}','Final answer: 3','Answer: 3','\0']:
        assert not rank.eligible(list(map(ord,bad+'a'*512)),512,tok,[0])
    assert rank.eligible(list(map(ord,'a'*512+'</think>')),512,tok,[0])
    assert not rank.eligible([2]*511,512,tok,[0])
    a=rank.compare([1,2],[0,1])
    assert a['auc']==.875 and a['margin']==1
    rows=[dict(id=i,correct=ok,weak=v,relation=v) for i,ok,v in
          [('a',True,2),('a',False,0),('a',False,0),('b',True,0),('b',False,2)]]
    stats=rank.aggregate(rows)['weak']
    assert stats['n']==2 and stats['auc']==.5 and stats['margin']==0
    assert rank.aggregate([])=={}


def test_scheduler_and_paired_report():
    s=queue.simulate(True)
    assert s['state']=='DONE' and s['jobs']==10 and s['warning_only'] and s['staggered']
    assert all(len(x.encode())<=15 and '_end_' not in x for x in s['titles'])
    assert queue.simulate(False)['jobs']==8
    a=[dict(id=str(i//2),strict_correct=v,semantic_correct=v) for i,v in enumerate([1,1,0,1])]
    b=[dict(x,strict_correct=False,semantic_correct=False) for x in a]
    z=report.contrast(a,b)['strict']
    assert z['n']==2 and z['pp']==75 and z['q']==1


def test_cpu_real_prefix_forward():
    import torch
    from test_w2s_delta import tiny
    (a,b,s),c,samples,actions,_ = tiny()
    s.eval()
    c.info = {'think_close_eos':{'S0':[2],'W0':[2]}}
    models = dict(W0=a,**{'W+':b},S0=s,D=s,CR=s,Q17=s,P17=s)
    tasks = [(dict(id='x',rep=i,correct=bool(i)),ps,pw,[7+i]*64) for i,(ps,pw,_) in enumerate(samples)]
    with torch.inference_mode():
        rows = rank.infer(tasks,models,c,dict(zip(('W0','S0'),actions)),dict(enumerate(range(64))),64)
    assert len(rows)==2 and all(r['polaris']==r['relation']==0 for r in rows)
    assert rank.aggregate(rows)['polaris']['auc']==.5


def test_atomic_summary(tmp_path):
    from w2s.w2s_delta.common import atomic,read
    records = [dict(id=f'{s}:{i}',stratum=s,strict_correct=i%2==0,semantic_correct=True,
                    low_vocab_collapse=False,truncated=False,tokens=42,prefix_tokens=0,semantic_status='integer',
                    unused_pool_match=s=='omni:3')
               for s,n in data.QUOTAS.items() for i in range(n)]
    for label in ['S0','CR100','D100']:
        atomic(tmp_path/('diag_'+label)/'scores.json',dict(pilot=records))
    report.refresh(tmp_path,dict(state='RUNNING',jobs={},sha='sha',pair17=True))
    out = read(tmp_path/'report.json')
    assert all(x['target'] for x in out['S0_strata'].values())
    assert out['panels']['pilot']['paired']['CR100-D100']['strict']['q']==0
    assert out['panels']['outside_pool']['models']['S0']['n']==120
    assert (tmp_path/'report.md').is_file() and not list(tmp_path.rglob('*.part'))
