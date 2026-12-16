from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import w2s_pilot_vllm_queue as queue
from w2s.w2s_delta.common import atomic, read
from w2s.w2s_delta.evaluation import seeded
from w2s.w2s_pilot import backend, common, jobs, qwen8
from w2s.w2s_pilot.assets import blocks


def test_q8_schedule():
    sim = queue.simulate(qwen8.JOBS)
    assert sim['state'] == 'DONE' and sim['leases'] == 4 and sim['staggered'] and sim['warning_only']
    assert sim['first_wave'] == ['q8_c_h1','q8_c_h2','q8_dev_human','q8_math500']
    assert sim['order'] == sim['first_wave']+['q8_aime2425']
    assert sim['titles'] == ['w2s_q8_c1','w2s_q8_c2','w2s_q8_dev','w2s_q8_math','w2s_q8_aime']
    assert all(len(t.encode()) <= 12 and '_end_' not in t for t in sim['titles']+[qwen8.QUEUE_TITLE])
    assert qwen8.RUN != common.RUN and qwen8.TMP != common.TMP
    assert 'dynamic_gpu_claims' not in Path(queue.__file__).read_text()
    row = dict(uuid='GPU-1',used=0,pids=[],reserved=True)
    q = queue.Queue([1],lambda _:row,lambda *_:SimpleNamespace(pid=42),lambda _:True,
                    lambda _:1,lambda _:None,jobs=qwen8.JOBS)
    q.tick()
    assert q.running[1][0] == 'q8_c_h1'


def test_q8_worker_profile(tmp_path,monkeypatch):
    monkeypatch.setattr(qwen8,'RUN',tmp_path)
    monkeypatch.setattr(qwen8,'TMP',tmp_path/'scratch')
    def spawn(cmd,**kwargs):
        assert cmd[0] == 'w2s_q8_math' and cmd[-5:] == ['--qwen3-8b','--worker','q8_math500','--gpu','3']
        assert kwargs['pass_fds'] == (11,12)
        env = kwargs['env']
        assert env['TMPDIR'] == str(tmp_path/'scratch/q8_math500') and env['PILOT_UUID'] == 'GPU-3'
        assert env['CUDA_VISIBLE_DEVICES'] == '3'
    monkeypatch.setattr(queue.subprocess,'Popen',spawn)
    queue.spawn('q8_math500',3,'GPU-3',11,12,qwen8)


def test_q8_blocks_and_report(tmp_path,monkeypatch):
    groups = blocks([f'aime26:{i}' for i in range(30)],[f'hmmt26:{i}' for i in range(33)])
    monkeypatch.setattr(jobs,'CACHE',tmp_path)
    monkeypatch.setattr(qwen8,'RUN',tmp_path)
    atomic(tmp_path/'pilot_c_blocks.json',groups)
    for name in ('aime26','hmmt26'):
        atomic(tmp_path/(name+'.json'),[dict(id=k,text=k) for k in sum(groups,[]) if k.startswith(name)])
    monkeypatch.setattr(jobs,'prompt',lambda *_:([1],{}))
    seen = {}
    @contextmanager
    def engine(arm,length,*,model,run):
        assert model == qwen8.MODEL and arm == 'S0' and length == 36864 and run == tmp_path
        tok = SimpleNamespace(eos_token_id=9)
        api = SimpleNamespace(TokensPrompt=dict,SamplingParams=lambda **kw:kw)
        def generate(path,rows,reqs):
            scored = []
            for req in reqs:
                _,params = backend.inputs(api,req,tok,[1,9])
                k = req['id']
                assert k not in seen and params['max_tokens'] == 31744
                seen[k] = params['seed']
                scored.append(dict(id=k,rep=0,strict_correct=path.parent.name=='q8_c_h1',
                                   legacy_correct=True,truncated=False,tokens=7000))
            atomic(path.with_suffix('.summary.json'),scored)
            return scored
        yield generate,SimpleNamespace(tok={'S0':tok})
    monkeypatch.setattr(backend,'engine',engine)
    state = dict(sha='test',jobs={},state='RUNNING')
    for job,n in [('q8_c_h2',31),('q8_c_h1',63)]:
        qwen8.execute(job,'test')
        qwen8.refresh(tmp_path,state,groups)
        c = read(tmp_path/'report.json')['pilot_C']
        assert c['combined']['n'] == n and len(seen) == n
    assert seen == {k:seeded(f'20261216:{k}:0') for k in sum(groups,[])}
    assert list(c['blocks']) == [str(i) for i in range(1,9)]
    assert c['combined']['strict'] == pytest.approx(32/63)
    assert c['combined']['curve']['6144'] == 0 and c['combined']['curve']['8192'] == pytest.approx(32/63)
    assert [read(tmp_path/'report.json')['main'][p]['n'] for p in ('aime26','hmmt26')] == [30,33]
    for name,(count,_,_) in common.PANELS.items():
        atomic(tmp_path/(name+'.json'),[dict(id=f'{name}:{i}',text='q') for i in range(count)])
    @contextmanager
    def panels(arm,length,*,model,run):
        assert length == 20480 and model == qwen8.MODEL and run == tmp_path
        def generate(path,rows,reqs):
            assert len(reqs) <= 128
            return [dict(id=r['id'],rep=r['rep'],strict_correct=r['rep']==0,legacy_correct=True,
                         truncated=False,tokens=r['cap']) for r in reqs]
        yield generate,SimpleNamespace(tok={'S0':None})
    monkeypatch.setattr(backend,'engine',panels)
    for job in qwen8.PANEL_JOBS:
        qwen8.execute(job,'test')
    qwen8.refresh(tmp_path,dict(state,state='DONE'),groups)
    main = read(tmp_path/'report.json')['main']
    assert set(main) == set(common.PANELS)|{'aime26','hmmt26'}
    assert all(main[p]['strict'] == .5 and main[p]['attempts'] == 60 for p in ('aime24','aime25'))
    assert not list(tmp_path.rglob('*.part'))


def test_q8_panel_split_and_stop(tmp_path,monkeypatch):
    assert qwen8.PANEL_JOBS == {'q8_dev_human':('dev','human'),'q8_math500':('math500',),
                                 'q8_aime2425':('aime24','aime25')}
    assert sorted(sum(qwen8.PANEL_JOBS.values(),())) == sorted(common.PANELS)
    monkeypatch.setattr(qwen8,'RUN',tmp_path)
    atomic(tmp_path/'STOP','')
    with pytest.raises(InterruptedError):
        qwen8.execute('q8_math500','test')
    assert not (tmp_path/'q8_math500').exists()
