import ast
import json
from pathlib import Path
from types import ModuleType

import pytest

NB = Path('colab/W2S_AIME24_25_Avg32_Step100_Colab_A100_80G.ipynb')


@pytest.fixture(scope='module')
def sm():
    obj = json.loads(NB.read_text(encoding='utf-8'))
    mod = ModuleType('aime')
    for cell in obj['cells']:
        if cell['cell_type']=='code':
            code = ''.join(cell['source'])
            compile(code,str(NB),'exec')
            if code.startswith('WORKER_SOURCE ='):
                exec(compile(ast.literal_eval(ast.parse(code).body[0].value),'aime_worker.py','exec'),mod.__dict__)
    return mod


def test_original_parquet_and_seeds(sm):
    from w2s.w2s_delta.assets import SOURCES
    from w2s.w2s_delta.evaluation import seeded
    from w2s.w2s_delta.tokens import prompt
    from transformers import AutoTokenizer
    p = Path('tmp/aime_colab')
    if not (p/'aime24').is_dir():
        pytest.skip('optional locally cached HF parquets unavailable')
    for panel,(repo,rev,path,_,_) in sm.SOURCES.items():
        assert (repo,rev,[path])==SOURCES[panel]
    rows = sm.requests(sm.load_questions(p))
    assert len(rows)==1920 and len({r['seed'] for r in rows.values()})==1920
    assert all(r['seed']==seeded('20261216:'+k) and 0<=int(r['gold'])<=999 for k,r in rows.items())
    orig = Path('tmp/w2s_rd_scores_20261217.json')
    if orig.exists():
        old = json.loads(orig.read_text(encoding='utf-8'))['scores']['W0']['aime']
        assert len(old)==120 and all(rows[r['id']+':'+str(r['rep'])]['seed']==r['seed'] for r in old)
    for folder,teacher in [(Path('tmp/sm_colab'),False),(p/'W0',True),(p/'JustRL',True)]:
        if (folder/'tokenizer.json').exists():
            t = AutoTokenizer.from_pretrained(folder,local_files_only=True)
            assert len(sm.actions(t,teacher))==151646
            for r in list(rows.values())[:60]:
                assert sm.prompt(t,r['text'])==prompt(t,r['text'])[0]


def test_milestones_and_resume(sm,tmp_path):
    q = {f'{p}:{i}':dict(panel=p,qid=i,text='x',gold='42') for p in sm.SOURCES for i in range(30)}
    rows = sm.requests(q)
    plan = sm.schedule(rows,False)
    assert [a for a,group in plan]==['D100','CR100','S0']*4
    extended = sm.schedule(rows,True)
    assert extended[:12]==plan and {x[0] for x in extended[12:]}=={'W0','W+'}
    for arm in sm.ARMS:
        keys = [key for a,g in extended if a==arm for key in g]
        assert len(keys)==len(set(keys))==1920
        assert [int(k.split(':')[-1]) for k in keys]==[r for r in range(32) for _ in range(60)]
    db = sm.Store(tmp_path/'local',tmp_path/'drive','test',rows)
    def sample(key,correct):
        return dict(id=key,seed=rows[key]['seed'],tokens=2,prompt_token_ids=[1],output_token_ids=[2,151645],
                    strict=correct,review=correct,truncated=False)
    for arm,group in plan[:3]:
        seq = [sample(k,arm=='CR100' and rows[k]['rep']==0) for k in reversed(group)]
        db.commit(arm,seq if arm!='S0' else seq[1:])
    assert sm.closed(db.scores)==7
    db = sm.Store(tmp_path/'new',tmp_path/'drive','test',rows)
    todo = [k for k in group if k not in db.scores['S0']]
    assert todo==[group[-1]]
    db.commit('S0',[sample(todo[0],False)])
    assert sm.closed(db.scores)==8
    with pytest.raises(ValueError):
        db.commit('S0',[sample(todo[0],False)])
    db.report(.6,False)
    out = json.loads((db.drive/'summary.json').read_text(encoding='utf8'))
    assert out['closed_k']==8 and out['milestones']['8']['closed'] and not out['milestones']['16']['closed']
    v = out['milestones']['8']['panels']['combined']['strict']
    assert v['models']['CR100']['avg']==.125 and v['pairs']['CR100-D100']['n']==60
    assert v['pairs']['CR100-D100']['ci95']==[.125,.125]
    assert out['milestones']['8']['panels']['aime25']['strict']['models']['D100']['n']==30
    assert not out['milestones']['16']['panels']['combined']['strict']['models']


def test_exact_paired_permutation(sm):
    import itertools
    for d in [[1,1,-2,0,2],[0]*3,[1]*8+[-1]*2,[8,4,4]]:
        p = sum(abs(sum(v*s for v,s in zip(d,signs)))>=abs(sum(d)) for signs in itertools.product([-1,1],repeat=len(d)))/2**len(d)
        assert sm.paired(d,8)['p']==p


def test_refill_out_of_order_and_legal_actions(sm,monkeypatch):
    import sys
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    class Engine:
        def __init__(self,**options):
            assert options['max_num_seqs']==128 and not options['enable_prefix_caching']
            self.llm_engine = self
            self.live = {}
            self.first = True
        def add_request(self,k,p,params):
            assert len(self.live)<128 and p['prompt_token_ids']==[params.seed]
            assert params.temperature==.7 and params.max_tokens==31744 and params.top_k==-1 and params.top_p==.95
            self.live[k] = p
        def step(self):
            if self.first:
                assert len(self.live)==128
                self.first=False
            k = next(reversed(self.live))
            result = SimpleNamespace(finish_reason='stop',token_ids=[8,151645])
            return [SimpleNamespace(request_id=k,finished=True,outputs=[result],**self.live.pop(k))]
        def has_unfinished_requests(self):
            return bool(self.live)
    fake = SimpleNamespace(__version__='0.11.0',LLM=Engine,TokensPrompt=dict,SamplingParams=SimpleNamespace)
    monkeypatch.setitem(sys.modules,'vllm',fake)
    monkeypatch.setitem(sys.modules,'vllm.sampling_params',SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=1)))
    monkeypatch.setenv('VLLM_USE_FLASHINFER_SAMPLER','0')
    monkeypatch.setattr(sm.shutil,'which',lambda _: 'ninja')
    monkeypatch.setattr(sm,'actions',lambda _,teacher: [8,151645])
    monkeypatch.setattr(sm,'prompt',lambda tok,text: [int(text)])
    tok = SimpleNamespace(eos_token_id=151645,decode=lambda *a,**kw: '</think>\\boxed{42}')
    monkeypatch.setattr(AutoTokenizer,'from_pretrained',lambda *a,**kw: tok)
    chunks = []
    items = [(str(i),dict(seed=i,gold='42',text=str(i),rep=i//60,panel='aime24',qid=i%30)) for i in range(480)]
    sm.generate(Path('model'),items,60,.7,SimpleNamespace(send=chunks.append,close=lambda:None))
    assert [len(b) for b,_ in chunks]==[60]*8
    assert {r['id'] for b,_ in chunks for r in b if r['strict']} == {k for k,_ in items}
