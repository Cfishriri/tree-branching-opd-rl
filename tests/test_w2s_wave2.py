import math
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from test_w2s_delta import tiny
from scripts import w2s_wave2_queue as queue
from w2s.w2s_delta import engine, objective as obj
from w2s.w2s_delta.common import atomic, read
from w2s.w2s_pilot import backend, jobs, wave2 as wave


@pytest.mark.parametrize('role,idx', [('A',1),('B',2)])
def test_pure(role,idx,monkeypatch):
    models,c,samples,actions,maps = tiny()
    ref = obj.losses(models,c,samples,actions,1.,'bridge_calib',maps)[idx]
    monkeypatch.setattr(obj,'output',lambda *_:pytest.fail('Output term in pure arm'))
    losses = obj.losses(models,c,samples,actions,1.,role,maps)
    assert losses[0] is None and losses[3] is None
    torch.testing.assert_close(losses[idx],ref)
    params = [p for p in models[-1].parameters() if p.requires_grad]
    before = [p.clone() for p in params]
    opt = torch.optim.AdamW(params,lr=1e-5,betas=(.9,.95),weight_decay=.01)
    ledger = dict(alpha=1.,step=0,tokens=engine.BUDGET//20)
    m = engine.update(models,c,samples,actions,role,maps,1.,ledger,opt)
    assert m['output'] is m['kl'] is None and ledger['alpha']==1.
    assert m['lr']==pytest.approx(1e-5) and 0 < m['grad'] < math.inf
    assert any(not torch.equal(a,b) for a,b in zip(before,params))
    assert all(p.isfinite().all() for p in params)
    if role=='B':
        assert m['prompt_to_answer']['layer_pairs']==6 and m['within_answer']['layer_pairs']==0


def test_matching_and_lower_triangle():
    sizes = [k+j for k in [1,9,1,4,8,9,4,8] for j in (3,1,2,0)]
    src = obj.derangement(sizes)
    assert sorted(src)==list(range(32))
    assert all(i//4!=j//4 and sizes[i]==sizes[j] for i,j in enumerate(src))
    assert all(len({i//4 for i in src[k:k+4]})==1 for k in range(0,32,4))
    # Source has two question columns, two answer rows. Upper triangle is poison.
    source = torch.tensor([[1.,2.,99.,99.],[3.,4.,-5.,99.]])
    real = torch.ones(5,8).tril(2)
    mapped,zero = obj.remap(source,real)
    assert not zero and mapped[:, :3].min()>0 and mapped[:,3:].max()==0
    assert mapped[1,3]<0 and torch.equal(mapped,mapped.tril(2))
    torch.testing.assert_close(mapped.norm(),real.norm())
    for x,y in [(source*0,real),(source,real*0),(source[:0,:2],real),(source,real[:0,:3])]:
        value,zero = obj.remap(x,y)
        assert zero and value.shape==y.shape and not value.any()


def test_n_uses_own_d_and_global_sources(monkeypatch):
    models,c,basic,actions,maps = tiny()
    c.info = {'think_close_eos':{'S0':[2],'W0':[2]}}
    samples = [(([1,3+i],[1]),([1,4+i],[1]),[8+i,9,7,2]) for i in range(8) for _ in range(4)]
    # Five samples per microbatch splits problem groups; derangement must still use the full batch.
    pack = engine.pack
    monkeypatch.setattr(engine,'pack',lambda xs:pack(xs,30))
    opt = torch.optim.AdamW([p for p in models[-1].parameters() if p.requires_grad])
    ledger = dict(alpha=1.,step=0,tokens=0)
    expected = obj.losses(models,c,samples,actions,1.,'D')[0].item()
    m = engine.update(models,c,samples,actions,'N',maps,4.23,ledger,opt)
    assert m['output']==pytest.approx(expected,abs=1e-5) and m['weight']==4.23
    assert m['paired_count']==32 and m['mean_length_diff']==m['zero_signal_frac']==0
    assert m['first_microbatch_ratio']>0 and abs(m['first_microbatch_cosine'])<=1.00001
    assert m['prompt_to_answer']['layer_pairs']==96
    assert all(i//4!=j//4 for i,j in enumerate(m['source_indices']))


def test_j_reward_only_selection():
    torch.manual_seed(4)
    w,p,s,x = torch.randn(4,21,8)
    x.requires_grad_()
    heads = tuple(torch.randn(24,8) for _ in range(3))
    actions = (torch.arange(24),)*2
    args = ((w,p,s,x),heads,actions)
    total,_,kl,count = obj.output(*args,1.,True,4)
    reward = obj.output(*args,0.,True,4)[0]
    full = obj.output(*args,1.,False,4)[2]
    grad, = torch.autograd.grad(reward,x)
    all_grad, = torch.autograd.grad(total,x)
    assert count==3 and (grad.norm(dim=1)>0).sum()==3 and (all_grad.norm(dim=1)>0).all()
    torch.testing.assert_close(kl,full)


def test_schedule_and_failure():
    result = queue.simulate()
    assert result['order']==list(wave.JOBS) and result['same_gpu']=={'eval_J':2,'eval_B':3,'eval_A':0,'eval_N':1}
    assert all(len(t.encode())<=15 and '_end_' not in t for t in result['titles'])
    rows = [dict(uuid=f'GPU-{i}',used=2048*2**20,pids=[],reserved=True) for i in range(4)]
    rows[0]['pids'] = [17]
    rows[2]['used'] += 1
    children = {}
    def start(job,gpu,uuid,fd):
        child = SimpleNamespace(pid=gpu+30,code=None)
        child.poll = lambda:child.code
        children[job] = child
        return child
    q = queue.Queue(rows.__getitem__,start,lambda _:True,lambda _:False,lambda _:True,
                    lambda _:pytest.fail(),lambda x:x,lambda _:None)
    q.tick()
    assert list(q.running)==[1,3] and len(q.state['waiting'])==2
    rows[0]['pids'] = []
    rows[2]['used'] -= 1
    q.tick()
    children['train_J'].code = 1
    q.tick()
    assert q.state['jobs']['train_J']['state']=='FAILED' and q.running[0][0]=='train_A'
    assert q.state['jobs']['eval_J']['state']=='BLOCKED' and not q.state['retry']
    assert 'eval_B' in q.pending and 'eval_J' not in q.pending
    for f in (Path(queue.__file__),Path(wave.__file__),Path('scripts/wake_w2s_wave2_jban_r01.sh')):
        assert 'dynamic_gpu_claims' not in f.read_text(encoding='utf8')


def test_train_and_publish(tmp_path,monkeypatch):
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    from safetensors import safe_open
    from copy import deepcopy
    models,contract,samples,actions,maps = tiny()
    base = Qwen3ForCausalLM(models[-1].config).eval().requires_grad_(False)
    monkeypatch.setattr(engine,'load',lambda key,device='cpu':deepcopy(base) if key=='S0' else models[int(key=='W+')])
    monkeypatch.setattr(wave,'TMP',tmp_path/'tmp')
    monkeypatch.setattr(wave,'RUN',tmp_path/'run')
    wave.TMP.mkdir()
    monkeypatch.setattr(engine,'CACHE',tmp_path)
    monkeypatch.setattr(engine,'BUDGET',128)
    monkeypatch.setattr(wave,'BUDGET',128)
    atomic(tmp_path/'train.json',[{'id':i,'text':str(i)} for i in range(8)])
    monkeypatch.setattr(engine,'paired',lambda *_:samples[0][:2])
    monkeypatch.setattr(engine,'generate',lambda *args,**kw:[[9] for _ in range(32)])
    monkeypatch.setattr(engine,'evaluate',lambda *_:pytest.fail('No HF evaluation'))
    tok = AutoTokenizer.from_pretrained('tmp/wdelta_fixtures/S0',local_files_only=True)
    contract.tok = {'S0':tok}
    contract.actions = {'S0':list(range(64)),'W0':list(range(64))}
    path = wave.RUN/'train_B'
    path.mkdir(parents=True)
    engine.train(path,contract,'B','test',calibration=(1.,None),publish=wave.merge)
    assert not list(path.glob('dev_*')) and not (path/'final').exists()
    for mark in (25,50,75):
        snap = torch.load(path/f'ckpt_{mark}.pt',map_location='cpu',weights_only=True)
        assert set(snap)=={'adapter','ledger'} and snap['ledger']['tokens']==128*mark//100
    assert not list(wave.TMP.glob('*.part')) and (path/'latest.pt').is_file()
    merged = wave.merged('B','test')
    with safe_open(merged/'model.safetensors',framework='pt',device='cpu') as f:
        assert all(f.get_slice(k).get_dtype()=='BF16' for k in f.keys())
    assert Qwen3ForCausalLM.from_pretrained(merged,local_files_only=True).config.vocab_size==64
    with pytest.raises(ValueError):
        wave.merged('B','wrong')


def test_out_of_order_v1(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'vllm.sampling_params',SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=3)))
    class Core:
        def __init__(self):
            self.requests = []
        def add_request(self,key,prompt,params):
            assert params.output_kind==3 and key==f'fresh-{prompt}'
            self.requests.append(SimpleNamespace(request_id=key,finished=True))
        def has_unfinished_requests(self):
            return bool(self.requests)
        def step(self):
            return [self.requests.pop()]
    blocks = list(backend.completed_blocks(Core(),range(5),[SimpleNamespace() for _ in range(5)],[3,2],tmp_path))
    assert [i for i,_ in blocks]==[1,0] and [r.request_id for r in blocks[1][1]]==['fresh-0','fresh-1','fresh-2']


def test_weak_template_and_report(tmp_path,monkeypatch):
    groups = [['aime26:1'],['hmmt26:1']]
    monkeypatch.setattr(wave,'FRESH',{'aime26':1,'hmmt26':1})
    monkeypatch.setattr(wave,'CACHE',tmp_path)
    monkeypatch.setattr(wave,'RUN',tmp_path)
    monkeypatch.setattr(wave,'finish',lambda *_:None)
    atomic(tmp_path/'pilot_c_blocks.json',groups)
    for name in wave.FRESH:
        atomic(tmp_path/(name+'.json'),[dict(id=name+':1',text='question')])
    monkeypatch.setattr(jobs,'request',lambda tok,row,rep,cap:(tok,rep,cap))
    @contextmanager
    def mock_engine(arm,length,**kwargs):
        assert arm=='W+' and length==36864 and kwargs['model'] is None
        def batch(path,rows,reqs,sizes):
            assert reqs==[('weak',0,31744)]*2 and sizes==[1,1]
            for i in [2,1]:
                atomic(path/f'block-{i:02}.summary.json',[dict(id=rows[i-1]['id'],rep=0,tokens=6,
                       strict_correct=False,legacy_correct=True,truncated=False)])
        yield batch,SimpleNamespace(tok={'W0':'weak','W+':'other','S0':'strong'})
    monkeypatch.setattr(backend,'engine',mock_engine)
    wave.evaluate('eval_2026_Wp','sha')
    baseline = {k:{} for k in ('S0','D','CA','CR','W0','Wp')}
    wave.refresh(tmp_path,dict(state='RUNNING',sha='sha',jobs={}),groups,baseline)
    data = read(tmp_path/'report.json')['main']
    assert data['Wp']['aime26']['legacy']==1 and data['Wp']['hmmt26']['strict']==0
    assert not list(tmp_path.rglob('*.part')) and (tmp_path/'report.md').is_file()
