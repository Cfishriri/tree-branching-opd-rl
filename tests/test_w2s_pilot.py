import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import get_peft_model_state_dict
from transformers import Qwen3Config, Qwen3ForCausalLM

from scripts import w2s_pilot_vllm_queue as queue
from scripts.w2s_pilot_vllm_queue import Queue, simulate, title
from w2s.w2s_delta.common import MODELS, atomic, read
from w2s.w2s_delta.engine import adapter
from w2s.w2s_delta.objective import relational
from w2s.w2s_pilot import backend, jobs, latent, report
from w2s.w2s_pilot.assets import blocks
from w2s.w2s_pilot.common import JOBS, stop


def test_native_sampler_and_path(monkeypatch):
    wake = (Path(__file__).parents[1]/'scripts/wake_w2s_pilot_vllm_r03.sh').read_text()
    assert 'export VLLM_USE_FLASHINFER_SAMPLER=0' in wake
    assert 'export PATH="'+queue.BIN_PATH+':$PATH"' in wake
    monkeypatch.setenv('PATH',queue.BIN_PATH+':/usr/bin')
    monkeypatch.setenv('VLLM_USE_FLASHINFER_SAMPLER','0')
    monkeypatch.setattr(queue.shutil,'which',lambda name:'/bin/ninja')
    queue.check_sampler_env()
    monkeypatch.setenv('VLLM_USE_FLASHINFER_SAMPLER','1')
    with pytest.raises(ValueError):
        queue.check_sampler_env()
    monkeypatch.setenv('VLLM_USE_FLASHINFER_SAMPLER','0')
    monkeypatch.setattr(queue.shutil,'which',lambda name:None)
    with pytest.raises(ValueError):
        queue.check_sampler_env()


def test_verified_context_before_model_import(monkeypatch):
    events = []
    driver = SimpleNamespace(cuInit=lambda _:0,cuDeviceGet=lambda *_:0,cuDeviceGetUuid=lambda *_:0,
                             cuDevicePrimaryCtxRetain=lambda *_:events.append('retain') or 0,
                             cuDevicePrimaryCtxRelease_v2=lambda *_:None)
    monkeypatch.setattr(queue.ctypes,'CDLL',lambda _:driver)
    monkeypatch.setattr(queue.atexit,'register',lambda *_:events.append('release_on_exit'))
    with pytest.raises(ValueError):
        queue.check_visible_uuid('GPU-incorrect')
    assert events == []
    queue.check_visible_uuid('GPU-00000000-0000-0000-0000-000000000000')
    assert events == ['retain','release_on_exit']


def test_premerged_only_and_hash_audit(tmp_path,monkeypatch):
    from w2s.w2s_pilot import premerge
    monkeypatch.setattr(backend,'MERGED',tmp_path)
    monkeypatch.setattr(backend,'weights',lambda *_:pytest.fail('No worker merge'))
    for key,path in MODELS.items():
        assert backend.model_path(key) == path
    for arm in ('D','CR','CA'):
        folder = tmp_path/arm
        folder.mkdir()
        for name in ('config.json','tokenizer.json','tokenizer_config.json','model.safetensors'):
            (folder/name).write_bytes(b'abcdefgh')
        files = premerge.inventory(folder)
        assert backend.model_path(arm) == folder
        premerge.verify_files(folder,files)
        (folder/'model.safetensors').write_bytes(b'12345678')
        with pytest.raises(ValueError):
            premerge.verify_files(folder,files)
        (folder/'model.safetensors').unlink()
        with pytest.raises(ValueError):
            backend.model_path(arm)


def test_queue_and_stop(tmp_path):
    assert simulate()['state'] == 'DONE'
    assert len(JOBS) == 12 and len(set(map(title, JOBS))) == 12
    assert all(len(title(j).encode()) <= 15 and '_end_' not in title(j) for j in (*JOBS, 'queue'))
    q = Queue([0], lambda _: dict(uuid='GPU-x', used=0, pids=[7]),
              lambda *_: pytest.fail(), lambda _: True, lambda _: pytest.fail())
    q.tick()
    assert not q.running and q.tick(stop=True)
    atomic(tmp_path/'STOP', '1')
    with pytest.raises(InterruptedError):
        stop(tmp_path)
    assert not list(tmp_path.glob('*.part'))


def test_idle_cards_ignore_stale_claims():
    rows = [dict(uuid=f'GPU-{g}',used=2048*2**20,pids=[],reserved=True) for g in range(4)]
    rows[0]['pids'] = [17]
    rows[2]['used'] += 1
    leases = []
    q = Queue(range(4),rows.__getitem__,lambda *_:SimpleNamespace(pid=123),lambda _:True,leases.append)
    q.tick()
    assert leases == ['GPU-1','GPU-3'] and list(q.running) == [1,3]
    assert 'reserved' not in q.state


def test_recheck_and_failed_s0():
    gpu = dict(uuid='GPU-x',used=0,pids=[])
    snapshots = iter([gpu,dict(gpu,pids=[42])])
    q = Queue([0],lambda _:next(snapshots),lambda *_:pytest.fail(),lambda _:True,lambda _:1,lambda _:None)
    q.tick()
    assert not q.running and not q.held
    q.snapshot = lambda _:gpu
    q.start = lambda *_:SimpleNamespace(pid=123,poll=lambda:1)
    q.tick()
    q.tick()
    assert q.state['jobs']['pilot_A']['state'] == 'BLOCKED'
    assert q.running[0][0] == 'eval_D' and 'pilot_B' in q.pending


def test_cpu_lora_logits():
    torch.set_num_threads(2)
    cfg = Qwen3Config(vocab_size=64, hidden_size=24, num_attention_heads=2, num_key_value_heads=1,
                      head_dim=12, num_hidden_layers=2, intermediate_size=48, eos_token_id=2)
    base = Qwen3ForCausalLM(cfg).eval()
    clone = Qwen3ForCausalLM(cfg)
    clone.load_state_dict(base.state_dict())
    model = adapter(base).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if 'lora_B' in name:
                p.normal_(0, .025)
        ids = torch.tensor([[1, 5, 8, 7]])
        expected = model(ids).logits
        weights = get_peft_model_state_dict(model)
        assert not torch.allclose(expected, clone(ids).logits)
        merged = backend.restore_adapter(clone, weights).merge_and_unload(safe_merge=True).eval()
        torch.testing.assert_close(expected, merged(ids).logits, atol=1e-4, rtol=0)


def test_strict_and_exact_prefix(monkeypatch):
    tok = SimpleNamespace(eos_token_id=9, decode=lambda ids, **_: ('</think>' if 7 in ids else '')+r'\boxed{2}')
    row = dict(id='x', text='q', gold=['2'])
    monkeypatch.setattr(backend, 'grade', lambda text, row: (True, 'passed'))
    for ids, reason, good in [([1, 7, 9], 'stop', True), ([1, 9], 'stop', False), ([7, 1], 'length', False)]:
        raw = dict(id='x', rep=0, output_token_ids=ids, finish_reason=reason)
        record = backend.score(tok, row, raw)
        assert record['strict_correct'] == good and record['legacy_correct']
    params = SimpleNamespace(LLM=None, TokensPrompt=dict, SamplingParams=lambda **kw: kw)
    request = dict(id='x', rep=0, prompt_token_ids=[3, 4], prefix=[7, 1], cap=6)
    prompt, sp = backend.inputs(params, request, tok, [1, 7, 9])
    assert prompt['prompt_token_ids'] == [3, 4, 7, 1] and sp['max_tokens'] == 4
    assert sp['allowed_token_ids'] == [1, 7, 9] and sp['top_k'] == -1
    assert backend.inputs(params, request, tok, [1, 7, 9])[1]['seed'] == sp['seed']
    result = SimpleNamespace(prompt_token_ids=[3, 4, 7, 1], outputs=[SimpleNamespace(token_ids=[1, 9], finish_reason='stop')])
    raw = backend.unpack(request, result, tok, {1, 7, 9})
    assert raw['output_token_ids'] == [7, 1, 1, 9]
    with pytest.raises(ValueError):
        backend.unpack(request, result, tok, {7, 9})
    result.prompt_token_ids.pop()
    with pytest.raises(ValueError):
        backend.unpack(request, result, tok, {1, 7, 9})


def test_blocks_and_partial_report(tmp_path):
    groups = blocks([f'a:{i}' for i in range(30)], [f'h:{i}' for i in range(33)])
    assert [len(g) for g in groups] == [8]*7+[7]
    assert len(set(sum(groups, []))) == 63 and all({s[0] for s in g} == {'a','h'} for g in groups)
    state = dict(sha='test', jobs={}, state='RUNNING')
    for arm in ('CR','D','CA','S0'):
        vals = [dict(id=i, rep=0, strict_correct=arm == 'CR', legacy_correct=True, tokens=5000,
                     truncated=False) for i in groups[0]]
        atomic(tmp_path/('pilot_C_'+arm)/'block-01.summary.json', vals)
        report.refresh(tmp_path, state, groups)
        c = read(tmp_path/'report.json')['pilot_C']
        assert c['blocks'] == (1 if arm == 'S0' else 0)
    assert c['paired']['CR-D']['improved'] == 8 and c['models']['CR']['curve']['4096'] == 0
    assert (tmp_path/'report.md').exists() and not list(tmp_path.glob('*.part'))


def test_relations_exact_causality_and_mismatch():
    x, y, z, u = torch.randn(4, 9, 8)
    r = [latent.gram([t], 3) for t in (x, y, z, u)]
    target, change = r[1]-r[0], r[3]-r[2]
    m = latent.measure(change, target, 3, [32, 64, 96, 2048, 2080, 2112])
    assert m['all/all']['mse'] == pytest.approx(relational((x,y,z,u), 3).item(), abs=1e-6)
    assert m['0-2K/PA']['pairs'] == 12 and m['2K-8K/AA']['pairs'] == 9
    assert latent.measure(target, target, 3, [32]*6)['all/all']['gain'] == pytest.approx(1.)
    assert latent.measure(target*0, target, 3, [32]*6)['all/all']['gain'] == pytest.approx(0.)
    bad = target.clone()
    bad[:,0,3:] = 1000
    assert latent.measure(change, bad, 3, [32]*6)['all/all']['mse'] == m['all/all']['mse']
    obj = dict(anchors=3,steps=[32]*6,vector_mse={},target=target,D=change*0,CR=target,CA=target)
    records = latent.diagnostics({'x':obj,'y':dict(obj,target=-target,CR=-target)})
    info = latent.summarize(records)
    assert info['common/all/all']['CR-D_mse']['delta'] < 0
    assert info['permuted/all/all']['CR-D_mse']['delta'] > 0


def test_b_partitions_and_flips():
    def row(i, end, passed):
        return dict(id=i, rep=0, tokens=4000 if end else 8192, truncated=not end,
                    strict_correct=passed, legacy_correct=passed)
    old = {'D': {i:row(i, i==1, i==1) for i in range(3)},
           'CR': {i:row(i, i==0, i==0) for i in range(3)}}
    one, both = jobs.partition(old)
    assert set(one) == {0,1} and both == [2]
    new = {a:dict(v) for a,v in old.items()}
    new['D'][0] = dict(row(0, True, True), tokens=13000)
    new['CR'][1] = dict(row(1, True, False), tokens=20000)
    pair = report.continuation(old, new, one)
    assert pair['curve']['8192']['pp'] == 0 and pair['curve']['16384']['pp'] == -50
    assert pair['flips']['CR_only']['both'] == 1


def test_b_engine_before_original(tmp_path,monkeypatch):
    events = []
    monkeypatch.setattr(jobs,'RUN',tmp_path)
    monkeypatch.setattr(jobs,'CACHE',tmp_path)
    atomic(tmp_path/'dev.json',[dict(id='x')])
    @contextmanager
    def engine(arm, length):
        assert (arm,length) == ('D',36864)
        events.append('loaded')
        def generate(path,rows,requests):
            assert path.name == 'B1-D' and len(requests[0]['prefix']) == 8192
            events.append('generate')
        yield generate,SimpleNamespace(tok={'S0':None})
    def original(c):
        events.append('original')
        return {'D':{'x':dict(truncated=True)},'CR':{'x':dict(truncated=False)}},{'D':{'x':[1]*8192}}
    monkeypatch.setattr(backend,'engine',engine)
    monkeypatch.setattr(jobs,'original',original)
    monkeypatch.setattr(jobs,'request',lambda *args:dict(prefix=args[-1]))
    jobs.b_stage('D1')
    assert events == ['loaded','original','generate']
    assert read(tmp_path/'pilot_B/plan.json')['one'] == ['x']


def test_vllm_batch_raw_and_publication(tmp_path,monkeypatch):
    tok = SimpleNamespace(eos_token_id=9,decode=lambda *args,**kw:r'</think>\boxed{2}')
    c = SimpleNamespace(tok={'S0':tok},actions={'S0':[1,7,9]})
    class LLM:
        def __init__(self,**kw):
            assert kw['max_model_len'] == 36864 and kw['gpu_memory_utilization'] == .88
        def generate(self,prompts,sampling_params,use_tqdm):
            return [SimpleNamespace(prompt_token_ids=p['prompt_token_ids'],
                                    outputs=[SimpleNamespace(token_ids=[7,9],finish_reason='stop')]) for p in prompts]
    api = SimpleNamespace(__version__='0.11.0',LLM=LLM,TokensPrompt=dict,SamplingParams=lambda **kw:kw)
    monkeypatch.setitem(sys.modules,'vllm',api)
    monkeypatch.setattr('w2s.w2s_delta.tokens.contract',lambda:c)
    monkeypatch.setattr(backend,'grade',lambda *_:(True,'passed'))
    monkeypatch.setattr(backend,'time',SimpleNamespace(monotonic=lambda:1.0))
    with backend.engine('S0',36864) as (batch,loaded):
        assert loaded is c
        rows = batch(tmp_path/'block-01',[dict(id='q')],
                     [dict(id='q',rep=0,prompt_token_ids=[5,6],prefix=[1],cap=32768)])
    assert read(tmp_path/'block-01.raw.json')['records'][0]['output_token_ids'] == [1,7,9]
    assert rows[0]['strict_correct'] and read(tmp_path/'block-01.summary.json') == rows
    assert backend.has_box(r'\boxed{\frac{2}{3}}') and not backend.has_box(r'\boxed{\frac{2}{3}')


def test_six_model_forward():
    torch.set_num_threads(2)
    cfg = Qwen3Config(vocab_size=64,hidden_size=16,num_attention_heads=2,num_key_value_heads=1,
                      head_dim=8,num_hidden_layers=3,intermediate_size=32,eos_token_id=2)
    models = {k:Qwen3ForCausalLM(cfg).eval() for k in ('S0','W0','W+','CR','CA','D')}
    models['D'] = models['S0']
    c = SimpleNamespace(info={'think_close_eos':{'S0':[2,3,4],'W0':[2,3,4]}},translate=list)
    p = ([1,6,7],[1,2])
    with torch.inference_mode():
        r, = latent.extract(models,[(torch.eye(16),torch.eye(16))]*3,c,[(p,p,[8]*36+[3,2])])
    assert r['steps'] == [32,36] and r['D'].abs().max() == 0 and r['target'].shape == (3,2,4)
