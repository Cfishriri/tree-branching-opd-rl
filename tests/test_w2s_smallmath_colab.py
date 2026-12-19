"""Focused CPU tests for the code that is actually shipped in the single notebook."""
import ast
import json
from pathlib import Path
from types import ModuleType

import pytest

NB = Path('colab/W2S_SmallMath_Step100_Colab_A100_80G.ipynb')


@pytest.fixture(scope='module')
def sm():
    obj = json.loads(NB.read_text(encoding='utf-8'))
    assert obj['nbformat'] == 4
    module = ModuleType('smallmath')
    for cell in obj['cells']:
        if cell['cell_type'] != 'code':
            continue
        code = ''.join(cell['source'])
        compile(code, str(NB), 'exec')
        if code.startswith('WORKER_SOURCE ='):
            src = ast.literal_eval(ast.parse(code).body[0].value)
            exec(compile(src, 'sm_worker.py', 'exec'), module.__dict__)
    return module


def test_pinned_public_split_and_seeds(sm):
    from w2s.w2s_delta.evaluation import seeded
    from w2s.w2s_delta.tokens import prompt
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    root = Path('tmp/sm_colab')
    if not (root/'smallmath.parquet').exists():
        pytest.skip('optional pinned public parquet and HF tokenizer not cached')
    assert sm.digest(root/'smallmath.parquet') == sm.DATA_SHA
    ids = sm.split(pq.read_table(root/'smallmath.parquet').to_pylist())
    assert len(ids) == 600
    pilot = {k for k, v in ids.items() if v['panel'] == 'pilot96'}
    orig = Path('tmp/w2s_rd_scores_20261217.json')
    if orig.exists():
        assert pilot == {x for x in json.loads(orig.read_text(encoding='utf-8'))['order'] if x.startswith('sm:')}
    assert all(v['seed'] == seeded(f'20261216:{k}:0') for k,v in ids.items())
    assert [len(g) for _,g in sm.schedule(ids,'sealed484_then_rest116')] == [484]*3 + [116]*3
    for mode in ['sealed484_then_rest116','full600_dcr_then_s0']:
        pairs = [(a,k) for a, group in sm.schedule(ids,mode) for k in group]
        assert len(pairs) == len(set(pairs)) == 1800
    if (root/'tokenizer.json').exists():
        tok = AutoTokenizer.from_pretrained(root,local_files_only=True)
        assert len(sm.actions(tok)) == 151646
        for row in list(ids.values())[:4]:
            assert sm.prompt(tok,row['text']) == prompt(tok,row['text'])[0]


def test_grading_and_stats(sm):
    for suffix in ['**Final Answer:**\n\n$$\\boxed{42}$$','Answer:\n42','\\[\n42\n\\]','42.']:
        labels = sm.grade('7</think>\n'+suffix, True, '42')
        assert labels['review'] and labels['strict'] == ('boxed' in suffix)
    for text in ['</think>Answer: 41 or 42','42','</think>\\boxed{41} or \\boxed{42}',
                 '</think>Answer: 13\n42','</think>\\boxed{42.5}','</think>\\boxed{42} or 21']:
        assert not sm.grade(text, True, '42')['review']
    assert not sm.grade('</think>\\boxed{42}', False, '42')['strict']
    assert sm.grade('</think>\\boxed{10000000000000000001}',True,'10000000000000000001')['strict']
    p = sm.paired([1]*8 + [-1]*2 + [0]*10)
    assert (p['n'],p['wins'],p['losses'],p['p']) == (20,8,2,.109375)
    assert p['ci95'][0] <= p['delta'] <= p['ci95'][1]
    assert sm.paired([0]*3)['p'] == 1
    assert sm.paired([])['p'] is None


def test_exact_merge_original_peft(sm):
    import torch
    from copy import deepcopy
    from peft import get_peft_model_state_dict
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from w2s.w2s_delta.engine import adapter
    torch.set_num_threads(2)
    cfg = Qwen3Config(vocab_size=80,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                      num_attention_heads=2,num_key_value_heads=1,head_dim=16,tie_word_embeddings=True)
    for dtype in [torch.float32,torch.bfloat16]:
        base = Qwen3ForCausalLM(cfg).to(dtype).eval()
        ref = adapter(deepcopy(base)).eval()
        for name,par in ref.named_parameters():
            if 'lora_B' in name:
                torch.nn.init.normal_(par,std=.01)
        state = get_peft_model_state_dict(ref)
        got = sm.merge(base,state)
        inp = torch.tensor([[1,3,4,5,9]])
        if dtype == torch.float32:
            torch.testing.assert_close(got(inp).logits,ref(inp).logits,rtol=0,atol=1e-5)
        for name,m in ref.get_base_model().named_modules():
            if hasattr(m,'lora_A'):
                expected = (m.get_base_layer().weight+m.get_delta_weight('default')).to(dtype)
                assert torch.equal(got.get_submodule(name).weight,expected)
        with pytest.raises(ValueError):
            sm.merge(deepcopy(got),dict(list(state.items())[:-1]))


def test_resume_and_pair_by_id(sm,tmp_path):
    local,drive = tmp_path/'local', tmp_path/'drive'
    rows = {k:dict(seed=i,panel='sealed484') for i,k in enumerate(['a','b','c'])}
    db = sm.Store(local,drive,'v1',rows)
    def rec(k,yes):
        return dict(id=k,seed=rows[k]['seed'],tokens=2,strict=yes,review=yes,truncated=False,
                    prompt_token_ids=[1],output_token_ids=[3,151645])
    db.commit('D100',[rec('a',False),rec('b',True)])
    db.commit('CR100',[rec('c',False),rec('a',True)])
    (db.remote/'ignored.part').write_bytes(b'broken')
    new = sm.Store(tmp_path/'other',drive,'v1',rows)
    assert set(new.scores['D100']) == {'a','b'}
    assert not sm.Store(tmp_path/'other',drive,'v2',rows).scores['D100']
    with pytest.raises(ValueError):
        new.commit('D100',[rec('a',True)])
    new.report()
    report = json.loads((drive/'summary.json').read_text(encoding='utf-8'))
    p = report['panels']['sealed484']['strict']['pairs']['CR100-D100']
    assert (p['n'],p['wins'],p['losses']) == (1,1,0)
    assert (drive/'summary_report.md').exists()
    next(db.remote.glob('*.json.gz')).write_bytes(b'tamper')
    with pytest.raises(ValueError):
        sm.Store(tmp_path/'bad',drive,'v1',rows)


def test_refill_out_of_order_and_legal_actions(sm,monkeypatch):
    import sys
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    class Engine:
        def __init__(self,**options):
            assert options['max_num_seqs']==128 and not options['enable_prefix_caching']
            self.llm_engine = self
            self.live = {}
        def add_request(self,k,p,params):
            assert len(self.live)<128 and p['prompt_token_ids']==[params.seed]
            assert params.max_tokens==31744 and params.top_k==-1 and params.top_p==.95
            self.live[k] = p
        def step(self):
            k = next(reversed(self.live))
            result = SimpleNamespace(finish_reason='stop',token_ids=[8,sm.EOS])
            return [SimpleNamespace(request_id=k,finished=True,outputs=[result],**self.live.pop(k))]
        def has_unfinished_requests(self):
            return bool(self.live)
    fake = SimpleNamespace(__version__='0.11.0',LLM=Engine,TokensPrompt=dict,SamplingParams=SimpleNamespace)
    monkeypatch.setitem(sys.modules,'vllm',fake)
    monkeypatch.setitem(sys.modules,'vllm.sampling_params',SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=1)))
    monkeypatch.setenv('VLLM_USE_FLASHINFER_SAMPLER','0')
    monkeypatch.setattr(sm.shutil,'which',lambda _: 'ninja')
    monkeypatch.setattr(sm,'actions',lambda _: [8,sm.EOS])
    monkeypatch.setattr(sm,'prompt',lambda tok,text: [int(text)])
    tok = SimpleNamespace(decode=lambda *a,**kw: '</think>\\boxed{42}')
    monkeypatch.setattr(AutoTokenizer,'from_pretrained',lambda *a,**kw: tok)
    chunks = []
    items = [(str(i),dict(seed=i,gold='42',text=str(i))) for i in range(151)]
    sm.generate('model',items,16,True,SimpleNamespace(send=chunks.append,close=lambda:None))
    assert [len(b) for b,_ in chunks]==[16]*9+[7]
    assert {r['id'] for b,_ in chunks for r in b if r['strict']} == {k for k,_ in items}
