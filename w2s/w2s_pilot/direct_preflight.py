"""CPU-only contracts for the deployed Direct-OPD budget release."""
import hashlib
import math
from pathlib import Path
import shutil
import sys
from types import MethodType, SimpleNamespace

from w2s.w2s_delta.common import CACHE, MODELS, ROOT, digest, log, read
from . import direct as d
from .common import R02_SHA
from .preflight import check_sampler, cpu_only


def packed_probe(torch):
    # Run the installed Qwen3 loaders over a tiny CPU replica of the four destination slots.
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM, Qwen3Model
    from transformers import Qwen3Config, Qwen3ForCausalLM as HF
    from w2s.w2s_delta.engine import adapter
    nn = torch.nn
    cfg = Qwen3Config(vocab_size=64,hidden_size=16,num_attention_heads=2,num_key_value_heads=2,
                      head_dim=8,num_hidden_layers=1,intermediate_size=16)
    student = adapter(HF(cfg).to(torch.bfloat16).requires_grad_(False),rank=4)
    dst,core,layer = nn.Module(),nn.Module(),nn.Module()
    dst.config,dst.model = cfg,core
    dst.load_weights = MethodType(Qwen3ForCausalLM.load_weights,dst)
    core.quant_config = None
    core.load_weights = MethodType(Qwen3Model.load_weights,core)
    core.layers = nn.ModuleList([layer])
    layer.self_attn,layer.mlp = nn.Module(),nn.Module()
    def copy_slice(param,value,shard):
        i = 'qkv'.index(shard) if isinstance(shard,str) else shard
        param.chunk(param.shape[0]//16)[i].copy_(value)
    for parent,name,n in ((layer.self_attn,'qkv_proj',3),(layer.self_attn,'o_proj',1),
                          (layer.mlp,'gate_up_proj',2),(layer.mlp,'down_proj',1)):
        mod = nn.Linear(16,16*n,bias=False,dtype=torch.bfloat16)
        setattr(parent,name,mod)
        if n>1:
            mod.weight.weight_loader = copy_slice
    stub = SimpleNamespace(apply_model=lambda f:[f(dst)],llm_engine=SimpleNamespace(has_unfinished_requests=lambda:False))
    with torch.no_grad():
        for name,p in student.named_parameters():
            if 'lora_B' in name:
                p.fill_(.125)
    assert d.sync_policy(stub,student)==7
    src = student.merge_and_unload().model.layers[0]
    assert torch.equal(layer.self_attn.qkv_proj.weight,torch.cat([getattr(src.self_attn,k+'_proj').weight for k in 'qkv']))
    assert torch.equal(layer.mlp.gate_up_proj.weight,torch.cat([src.mlp.gate_proj.weight,src.mlp.up_proj.weight]))
    assert torch.equal(layer.self_attn.o_proj.weight,src.self_attn.o_proj.weight)
    assert torch.equal(layer.mlp.down_proj.weight,src.mlp.down_proj.weight)
    return dict(loader=Qwen3Model.load_weights.__qualname__,projections=7,packed=4,bf16_equal=True,
                fixture='real HF PEFT and installed V1 loaders, simulated CPU destination slices, no engine')


def dry_run(cfg,scheduler):
    if d.RUN.exists() or not __debug__:
        raise ValueError('Expected fresh run and enabled assertions')
    torch,attempts = cpu_only()
    import vllm.platforms
    from vllm.platforms.interface import UnspecifiedPlatform
    vllm.platforms._current_platform = UnspecifiedPlatform()
    from vllm import LLM
    from vllm.v1.engine.llm_engine import LLMEngine
    from w2s.w2s_delta.tokens import contract, paired, prompt
    from .backend import inputs
    from .direct_probe import SHA, SOURCE, samples
    from .jobs import request
    assert vllm.__version__=='0.11.0' and callable(LLM.apply_model)
    assert all(callable(getattr(LLMEngine,k)) for k in ('apply_model','add_request','step','has_unfinished_requests'))
    assert not d.V1_SETTINGS['enable_prefix_caching'] and d.V1_SETTINGS['tensor_parallel_size']==1
    sampler = check_sampler()
    probe = packed_probe(torch)
    lib = Path(vllm.__file__).parent
    for file,fragment in [('v1/engine/processor.py','params.allowed_token_ids'),
                          ('v1/worker/gpu_input_batch.py','sampling_params.allowed_token_ids'),
                          ('v1/sample/sampler.py','logits.masked_fill_(sampling_metadata.allowed_token_ids_mask')]:
        assert fragment in (lib/file).read_text()
    stats = read(d.BRIDGE/'complete.json')
    weights = stats['weights']
    assert stats['sha']==R02_SHA and all(math.isfinite(weights[k]) and weights[k]>0 for k in ('CA','CR'))
    _,maps = d.calibration('A','cpu')
    manifest = read(CACHE/'manifest.json')
    c = contract()
    assert c.info==manifest['tokens']
    assert digest(SOURCE)==SHA
    trajectories = list(samples(c))
    assert len(trajectories)==64
    for name in ('train',*d.PANELS):
        assert cfg['cache'][name+'.json']==manifest['files'][str(CACHE/(name+'.json'))]['sha256']
    train = d.training_data()
    ids = {r['id'] for r in train}
    assert len(ids)==len({r['text'] for r in train})==19200 and d.MAX_TOKENS==157286400
    assert all(p[1] for p in paired(c,train[0]['text']))
    longest = 0
    for key in ('S0','W0'):
        tok = c.tok[key]
        overhead = len(prompt(tok,'x')[0])+2
        for i in range(0,len(train),512):
            lengths = tok([r['text'] for r in train[i:i+512]],add_special_tokens=False,return_length=True)['length']
            longest = max(longest,overhead+max(lengths))
    assert longest<=1024
    def fake(ids,seeds):
        assert len(ids)==len(set(seeds))==256
        sp = d.sampling(vllm,c.tok['S0'],c.actions['S0'],seeds[0])
        assert (sp.temperature,sp.top_p,sp.top_k,sp.max_tokens)==(1.,1.,-1,2048)
        assert sp.allowed_token_ids==c.actions['S0'] and sp.stop_token_ids==[c.tok['S0'].eos_token_id]
        return [sp.stop_token_ids]*256
    for step in (0,299):
        assert len(d.rollout(train,step,c,fake)[1])==256
    models,panels = {},{}
    for key,folder in MODELS.items():
        info = read(folder/'config.json')
        tok,allowed = c.tok[key],c.actions[key]
        assert info['max_position_embeddings']>=d.CONTEXT and tok.eos_token_id==info['eos_token_id']
        assert len(allowed)==151646 and max(allowed)<info['vocab_size']
        shards = set(folder.glob('*.safetensors'))
        expected = {Path(f) for f in manifest['files'] if Path(f).parent==folder and f.endswith('.safetensors')}
        assert shards and shards==expected and all(f.stat().st_size==manifest['files'][str(f)]['bytes'] for f in shards)
        models[key] = dict(context=info['max_position_embeddings'],shards=len(shards),allowed=len(allowed),eos=tok.eos_token_id)
    for name,n in d.PANELS.items():
        rows = read(CACHE/(name+'.json'))
        assert len(rows)==len({r['id'] for r in rows})==n and not ids.intersection(r['id'] for r in rows)
        length = max(len(prompt(c.tok[k],r['text'])[0]) for r in rows for k in ('W0','S0'))
        assert length+d.EVAL_CAP<=d.CONTEXT
        seeds = set()
        for key in MODELS:
            req = request(c.tok['S0' if key=='S0' else 'W0'],rows[0],0,d.EVAL_CAP)
            x,sp = inputs(vllm,req,c.tok[key],c.actions[key])
            assert sp.max_tokens==31744 and x['prompt_token_ids']==req['prompt_token_ids']
            assert sp.allowed_token_ids==c.actions[key] and sp.stop_token_ids==[c.tok[key].eos_token_id]
            seeds.add(sp.seed)
        assert len(seeds)==1
        panels[name] = dict(n=n,max_prompt=length,cap=d.EVAL_CAP)
    for ref in ('ref_W0','ref_Wp','ref_S0'):
        scores = read(d.SOURCE_RUN/ref/'scores.json')
        assert {k:s['n'] for k,s in scores.items()}==d.PANELS
    resumed_from = {}
    for arm in d.ARMS:
        for mark in (40,100):
            scores = read(d.SOURCE_RUN/arm/f'eval_{mark}'/'scores.json')
            assert {k:s['n'] for k,s in scores.items()}==d.PANELS
        saved = torch.load(d.SOURCE_RUN/arm/'latest.pt',map_location='cpu',weights_only=True)
        ledger = saved['ledger']
        assert (ledger['sha'],ledger['role'])==(d.SOURCE_SHA,arm)
        assert 100<=ledger['step']<200 and ledger['marks']==[40,100] and saved['opt']['state']
        resumed_from[arm] = dict(step=ledger['step'],tokens=ledger['tokens'],marks=ledger['marks'])
        del saved
    assert scheduler['state']=='DONE' and scheduler['jobs']==len(d.JOBS)
    assert all(len(t.encode())<=15 and '_end_' not in t for t in scheduler['titles'])
    release = ROOT/'releases'/d.NAME
    imports = {k:str(Path(m.__file__).resolve()) for k,m in sys.modules.items()
               if k.split('.')[0] in ('w2s','scripts') and getattr(m,'__file__',None)}
    assert all(Path(p).is_relative_to(release) for p in imports.values()) and Path.cwd()==release
    if attempts or torch.cuda.is_initialized() or d.RUN.exists():
        raise ValueError('Device access or run creation in CPU-only preflight')
    log(git_commit_sha=cfg['GIT_COMMIT_SHA'],cuda_initialized=torch.cuda.is_initialized(),nvml_queried=False,
        run_started=False,run_exists=d.RUN.exists(),driver_load_attempts=attempts,imports=imports,
        vllm=vllm.__version__,sampler=sampler,policy_probe=probe,settings=d.V1_SETTINGS,models=models,
        admission='NVML idle + UUID flock + recheck',scheduler=scheduler,panels=panels,marks=d.MARKS,
        source_run=str(d.SOURCE_RUN),source_sha=d.SOURCE_SHA,resumed_from=resumed_from,
        train_questions=len(train),prompt_upper_bound=longest,questions_per_step=d.QUESTIONS,samples_per_question=d.REPS,
        train_cap=d.CAP,steps=d.STEPS,max_tokens=d.MAX_TOKENS,bridge_sha256=cfg['bridge'],weights=weights,
        fixed_probe=dict(n=len(trajectories),over_2k=sum(len(y)>2048 for _,_,y in trajectories),sha256=SHA),
        training_order_sha256=hashlib.sha256('\n'.join(r['id'] for r in train).encode()).hexdigest(),
        bridge_layers=len(maps),r02_sha=R02_SHA,token_contract=c.info,free_gib=round(shutil.disk_usage(ROOT).free/2**30,2))
