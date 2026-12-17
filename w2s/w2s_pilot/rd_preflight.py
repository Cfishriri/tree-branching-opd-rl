"""Run in the released tree only. Never construct an engine or query a device."""
from collections import Counter
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

from w2s.w2s_delta.common import CACHE, MODELS, ROOT, digest, log, read
from w2s.w2s_delta.tokens import contract, paired, prompt
from . import rd_eval as rd
from .common import SEED
from .direct_preflight import packed_probe
from .preflight import check_sampler, cpu_only
from .rd_data import MANIFEST, QUOTAS, REVISIONS


def audit_pair(torch,c,rows):
    from safetensors import safe_open
    from transformers import AutoConfig
    from vllm.model_executor.custom_op import CustomOp
    from vllm.model_executor.layers.rotary_embedding import get_rope
    config,keys,models = {},{},{}
    for name,p in rd.MODELS17.items():
        x = config[name] = read(p/'config.json')
        hf = AutoConfig.from_pretrained(str(p),local_files_only=True)
        assert hf.model_type=='qwen3' and x['architectures']==['Qwen3ForCausalLM']
        assert x['vocab_size']==151936 and x['num_hidden_layers']==28 and x['tie_word_embeddings']
        assert c.actions[name]==c.actions['S0'] and c.tok[name].eos_token_id==hf.eos_token_id
        assert all(prompt(c.tok[name],r['text'])[0]==prompt(c.tok['S0'],r['text'])[0] for r in rows)
        # Only substitute the device dispatch. Exercise the installed cache construction itself.
        with patch.object(CustomOp,'dispatch_forward',lambda self:self.forward_native):
            rope = get_rope(x['head_dim'],x['head_dim'],x['max_position_embeddings'],x['rope_theta'],
                            rope_scaling=x['rope_scaling'],dtype=torch.bfloat16)
        cache = rope.cos_sin_cache
        assert cache.device.type=='cpu' and cache.shape[0]>=rd.direct.CONTEXT and cache.isfinite().all()
        keys[name] = {}
        for f in p.glob('*.safetensors'):
            with safe_open(str(f),framework='pt',device='cpu') as weights:
                for k in weights.keys():
                    t = weights.get_slice(k)
                    assert t.get_dtype()=='BF16'
                    keys[name][k] = t.get_shape()
        models[name] = dict(rope=type(rope).__name__,cache_positions=len(cache),tensors=len(keys[name]),
                            prompt_equal=True,actions=len(c.actions[name]),template_equal=c.tok[name].chat_template==c.tok['S0'].chat_template)
    q,p = config.values()
    assert all(q[k]==p[k] for k in ('hidden_size','intermediate_size','head_dim','num_attention_heads',
                                    'num_key_value_heads','rope_theta','rms_norm_eps','hidden_act'))
    assert len(keys['P17'])==310 and {k:t for k,t in keys['Q17'].items() if k!='lm_head.weight'}==keys['P17']
    return dict(compatible=True,models=models,config_diff={k:[q.get(k),p.get(k)] for k in sorted(q.keys()|p.keys())
                if q.get(k)!=p.get(k)},common={k:q[k] for k in sorted(q.keys()&p.keys()) if q[k]==p[k]},
                scope='Real CPU rotary caches, native dispatch bound; no GPU kernels. Native RoPE differs.')


def dry_run(cfg,scheduler):
    if rd.RUN.exists() or not __debug__:
        raise ValueError('Expected a fresh run and assertions')
    torch,attempts = cpu_only()
    import vllm.platforms
    from vllm.platforms.interface import UnspecifiedPlatform
    vllm.platforms._current_platform = UnspecifiedPlatform()
    from vllm import LLM
    from w2s.w2s_delta.evaluation import seeded
    from .backend import inputs
    from .jobs import request
    from .rd_rank import eligible
    assert vllm.__version__=='0.11.0' and callable(LLM.apply_model)
    sampler,probe = check_sampler(),packed_probe(torch)
    assert read(rd.direct.RUN/'release.json')['GIT_COMMIT_SHA']==rd.DIRECT_SHA
    adapters = {}
    for arm in rd.direct.ARMS:
        state = rd.checkpoint(arm)
        assert len(state)==504 and all(t.isfinite().all() for t in state.values())
        assert all(sum(f'.layers.{i}.' in k for k in state)==14 for i in range(36))
        adapters[arm] = dict(sha256=cfg['adapters'][arm+'/ckpt_100.pt'],step=100,tensors=len(state))
    assert len({x['sha256'] for x in adapters.values()})==4
    data = read(MANIFEST)
    assert data['source_revisions']==REVISIONS and data['pilot']==QUOTAS
    for f,h in data['sha256'].items():
        assert (cfg['cache'][f] if f in cfg['cache'] else digest(CACHE/f))==h
    rows = read(CACHE/'pilot128.json')
    assert Counter(r['stratum'] for r in rows)==QUOTAS
    assert Counter(r['stratum'] for r in rows[:64])=={k:v//2 for k,v in QUOTAS.items()}
    assert len({r['id'] for r in rows})==len({r['seed'] for r in rows})==128
    assert data['trained_per_arm']==6400 and data['excluded_plan']==19200
    assert Counter(r['stratum'] for r in rows if r['unused_pool_match'])==data['pilot_unused_pool_match']=={'omni:3':8}
    seeds = {seeded(f"{SEED}:{r['id']}:{i}") for i in range(4) for r in (rows[:64] if i else rows)}
    assert len(seeds)==320 and all(rd.semantic('</think>'+r['gold'][0],False,r['gold'][0])[0] for r in rows)
    assert rd.semantic(r'</think>Answer: \frac{84}{2}',False,'42')[0]
    c = contract({**MODELS,**rd.MODELS17} if cfg['pair17'] else MODELS)
    extra = audit_pair(torch,c,rows) if cfg['pair17'] else dict(compatible=False,reason=cfg['pair_reason'])
    assert c.info['actions']==151646 and c.info['coverage']==1
    assert c.actions['W0']==c.actions['W+']
    assert all(paired(c,r['text'])[0][1] for r in rows)
    assert not eligible(c.tok['S0'].encode(r'\boxed{7}')+[1]*512,512,c.tok['S0'],c.info['think_close_eos']['S0'])
    models = {}
    for k,p in {**MODELS,**(rd.MODELS17 if cfg['pair17'] else {})}.items():
        tok = c.tok[k]
        info = read(p/'config.json')
        shards = list(p.glob('*.safetensors'))
        assert shards and info['max_position_embeddings']>=rd.direct.CONTEXT and max(c.actions[k])<info['vocab_size']
        assert info['eos_token_id']==tok.eos_token_id
        longest = 0
        for r in rows:
            req = request(tok,r,0,rd.CAP)
            assert seeded(f"{SEED}:{r['id']}:0")==r['seed']
            longest = max(longest,len(req['prompt_token_ids']))
        assert longest+rd.CAP<=rd.direct.CONTEXT
        x,sp = inputs(vllm,req,tok,c.actions[k])
        assert x['prompt_token_ids']==req['prompt_token_ids'] and sp.seed==r['seed'] and sp.max_tokens==31744
        assert sp.stop_token_ids==[tok.eos_token_id] and sp.allowed_token_ids==c.actions[k]
        models[k] = dict(shards=len(shards),context=info['max_position_embeddings'],max_prompt=longest)
    aime = {}
    for role,k in rd.TEACHERS.items():
        fixed,pending = rd.original(role,c.tok[k],set(c.actions[k]))
        assert len({(x['id'],x['rep']) for r,x in fixed+pending})==120
        assert all(len(x['prompt_token_ids'])+rd.CAP<=rd.direct.CONTEXT for r,x in pending)
        req = pending[0][1]
        x,sp = inputs(vllm,req,c.tok[k],c.actions[k])
        assert sp.max_tokens==16384 and x['prompt_token_ids']==req['prompt_token_ids']+req['prefix']
        aime[role] = dict(complete=len(fixed),truncated=len(pending),prefix_tokens=15360,remaining=sp.max_tokens)
    assert scheduler['state']=='DONE' and scheduler['jobs']==(10 if cfg['pair17'] else 8)
    assert all(len(t.encode())<=15 and '_end_' not in t for t in scheduler['titles'])
    release = ROOT/'releases'/rd.NAME
    imports = [Path(m.__file__).resolve() for k,m in sys.modules.items()
               if k.split('.')[0] in ('w2s','scripts') and getattr(m,'__file__',None)]
    assert all(p.is_relative_to(release) for p in imports) and Path.cwd()==release
    if attempts or torch.cuda.is_initialized() or rd.RUN.exists():
        raise ValueError('Device access or run creation in CPU-only preflight')
    log(git_commit_sha=cfg['GIT_COMMIT_SHA'],cuda_initialized=torch.cuda.is_initialized(),nvml_queried=False,
        run_started=False,run_exists=rd.RUN.exists(),driver_load_attempts=attempts,release_imports=len(imports),
        vllm=vllm.__version__,sampler=sampler,policy_probe=probe,scheduler=scheduler,step100=adapters,
        aime=aime,models=models,pair17=extra,contract=c.info,pilot=data['pilot'],counts=data['counts'],
        dedup_removed=data['dedup_removed'],same_event=data['excluded_same_event'],seeds=len(seeds),
        exposure={k:data[k] for k in ('trained_per_arm','excluded_plan','pilot_unused_pool_match','outside_pool','sealed_unused_pool_match')},
        pilot_sha256=cfg['cache']['pilot128.json'],manifest_sha256=cfg['cache'][MANIFEST.name],
        admission='NVML idle + UUID flock + recheck',free_gib=round(shutil.disk_usage(ROOT).free/2**30,2))
