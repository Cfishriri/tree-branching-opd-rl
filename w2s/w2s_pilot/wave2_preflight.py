"""Installed V1 interfaces and immutable inputs only. Never construct a GPU engine."""
import inspect
import math
from pathlib import Path
import shutil
import sys

from w2s.w2s_delta.common import BUDGET, CACHE, MODELS, ROOT, log, read
from .common import PANELS, R02, R02_SHA
from .preflight import check_sampler, cpu_only
from .wave2 import BRIDGE, FRESH, NAME, R03_SHA, RUN, TMP, calibration, reference


def dry_run(cfg,scheduler):
    if RUN.exists() or list(TMP.glob('merged_*')) or not __debug__:
        raise ValueError('Expected fresh run, fresh merge destinations and enabled assertions')
    torch,attempts = cpu_only()
    import vllm.platforms
    from vllm.platforms.interface import UnspecifiedPlatform
    vllm.platforms._current_platform = UnspecifiedPlatform()
    from vllm import LLM
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.llm_engine import LLMEngine
    from w2s.w2s_delta import engine
    from w2s.w2s_delta.evaluation import sandbox, seeded
    from w2s.w2s_delta.tokens import contract, paired
    from .backend import inputs
    from .jobs import request
    assert vllm.__version__=='0.11.0' and callable(LLM) and callable(engine.train)
    assert all(callable(getattr(LLMEngine,k)) for k in ('add_request','step','has_unfinished_requests'))
    sampler = check_sampler()
    lib = Path(vllm.__file__).parent
    for file,fragment in [('v1/engine/processor.py','params.allowed_token_ids'),
                          ('v1/worker/gpu_input_batch.py','sampling_params.allowed_token_ids'),
                          ('v1/sample/sampler.py','logits.masked_fill_(sampling_metadata.allowed_token_ids_mask')]:
        assert fragment in (lib/file).read_text()
    assert read(R02/'release.json')['GIT_COMMIT_SHA']==R02_SHA
    weights = read(BRIDGE/'complete.json')['weights']
    assert all(math.isfinite(weights[k]) and weights[k]>0 for k in ('CA','CR'))
    _,maps = calibration('A','cpu')
    assert calibration('N','cpu')==(weights['CR'],None)
    ref = reference()
    assert all(set(ref[a])==set(PANELS)|set(FRESH) for a in ('S0','D','CR','CA'))
    manifest = read(CACHE/'manifest.json')
    c = contract()
    assert c.info==manifest['tokens']
    training = read(CACHE/'train.json')
    assert len(training)>=8 and all(set(r)=={'id','text'} for r in training)
    assert len({r['id'] for r in training})==len({r['text'] for r in training})==len(training)
    assert all(p[1] for p in paired(c,training[0]['text']))
    for name in ('train',*PANELS):
        assert cfg['cache'][name+'.json']==manifest['files'][str(CACHE/(name+'.json'))]['sha256']
    groups = read(CACHE/'pilot_c_blocks.json')
    ids = [k for block in groups for k in block]
    assert len(set(ids))==63 and list(map(len,groups))==[8]*7+[7]
    panels,seeds,models = {},{},{}
    for key,folder in MODELS.items():
        config = read(folder/'config.json')
        allowed,tok = c.actions[key],c.tok[key]
        assert len(allowed)==151646 and max(allowed)<config['vocab_size']
        assert tok.eos_token_id==config['eos_token_id'] and config['max_position_embeddings']>=36864
        shards = list(folder.glob('*.safetensors'))
        expected = {Path(f) for f in manifest['files'] if Path(f).parent==folder and f.endswith('.safetensors')}
        assert shards and set(shards)==expected and all(f.stat().st_size==manifest['files'][str(f)]['bytes'] for f in shards)
        models[key] = dict(context=config['max_position_embeddings'],allowed=len(allowed),eos=tok.eos_token_id,
                           shards=len(shards),template='S0' if key=='S0' else 'W0')
    for name,(n,cap,reps) in {**PANELS,**{k:(n,31744,1) for k,n in FRESH.items()}}.items():
        rows = read(CACHE/(name+'.json'))
        assert len(rows)==len({r['id'] for r in rows})==n
        longest = 0
        for row in rows:
            for key in (MODELS if name in FRESH else ['S0']):
                tok = c.tok[key]
                req = request(c.tok['S0' if key=='S0' else 'W0'],row,0,cap)
                longest = max(longest,len(req['prompt_token_ids']))
                if name in FRESH:
                    prompt,sp = inputs(vllm,req,tok,c.actions[key])
                    sp.output_kind = RequestOutputKind.FINAL_ONLY
                    inspect.signature(LLMEngine.add_request).bind(None,'fresh-0',prompt,sp)
                    assert prompt['prompt_token_ids']==req['prompt_token_ids'] and sp.allowed_token_ids==c.actions[key]
                    assert sp.max_tokens==31744 and sp.stop_token_ids==[tok.eos_token_id] and sp.top_k==-1
                    assert sp.seed==seeded(f"20261216:{row['id']}:0")
                    seeds[row['id']] = sp.seed
        assert longest+cap<=36864
        panels[name] = dict(n=n,cap=cap,reps=reps,max_prompt=longest)
    assert seeds.keys()==set(ids) and scheduler['state']=='DONE' and scheduler['jobs']==10
    assert sandbox('assert 1+1==2')[0] and not sandbox('assert False')[0]
    release = ROOT/'releases'/NAME
    imports = {k:str(Path(m.__file__).resolve()) for k,m in sys.modules.items()
               if k.split('.')[0] in ('w2s','scripts') and getattr(m,'__file__',None)}
    assert all(Path(p).is_relative_to(release) for p in imports.values()) and Path.cwd()==release
    if attempts or torch.cuda.is_initialized() or RUN.exists():
        raise ValueError('Device access or run creation in CPU-only preflight')
    log(git_commit_sha=cfg['GIT_COMMIT_SHA'],cuda_initialized=torch.cuda.is_initialized(),nvml_queried=False,
        run_started=False,run_exists=RUN.exists(),driver_load_attempts=attempts,imports=imports,
        vllm=vllm.__version__,sampler=sampler,admission='NVML idle + UUID flock + recheck',scheduler=scheduler,
        models=models,training_questions=len(training),budget=BUDGET,bridge_sha256=cfg['bridge'],weights=weights,
        bridge_layers=len(maps),r02_sha=R02_SHA,r03_sha=R03_SHA,panels=panels,paired_seeds=len(seeds),
        blocks=list(map(len,groups)),v1_final_only=True,token_contract=c.info,sandbox='PASS',
        free_gib=round(shutil.disk_usage(ROOT).free/2**30,2))
