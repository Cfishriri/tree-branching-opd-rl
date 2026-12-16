"""CPU-only audit. Never instantiate LLM, load the driver or run a device query."""
import inspect
import os
from pathlib import Path
import shutil
import sys

from w2s.w2s_delta.common import CACHE, MODELS, digest, log, read
from .common import PANELS, R02, R02_SHA, RUN


def cpu_only():
    if os.environ['CUDA_VISIBLE_DEVICES'] != '':
        raise ValueError('Expected no visible devices')
    attempted = []
    def guard(event, args):
        if event == 'ctypes.dlopen' and any(x in str(args[0]) for x in ('libcuda.so','libnvidia-ml')):
            attempted.append(str(args[0]))
            raise OSError('Forbidden device query during dry-run')
    sys.addaudithook(guard)
    import torch
    torch.cuda.is_available = lambda:False
    torch.cuda.device_count = lambda:0
    return torch,attempted


def check_sampler():
    # Exercise the installed CUDA-eligible branch, without importing FlashInfer's JIT or probing devices.
    from importlib.metadata import version
    from types import ModuleType, SimpleNamespace
    from unittest.mock import patch
    from vllm import envs
    ninja = shutil.which('ninja')
    assert ninja and os.environ['VLLM_USE_FLASHINFER_SAMPLER'] == '0'
    assert envs.VLLM_USE_FLASHINFER_SAMPLER is False
    fi = ModuleType('flashinfer')
    fi.__version__ = version('flashinfer-python')
    fi.sampling = ModuleType('flashinfer.sampling')
    with patch.dict(sys.modules,{'flashinfer':fi,'flashinfer.sampling':fi.sampling}):
        from vllm.v1.sample.ops import topk_topp_sampler as op
        with (patch.object(op,'current_platform',SimpleNamespace(is_cuda=lambda:True)),
              patch.object(op,'is_flashinfer_available',True),patch.object(op,'flashinfer',fi,create=True)):
            native = op.TopKTopPSampler()
            assert native.forward == native.forward_native
            with patch.object(op,'envs',SimpleNamespace(VLLM_USE_FLASHINFER_SAMPLER=True)):
                enabled = op.TopKTopPSampler()
                assert enabled.forward == enabled.forward_cuda
    return dict(VLLM_USE_FLASHINFER_SAMPLER='0',ninja=ninja,forward=native.forward.__name__,
                positive_control=enabled.forward.__name__,flashinfer_version=fi.__version__,
                probe='installed constructor, simulated CUDA and FlashInfer availability; no kernel execution',
                source_sha256=digest(Path(op.__file__)))


def dry_run(cfg, scheduler):
    if RUN.exists():
        raise ValueError('Expected a fresh release')
    torch,attempted = cpu_only()
    import vllm.platforms
    from vllm.platforms.interface import UnspecifiedPlatform
    vllm.platforms._current_platform = UnspecifiedPlatform()
    from vllm import LLM
    from transformers import AutoConfig
    from w2s.w2s_delta.evaluation import sandbox
    from w2s.w2s_delta.tokens import contract, prompt
    from .assets import MANIFEST, validate
    from .backend import inputs, weights
    from .jobs import original, partition, request
    from .latent import STUDENTS
    from .premerge import verify_merged
    assert vllm.__version__ == '0.11.0' and 'tensor_parallel_size' in inspect.signature(LLM).parameters
    sampler = check_sampler()
    lib = Path(vllm.__file__).parent
    for rel,s in [('v1/engine/processor.py','params.allowed_token_ids'),
                  ('v1/worker/gpu_input_batch.py','sampling_params.allowed_token_ids'),
                  ('v1/sample/sampler.py','logits.masked_fill_(sampling_metadata.allowed_token_ids_mask')]:
        assert s in (lib/rel).read_text()
    assert read(R02/'release.json')['GIT_COMMIT_SHA'] == R02_SHA
    assert read(R02/'bridge_calib/complete.json')['sha'] == R02_SHA
    maps = torch.load(R02/'bridge_calib/bridge.pt',map_location='cpu',weights_only=True)
    assert len(maps) == 3 and all(x.shape == (1536,256) and y.shape == (2560,256)
                                    and x.isfinite().all() and y.isfinite().all() for x,y in maps)
    adapters = {}
    for arm in STUDENTS:
        state = weights(arm)
        assert len(state) == 504 and all(v.isfinite().all() for v in state.values())
        adapters[arm] = dict(step=98,tensors=len(state),sha256=digest(R02/arm/'latest.pt'))
    c = contract()
    merged = verify_merged(adapters,c.tok['S0'])
    manifest = read(CACHE/'manifest.json')
    assert c.info == manifest['tokens']
    for file,info in manifest['files'].items():
        assert Path(file).stat().st_size == info['bytes']
        if not file.endswith('.safetensors'):
            assert digest(Path(file)) == info['sha256']
    models = {}
    for key,folder in MODELS.items():
        model = AutoConfig.from_pretrained(str(folder),local_files_only=True)
        tok = c.tok[key]
        ids = c.actions[key]
        assert min(ids) >= 0 and max(ids) < min(len(tok),model.vocab_size)
        assert model.eos_token_id == tok.eos_token_id and tok.eos_token_id in ids
        req = request(tok,dict(id='probe',text='2+2'),0,8192)
        p,s = inputs(vllm,req,tok,ids)
        assert p['prompt_token_ids'] == req['prompt_token_ids'] and s.stop_token_ids == [tok.eos_token_id]
        assert s.allowed_token_ids == ids and s.top_k == -1 and s.temperature == .6 and s.top_p == .95
        models[key] = dict(allowed=len(ids),invalid=model.vocab_size-len(ids),eos=tok.eos_token_id,
                           max_context=model.max_position_embeddings)
        assert model.max_position_embeddings >= (36864 if key == 'S0' else 20480)
        if key != 'W+':
            for name,(n,cap,_) in PANELS.items():
                rows = read(CACHE/(name+'.json'))
                assert len(rows) == len({r['id'] for r in rows}) == n
                longest = max(len(prompt(tok,r['text'],name=='human')[0]) for r in rows)
                assert longest+cap <= 20480 and (name != 'dev' or longest+32768 <= 36864)
    assert sandbox('assert 1+1==2')[0] and not sandbox('assert False')[0]
    fresh = read(MANIFEST)
    assert fresh['checks'] == validate(c.tok['S0'])
    for file,sha in fresh['files'].items():
        assert digest(CACHE/file) == sha
    old,prefixes = original(c)
    one,both = partition(old)
    assert (len(one),len(both)) == (28,112)
    req = request(c.tok['S0'],read(CACHE/'dev.json')[0],0,32768)
    req['prefix'] = next(iter(prefixes['D'].values()))
    p,s = inputs(vllm,req,c.tok['S0'],c.actions['S0'])
    assert s.max_tokens == 24576 and p['prompt_token_ids'] == req['prompt_token_ids']+req['prefix']
    if attempted or torch.cuda.is_initialized() or RUN.exists() or scheduler['state'] != 'DONE':
        raise ValueError('Not a CPU-only dry-run')
    log(git_commit_sha=cfg['GIT_COMMIT_SHA'],cuda_initialized=torch.cuda.is_initialized(),
        run_exists=RUN.exists(),nvml_queried=False,run_started=False,driver_load_attempts=attempted,
        vllm=vllm.__version__,cpu_imports=['LLM','SamplingParams','TokensPrompt'],platform_discovery='disabled',
        sampler=sampler,merged=merged,merged_manifest_sha256=cfg['cache']['merged_r02/merged_manifest.json'],
        mask='V1 native allowed_token_ids + exact postcheck; CPU parameters and installed source checked',
        scheduler=scheduler,admission='NVML idle + UUID flock + recheck',models=models,adapters=adapters,source_sha=R02_SHA,
        bridge_sha256=digest(R02/'bridge_calib/bridge.pt'),bridge_layers=len(maps),pilot_A_n=128,
        r02_path='final/dev-0-*.raw.json',dev_shards_per_arm=16,one_sided_truncated=len(one),
        both_truncated=len(both),strict_dev={a:sum(r['strict_correct'] for r in v.values()) for a,v in old.items()},
        pilot_C=fresh,token_contract=c.info,sandbox='PASS',panels=PANELS)
