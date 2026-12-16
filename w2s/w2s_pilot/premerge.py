"""Offline, CPU-only staging; no worker is allowed to build or repair this cache."""
import gc
import os
from pathlib import Path
import tempfile
import time

from w2s.w2s_delta.common import CACHE, MODELS, atomic, digest, log, read
from .common import ARMS, MERGED, R02, R02_SHA


def inventory(folder):
    return {p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(folder.iterdir())}


def verify_files(folder, files):
    if (not {'config.json','tokenizer.json','tokenizer_config.json'} <= files.keys()
            or not any(f.endswith('.safetensors') for f in files) or inventory(folder) != files):
        raise ValueError('Invalid merged cache: '+str(folder))


def verify_merged(adapters, tok):
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    manifest = read(MERGED/'merged_manifest.json')
    base = MODELS['S0']
    if (manifest['source_sha'] != R02_SHA or manifest['base'] != str(base)
            or manifest['base_manifest_sha256'] != digest(CACHE/'manifest.json')
            or manifest['arms'].keys() != adapters.keys() or manifest['dtype'] != 'bfloat16'):
        raise ValueError('Invalid merged model provenance')
    expected = set(read(base/'model.safetensors.index.json')['weight_map'])
    checked = {}
    for arm,row in manifest['arms'].items():
        folder = MERGED/arm
        if row['checkpoint_sha256'] != adapters[arm]['sha256'] or row['step'] != 98:
            raise ValueError('Wrong source checkpoint: '+arm)
        verify_files(folder,row['files'])
        config = AutoConfig.from_pretrained(folder,local_files_only=True)
        saved = AutoTokenizer.from_pretrained(folder,local_files_only=True)
        if (config.model_type != 'qwen3' or config.max_position_embeddings < 36864
                or saved.get_vocab() != tok.get_vocab() or saved.eos_token_id != tok.eos_token_id
                or saved.chat_template != tok.chat_template):
            raise ValueError('Merged tokenizer/config drift: '+arm)
        keys = {}
        for shard in folder.glob('*.safetensors'):
            with safe_open(shard, framework='pt',device='cpu') as f:
                for key in f.keys():
                    if key in keys or f.get_slice(key).get_dtype() != 'BF16':
                        raise ValueError('Wrong merged tensor: '+key)
                    keys[key] = shard.name
        if keys.keys() != expected or read(folder/'model.safetensors.index.json')['weight_map'] != keys:
            raise ValueError('Merged tensor index mismatch: '+arm)
        checked[arm] = dict(tensors=len(keys),files=len(row['files']),step=row['step'],dtype=manifest['dtype'],
                            bytes=sum(f['bytes'] for f in row['files'].values()),sha256_verified=True,
                            checkpoint_sha256=row['checkpoint_sha256'],tokenizer='PASS')
    return checked


def main():
    if (os.getenv('CUDA_VISIBLE_DEVICES') != '' or os.getenv('HF_HUB_OFFLINE') != '1'
            or MERGED.exists() or read(R02/'release.json')['GIT_COMMIT_SHA'] != R02_SHA):
        raise ValueError('Expected offline CPU staging, immutable inputs and a fresh target')
    from .preflight import cpu_only
    torch,attempted = cpu_only()
    from transformers import AutoTokenizer
    from w2s.w2s_delta.engine import load
    from .backend import restore_adapter, weights
    base = MODELS['S0']
    manifest = dict(base=str(base),base_manifest_sha256=digest(CACHE/'manifest.json'),source_sha=R02_SHA,
                    dtype='bfloat16',arms={})
    for file,meta in read(CACHE/'manifest.json')['files'].items():
        if Path(file).parent == base and digest(Path(file)) != meta['sha256']:
            raise ValueError('Base model drift: '+file)
    tok = AutoTokenizer.from_pretrained(base,local_files_only=True)
    with tempfile.TemporaryDirectory(dir=CACHE,prefix='merged_r02.',suffix='.part') as tmp:
        for arm in ARMS[1:]:
            begin = time.monotonic()
            folder = Path(tmp)/arm
            log(arm=arm,event='cpu_merge_start')
            sha = digest(R02/arm/'latest.pt')
            model = restore_adapter(load('S0','cpu'),weights(arm))
            merged = model.merge_and_unload(safe_merge=True).to(torch.bfloat16).eval()
            merged.save_pretrained(folder,safe_serialization=True,max_shard_size='4GB')
            tok.save_pretrained(folder)
            del model,merged
            gc.collect()
            files = inventory(folder)
            manifest['arms'][arm] = dict(checkpoint_sha256=sha,step=98,files=files)
            log(arm=arm,event='cpu_merge_done',seconds=time.monotonic()-begin,files=len(files),
                bytes=sum(f['bytes'] for f in files.values()))
        if attempted or torch.cuda.is_initialized():
            raise ValueError('GPU access during CPU merge')
        atomic(Path(tmp)/'merged_manifest.json',manifest)
        os.replace(tmp,MERGED)
    log(path=str(MERGED),sha256=digest(MERGED/'merged_manifest.json'),cuda_initialized=False,
        driver_load_attempts=attempted,nvml_queried=False)


if __name__ == '__main__':
    main()
