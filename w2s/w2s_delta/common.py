import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timedelta, timezone

ROOT = Path('/root/data2/w2s_mvp')
NAME = 'w2s_delta_v1_20261215_r02'
CACHE = ROOT/'cache/w2s_delta_v1'
RUN = ROOT/'runs'/NAME
TMP = ROOT/'tmp'/NAME
ARMS = ('D', 'CR', 'CA', 'J')
JOBS = ('bridge_calib', *ARMS, 'ref_W0', 'ref_W+', 'ref_S0')
BUDGET = 6_291_456
MODELS = {'W0': Path('/public/huggingface-models/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B'),
          'W+': CACHE/'JustRL', 'S0': Path('/public/huggingface-models/Qwen/Qwen3-4B')}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_name(path.name + '.part')
    if path.suffix == '.pt':
        import torch
        torch.save(obj, part)
    else:
        part.write_text(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False,
                        allow_nan=False, indent=2) + '\n', encoding='utf-8')
    os.replace(part, path)


def stop(run=RUN):
    if (run/'STOP').exists():
        raise InterruptedError('STOP')


def log(**row):
    print(json.dumps(dict(at=now(), **row), allow_nan=False), flush=True)
