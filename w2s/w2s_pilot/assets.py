"""Network is permitted only when this module is explicitly run in CPU staging."""
import hashlib
import io
import os
import random
from pathlib import Path

from w2s.w2s_delta.assets import key, Exclusions
from w2s.w2s_delta.common import CACHE, atomic, digest, read
from w2s.w2s_delta.evaluation import grade
from w2s.w2s_delta.tokens import prompt
from .common import SEED, R02

SOURCES = {
    'aime26': ('aime_2026', 'd61f486805306e6e6b5913504c07763a99e1b112', 30,
               'ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e'),
    'hmmt26': ('hmmt_feb_2026', '589a53fe152febc0f4f99f3e561007bf8da8e664', 33,
               '0b66a6f02933030bec1785e1e6284eeb633bb101267418b4bc12b5091ed829cb')}
MANIFEST = CACHE/'pilot_vllm_manifest.json'


def blocks(a, h):
    a, h = list(a), list(h)
    rng = random.Random(SEED)
    rng.shuffle(a)
    rng.shuffle(h)
    groups = []
    for i in range(8):
        n = 4 if i < 6 else 3
        chunk = [a.pop() for _ in range(n)]+[h.pop() for _ in range((8 if i < 7 else 7)-n)]
        rng.shuffle(chunk)
        groups.append(chunk)
    if a or h or len(set(sum(groups, []))) != 63:
        raise ValueError('Panel cardinality or duplicated IDs')
    return groups


def validate(tok):
    from math_verify import parse, verify
    ids, seen, longest = [], set(), 0
    for name, (_, _, n, _) in SOURCES.items():
        rows = read(CACHE/(name+'.json'))
        if len(rows) != n:
            raise ValueError(name)
        ids.append([r['id'] for r in rows])
        for r in rows:
            norm = key(r['text'])
            if not norm or norm in seen:
                raise ValueError('Invalid or repeated question')
            seen.add(norm)
            longest = max(longest, len(prompt(tok, r['text'])[0]))
            boxed = '\\boxed{'+r['gold'][0]+'}'
            answer = parse(boxed, fallback_mode='no_fallback')
            if not answer or not verify(answer, answer) or not grade(boxed, r)[0]:
                raise ValueError('Gold parsing: '+r['id'])
    if longest+31744 > 36864 or read(CACHE/'pilot_c_blocks.json') != blocks(*ids):
        raise ValueError('Block order or prompt length mismatch')
    return dict(questions=len(seen), parsed=len(seen), max_prompt=longest, seed=SEED,
                blocks=[len(g) for g in blocks(*ids)])


def prepare():
    import pyarrow.parquet as pq
    import requests
    from w2s.w2s_delta.tokens import contract
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('HF_ENDPOINT') != 'https://hf-mirror.com':
        raise ValueError('Require explicit CPU staging')
    ids, sources = [], {}
    excluded = Exclusions()
    for name, (repo, rev, n, sha) in SOURCES.items():
        data = CACHE/(name+'.parquet')
        if not data.exists():
            url = f'https://hf-mirror.com/datasets/MathArena/{repo}/resolve/{rev}/data/train-00000-of-00001.parquet'
            r = requests.get(url, timeout=(30,120))
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != sha:
                raise ValueError('Source digest mismatch')
            part = data.with_suffix('.parquet.part')
            part.write_bytes(r.content)
            os.replace(part, data)
        if digest(data) != sha:
            raise ValueError('Source cache mismatch')
        rows = [dict(id=f"{name}:{x['problem_idx']}", text=x['problem'].strip(), gold=[str(x['answer'])])
                for x in pq.read_table(io.BytesIO(data.read_bytes())).to_pylist()]
        for row in rows:
            excluded.add(key(row['text']))
        ids.append([r['id'] for r in rows])
        atomic(CACHE/(name+'.json'), rows)
        sources[name] = dict(repo='MathArena/'+repo, revision=rev, source_sha256=sha, n=n)
    atomic(CACHE/'pilot_c_blocks.json', blocks(*ids))
    used = {i for f in (R02/'D/updates').glob('*.json') for i in read(f)['ids']}
    checked = [r for r in read(CACHE/'train.json') if r['id'] in used]
    if len(checked) != len(used) or len(used) != 784:
        raise ValueError('Unexpected r02 training history')
    checked += read(CACHE/'calib.json')+read(CACHE/'dev.json')
    if any(excluded.near(key(r['text'])) for r in checked):
        raise ValueError('Pilot C overlaps the training, calibration or dev split')
    files = {name+ext: digest(CACHE/(name+ext)) for name in SOURCES for ext in ('.json','.parquet')}
    files['pilot_c_blocks.json'] = digest(CACHE/'pilot_c_blocks.json')
    checks = validate(contract().tok['S0'])
    manifest = dict(sources=sources, files=files, checks=checks, overlap_checked=len(checked))
    atomic(MANIFEST, manifest)
    print(manifest)


if __name__ == '__main__':
    if Path.cwd().is_relative_to(R02):
        raise ValueError('Never stage in a source run')
    prepare()
