"""CPU staging. No evaluation or training opens the sealed subsets."""
from collections import Counter
import hashlib
import json
import random
import re

from w2s.w2s_delta.assets import Exclusions, key
from w2s.w2s_delta.common import CACHE, atomic, digest, log, read
from .common import SEED

SPLIT_SEED = 20261217
QUOTAS = {**{f'smallmath:{i}':16 for i in range(1,7)}, **{f'omni:{i}':8 for i in range(4)}}
SOURCE = CACHE/'rl_diag_sources'
POLARIS = CACHE/'Polaris-1.7B-Preview'
MANIFEST = CACHE/'rl_diag_manifest.json'
REVISIONS = {'MathArena/smallmath':'bac2249b870933b3719bb3cc8b947458afbfe0d9',
             'KbsdJames/Omni-MATH':'40ba231d8f16e29ecd40e6407e2c8640145a8f62',
             'POLARIS-Project/Polaris-1.7B-Preview':'f4f2331bd496862e443a4f17703211a72f7f8146'}
PINNED = {SOURCE/'train-00000-of-00001.parquet':'507cbe2532a985a96e16c55cfd9e0eba465b6bd0b01a66d54cea276b4872e2ea',
          SOURCE/'test.jsonl':'7c87be8ee41ac7c7a597ef5a5500e84bd2b639a85a06db3da7f69bf9a32ef168',
          POLARIS/'model.safetensors':'3d3f5ed37cd9c040e7ad7447e2d817804b1227e647a32fd3c36f5dee7c1c7ab9'}


def clean(rows, seen):
    # Index the smaller set and stream the 100k Skywork prompts in reverse.
    index = Exclusions()
    keep = {}
    for r in rows:
        s = key(r['text'])
        if s and s not in keep and not index.near(s):
            index.add(s)
            keep[s] = r
    for text in seen:
        s = key(text)
        keep.pop(s,None)
        candidates = set()
        for i in range(max(1,len(s)-11)):
            candidates.update(index.index.get(s[i:i+12],()))
        if not candidates:
            continue
        grams = {s[i:i+5] for i in range(max(1,len(s)-4))}
        for t in candidates:
            target = index.grams[t]
            size = min(len(grams),len(target))
            if size>=12 and len(grams & target)>=.9*size:
                keep.pop(t,None)
    return list(keep.values())


def split(rows):
    rng = random.Random(SPLIT_SEED)
    first,second,sealed = [],[],[]
    for tag,n in QUOTAS.items():
        group = sorted((r for r in rows if r['stratum']==tag),key=lambda r:r['id'])
        if len(group)<n:
            raise ValueError('Insufficient clean questions in '+tag)
        rng.shuffle(group)
        group.sort(key=lambda r:r.get('unused_pool_match',False))
        first.extend(group[:n//2])
        second.extend(group[n//2:n])
        sealed.extend(group[n:])
    rng.shuffle(first)
    rng.shuffle(second)
    def freeze(row):
        tag = f"{SEED}:{row['id']}:0"
        return dict(row,seed=int.from_bytes(hashlib.sha256(tag.encode()).digest()[:4],'big'))
    return list(map(freeze,first+second)),sealed


def prepare():
    import pyarrow.parquet as pq
    from . import direct
    for f,h in PINNED.items():
        if digest(f)!=h:
            raise ValueError('Pinned source mismatch: '+str(f))
    small = pq.read_table(SOURCE/'train-00000-of-00001.parquet').to_pylist()
    rows = [dict(id='sm:'+r['stable_id'],text=r['problem'].strip(),gold=[r['answer'].strip()],
                 stratum='smallmath:'+str(r['level']),source=r['source_competition']) for r in small
            if not r['stable_id'].startswith(('aime_2026_','hmmt_feb_2026_'))]
    if len(small)!=600 or len(rows)!=580:
        raise ValueError('SmallMath provenance mismatch')
    for i,line in enumerate((SOURCE/'test.jsonl').read_bytes().splitlines()):
        r = json.loads(line)
        a = str(r['answer']).strip()
        if re.fullmatch('[+-]?[0-9]+',a):
            level = sum(r['difficulty']>=x for x in (4,5,6))
            rows.append(dict(id=f'omni:{i}',text=r['problem'].strip(),gold=[a],source=r['source'],
                             difficulty=r['difficulty'],stratum=f'omni:{level}'))
    if len(rows)!=580+1962:
        raise ValueError('Omni integer pool mismatch')
    inputs = [CACHE/(n+'.json') for n in ('train','calib','dev','math500','aime24','aime25','aime26','hmmt26')]
    planned = direct.training_data()
    trained = [r['id'] for r in planned[:6400]]
    for arm in direct.ARMS:
        ids = [i for n in range(1,101) for i in read(direct.RUN/arm/'updates'/f'{n:03}.json')['ids']]
        if ids!=trained or len(set(ids))!=6400:
            raise ValueError('Unexpected step-100 training exposure: '+arm)
    seen = [r['text'] for r in planned]+[r['text'] for f in inputs[1:] for r in read(f)]
    cleaned = clean(rows,seen)
    # Every >=6 integer Omni item matches the *candidate* pool, not the actual training set.
    # Prefer pool-disjoint questions, flag the remaining hard stratum, never relax training exclusion.
    disjoint = {r['id'] for r in clean(cleaned,(r['text'] for r in read(inputs[0])))}
    for r in cleaned:
        r['unused_pool_match'] = r['id'] not in disjoint
    pilot,sealed = split(cleaned)
    overlap = Counter(r['stratum'] for r in pilot if r['unused_pool_match'])
    if overlap!={'omni:3':8}:
        raise ValueError('Unexpected candidate-only overlap')
    parts = {'pilot128.json':pilot,'smallmath_sealed.json':[r for r in sealed if r['id'].startswith('sm:')],
             'omni_int_sealed.json':[r for r in sealed if r['id'].startswith('omni:')]}
    if len({r['id'] for r in cleaned})!=len(cleaned) or len(cleaned)!=sum(map(len,parts.values())):
        raise ValueError('Duplicate ids or incomplete split')
    for name,values in parts.items():
        path = CACHE/name
        if path.exists():
            if read(path)!=values:
                raise FileExistsError('Refusing to change frozen split '+name)
        else:
            atomic(path,values)
    files = inputs+[CACHE/k for k in parts]+list(SOURCE.iterdir())+list(POLARIS.iterdir())
    hashes = {str(p.relative_to(CACHE)):(PINNED[p] if p in PINNED else digest(p)) for p in sorted(files)}
    stats = dict(seed=SPLIT_SEED,counts={k:len(v) for k,v in parts.items()},excluded_same_event=20,
                 dedup_removed=len(rows)-len(cleaned),clean_by_stratum=Counter(r['stratum'] for r in cleaned),
                 trained_per_arm=len(trained),excluded_plan=len(planned),pilot_unused_pool_match=overlap,
                 outside_pool=Counter(r['stratum'] for r in cleaned if not r['unused_pool_match']),
                 sealed_unused_pool_match=sum(r['unused_pool_match'] for r in sealed),
                 pilot=QUOTAS,source_revisions=REVISIONS,sha256=hashes)
    if MANIFEST.exists() and read(MANIFEST)!=stats:
        raise FileExistsError('Refusing to overwrite manifest')
    atomic(MANIFEST,stats)
    log(**stats)


if __name__=='__main__':
    prepare()
