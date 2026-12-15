"""Online only when invoked explicitly during CPU staging."""
import hashlib
import json
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from .common import CACHE, MODELS, atomic, digest, log
from .tokens import contract, prompt

HE = Path('/public/huggingface-datasets/openai/openai_humaneval/openai_humaneval/test-00000-of-00001.parquet')
SOURCES = {
    'JustRL': ('hbx/JustRL-DeepSeek-1.5B', '0637e4096c789c67f9eecbe8355e0bdeddede1c2',
               ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors']),
    'sky': ('Skywork/Skywork-OR1-RL-Data', '1cdedc52e0e2db85fdf252f9be682e63a5a38c33',
            ['data/math-00000-of-00001.parquet']),
    'math500': ('HuggingFaceH4/MATH-500', '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be', ['test.jsonl']),
    'aime24': ('Maxwell-Jia/AIME_2024', '8d88b2876a82a080e2f172cc9b25d0d9d2cb4792', ['aime_2024_problems.parquet']),
    'aime25': ('yentinglin/aime_2025', '6f71d77b0b89b9dabe07ab466c51df33f514df7f',
               ['data/train-00000-of-00001-243207c6c994e1bd.parquet'])}


def fetch():
    import requests
    base = os.environ['HF_ENDPOINT'].rstrip('/')
    files = {}
    for key, (repo, rev, names) in SOURCES.items():
        category = 'models' if key == 'JustRL' else 'datasets'
        meta = requests.get(f'{base}/api/{category}/{repo}/revision/{rev}?blobs=true', timeout=60)
        if not meta.ok:
            meta = requests.get(f'{base}/api/{category}/{repo}?blobs=true', timeout=60)
        meta.raise_for_status()
        if meta.json()['sha'] != rev:
            raise ValueError('Wrong revision '+repo)
        catalog = {f['rfilename']: f for f in meta.json()['siblings']}
        prefix = '' if category == 'models' else 'datasets/'
        for name in names:
            path = CACHE/key/Path(name).name
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(path.suffix+'.part')
            item = catalog[name]
            size = item['size']
            candidate = path if path.exists() else part
            if not path.exists():
                start = part.stat().st_size if part.is_file() else 0
                if start < size:
                    headers = {'Range': f'bytes={start}-'} if start else {}
                    with requests.get(f'{base}/{prefix}{repo}/resolve/{rev}/{name}', headers=headers,
                                      stream=True, timeout=(30, 180)) as res:
                        if not res.ok or (start and not res.headers.get('Content-Range', '').startswith(f'bytes {start}-')):
                            raise ValueError(f'Unexpected download response {res.status_code}: {name}')
                        with part.open('ab' if start else 'xb') as out:
                            for chunk in res.iter_content(4 << 20):
                                out.write(chunk)
            sha = digest(candidate)
            if 'lfs' in item:
                valid = sha == item['lfs']['sha256']
            else:
                valid = hashlib.sha1(f'blob {size}\0'.encode()+candidate.read_bytes()).hexdigest() == item['blobId']
            if not valid or candidate.stat().st_size != size:
                raise ValueError('Asset integrity mismatch: '+name)
            if candidate == part:
                os.replace(part, path)
            files[str(path)] = dict(repo=repo, revision=rev, bytes=size, sha256=sha)
            log(asset=name, bytes=size, sha256=sha)
    return files


def key(text):
    s = unicodedata.normalize('NFKC', text).lower()
    s = re.sub(r'^\s*(?:problem\s*)?\d+[.)]\s+', '', s)
    return re.sub(r'[\s$\\{}]|(?:left|right|displaystyle|text)(?=\{)', '', s)


class Exclusions:
    """Index the sealed questions only; match cosmetic edits and appended instructions."""
    def __init__(self):
        self.index = defaultdict(set)
        self.grams = {}

    def add(self, s):
        self.grams[s] = {s[i:i+5] for i in range(max(1, len(s)-4))}
        for i in range(0, max(1, len(s)-11), 12):
            self.index[s[i:i+12]].add(s)

    def near(self, s):
        candidates = set()
        for i in range(max(1, len(s)-11)):
            candidates.update(self.index.get(s[i:i+12], ()))
        if not candidates:
            return False
        grams = {s[i:i+5] for i in range(max(1, len(s)-4))}
        for t in candidates:
            small = min(len(grams), len(self.grams[t]))
            if s == t or (small >= 12 and len(grams & self.grams[t]) >= .9*small):
                return True
        return False


def parts(tok):
    import pyarrow.parquet as pq
    def rows(name):
        file = CACHE/name/Path(SOURCES[name][2][0]).name
        return pq.read_table(file).to_pylist()

    tests = {}
    for name in ('math500', 'aime24', 'aime25'):
        source = (map(json.loads, (CACHE/name/'test.jsonl').read_bytes().splitlines())
                  if name == 'math500' else rows(name))
        tests[name] = [dict(id=f'{name}:{i}', text=(r.get('problem') or r.get('Problem')).strip(),
                            gold=[str(r['Answer'] if 'Answer' in r else r['answer'])]) for i, r in enumerate(source)]
    seen = {key(r['text']) for group in tests.values() for r in group}
    excluded = Exclusions()
    for s in seen:
        excluded.add(s)
    tests['human'] = [dict(id=r['task_id'], text=r['prompt'].rstrip(), tests=r['test'], entry=r['entry_point'])
                      for r in pq.read_table(HE).to_pylist()]
    pool = []
    for row in rows('sky'):
        turns = row['prompt']
        if len(turns) != 1 or turns[0]['role'] != 'user':
            continue
        text = turns[0]['content'].strip()
        norm = key(text)
        if not norm or norm in seen or '<|' in text or '<｜' in text or '<think>' in text or '</think>' in text:
            continue
        gold = row['reward_model']['ground_truth']
        if isinstance(gold, str) and gold.startswith('['):
            gold = json.loads(gold)
        if not isinstance(gold, list):
            gold = [gold]
        if not gold:
            continue
        seen.add(norm)
        pool.append(dict(id=hashlib.sha256(norm.encode()).hexdigest(), text=text, gold=list(map(str, gold))))
    pool.sort(key=lambda x: x['id'])
    # Check the rendered length, not a character-count estimate. The two teachers share their template.
    for t in (tok['W0'], tok['S0']):
        overhead = len(prompt(t, 'x')[0])+2
        keep = []
        for i in range(0, len(pool), 512):
            batch = pool[i:i+512]
            lengths = t([r['text'] for r in batch], add_special_tokens=False, return_length=True)['length']
            keep.extend(r for r, n in zip(batch, lengths) if 0 < n <= 1024-overhead)
        pool = keep
    accepted = []
    for row in pool:
        norm = key(row['text'])
        if excluded.near(norm):
            continue
        if len(accepted) < 512:
            excluded.add(norm)
        accepted.append(row)
    log(near_duplicates_removed=len(pool)-len(accepted))
    pool = accepted
    tests['dev'] = pool[256:512]
    if [len(x) for x in tests.values()] != [500, 30, 30, 164, 256] or len(pool) < 544:
        raise ValueError('Dataset cardinality mismatch')
    for row in pool[:256]+pool[512:]:
        del row['gold']
    return dict(train=pool[512:], calib=pool[:256], **tests)


def prepare():
    files = fetch()
    c = contract()
    groups = parts(c.tok)
    for name, rows in groups.items():
        atomic(CACHE/(name+'.json'), rows)
    extra = [HE] + [CACHE/(k+'.json') for k in groups]
    for k in ('W0', 'S0'):
        extra.extend(p for p in MODELS[k].iterdir() if p.suffix in ('.safetensors', '.json'))
    for path in extra:
        files[str(path)] = dict(bytes=path.stat().st_size, sha256=digest(path))
    counts = {k: len(v) for k, v in groups.items()}
    atomic(CACHE/'manifest.json', dict(files=files, tokens=c.info, counts=counts))
    log(counts=counts, tokens=c.info, manifest_sha256=digest(CACHE/'manifest.json'))


if __name__ == '__main__':
    prepare()
