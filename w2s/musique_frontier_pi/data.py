"""Materialize public retrieval assets separately from sealed QA annotations."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import string
import unicodedata

PANEL_SEED = 20261204
DAG_RULE = "#i -> question_decomposition[i - 1]['id'] (1-based)"
LITERAL_HASH_TITLES = {'2hop__444285_737459': '#9 Dream >> performer',
                       '2hop__169108_61463': '#9 Dream >> lyrics by'}
PROTOCOL_SHA = '475833abd10eb0c7c26552c41ef67f27292cea3b537050a2efea737e086d0eb0'
SCORER = 'StonyBrookNLP/musique@922ac98f19a201998dbdae6d7f2887a5258dbdeb evaluate_v1.0.py / metrics/answer.py'


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def digest(*parts):
    return sha256(json.dumps(parts, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def file_sha(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.part')
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


@dataclass(frozen=True)
class PublicQuestion:
    id: str
    question: str


class DatasetContract(ValueError):
    pass


def parse(row, corpus):
    qid = row.get('id', '<missing>')

    def require(ok, reason):
        if not ok:
            raise DatasetContract(f'{qid}: {reason}')

    require(isinstance(qid, str) and re.fullmatch(r'[234]hop\d*__.+', qid), 'invalid official id')
    require(row.get('answerable') is True, 'expected answerable record')
    require(isinstance(row.get('question'), str) and row['question'].strip(), 'invalid question')
    require(isinstance(row.get('answer'), str) and isinstance(row.get('answer_aliases'), list)
            and all(isinstance(a, str) for a in row['answer_aliases']), 'invalid gold answers')
    require(isinstance(row.get('paragraphs'), list) and row['paragraphs'], 'missing paragraphs')
    keys = {}
    for para in row['paragraphs']:
        require(isinstance(para, dict) and type(para.get('idx')) is int and para['idx'] not in keys
                and isinstance(para.get('title'), str) and isinstance(para.get('paragraph_text'), str)
                and type(para.get('is_supporting')) is bool, 'invalid paragraph')
        title, body = para['title'], para['paragraph_text']
        key = keys[para['idx']] = sha256(normalize(body).encode()).hexdigest()
        display = (normalize(title), title, body)
        if key not in corpus or display < corpus[key]:
            corpus[key] = display
    hops = row.get('question_decomposition')
    require(isinstance(hops, list) and len(hops) == int(qid[0]), 'invalid decomposition length')
    require(all(isinstance(h, dict) and type(h.get('id')) is int for h in hops), 'invalid hop IDs')
    ids = [h['id'] for h in hops]
    require(len(set(ids)) == len(ids), 'duplicate hop ID')
    deps, support = {}, {}
    for h in hops:
        hid, idx, question = h['id'], h.get('paragraph_support_idx'), h.get('question')
        require(type(idx) is int and idx in keys, f'unmappable support index: {idx}')
        require(isinstance(question, str), 'invalid decomposition question')
        refs = [] if LITERAL_HASH_TITLES.get(qid) == question else [int(i) for i in re.findall(r'#(\d+)', question)]
        require(all(1 <= i <= len(ids) for i in refs), f'dangling reference: {refs}')
        deps[hid] = {ids[i - 1] for i in refs}
        support[hid] = keys[idx]
    closed = {}

    def visit(hid, pending):
        require(hid not in pending, f'self-loop or cycle at hop {hid}')
        if hid not in closed:
            parent_ids = deps[hid]
            closed[hid] = parent_ids.union(*(visit(p, pending | {hid}) for p in parent_ids))
        return closed[hid]

    entries = [[support[h], sorted({support[p] for p in visit(h, set())})] for h in ids]
    return PublicQuestion(qid, row['question']), dict(hops=len(ids), support=entries,
                                                     answers=[row['answer'], *row['answer_aliases']])


def frontier(private, seen):
    return tuple(sorted({key for key, prereqs in private['support']
                         if key not in seen and seen.issuperset(prereqs)}))


def answer_normalize(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def score(answer, private):
    if answer is None:
        return 0, 0.0
    pred = answer_normalize(answer).split()
    em, f1 = 0, 0.0
    for gold in private['answers']:
        gold = answer_normalize(gold).split()
        em = max(em, int(pred == gold))
        overlap = sum((Counter(pred) & Counter(gold)).values())
        if overlap:
            p, r = overlap / len(pred), overlap / len(gold)
            f1 = max(f1, 2 * p * r / (p + r))
        elif not pred and not gold:
            f1 = 1.0
    return em, f1


def select_main(dev, size=400):
    strata = {h: [qid for qid in dev if int(qid[0]) == h] for h in (2, 3, 4)}
    if len(dev) < size:
        raise DatasetContract('not enough dev IDs for main panel')
    quota = {h: size * len(ids) // len(dev) for h, ids in strata.items()}
    order = sorted(strata, key=lambda h: (-(size * len(strata[h]) % len(dev)), h))
    for h in order[:size - sum(quota.values())]:
        quota[h] += 1
    return [qid for h in strata for qid in sorted(strata[h], key=lambda q: (digest(PANEL_SEED, 'main', q), q))[:quota[h]]]


def prepare(root):
    from .bm25 import BM25

    root = Path(root)
    index_dir = root / 'bm25_index_v1'
    index_dir.mkdir(exist_ok=False)
    corpus, public, raw_hashes, revisions, all_ids = {}, {}, {}, {}, set()
    for split in ('train', 'dev'):
        rows, sealed = {}, {}
        path = root / f'musique_ans_v1.0_{split}.jsonl'
        raw_hashes[path.name] = file_sha(path)
        headers = path.with_name(path.name + '.http').read_text(encoding='utf-8')
        revisions[split] = sorted(set(re.findall(r'^x-repo-commit:\s*([0-9a-f]+)', headers, re.I | re.M)))
        if len(revisions[split]) != 1:
            raise DatasetContract(f'{split}: mirror revision not pinned: {revisions[split]}')
        with path.open(encoding='utf-8') as f:
            for line in f:
                question, private = parse(json.loads(line), corpus)
                if question.id in all_ids:
                    raise DatasetContract(f'duplicate question ID: {question.id}')
                all_ids.add(question.id)
                rows[question.id], sealed[question.id] = question.question, private
        public[split] = rows
        dump(index_dir / f'{split}_public.json', rows)
        dump(index_dir / f'{split}_sealed.json', sealed)
        print(f'validated {split}: {len(rows)} IDs', flush=True)
    rows = [[key, title, body] for key, (_, title, body) in sorted(corpus.items())]
    dump(index_dir / 'corpus.json', rows)
    dump(index_dir / 'main_panel.json', select_main(public['dev']))
    BM25.build(rows).save(index_dir)
    manifest = dict(dataset='bdsaglam/musique MuSiQue-Ans v1.0', revisions=revisions, raw_sha256=raw_hashes,
                    ids_sha256={k: digest(*sorted(v)) for k, v in public.items()}, dag_rule=DAG_RULE,
                    counts={k: len(v) for k, v in public.items()}, paragraphs=len(rows), scorer=SCORER,
                    literal_hash_titles=LITERAL_HASH_TITLES,
                    assets_sha256={p.name: file_sha(p) for p in sorted(index_dir.iterdir())})
    dump(index_dir / 'manifest.json', manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    import sys
    prepare(sys.argv[1])
