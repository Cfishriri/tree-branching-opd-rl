"""Offline, label-free splits and the two overlapping evaluation panels."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import math
import re
from types import MappingProxyType
import unicodedata
import zlib

from .spec import Protocol, fingerprint


PANEL_SIZES = MappingProxyType({'aime24': 30, 'aime25': 30, 'aime26': 30,
                                'hmmt_nov25': 30, 'hmmt_feb26': 33})


def seed(panel, qid, rep, *, root=20261216):
    if panel not in PANEL_SIZES or not isinstance(qid, str) or not qid.strip() or qid != qid.strip():
        raise ValueError('noncanonical panel or qid')
    if type(rep) is not int or not 0 <= rep < (32 if panel.startswith('aime') else 16):
        raise ValueError('invalid replicate')
    key = f'{root}:{panel}:{qid}:{rep}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'big')


@dataclass(frozen=True)
class Request:
    panel: str
    qid: str
    rep: int
    seed: int


@dataclass(frozen=True)
class Ledger:
    main: tuple[Request, ...]
    extension: tuple[Request, ...]

    @property
    def generation(self):
        # Physical work: the exact same AIME26 requests serve both panels.
        return self.main + tuple(r for r in self.extension if r.panel != 'aime26')


def panel_ledger(ids_by_panel, protocol=Protocol()):
    if ids_by_panel.keys() != PANEL_SIZES.keys():
        raise ValueError('expected all five source panels')
    main, extension = [], []
    for panel, n in PANEL_SIZES.items():
        ids = tuple(ids_by_panel[panel])
        if len(ids) != n or len(set(ids)) != n:
            raise ValueError('missing or duplicate qid in '+panel)
        aime = panel.startswith('aime')
        for rep in range(32 if aime else 16):
            for qid in ids:
                req = Request(panel, qid, rep, seed(panel, qid, rep, root=protocol.eval_seed))
                if aime:
                    main.append(req)
                if rep < 16 and (not aime or panel == 'aime26'):
                    extension.append(req)
    return Ledger(tuple(main), tuple(extension))


def normalized(text):
    """Comparison key, never a replacement for the original prompt."""
    text = unicodedata.normalize('NFKC', text).casefold().replace('−', '-')
    text = re.sub(r'\s*(?:give|provide|return) (?:only the answer|the answer only)\.?\s*$', '', text)
    text = re.sub(r'^\s*(?:problem\s*)?\d+[.)]\s+', '', text)
    text = re.sub(r'\\(?:left|right|displaystyle)\b|[\s$]', '', text)
    if not text:
        raise ValueError('empty normalized problem')
    return text


def _grams(s):
    return {s[i:i+5] for i in range(max(1, len(s)-4))}


class DuplicateIndex:
    """Exact keys + prefix-filtered 5-gram Jaccard. Recheck every proposed hit."""
    def __init__(self, threshold=0.85, *, order=None):
        if not 0 < threshold <= 1:
            raise ValueError('invalid Jaccard threshold')
        self.threshold = threshold
        self.order = order
        self.exact = {}
        self.grams = {}
        self.postings = defaultdict(list)

    def _prefix(self, grams):
        # Any fixed total order satisfies the pigeonhole prefix bound; rarest-first eliminates giant buckets.
        if self.order is not None:
            ordered = sorted(grams, key=lambda g: (self.order.get(g, 0), g))
        else:
            ordered = sorted(grams, key=lambda g: (zlib.crc32(g.encode('utf-8')), g))
        return ordered[:len(ordered)-math.ceil(self.threshold*len(ordered))+1]

    def add(self, text, ref):
        key = normalized(text)
        if key not in self.exact:
            self.exact[key] = ref
            grams = _grams(key)
            self.grams[key] = grams
            for g in self._prefix(grams):
                self.postings[g].append(key)

    def match(self, text):
        key = normalized(text)
        if key in self.exact:
            return self.exact[key], 'exact', 1.0
        grams = _grams(key)
        n = len(grams)
        lo = math.ceil(self.threshold*n)
        hi = math.floor(n/self.threshold)
        candidates = set()
        for g in self._prefix(grams):
            for k in self.postings.get(g, ()):
                m = len(self.grams[k])
                if lo <= m <= hi:
                    candidates.add(k)
        for other in sorted(candidates):
            ref = self.grams[other]
            inter = len(grams & ref)
            score = inter/(n+len(ref)-inter)
            if score >= self.threshold:
                return self.exact[other], 'near', score
        return None


def _blind(row):
    if set(row) != {'id', 'text'} or any(not isinstance(x, str) or not x.strip() for x in row.values()):
        raise ValueError('only nonempty {id,text} allowed; labels/metadata are forbidden')
    if row['id'] != row['id'].strip():
        raise ValueError('noncanonical id')
    if re.search(r'(?i)#{4}|\b(?:answer|solution|gold)\s*[:：]|</?think>|\\boxed\s*\{\s*[^}\s]', row['text']):
        raise ValueError('embedded solution or control token')
    return {'id': row['id'], 'text': row['text']}


def split_manifest(*, train, calibration, evaluation, revisions, clean_train=False, threshold=0.85):
    """Input IDs are source-qualified. Reject overlaps unless explicitly filtering train.

    Never pass labels to this API. Only manifest['train'] is an actor input. Retain
    evaluation slots (including duplicates) with flags; never silently refill a split.
    """
    if not revisions or not all(revisions.values()):
        raise ValueError('source revisions are required')
    freq = Counter()
    for rows in (evaluation, calibration, train):
        for raw in rows:
            if isinstance(raw, dict) and isinstance(raw.get('text'), str) and raw['text'].strip():
                try:
                    freq.update(_grams(normalized(raw['text'])))
                except ValueError:
                    pass
    index = DuplicateIndex(threshold, order=freq)
    seen_ids, collisions, hashes = set(), [], {}
    manifest = {'revisions': dict(revisions), 'threshold': threshold, 'collisions': collisions,
                'normalized_sha256': hashes}
    for name, rows in (('evaluation', evaluation), ('calibration', calibration), ('train', train)):
        kept = manifest[name] = []
        for raw in rows:
            row = _blind(raw)
            qid, text = row['id'], row['text']
            if qid in seen_ids:
                raise ValueError('duplicate or leaked id: '+qid)
            seen_ids.add(qid)
            hashes[qid] = hashlib.sha256(normalized(text).encode()).hexdigest()
            hit = index.match(text)
            if hit:
                ref, kind, score = hit
                collisions.append(dict(split=name, id=qid, other=ref, kind=kind, score=score))
                if name == 'train' and clean_train:
                    continue
                if name != 'evaluation':
                    raise ValueError(f'{kind} duplicate/leakage: {qid} versus {ref}')
            index.add(text, qid)
            kept.append(row)
    manifest['split_id'] = fingerprint('split-v1', manifest)
    return manifest


def audit_exposure(evaluation, *, actual, planned, unused, pilot):
    """Keep historical use separate from overlap with a never-used candidate."""
    index = DuplicateIndex()
    for row in evaluation:
        index.add(row['text'], row['id'])
    return {name: [(row['id'], hit) for row in rows if (hit := index.match(row['text']))]
            for name, rows in (('actual', actual), ('planned', planned), ('unused', unused), ('pilot', pilot))}
