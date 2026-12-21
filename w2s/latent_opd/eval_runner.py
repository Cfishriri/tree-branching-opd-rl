"""Deterministic physical request blocks and independently resumable scoring."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from uuid import uuid4

from .assets import PANEL_SIZES, panel_ledger
from .spec import Protocol, fingerprint


def read_json(path):
    return json.loads(Path(path).read_bytes())


def publish_file(path, data):
    """Single-writer publication; unrelated stale .part files are never accepted or overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.'+uuid4().hex+'.part')
    with tmp.open('w', encoding='utf8', newline='\n') as f:
        if isinstance(data, str):
            f.write(data)
        else:
            json.dump(data, f, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@dataclass(frozen=True)
class Block:
    key: str
    requests: tuple


def split_blocks(ids_by_panel, *, block_size=5, protocol=Protocol()):
    if block_size < 1:
        raise ValueError('invalid question block size')
    ledger = panel_ledger(ids_by_panel, protocol)
    by_key = {(r.panel, r.qid, r.rep): r for r in ledger.generation}
    blocks = []
    for first, last in ((0, 8), (8, 16), (16, 32)):
        for panel in PANEL_SIZES:
            if first == 16 and not panel.startswith('aime'):
                continue
            ids = sorted(ids_by_panel[panel], key=lambda q: by_key[panel, q, 0].seed)
            for i in range(0, len(ids), block_size):
                requests = tuple(by_key[panel, q, rep] for rep in range(first, last)
                                 for q in ids[i:i+block_size])
                blocks.append(Block(f'{panel}-{first}-{i}', requests))
    return tuple(blocks)


@dataclass(frozen=True)
class Manifest:
    run: str
    weights: str
    grader: str
    blocks: tuple

    def __post_init__(self):
        keys = [b.key for b in self.blocks]
        reqs = [(r.panel, r.qid, r.rep) for b in self.blocks for r in b.requests]
        if (not self.run or not self.weights or not self.grader or not reqs
                or len(set(keys)) != len(keys) or len(set(reqs)) != len(reqs)
                or any(not re.fullmatch('[a-z0-9_-]+', k) for k in keys)):
            raise ValueError('invalid or overlapping evaluation manifest')

    @property
    def generation_id(self):
        return fingerprint('generation', [self.run, self.weights])

    @property
    def grading_id(self):
        return fingerprint('grading', [self.generation_id, self.grader])


def mark_exported(root, manifest):
    """Call only after validating the policy COMMITTED receipt."""
    publish_file(Path(root)/manifest.generation_id/'exported.json',
                 dict(run=manifest.run, weights=manifest.weights))


def _path(root, manifest, block, stage):
    identity = {'generated': manifest.generation_id, 'graded': manifest.grading_id}[stage]
    return Path(root)/identity/stage/(block.key+'.json')


def _validate(block, stage, records):
    if len(records) != len(block.requests):
        raise ValueError('incomplete evaluation block')
    for r, item in zip(block.requests, records):
        if (item['panel'], item['qid'], item['rep'], item['seed']) != (r.panel, r.qid, r.rep, r.seed):
            raise ValueError('request identity mismatch')
        if stage == 'generated':
            if (not item['token_ids'] or not all(type(t) is int and t >= 0 for t in item['token_ids'])
                    or not item['finish_reason'] or not math.isfinite(item['seconds']) or item['seconds'] < 0):
                raise ValueError('invalid generated record')
        elif any(type(item[k]) is not bool for k in ('correct', 'format_error')):
            raise ValueError('invalid grade')


def _read(path, block, stage, parent):
    if not path.is_file():
        return None
    doc = json.loads(path.read_bytes())
    _validate(block, stage, doc['records'])
    expected = fingerprint(stage, [parent, block.key, doc['records']])
    if doc['sha256'] != expected:
        raise ValueError('block checksum or lineage mismatch')
    return expected


def write_block(root, manifest, block, stage, records):
    if block not in manifest.blocks:
        raise ValueError('unregistered block')
    path = _path(root, manifest, block, stage)
    parent = manifest.generation_id
    if stage == 'graded':
        source = _read(_path(root, manifest, block, 'generated'), block, 'generated', parent)
        if not source:
            raise ValueError('generation required before grading')
        parent = [manifest.grading_id, source]
    _validate(block, stage, records)
    checksum = fingerprint(stage, [parent, block.key, records])
    if path.exists():
        if _read(path, block, stage, parent) != checksum:
            raise ValueError('conflicting completed block')
        return
    publish_file(path, dict(sha256=checksum, records=records))


def reconcile_marks(root, manifest, marks=None):
    """Rebuild the three states from validated files, not a possibly interrupted ledger."""
    result = dict(marks or {})
    export = Path(root)/manifest.generation_id/'exported.json'
    exported = export.is_file() and json.loads(export.read_bytes()) == dict(run=manifest.run, weights=manifest.weights)
    generated, graded = [], []
    for b in manifest.blocks:
        source = _read(_path(root, manifest, b, 'generated'), b, 'generated', manifest.generation_id)
        if source:
            generated.append(b.key)
            if _read(_path(root, manifest, b, 'graded'), b, 'graded', [manifest.grading_id, source]):
                graded.append(b.key)
    result.update(exported=exported, generated=generated, graded=graded,
                  generation_id=manifest.generation_id, grading_id=manifest.grading_id)
    return result


def build_worker_env(root, worker, *, base=None):
    """root is the verified project root, e.g. /root/data2/w2s_mvp on :34591."""
    if not re.fullmatch('[A-Za-z0-9_-]+', worker) or not Path(root).is_absolute():
        raise ValueError('need absolute project root and isolated worker name')
    root = Path(root).resolve()
    if root == Path('/tmp') or Path('/tmp') in root.parents:
        raise ValueError('system temporary directory is forbidden')
    env = dict(os.environ if base is None else base)
    for key in list(env):
        if key.startswith(('MASTER_', 'TORCHELASTIC_')) or key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE',
                                                                   'LOCAL_WORLD_SIZE', 'GROUP_RANK'):
            env.pop(key)
    for name, folder in [('TMPDIR', 'tmp'), ('VLLM_CACHE_ROOT', 'cache/vllm'),
                         ('VLLM_CONFIG_ROOT', 'cache/vllm-config'), ('CUDA_CACHE_PATH', 'cache/cuda'),
                         ('TORCH_HOME', 'cache/torch'), ('TORCHINDUCTOR_CACHE_DIR', 'cache/inductor'),
                         ('TRITON_CACHE_DIR', 'cache/triton'), ('XDG_CACHE_HOME', 'cache/xdg'),
                         ('HF_HOME', 'cache/hf')]:
        path = (root/folder/worker).resolve()
        if root not in path.parents:
            raise ValueError('worker path outside project')
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env.update(TMP=env['TMPDIR'], TEMP=env['TMPDIR'], VLLM_USE_V1='1',
               VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_USE_FLASHINFER_SAMPLER='0',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_CACHE=env['HF_HOME'],
               TRANSFORMERS_CACHE=env['HF_HOME'], PYTHONDONTWRITEBYTECODE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', VLLM_WORKER_MULTIPROC_METHOD='spawn')
    return env
