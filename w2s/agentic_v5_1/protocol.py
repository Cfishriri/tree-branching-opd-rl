"""Frozen V5.1 roster, token accounting, and relay transitions."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from w2s.agentic.data_manifest import TASK_TYPES, digest as file_sha
from w2s.agentic_v5_stage0.roster import CHECKSUMS, MANIFEST, ROOT, encode, list_sha, require, write_json

SEED = 20261204
DEPTHS = (0, 1, 3, 6)
STAGE1_DEPTHS = (0, 1)
CAP = 150_000
PROTOCOL_SHA = '091921baaf24a64b923b8d19d6082f86336f5bb6ead1cd13c686f20247b53c1c'
STAGE0_PROTOCOL_SHA = '22fa4d5d9601117360fb369091fc8efcc27b995475e7547527d042868a58d86c'
STAGE1_ROSTER = ROOT / 'runs/v5_1_32b8b_20261204_015203/roster.json'
STAGE1_ROSTER_SHA = 'c0ea9caaacde97eb1347fee61cadfa4ad4bb905d1e6f957493d90c9609c9dab2'
STAGE1_STREAM_SHA = 'c3fe986815176aa2aa9fddc4551b5e96ea66c8181afdb6a72410f99d052cc25c'
TRAIN_SHA = 'dce8951b44e0365719703879cea74f1fd53d4bc21cb3eed4ed8c3bb001c6e3e8'
POOL_COUNTS = dict(zip(sorted(TASK_TYPES), (23, 325, 186, 82, 86, 406)))
UUIDS = ('GPU-6e7bdb7c-f0c1-d0b3-44f0-66304ca60f1c', 'GPU-34c88f6b-c903-1130-23d0-91735daf479c')
MODEL_ROOT = Path('/public/huggingface-models/Qwen')
PHASES = ('rollout', 'score', 'calibration', 'opd', 'baseline_and_eval', 'baseline_eval', 'summary')


def stage1_roster():
    require(STAGE1_ROSTER.resolve(strict=True) == STAGE1_ROSTER, 'Stage 1 roster path')
    data = STAGE1_ROSTER.read_bytes()
    require(hashlib.sha256(data).hexdigest() == STAGE1_ROSTER_SHA, 'Stage 1 roster SHA-256')
    roster = json.loads(data)
    calibration, diagnostic, stream = (roster[key] for key in ('calibration', 'diagnostic', 'stream'))
    reserved = [row['task_id'] for row in calibration + diagnostic]
    ids = [row['task_id'] for row in stream]
    require(roster['protocol_sha'] == STAGE0_PROTOCOL_SHA and roster['train_sha'] == TRAIN_SHA
            and (len(calibration), len(diagnostic), len(ids)) == (12, 96, 3445)
            and len(set(reserved + ids)) == 3553 and all(row['depth'] == 0 for row in calibration)
            and all(row['partition'] == 'train' for row in calibration + diagnostic + stream)
            and list_sha(reserved) == roster['list_sha']
            and hashlib.sha256(''.join(key + '\n' for key in ids).encode()).hexdigest()
                == roster['stream_sha'] == STAGE1_STREAM_SHA, 'Stage 1 roster integrity')
    return roster, data


def h(*parts):
    return hashlib.sha256(encode([SEED, *parts])).hexdigest()


def train_rows(manifest_path):
    manifest = json.loads(manifest_path.read_bytes())
    entry = manifest['partitions']['train']
    path = manifest_path.parent / 'train.jsonl'
    require(entry['file'] == path.name and path.resolve() == path, 'roster_integrity: train path')
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == entry['tasks_sha256'] == TRAIN_SHA,
            'roster_integrity: train hash')
    rows = [json.loads(line) for line in data.splitlines()]
    require(len(rows) == len({row['task_id'] for row in rows}) == entry['count'] == 3553
            and {row['task_type'] for row in rows} == set(TASK_TYPES), 'roster_integrity: train counts')
    root = Path(manifest['data_root']) / 'json_2.1.1/train'
    require(root.is_relative_to(ROOT), 'roster_integrity: train root')
    for row in rows:
        split, spec, trial = row['task_id'].split('/')
        template, scene = spec.rsplit('-', 1)
        require(split == row['partition'] == 'train' and scene == row['scene_group'] and scene.isdecimal()
                and spec.startswith(row['task_type'] + '-') and trial.startswith('trial_')
                and Path(row['game_file']) == root / spec / trial / 'game.tw-pddl',
                'roster_integrity: train identity')
        row['template'] = template
    return rows, root


def pool_b(rows, v4, v5):
    by_id = {row['task_id']: row for row in rows}
    require(not v4 & v5 and v4 | v5 <= by_id.keys(), 'roster_integrity: exclusion IDs')
    scenes = {by_id[key]['scene_group'] for key in v4}
    templates4 = {by_id[key]['template'] for key in v4}
    templates5 = {by_id[key]['template'] for key in v5}
    require((len(v4), len(scenes), len(templates4), len(v5), len(templates5)) == (45, 36, 42, 120, 89),
            'roster_integrity: exclusions')
    pool = [row for row in rows if row['task_id'] not in v4 | v5 and row['scene_group'] not in scenes
            and row['template'] not in templates4 | templates5]
    counts = Counter(row['task_type'] for row in pool)
    require(counts == POOL_COUNTS and len(pool) == 1108 and len({r['scene_group'] for r in pool}) == 72,
            f'roster_integrity: Pool B {dict(counts)}')
    return pool


def select(pool, rows):
    calibration, diagnostic = [], []
    for kind in sorted(TASK_TYPES):
        ranked = sorted((r for r in pool if r['task_type'] == kind),
                        key=lambda r: (h('task', kind, r['task_id']), r['task_id']))
        require(len(ranked) >= 18, f'roster_integrity: underfilled {kind}')
        calibration.extend(dict(r, depth=0) for r in ranked[:2])
        chosen = sorted(ranked[2:18], key=lambda r: (h('depth', kind, r['task_id']), r['task_id']))
        diagnostic.extend(dict(r, depth=DEPTHS[i % 4]) for i, r in enumerate(chosen))
    excluded = {r['task_id'] for r in calibration + diagnostic}
    require(len(excluded) == 108, 'roster_integrity: roster overlap')
    stream = sorted((r for r in rows if r['task_id'] not in excluded),
                    key=lambda r: (h('stream', r['task_id']), r['task_id']))
    return dict(calibration=sorted(calibration, key=lambda r: r['task_id']),
                diagnostic=sorted(diagnostic, key=lambda r: r['task_id']), stream=stream,
                list_sha=list_sha(excluded),
                stream_sha=hashlib.sha256(''.join(r['task_id'] + '\n' for r in stream).encode()).hexdigest())


def freeze(run, protocol_path, previous_roster, manifest_path=MANIFEST):
    require(file_sha(protocol_path) == PROTOCOL_SHA, 'roster_integrity: protocol hash')
    rows, root = train_rows(manifest_path)
    from w2s.agentic_v5_stage0 import roster as v5_roster
    v4_path = Path(v5_roster.__file__).with_name('excluded_45.txt')
    v4 = set(v4_path.read_text(encoding='utf-8').splitlines())
    require(list_sha(v4) == CHECKSUMS['excluded'], 'roster_integrity: V4.1 digest')
    bundle = json.loads(previous_roster.read_bytes())
    old = bundle['roster']
    require(v5_roster.digest(old) == bundle['sha256'] and old['train_sha'] == TRAIN_SHA,
            'roster_integrity: V5 roster digest')
    v5 = set()
    for part in ('fit', 'heldout'):
        keys = [row['task_id'] for row in old[part]]
        require(list_sha(keys) == CHECKSUMS[part], f'roster_integrity: V5 {part} digest')
        v5.update(keys)
    roster = select(pool_b(rows, v4, v5), rows)
    roster.update(train_root=str(root), train_sha=TRAIN_SHA, protocol_sha=PROTOCOL_SHA,
                  manifest_sha=file_sha(manifest_path), v4_list_sha=CHECKSUMS['excluded'],
                  v5_roster_sha=bundle['sha256'], pool_counts=POOL_COUNTS)
    write_json(run / 'roster.json', roster)
    return roster


class TokenCap:
    def __init__(self, limit=CAP):
        self.limit = limit
        self.generated = 0

    @property
    def remaining(self):
        return self.limit - self.generated

    def take(self, lanes):
        count = min(lanes, self.remaining)
        self.generated += count
        return count


def advantages(rewards):
    require(len(rewards) == 4 and set(rewards) <= {0, 1}, 'invalid binary forest rewards')
    mean = sum(rewards) / 4
    if mean in (0, 1):
        return (0.0,) * 4
    std = (mean * (1 - mean)) ** 0.5
    return tuple((value - mean) / std for value in rewards)


def continue_stage1(verdict):
    require(verdict['verdict'] in {'GO_STAGE1', 'STOP', 'INCONCLUSIVE'}, 'invalid Stage 0 verdict')
    return verdict['hard_checks_pass'] is True


def next_phase(current=None, *, verdict=None):
    if current is None:
        return PHASES[0]
    if current == 'calibration' and not continue_stage1(verdict):
        return None
    index = PHASES.index(current) + 1
    return PHASES[index] if index < len(PHASES) else None
