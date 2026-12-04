import hashlib
import json
from pathlib import Path

from w2s.agentic.data_manifest import TASK_TYPES, digest as file_sha

ROOT = Path('/root/data2/w2s_mvp')
MANIFEST = ROOT / 'data/alfworld/manifests_v4_opd_20261201/manifest.json'
SEED = 20261203
CHECKSUMS = {
    'excluded': 'fa20c8a7f7c04352ab8c172fc6c91adeebc943517cff5aeffee81d857ede9d4f',
    'fit': 'c97a650456479113fca6db08d3aa6c6089fe9a162dc36384f3a9030236ee97a9',
    'heldout': 'f9ef92416f3da4c61dc266400306c938138fbc6ed8a82bb3c78f74f482869eb3',
}
DEPTHS = {'fit': (0, 1, 3, 6, 8, 10, 15, 25),
          'heldout': (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 15, 25)}


def encode(value, *, sort_keys=False):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False, sort_keys=sort_keys).encode('utf-8')


def digest(value):
    return hashlib.sha256(encode(value, sort_keys=True)).hexdigest()


def h(*parts):
    return hashlib.sha256(encode([SEED, *parts])).hexdigest()


def list_sha(ids):
    return hashlib.sha256(''.join(key + '\n' for key in sorted(ids)).encode('utf-8')).hexdigest()


def side(kind, key):
    return 'fit' if int(h(kind, 0, key)[:8], 16) % 5 < 2 else 'heldout'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_bytes(encode(value, sort_keys=True) + b'\n')
    pending.replace(path)


def load_roster(manifest_path=MANIFEST):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_bytes())
    entry = manifest['partitions']['train']
    path = manifest_path.parent / 'train.jsonl'
    require(entry['file'] == path.name and path.resolve() == path, 'train path')
    raw = path.read_bytes()
    train_sha = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.splitlines()]
    require(train_sha == entry['tasks_sha256'] and len(rows) == entry['count'] == 3553,
            f'train digest/count {train_sha} {len(rows)}')
    require({row['task_type'] for row in rows} == set(TASK_TYPES), 'train task types')
    require(len({row['task_id'] for row in rows}) == len({row['game_sha256'] for row in rows})
            == len(rows), 'duplicate train rows')
    train_root = Path(manifest['data_root']) / 'json_2.1.1/train'
    for row in rows:
        split, spec, trial = row['task_id'].split('/')
        template, floor = spec.rsplit('-', 1)
        require(row['partition'] == split == 'train' and floor.isdecimal()
                and floor == row['scene_group'] and spec.startswith(row['task_type'] + '-')
                and trial.startswith('trial_') and row['game_file'] == str(train_root / spec / trial / 'game.tw-pddl'),
                f'train identity {row["task_id"]}')
        row['template'] = template
    task_ids = (Path(__file__).with_name('excluded_45.txt')).read_text(encoding='utf-8').splitlines()
    excluded = set(task_ids)
    require(len(task_ids) == len(excluded) == 45 and list_sha(excluded) == CHECKSUMS['excluded'],
            'V4.1 exclusion checksum')
    blocked = [row for row in rows if row['task_id'] in excluded]
    require(len(blocked) == 45, 'missing excluded train tasks')
    scenes = {row['scene_group'] for row in blocked}
    templates = {row['template'] for row in blocked}
    games = {row['game_sha256'] for row in blocked}
    eligible = [row for row in rows if row['task_id'] not in excluded and row['scene_group'] not in scenes
                and row['template'] not in templates and row['game_sha256'] not in games]
    require((len(scenes), len(templates), len(eligible)) == (36, 42, 1813), 'exclusion counts')
    roster = {}
    for split, depths in DEPTHS.items():
        tasks = []
        for kind in TASK_TYPES:
            candidates = [row for row in eligible if row['task_type'] == kind
                          and side('scene', row['scene_group']) == side('template', row['template']) == split]
            rank = lambda row: (h('task', split, row['task_id']), row['task_id'])
            ordinals = {}
            ordered = []
            for row in sorted(candidates, key=rank):
                scene = row['scene_group']
                ordinal = ordinals.get(scene, 0)
                ordinals[scene] = ordinal + 1
                ordered.append((ordinal, rank(row), row))
            selected = [row for _, _, row in sorted(ordered)[:len(depths)]]
            require(len(selected) == len(depths), f'{split} {kind} quota')
            pick_order = lambda row: (h('greedy' if split == 'heldout' else 'shadow', row['task_id']), row['task_id'])
            subset = {row['task_id'] for row in sorted(selected, key=pick_order)[:6 if split == 'heldout' else 2]}
            depth_order = lambda row: (h('depth', split, kind, row['task_id']), row['task_id'])
            for row, depth in zip(sorted(selected, key=depth_order), depths):
                key = row['task_id']
                shadow = split == 'fit' and key in subset
                tasks.append(dict(row, split=split, depth=depth, greedy=split == 'heldout' and key in subset,
                                  shadow=shadow, cap=(6, 8, 10)[int(h('cap', key)[:8], 16) % 3] if shadow else None))
        actual = list_sha(row['task_id'] for row in tasks)
        require(actual == CHECKSUMS[split], f'{split} checksum: {actual}')
        require(len({row['scene_group'] for row in tasks}) == (20 if split == 'fit' else 31), f'{split} scene count')
        roster[split] = tasks
    for key in ('scene_group', 'template'):
        require(not ({r[key] for r in roster['fit']} & {r[key] for r in roster['heldout']}), f'overlap {key}')
    roster.update(checksums=CHECKSUMS, train_sha=train_sha, train_rows=len(rows), train_root=str(train_root))
    return roster


def verify_game(task, train_root):
    path = Path(task['game_file']).resolve(strict=True)
    require(path.is_relative_to(Path(train_root).resolve()) and file_sha(path) == task['game_sha256'],
            f'game integrity {task["task_id"]}')
    return path
