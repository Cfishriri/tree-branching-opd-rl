"""Build deterministic, disjoint ALFWorld manifests using only the standard library."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re


TASK_TYPES = (
    'pick_and_place_simple', 'look_at_obj_in_light',
    'pick_clean_then_place_in_recep', 'pick_heat_then_place_in_recep',
    'pick_cool_then_place_in_recep', 'pick_two_obj_and_place',
)
PARTITIONS = ('train_smoke', 'train_dev', 'valid_seen', 'valid_unseen', 'train_sealed')
TRAIN_PARTITIONS = ('train_smoke', 'train_dev', 'train_sealed')
DEFAULT_SIZES = dict(train_smoke=12, train_dev=60, train_sealed=300)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def _rank(seed, value):
    return hashlib.sha256((str(seed) + '\0' + value).encode('utf-8')).hexdigest()


def _atomic(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text, encoding='utf-8', newline='\n')
    temporary.replace(path)


def _identity(path, split_root):
    relative = path.relative_to(split_root)
    task_dir = next((part for part in relative.parts[:-1]
                     if any(part == task or part.startswith(task + '-') for task in TASK_TYPES)), None)
    if task_dir is None:
        raise ValueError('Cannot determine ALFWorld task type: ' + str(path))
    task = next(task for task in TASK_TYPES if task_dir == task or task_dir.startswith(task + '-'))
    # ALFRED directories usually end in a floor number, e.g. Apple-None-CounterTop-201.
    floor = re.search(r'FloorPlan[_-]?(\d+[A-Za-z0-9]*)', relative.as_posix(), re.IGNORECASE)
    suffix = task_dir[len(task):].strip('-')
    trailing_floor = re.search(r'(?:^|-)(\d+)$', suffix)
    if floor:
        scene = floor[1]
    elif trailing_floor:
        scene = trailing_floor[1]
    elif suffix:
        scene = 'objects:' + suffix
    else:
        # Fixtures / distributions may store layout names in a separate component.
        components = relative.parts[:-1]
        index = components.index(task_dir)
        scene = next((p for p in components[index + 1:]
                      if not p.lower().startswith(('trial', 'problem'))), None)
        if scene is None:
            scene = 'unidentified'
    return task, scene, relative.parent.as_posix()


def _scan(root, split, seed):
    split_root = root / 'json_2.1.1' / split
    if not split_root.is_dir():
        raise ValueError('Missing ALFWorld split: ' + str(split_root))
    paths = sorted(split_root.rglob('game.tw-pddl'), key=lambda p: p.relative_to(split_root).as_posix())
    if not paths:
        raise ValueError('No game.tw-pddl files in ' + str(split_root))
    rows = []
    for path in paths:
        task, scene, trial = _identity(path, split_root)
        rows.append(dict(task_id=split + '/' + trial, task_type=task, scene_group=scene,
                         game_file=str(path.resolve()), game_sha256=digest(path), seed=seed,
                         trial_id=trial))
    return rows


def _quotas(size):
    quotient, remainder = divmod(size, len(TASK_TYPES))
    return {task: quotient + (i < remainder) for i, task in enumerate(TASK_TYPES)}


def _group_pools(rows, sizes, seed, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    pools = {part: [] for part in TRAIN_PARTITIONS}
    counts = {part: Counter() for part in TRAIN_PARTITIONS}
    targets = {part: _quotas(sizes[part]) for part in TRAIN_PARTITIONS}
    for group in sorted(groups, key=lambda value: (_rank(seed, value), value)):
        composition = Counter(r['task_type'] for r in groups[group])
        # Fill the largest relative unmet stratified quota, with deterministic ties.
        def score(part):
            target = targets[part]
            gain = sum(min(max(target[t] - counts[part][t], 0), composition[t]) / target[t]
                       for t in TASK_TYPES if target[t])
            fullness = sum(counts[part].values()) / max(sizes[part], 1)
            return gain, -fullness, -TRAIN_PARTITIONS.index(part)
        active = [p for p in TRAIN_PARTITIONS if sizes[p] > 0]
        if not active:
            break
        partition = max(active, key=score)
        pools[partition].extend(groups[group])
        counts[partition].update(composition)
    return pools


def _training_split(rows, sizes, seed):
    pools = _group_pools(rows, sizes, seed, 'scene_group')
    available = Counter(row['task_type'] for row in rows)
    # Use trial-level groups whenever scene pools underfill a task quota that the source can satisfy.
    fallback = any(sizes[p] and available[t] >= sum(_quotas(sizes[q])[t] for q in TRAIN_PARTITIONS)
                   and sum(r['task_type'] == t for r in pools[p]) < _quotas(sizes[p])[t]
                   for p in TRAIN_PARTITIONS for t in TASK_TYPES)
    if not fallback:
        fallback = any(sizes[p] and available[t] >= sum(_quotas(sizes[q])[t] > 0 for q in TRAIN_PARTITIONS)
                       and _quotas(sizes[p])[t] and not any(r['task_type'] == t for r in pools[p])
                       for p in TRAIN_PARTITIONS for t in TASK_TYPES)
    mode = 'scene_group'
    if fallback:
        mode = 'trial_id'
        pools = _group_pools(rows, sizes, seed, 'trial_id')
    selected = {}
    for partition in TRAIN_PARTITIONS:
        selected[partition] = []
        quotas = _quotas(sizes[partition])
        for task in TASK_TYPES:
            candidates = sorted((r for r in pools[partition] if r['task_type'] == task),
                                key=lambda r: (_rank(seed, r['task_id']), r['task_id']))
            for row in candidates[:quotas[task]]:
                result = dict(row)
                if fallback:
                    result['isolation_group'] = 'trial:' + result['trial_id']
                result.pop('trial_id')
                result['partition'] = partition
                selected[partition].append(result)
        if len(rows) >= sum(sizes.values()) and len(selected[partition]) != sizes[partition]:
            raise ValueError(f'Training quota underfilled for {partition}: {len(selected[partition])} != {sizes[partition]}')
    return selected, mode


def _assert_disjoint(partitions, mode):
    for field in ('task_id', 'game_sha256'):
        seen = set()
        for partition in PARTITIONS:
            values = [row[field] for row in partitions[partition]]
            if len(values) != len(set(values)) or seen.intersection(values):
                raise ValueError('Cross-partition or duplicate ' + field + ' in ' + partition)
            seen.update(values)
    scenes = set()
    for partition in TRAIN_PARTITIONS:
        values = {row['scene_group'] if mode == 'scene_group' else row['isolation_group']
                  for row in partitions[partition]}
        if scenes.intersection(values):
            raise ValueError('Training group isolation failed: ' + mode)
        scenes.update(values)


def build_manifest(alfworld_data=None, output_dir=None, *, seed=20261127, smoke=False,
                   train_smoke=12, train_dev=60, train_sealed=300):
    """Return the manifest after writing its five JSONL partitions; refuse overwrites."""
    if output_dir is None:
        raise ValueError('output_dir is required')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    sizes = dict(train_smoke=train_smoke, train_dev=train_dev, train_sealed=train_sealed)
    if any(type(n) is not int or n < 0 for n in sizes.values()):
        raise ValueError('Training partition sizes must be nonnegative integers')
    output = Path(output_dir).resolve()
    targets = [output / 'alfworld_manifest.json'] + [output / (p + '.jsonl') for p in PARTITIONS]
    if any(path.exists() or path.with_suffix(path.suffix + '.tmp').exists() for path in targets):
        raise FileExistsError('Refusing to overwrite an existing ALFWorld manifest or partition')
    if smoke:
        sizes = dict(train_smoke=6, train_dev=12, valid_seen=12, valid_unseen=12, train_sealed=12)
        partitions = {}
        for index, partition in enumerate(PARTITIONS):
            partitions[partition] = []
            for i in range(sizes[partition]):
                task = TASK_TYPES[i % len(TASK_TYPES)]
                # Global indices keep synthetic game identity disjoint across partitions.
                game = 'synthetic://' + task + '/' + str(index * 100000 + i)
                partitions[partition].append(dict(task_id=partition + '/' + task + '/' + f'{i:04d}',
                    partition=partition, task_type=task, scene_group=partition + ':' + str(i),
                    game_file=game, game_sha256=hashlib.sha256(game.encode('utf-8')).hexdigest(), seed=seed))
        manifest = dict(schema_version=1, kind='synthetic_smoke_v1', grammar_version='2.1.1',
                        alfworld_data_root=None, seed=seed, task_types=list(TASK_TYPES),
                        group_isolation_mode='scene_group')
    else:
        if alfworld_data is None:
            raise ValueError('--alfworld-data is required unless --smoke is selected')
        root = Path(alfworld_data).resolve()
        source = {split: _scan(root, split, seed) for split in ('train', 'valid_seen', 'valid_unseen')}
        first = Path(source['train'][0]['game_file']).read_text(encoding='utf-8')
        grammar = '2.1.1' if 'in/on' in first else '2.1.3'
        partitions = {}
        evaluation_hashes = set()
        for split in ('valid_seen', 'valid_unseen'):
            partitions[split] = []
            for row in source[split]:
                result = {k: v for k, v in row.items() if k != 'trial_id'}
                result['partition'] = split
                partitions[split].append(result)
                evaluation_hashes.add(row['game_sha256'])
        # Deduplicate train games before grouping, and never borrow an evaluation game.
        unique = {}
        for row in source['train']:
            if row['game_sha256'] not in evaluation_hashes:
                unique.setdefault(row['game_sha256'], row)
        training, mode = _training_split(list(unique.values()), sizes, seed)
        partitions.update(training)
        manifest = dict(schema_version=1, kind='alfworld_tw_v1', grammar_version=grammar,
                        alfworld_data_root=str(root), seed=seed, task_types=list(TASK_TYPES),
                        group_isolation_mode=mode, requested_train_counts=sizes,
                        source_counts={split: len(rows) for split, rows in source.items()},
                        train_duplicate_or_evaluation_overlap_excluded=len(source['train']) - len(unique))
        if mode != 'scene_group':
            manifest['group_isolation_reason'] = 'Scene pools cannot cover the available task classes; use trial_dir/problem groups'
    _assert_disjoint(partitions, manifest['group_isolation_mode'])
    output.mkdir(parents=True, exist_ok=True)
    manifest['partitions'] = {}
    for partition in PARTITIONS:
        rows = partitions[partition]
        path = output / (partition + '.jsonl')
        _atomic(path, ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows))
        manifest['partitions'][partition] = dict(count=len(rows), file=path.name, sha256=digest(path))
    _atomic(output / 'alfworld_manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--alfworld-data', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261127)
    parser.add_argument('--train-smoke-size', type=int, default=12)
    parser.add_argument('--train-dev-size', type=int, default=60)
    parser.add_argument('--train-sealed-size', type=int, default=300)
    args = parser.parse_args(argv)
    if args.smoke and args.alfworld_data is not None:
        parser.error('--smoke and --alfworld-data are mutually exclusive')
    build_manifest(args.alfworld_data, args.output_dir, seed=args.seed, smoke=args.smoke,
                   train_smoke=args.train_smoke_size, train_dev=args.train_dev_size,
                   train_sealed=args.train_sealed_size)
    return 0


def select_v2_diverse(rows, per_type, seed, *, require_unique=False):
    """Metadata-only selection: one representative per scene before any repeat."""
    selected = []
    allowed = ('task_id', 'task_type', 'scene_group', 'game_file', 'game_sha256', 'seed', 'partition', 'isolation_group')
    for task in TASK_TYPES:
        candidates = sorted((r for r in rows if r['task_type'] == task),
                            key=lambda r: (_rank(seed, r['task_id']), r['task_id']))
        groups = defaultdict(list)
        for row in candidates:
            groups[row['scene_group']].append(row)
        if len(candidates) < per_type or require_unique and len(groups) < per_type:
            raise ValueError('V2 quota/unique scene underfill: ' + task)
        first = [groups[scene][0] for scene in sorted(groups, key=lambda scene: (_rank(seed, str(scene)), str(scene)))]
        used = {r['task_id'] for r in first}
        ordered = first + [r for r in candidates if r['task_id'] not in used]
        selected.extend({key: row[key] for key in allowed if key in row} for row in ordered[:per_type])
    return selected


def v2_cluster_stats(rows):
    counts = Counter(r['scene_group'] for r in rows)
    return dict(count=len(rows), unique_scene_groups=len(counts),
        cluster_size_distribution=dict(sorted(Counter(counts.values()).items())),
        by_task_type={task: dict(count=sum(r['task_type'] == task for r in rows),
            unique_scene_groups=len({r['scene_group'] for r in rows if r['task_type'] == task})) for task in TASK_TYPES})


def validate_v2_isolation(pools, mode):
    if mode not in ('scene_group', 'trial_id'):
        raise ValueError('Unknown frozen training isolation mode')
    for key in ('task_id', 'game_sha256', 'scene_group' if mode == 'scene_group' else 'isolation_group'):
        seen = set()
        for rows in pools.values():
            values = [r[key] for r in rows]
            if seen.intersection(values) or key in ('task_id', 'game_sha256') and len(values) != len(set(values)):
                raise ValueError('V2 training isolation failed: ' + key)
            seen.update(values)


def build_v2_manifest(source_manifest, output_dir, *, seed=20261129):
    source_manifest, output = Path(source_manifest).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError('Frozen V2 manifest refuses an existing destination')
    source = json.loads(source_manifest.read_text(encoding='utf-8'))
    pools, assets = {}, [{'path': str(source_manifest), 'sha256': digest(source_manifest)}]
    for partition in ('train_smoke', 'train_dev', 'train_sealed'):
        entry = source['partitions'][partition]
        path = source_manifest.parent / entry['file']
        if digest(path) != entry['sha256']:
            raise ValueError('Source partition hash mismatch: ' + partition)
        rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
        if len(rows) != entry['count']:
            raise ValueError('Source partition count mismatch')
        pools[partition] = rows
        assets.append({'path': str(path), 'sha256': digest(path)})
    mode = source.get('group_isolation_mode', 'scene_group')
    validate_v2_isolation(pools, mode)
    selections = dict(preflight_v2_6=select_v2_diverse(pools['train_smoke'], 1, seed),
        dev_v2_24=select_v2_diverse(pools['train_dev'], 4, seed),
        confirm_v2_90=select_v2_diverse(pools['train_sealed'], 15, seed, require_unique=True))
    selections['dev_v2_diag12'] = select_v2_diverse(selections['dev_v2_24'], 2, seed)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema_version=2, protocol='v2', kind=source['kind'], selection_seed=seed,
        source_manifest_sha256=digest(source_manifest), source_assets=assets,
        group_isolation_mode=mode,
        confirmation_size=90, confirmation_seeds=[seed, seed+1],
        task_types=list(TASK_TYPES), partitions={}, selection='per-type distinct scene first; metadata only')
    for name, rows in selections.items():
        path = output / (name + '.jsonl')
        _atomic(path, ''.join(json.dumps(row, sort_keys=True, ensure_ascii=False)+'\n' for row in rows))
        manifest['partitions'][name] = dict(file=path.name, sha256=digest(path), **v2_cluster_stats(rows))
    _atomic(output / 'alfworld_v2_manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    raise SystemExit(main())
