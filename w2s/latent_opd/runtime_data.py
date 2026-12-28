"""Stage 1a file contracts shared by the CPU supervisor and isolated workers."""
from dataclasses import asdict
import hashlib
from itertools import groupby, zip_longest
from pathlib import Path
import random

from . import assets, eval_runner as ev
from .eval_runner import publish_file, read_json
from .spec import PAIR_SEEDS, Protocol, fingerprint


ARMS = ('D0', 'L0')
EARLY_SHARDS = ('L0.early.0', 'L0.early.1')
EARLY_SHARDS_4 = ('L0.early.0', 'L0.early.1', 'L0.early.2', 'L0.early.3')
EXPORTS = (100, 160, 200, 300)
INPUTS = {'base4', 'cal_questions', 'pair4', 'bases4', 'w0', 'order0', 'panels', 'aime', 'aime24_25'}
BASE_EVAL_MODELS = {'S0.4.eval': 'qwen4', 'justrl.eval': 'justrl', 'r1_15.eval': 'r1_15'}


def early_shard_count(cfg):
    value = cfg.get('sharded_early_eval', False)
    if type(value) is bool:
        return 2 if value else 0
    if type(value) is int and value in (0, 2, 4):
        return value
    raise ValueError('invalid sharded_early_eval')


def early_shards(count):
    if count == 0:
        return ()
    if count == 2:
        return EARLY_SHARDS
    if count == 4:
        return EARLY_SHARDS_4
    raise ValueError('invalid early shard count')


def early_eval_step(cfg):
    value = cfg.get('early_eval_step', 100)
    if type(value) is not int or value < 1:
        raise ValueError('invalid early_eval_step')
    return value


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def receipt(root, key, paths):
    files = {path.relative_to(root).as_posix(): sha(path) for path in paths}
    if not files:
        raise ValueError('no evidence for task')
    publish_file(root/'receipts'/(key+'.json'), dict(task=key, identity=read_json(root/'run.json'), files=files))


def verified(root, key):
    path = root/'receipts'/(key+'.json')
    if not path.is_file():
        return False
    info = read_json(path)
    if (info['task'] != key or info['identity'] != read_json(root/'run.json') or not info['files']
            or any(root.resolve() not in (root/k).resolve().parents or sha(root/k) != digest
                   for k, digest in info['files'].items())):
        raise ValueError('invalid task receipt: '+key)
    return True


def prepare(root, cfg, *, protocol=Protocol(), steps=300, validate=None):
    """Inputs: local Skywork JSON [{id,text}] and five JSON panels [{id,text,gold}]."""
    if verified(root, 'data'):
        return
    panels = {k: read_json(Path(cfg['panels'][k])) for k in assets.PANEL_SIZES}
    ids = {k: [x['id'] for x in rows] for k, rows in panels.items()}
    assets.panel_ledger(ids, protocol)
    # The published February prompt includes a literal boxed formatting example.
    # Exclude only this exact suffix from leakage matching, never from evaluation.
    example = (r' For instance, if you believe 0,1, and 2 are the possible values, '
               r'format you reply as \\boxed{0,1,2}')
    blind = []
    for key, rows in panels.items():
        for row in rows:
            text = row['text']
            if key == 'hmmt_feb26' and row['id'] == 'hmmt26:32':
                text = text.removesuffix(example)
            blind.append(dict(id=key+':'+row['id'], text=text))
    if any(not str(x['gold']).strip() for rows in panels.values() for x in rows):
        raise ValueError('missing evaluation gold')
    clean = assets.split_manifest(train=read_json(Path(cfg['skywork'])), calibration=[], evaluation=blind,
                                  revisions=cfg['revisions'], clean_train=True)
    pool = clean['train']
    random.Random(PAIR_SEEDS[0]).shuffle(pool)
    n, count = protocol.calibration_size, protocol.prompts*steps
    if len(pool) < n+count:
        raise ValueError('insufficient distinct clean training inputs')
    train, cal = pool[n:], pool[:n]
    orders = [random.Random(seed).sample(train, count) for seed in PAIR_SEEDS]
    if validate:
        for row in cal+orders[0]:
            validate(row['text'])
    split_id = fingerprint('stage1a-split', [clean['split_id'], cal, orders, panels])
    files = {'train': train, 'calibration': cal, 'panels': panels, 'ids': ids,
             'split': dict(split_id=split_id, revisions=cfg['revisions'], collisions=clean['collisions'])}
    files.update({'order'+str(i): rows for i, rows in enumerate(orders)})
    for key, value in files.items():
        path = root/'inputs'/(key+'.json')
        publish_file(path, value)
        if key == 'panels':
            path.chmod(0o400)
    receipt(root, 'data', [root/'inputs'/(k+'.json') for k in files])


def eval_block_order(cfg):
    order = cfg.get('eval_block_order', 'legacy')
    if order not in ('legacy', 'panel_round_robin'):
        raise ValueError('invalid eval_block_order')
    return order


def _panel_round_robin(blocks):
    # split_blocks and shard filtering preserve repetition order. A four-way
    # shard can exhaust some panels before the last round in a half.
    for _, half in groupby(blocks, key=lambda b: b.requests[0].rep):
        panels = {p: [] for p in assets.PANEL_SIZES}
        for block in half:
            panels[block.requests[0].panel].append(block)
        for cycle in zip_longest(*panels.values()):
            yield from (b for b in cycle if b is not None)


def eval_manifest(root, task, protocol):
    frozen = Path(root)/'frozen.json'
    runtime_cfg = read_json(frozen).get('runtime', {}) if frozen.is_file() else {}
    order = eval_block_order(runtime_cfg)
    ids = read_json(root/'inputs/ids.json')
    blocks = ev.split_blocks(ids, protocol=protocol)
    if task.endswith('.early') or task in EARLY_SHARDS_4:
        blocks = tuple(b for b in blocks if b.requests[0].panel.startswith('aime') and b.requests[0].rep < 16)
        if task in EARLY_SHARDS_4:
            count = early_shard_count(runtime_cfg) if frozen.is_file() else 2
            allowed = early_shards(count)
            if task not in allowed:
                raise ValueError('unexpected early evaluation shard: '+task)
            shard = allowed.index(task)
            if count == 2:
                # split_blocks is ordered by repetition half, panel, then six seeded question blocks.
                blocks = tuple(b for i, b in enumerate(blocks) if i % 6 // 3 == shard)
            else:
                # 4 shards of 9 blocks each: every shard finishes all its rep<8 blocks (5/5/4/4) before rep>=8.
                blocks = tuple(b for i, b in enumerate(blocks) if i % 4 == shard)
            task = 'L0.early'  # Only the parent determines the weight version, not the output directory.
    if '.curve' in task:
        blocks = tuple(b for b in blocks if b.requests[0].panel in ('aime24', 'aime25') and b.requests[0].rep < 8)
    if order == 'panel_round_robin':
        blocks = tuple(_panel_round_robin(blocks))
    if task in BASE_EVAL_MODELS:
        version = 'base4' if task == 'S0.4.eval' else BASE_EVAL_MODELS[task]
    else:
        arm, suffix = task.split('.')
        early_step = early_eval_step(runtime_cfg) if arm == 'L0' else 100
        step = {'end': 300, 'early': early_step}.get(suffix, suffix.removeprefix('curve'))
        version = f'{arm}@{step}'
        if not verified(root, version):
            raise ValueError('uncommitted evaluation policy')
    return ev.Manifest(run=read_json(root/'run.json')['manifest_id'], weights=version,
                       blocks=blocks, grader=protocol.grader)


def evaluate(root, task, protocol, generate, decode, *, model=None):
    from .grade import SymbolicJudge, grade
    from .spec import MODELS
    model = model or MODELS[BASE_EVAL_MODELS.get(task, 'qwen4')]
    manifest = eval_manifest(root, task, protocol)
    directory = root/'evaluation'/task
    panels = read_json(root/'inputs/panels.json')
    lookup = {(k, x['id']): x for k, rows in panels.items() for x in rows}
    ev.mark_exported(directory, manifest)
    marks = ev.reconcile_marks(directory, manifest)
    observed_tokens, elapsed, requests_done = 0, 0., 0
    with SymbolicJudge() as judge:
        for block in manifest.blocks:
            if (root/'STOP').exists():
                return False
            if block.key not in marks['generated']:
                requests = [dict(**asdict(r), text=lookup[r.panel, r.qid]['text']) for r in block.requests]
                ev.write_block(directory, manifest, block, 'generated', generate(requests))
            rows = read_json(ev._path(directory, manifest, block, 'generated'))['records']
            observed_tokens += sum(len(x['token_ids']) for x in rows)
            elapsed += sum(x['seconds'] for x in rows)
            requests_done += len(rows)
            if block.key in marks['graded']:
                continue
            grades = []
            for r, row in zip(block.requests, rows, strict=True):
                cut = row['finish_reason'] == 'length'
                result = grade(decode(row['token_ids']), lookup[r.panel, r.qid]['gold'],
                               contest='aime' if r.panel.startswith('aime') else 'hmmt',
                               protocol=protocol, model=model, truncated=cut, judge=judge)
                grades.append(dict(**asdict(r), correct=result.strict_score, format_error=result.format_error,
                                   truncated=cut, length=len(row['token_ids']), reason=result.reason))
            ev.write_block(directory, manifest, block, 'graded', grades)
            marks['graded'].append(block.key)
            if block.key not in marks['generated']:
                marks['generated'].append(block.key)
            publish_file(directory/'marks.json', marks)
            if elapsed > 0:
                from datetime import datetime, timedelta, timezone
                remaining = sum(len(b.requests) for b in manifest.blocks)-requests_done
                seconds = remaining*elapsed/requests_done
                eta = datetime.now(timezone(timedelta(hours=8)))+timedelta(seconds=seconds)
                publish_file(directory/'progress.json', dict(requests=requests_done, tokens=observed_tokens,
                             tokens_per_second=observed_tokens/elapsed, generation_eta=eta.isoformat()))
    return finish_eval(root, task, protocol)


def finish_eval(root, task, protocol):
    manifest = eval_manifest(root, task, protocol)
    directory = root/'evaluation'/task
    marks = ev.reconcile_marks(directory, manifest)
    if not marks['exported'] or len(marks['graded']) != len(manifest.blocks):
        return False
    publish_file(directory/'marks.json', marks)
    receipt(root, task, [directory/'marks.json'])
    return True


def reports(root, protocol, *, evaluation=True, dynamic=True):
    if evaluation and not verified(root, 'paired'):
        from .report import Outcome, paired_report, publish_report
        pair = []
        for arm in ARMS:
            task = arm+'.end'
            manifest = eval_manifest(root, task, protocol)
            if not finish_eval(root, task, protocol):
                raise ValueError('incomplete evaluation')
            rows = {}
            for b in manifest.blocks:
                path = ev._path(root/'evaluation'/task, manifest, b, 'graded')
                for r, x in zip(b.requests, read_json(path)['records'], strict=True):
                    rows[r] = Outcome(x['correct'], x['truncated'], x['format_error'], x['length'])
            pair.append(rows)
        ledger = assets.panel_ledger(read_json(root/'inputs/ids.json'), protocol)
        publish_report(root/'reports', paired_report(ledger, [pair]))
        receipt(root, 'paired', [root/'reports/report.json', root/'reports/report.md'])
    if dynamic and not verified(root, 'dynamic'):
        from .dynamic_ot import compare_dynamic_ot, publish_dynamic_ot
        files = []
        for source in ('fixed_cal', 'on_policy'):
            data = [[read_json(root/arm/'audit'/f'{source}-{s}.json')
                     for s in protocol.dynamic_ot_steps] for arm in ARMS]
            out = root/'reports'/source
            publish_dynamic_ot(out, compare_dynamic_ot(*data, trajectory_source=source))
            files.extend([out/'dynamic_ot.json', out/'dynamic_ot.md'])
        receipt(root, 'dynamic', files)
