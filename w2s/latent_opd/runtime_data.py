"""Stage 1a file contracts shared by the CPU supervisor and isolated workers."""
from dataclasses import asdict
import hashlib
import math
from itertools import groupby, zip_longest
from pathlib import Path
import random

from . import assets, eval_runner as ev
from .eval_runner import publish_file, read_json
from .spec import (PAIR_SEEDS, SINGLE_L0_MODES, Protocol, calibration_id, check_pure_weights,
                   fingerprint, student_key)


ARMS = ('D0', 'L0')
EARLY_SHARDS = ('L0.early.0', 'L0.early.1')
EARLY_SHARDS_4 = ('L0.early.0', 'L0.early.1', 'L0.early.2', 'L0.early.3')
EXPORTS = (100, 160, 200, 300)
INPUTS = {'base4', 'cal_questions', 'pair4', 'bases4', 'w0', 'order0', 'panels', 'aime', 'aime24_25'}
BASE_EVAL_MODELS = {'S0.4.eval': 'qwen4', 'justrl.eval': 'justrl', 'r1_15.eval': 'r1_15'}


def _frozen_runtime(root):
    frozen = Path(root)/'frozen.json'
    return read_json(frozen).get('runtime', {}) if frozen.is_file() else {}


def paired_run(cfg):
    # Only new contracts opt into the bounded D/L graph, never historical V1-V5 manifests.
    return (student_key(cfg) == 'r1_7' or cfg.get('schedule_horizon') is not None
            or 'eval_panels' in cfg or 'eval_repeats' in cfg)


def warm_only(cfg):
    return cfg.get('mode') == 'warm_l0_only'


def single_l0(cfg):
    return cfg.get('mode') in SINGLE_L0_MODES


def warm_inputs(cfg, protocol, root=None):
    """Validate the frozen daily inputs; import only audited training files, never arm state."""
    source = Path(cfg['project_root'])/'runs'/cfg['source_run_id']
    prior = read_json(source/'frozen.json')
    old = prior['runtime']
    if (prior['run_id'] != cfg['source_run_id'] or run_identity(prior) != read_json(source/'run.json')
            or 'daily_phase' not in old or student_key(old) != 'r1_7'
            or fingerprint('protocol', prior['protocol']) != fingerprint('protocol', asdict(protocol))
            or any(old[k] != cfg[k] for k in ('models', 'model_revisions', 'revisions', 'selection'))):
        raise ValueError('incompatible warm source run')
    paths = {'cal4': ('cal4.json',), 'plan4': ('plan4.json',),
             'data': ('inputs/order0.json', 'inputs/split.json')}
    digests = {}
    for key, names in paths.items():
        if not verified(source, key):
            raise ValueError('missing source receipt: '+key)
        files = read_json(source/'receipts'/(key+'.json'))['files']
        digests.update({name: files[name] for name in names})
    if digests != cfg.get('source_files', digests):
        raise ValueError('warm inputs changed since launch')
    plan = read_json(source/'plan4.json')
    if (len(read_json(source/'inputs/order0.json')) != 100*protocol.prompts
            or plan.get('student_key') != 'r1_7'
            or plan['calibration_id'] != calibration_id(read_json(source/'cal4.json'), 'r1_7')):
        raise ValueError('invalid warm order or plan')
    if root is not None:
        for key, names in paths.items():
            for name in names:
                publish_file(root/name, read_json(source/name))
                if sha(root/name) != digests[name]:
                    raise ValueError('warm input digest mismatch: '+name)
            receipt(root, key, [root/name for name in names])
    return digests


def daily_config(cfg, phase):
    """Only the work list changes; data order, optimizer and cosine lineage stay fixed."""
    if phase not in ('train40', 'eval4', 'eval8', 'train100'):
        raise ValueError('invalid daily phase')
    extend = phase == 'train100'
    return dict(cfg, daily_phase=phase, train_steps=100 if extend else 40,
                export_steps=[40, 100] if extend else [40], eval_repeats=8 if phase == 'eval8' else 4)


def run_identity(doc):
    # Four-route blocks are immutable. Extending 4 -> 8 changes the work list, not model lineage.
    cfg = doc.get('runtime', {})
    if 'daily_phase' in cfg:
        doc = dict(doc, runtime=daily_config(cfg, 'train40'))
    elif cfg.get('eval_repeats') == 8:
        doc = dict(doc, runtime=dict(cfg, eval_repeats=4))
    return dict(run_id=doc['run_id'], manifest_id=fingerprint('launch-v1', doc))


def check_resume(root, doc, *, dry_run=False):
    previous = read_json(root/'frozen.json')
    if read_json(root/'run.json') != run_identity(doc):
        raise ValueError('foreign resume')
    if previous != doc:
        cfg = previous['runtime']
        phase = doc['runtime'].get('daily_phase')
        if 'daily_phase' in cfg:
            validate_runtime(cfg)
            validate_runtime(doc['runtime'])
            transitions = {'train40': ('eval4',), 'eval4': ('eval8', 'train100')}
            if (phase not in transitions.get(cfg['daily_phase'], ())
                    or dict(previous, runtime=daily_config(cfg, phase)) != doc):
                raise ValueError('foreign resume')
            for arm in ARMS:
                folder = root/arm/'checkpoints'
                if (not verified(root, arm) or not verified(root, arm+'@40')
                        or read_json(folder/'latest.json')['generation'] != 40
                        or not (folder/'gen-40/COMMITTED').is_file()):
                    raise ValueError('missing paired gen-40')
                if phase != 'eval4' and not all(verified(root, task) for task in early_shards(4, arm)):
                    raise ValueError('missing daily @4 evidence')
        elif cfg.get('eval_repeats') != 4 or dict(previous, runtime=dict(cfg, eval_repeats=8)) != doc:
            raise ValueError('foreign resume')
        if not dry_run:  # caller holds supervisor.lock
            publish_file(root/'frozen.json', doc)


def paired_exports(cfg):
    steps = cfg.get('train_steps', 300)
    exports = cfg.get('export_steps', [steps])
    if (type(steps) is not int or steps < 1 or not isinstance(exports, (list, tuple))
            or any(type(i) is not int or not 1 <= i <= steps for i in exports)
            or len(set(exports)) != len(exports)):
        raise ValueError('invalid train_steps or export_steps')
    return tuple(sorted(exports))


def eval_options(cfg):
    panels = cfg.get('eval_panels', ['aime24', 'aime25', 'aime26'])
    repeats = cfg.get('eval_repeats', 16)
    if (not isinstance(panels, (tuple, list)) or not panels
            or any(p not in ('aime24', 'aime25', 'aime26') for p in panels)
            or len(set(panels)) != len(panels)):
        raise ValueError('invalid eval_panels')
    if type(repeats) is not int or repeats not in (4, 8, 16):
        raise ValueError('invalid eval_repeats')
    return panels, repeats


def rollout_limits(cfg):
    kv = cfg.get('rollout_kv_gib', cfg.get('rollout_kv_cache_gib', 14))
    seqs = cfg.get('rollout_max_num_seqs', 64 if cfg.get('single_gpu_4b') else 32)
    if type(kv) not in (int, float) or not math.isfinite(kv) or kv <= 0 or int(kv*2**30) < 1:
        raise ValueError('invalid rollout_kv_gib')
    if type(seqs) is not int or seqs < 1:
        raise ValueError('invalid rollout_max_num_seqs')
    return int(kv*2**30), seqs


def validate_runtime(cfg):
    key = student_key(cfg)
    eval_block_order(cfg)
    eval_options(cfg)
    rollout_limits(cfg)
    if type(cfg.get('overlap_telemetry', False)) is not bool:
        raise ValueError('invalid overlap_telemetry')
    pure = cfg.get('mode') == 'pure_latent_kl'
    if pure:
        check_pure_weights(cfg.get('pure_latent_lambda'), cfg.get('pure_latent_kl_alpha'))
        if (cfg.get('checkpoint_every') != cfg.get('train_steps') or cfg.get('keep_checkpoint_steps')
                or 'relation_stop_step' in cfg or 'band_rho' in cfg):
            raise ValueError('invalid pure_latent_kl checkpoint or schedule')
    elif 'pure_latent_lambda' in cfg or 'pure_latent_kl_alpha' in cfg:
        raise ValueError('pure weights require pure_latent_kl mode')
    if single_l0(cfg):
        stop, rho = cfg.get('relation_stop_step'), cfg.get('band_rho', (1., 1.2, 1.2))
        exports = paired_exports(cfg)
        source = cfg.get('source_run_id', '')
        if (key != 'r1_7' or 'daily_phase' in cfg or cfg.get('train_gpus') != 4
                or not 1 <= cfg['train_steps'] <= 100
                or (not pure and (type(stop) is not int or not 1 <= stop <= cfg['train_steps']))
                or not exports or exports[-1] != cfg['train_steps'] or not cfg.get('save_checkpoints')
                or cfg.get('competence_gate', 'none') != 'none' or cfg.get('dynamic_align_rho') is not None
                or cfg.get('dynamic_align_band_telemetry') or cfg.get('selection') != 'fixed'
                or not isinstance(rho, (list, tuple)) or len(rho) != 3
                or any(type(r) not in (int, float) or not math.isfinite(r) or r < 0 for r in rho) or rho[0] > 1.
                or not source or source in ('.', '..') or Path(source).name != source):
            raise ValueError('invalid single L0 configuration')
    elif 'relation_stop_step' in cfg or 'band_rho' in cfg:
        raise ValueError('warm parameters require warm_l0_only mode')
    if 'daily_phase' in cfg:
        if (key != 'r1_7' or cfg != daily_config(cfg, cfg['daily_phase'])
                or cfg.get('train_gpus') != 4 or cfg.get('save_checkpoints') is not True
                or cfg.get('keep_checkpoint_steps') != [40] or cfg.get('schedule_horizon') != 100
                or cfg.get('dynamic_align_schedule') != 'cosine_m2' or cfg.get('competence_gate', 'none') != 'none'
                or early_shard_count(cfg) != 4 or cfg.get('eval_panels') != ['aime24', 'aime25']):
            raise ValueError('invalid daily lineage')
    if key == 'r1_7' and cfg.get('single_gpu_4b'):
        raise ValueError('single_gpu_4b is not an r1_7 strategy')
    if paired_run(cfg):
        exports = paired_exports(cfg)
        if exports and early_eval_step(cfg) not in exports:
            raise ValueError('early_eval_step must be in export_steps')
        if cfg.get('selection', 'jsd') not in ('fixed', 'jsd'):
            raise ValueError('invalid selection')
        required = {key, 'justrl', 'r1_15'}
        if 'models' in cfg and not required <= cfg['models'].keys():
            raise ValueError('models do not match student_key')
        if 'model_revisions' in cfg and set(cfg['model_revisions']) != required:
            raise ValueError('model_revisions do not match student_key')
        early_shard_count(cfg)
        if 'train_gpus' in cfg and (type(cfg['train_gpus']) is not int or cfg['train_gpus'] not in (1, 2, 4)):
            raise ValueError('invalid train_gpus')
        if cfg.get('dynamic_align_schedule') not in (None, 'cosine_m2'):
            raise ValueError('invalid dynamic_align_schedule')
        if cfg.get('dynamic_align_schedule') and cfg.get('dynamic_align_rho') is None:
            raise ValueError('dynamic_align_schedule requires dynamic_align_rho')
        horizon = cfg.get('schedule_horizon')
        if horizon is not None and (type(horizon) is not int or horizon < max(2, cfg.get('train_steps', 300))
                or cfg.get('dynamic_align_schedule') != 'cosine_m2'
                or cfg.get('competence_gate') == 'dual_quantile_cr'):
            raise ValueError('invalid schedule_horizon for cosine_m2')


def early_shard_count(cfg):
    value = cfg.get('sharded_early_eval', False)
    if type(value) is bool:
        return 2 if value else 0
    if type(value) is int and value in (0, 2, 4):
        return value
    raise ValueError('invalid sharded_early_eval')


def early_shards(count, arm='L0'):
    if count in (0, 2, 4):
        return tuple(f'{arm}.early.{i}' for i in range(count))
    raise ValueError('invalid early shard count')


def early_eval_step(cfg):
    exports = paired_exports(cfg) if paired_run(cfg) else ()
    value = cfg.get('early_eval_step', exports[-1] if exports else 100)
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
    info = dict(task=key, identity=read_json(root/'run.json'), files=files)
    if key in (*ARMS, 'dynamic'):
        cfg = _frozen_runtime(root)
        if 'daily_phase' in cfg:
            info['train_steps'] = cfg['train_steps']
    if '.early' in key:
        repeats = _frozen_runtime(root).get('eval_repeats')
        if repeats in (4, 8):
            info['eval_repeats'] = repeats
    publish_file(root/'receipts'/(key+'.json'), info)


def verified(root, key):
    path = root/'receipts'/(key+'.json')
    if not path.is_file():
        return False
    info = read_json(path)
    if 'train_steps' in info and info['train_steps'] != _frozen_runtime(root).get('train_steps'):
        return False  # @40 arms and dynamic reports do not certify @100
    if 'eval_repeats' in info and info['eval_repeats'] != _frozen_runtime(root).get('eval_repeats'):
        return False  # generation is reusable, but @4 completion does not certify @8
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
    runtime_cfg = _frozen_runtime(root)
    order = eval_block_order(runtime_cfg)
    panels, repeats = eval_options(runtime_cfg)
    paired = paired_run(runtime_cfg)
    ids = read_json(root/'inputs/ids.json')
    blocks = ev.split_blocks(ids, protocol=protocol)
    arm = task.split('.')[0]
    sharded = task in early_shards(4, arm)
    if task.endswith('.early') or sharded:
        blocks = tuple(b for b in blocks if b.requests[0].panel in panels and b.requests[0].rep < repeats)
        if sharded:
            count = early_shard_count(runtime_cfg) if frozen.is_file() else 2
            allowed = early_shards(count, arm)
            if task not in allowed:
                raise ValueError('unexpected early evaluation shard: '+task)
            shard = allowed.index(task)
            if count == 2:
                # split_blocks is ordered by repetition half, panel, then six seeded question blocks.
                blocks = tuple(b for i, b in enumerate(blocks) if i % 6 // 3 == shard)
            else:
                # 4 shards of 9 blocks each: every shard finishes all its rep<8 blocks (5/5/4/4) before rep>=8.
                blocks = tuple(b for i, b in enumerate(blocks) if i % 4 == shard)
            task = arm+'.early'
        if repeats <= 8:
            # Shard first: the same question block stays on its shard across both rounds.
            blocks = tuple(ev.Block(f'{b.key}-r{first}', tuple(r for r in b.requests if first <= r.rep < first+4))
                           for first in range(0, repeats, 4) for b in blocks)
    if '.curve' in task:
        blocks = tuple(b for b in blocks if b.requests[0].panel in ('aime24', 'aime25') and b.requests[0].rep < 8)
    if order == 'panel_round_robin':
        blocks = tuple(_panel_round_robin(blocks))
    if task in BASE_EVAL_MODELS:
        version = eval_model_key(task, runtime_cfg)
        if version == 'qwen4':
            version = 'base4'
    else:
        arm, suffix = task.split('.')
        early_step = early_eval_step(runtime_cfg) if paired or arm == 'L0' else 100
        step = {'end': 300, 'early': early_step}.get(suffix, suffix.removeprefix('curve'))
        version = f'{arm}@{step}'
        if not verified(root, version):
            raise ValueError('uncommitted evaluation policy')
    run = read_json(root/'run.json')['manifest_id']
    if student_key(runtime_cfg) != 'qwen4':
        run = fingerprint('student-eval', [run, student_key(runtime_cfg)])
    return ev.Manifest(run=run, weights=version,
                       blocks=blocks, grader=protocol.grader)


def eval_model_key(task, cfg):
    if task in ('justrl.eval', 'r1_15.eval'):
        return BASE_EVAL_MODELS[task]
    return student_key(cfg)


def evaluate(root, task, protocol, generate, decode, *, model=None):
    from .grade import SymbolicJudge, grade
    from .spec import MODELS
    cfg = _frozen_runtime(root)
    model = model or MODELS[eval_model_key(task, cfg)]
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
        cfg = _frozen_runtime(root)
        steps = [s for s in protocol.dynamic_ot_steps if s <= cfg.get('train_steps', 300)]
        for source in ('fixed_cal', 'on_policy'):
            data = [[read_json(root/arm/'audit'/f'{source}-{s}.json')
                     for s in steps] for arm in ARMS]
            out = root/'reports'/source
            publish_dynamic_ot(out, compare_dynamic_ot(*data, trajectory_source=source))
            files.extend([out/'dynamic_ot.json', out/'dynamic_ot.md'])
        receipt(root, 'dynamic', files)
