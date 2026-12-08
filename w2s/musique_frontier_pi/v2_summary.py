"""Paired blind outcomes and actual V2 training cost by arm and block."""
import json
from pathlib import Path

import numpy as np

from .data import dump, read
from .summary import RESAMPLES, paired
from .v2_config import PAIRS, SLOTS


def block_contrasts(rows):
    baseline = rows.get('G1_PR')
    return {arm: add_relative(row, baseline) for arm, row in rows.items()}


def add_relative(cost, baseline):
    result = dict(cost, relative_charged_token_overhead_vs_G1_PR=None,
                  delta_tokens_vs_G1_PR_pct=None, delta_wall_hours_vs_G1_PR_pct=None)
    if baseline and baseline['total_charged_tokens']:
        relative = cost['total_charged_tokens'] / baseline['total_charged_tokens'] - 1
        result.update(relative_charged_token_overhead_vs_G1_PR=relative, delta_tokens_vs_G1_PR_pct=100 * relative)
    if baseline and baseline['wall_seconds']:
        result['delta_wall_hours_vs_G1_PR_pct'] = 100 * (cost['wall_seconds'] / baseline['wall_seconds'] - 1)
    return result


def contrasts(predictions, ids):
    result = {}
    for a, b in PAIRS:
        name = f'{a} - {b}'
        result[name] = {metric: None for metric in ('em', 'f1')}
        if ids and a in predictions and b in predictions:
            for metric in ('em', 'f1'):
                delta = np.asarray([predictions[a][q][metric] - predictions[b][q][metric] for q in ids])
                result[name][metric] = paired(delta, ids, mcnemar=metric == 'em')
    return result


def jsonl(path):
    if not path.exists():
        return []
    with path.open('rb') as source:
        return [json.loads(line) for line in source if line.endswith(b'\n')]


def summarize(run, cfg):
    root = Path(cfg['index'])
    panels = dict(main=read(root / 'main_panel.json'), hard=read(run / 'hard_panel.json')['ids'])
    expected = {q: panel for panel, ids in panels.items() for q in ids}
    if len(panels['main']) != 400 or len(panels['hard']) != 80 or len(expected) != 480:
        raise RuntimeError('frozen evaluation panel size or overlap mismatch')
    blocks, train, evaluation, predictions, scores, delivery = {}, {}, {}, {}, {}, {}
    for slot in SLOTS:
        arm = slot['arm']
        blocks[arm] = jsonl(run / f'{arm}_blocks.jsonl')
        delivery[arm] = {b: read(p) for b in (8, 32) if (p := run / f'{arm}_delivery_{b}.json').exists()}
        if (p := run / f'{arm}_train.json').exists():
            train[arm] = read(p)
        if not (p := run / f'{arm}_eval.json').exists():
            continue
        evaluation[arm] = read(p)
        if arm not in train or train[arm]['pid'] != evaluation[arm]['pid']:
            raise RuntimeError(f'{arm} evaluation was not resident')
        rows = jsonl(run / f'{arm}_predictions.jsonl')
        if len(rows) != len(expected) or {r['id']: r['panel'] for r in rows} != expected:
            raise RuntimeError(f'{arm} blind prediction panel mismatch')
        predictions[arm] = {r['id']: r for r in rows}
        scores[arm] = {}
        for panel, ids in panels.items():
            scores[arm][panel] = dict(n=len(ids), **{m: float(np.mean([predictions[arm][q][m] for q in ids]))
                                                   for m in ('em', 'f1', 'calls', 'truncated')})
            scores[arm][panel]['per_hop_em'] = {hop: float(np.mean([predictions[arm][q]['em'] for q in ids if q[0] == hop]))
                                               for hop in sorted({q[0] for q in ids})}
    by_block = {b: block_contrasts({arm: rows[b - 1]['cost_benefit'] for arm, rows in blocks.items() if len(rows) >= b})
                for b in range(1, max(map(len, blocks.values())) + 1)}
    totals = block_contrasts({arm: data['cost_benefit'] for arm, data in train.items()})
    base_tokens = totals.get('G1_PR', {}).get('total_charged_tokens')
    base_em = scores.get('G1_PR', {}).get('main', {}).get('em')
    for arm, totals_for_arm in totals.items():
        tokens = totals_for_arm['total_charged_tokens']
        em = scores.get(arm, {}).get('main', {}).get('em')
        extra = tokens - base_tokens if base_tokens is not None else None
        totals_for_arm.update(readouts=train[arm]['readouts'], delivery=delivery[arm], status=train[arm]['status'],
             em_per_100k_charged_tokens=None if em is None or not tokens else 100_000 * em / tokens,
             delta_em_per_100k_extra_tokens=None if em is None or base_em is None or not extra or extra < 0
                                           else 100_000 * (em - base_em) / extra,
             resident_gpu_hours=evaluation.get(arm, {}).get('resident_gpu_hours'),
             blind_eval_wall_seconds=evaluation.get(arm, {}).get('wall_seconds'))
    comparisons = {panel: contrasts(predictions, ids) for panel, ids in panels.items()}
    dump(run / 'summary.json', dict(panel_seed=cfg['panel_seed'], bootstrap_resamples=RESAMPLES,
         slots=SLOTS, train=train, evals=evaluation, blocks=blocks, by_slot=scores, delivery=delivery,
         missing_slots=[s['arm'] for s in SLOTS if s['arm'] not in evaluation],
         hard_preselection={i: read(run / f'hard_slot_{i}.json') for i in range(4)},
         contrasts=comparisons, primary=comparisons['main']['G3_B - G1_PR']['em'],
         cost_benefit=dict(overall=totals, by_block=by_block, em_units='fraction')))
