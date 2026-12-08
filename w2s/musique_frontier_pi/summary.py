"""Paired outcomes and expenditure for the two fixed training seeds."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .config import SLOTS
from .data import PANEL_SEED, dump, read
from .trainer import CALL_LIMIT, TOKEN_LIMIT

RESAMPLES = 10_000
PAIRS = {'s0': ('G3_s0', 'G1_s0'), 's1': ('G3_s1', 'G1_s1')}


def paired(delta, ids, *, mcnemar=False):
    rng = np.random.default_rng(PANEL_SEED)
    bootstrap = np.zeros(RESAMPLES)
    hops = np.asarray([int(q[0]) for q in ids])
    for hop in np.unique(hops):
        v = delta[hops == hop]
        bootstrap += rng.choice(v, size=(RESAMPLES, len(v)), replace=True).sum(axis=1)
    wins, losses = int(np.count_nonzero(delta > 0)), int(np.count_nonzero(delta < 0))
    result = dict(n=len(delta), delta_pp=float(100 * delta.mean()),
                  ci95_pp=(np.percentile(bootstrap / len(delta), [2.5, 97.5]) * 100).tolist(),
                  wins=wins, losses=losses, ties=len(delta) - wins - losses)
    if mcnemar:
        result['exact_mcnemar_p'] = float(binomtest(wins, wins + losses, .5).pvalue) if wins + losses else 1.0
    return result


def paired_two_seed(pred, ids, metric):
    if not ids:
        return None
    deltas = {seed: np.asarray([pred[g3][q][metric] - pred[g1][q][metric] for q in ids], dtype=np.float64)
              for seed, (g3, g1) in PAIRS.items() if g3 in pred and g1 in pred}
    by_seed = {seed: paired(delta, ids, mcnemar=metric == 'em') for seed, delta in deltas.items()}
    pooled = paired((deltas['s0'] + deltas['s1']) / 2, ids) if len(deltas) == 2 else None
    return dict(by_seed=by_seed, pooled=pooled,
                Delta_s0=by_seed.get('s0', {}).get('delta_pp'), Delta_s1=by_seed.get('s1', {}).get('delta_pp'),
                Delta_bar=pooled['delta_pp'] if pooled else None,
                both_seeds_positive=len(by_seed) == 2 and all(row['delta_pp'] > 0 for row in by_seed.values()))


def budget_pair(g3, g1):
    def utilization(record):
        spent = record['spend']
        call, token = spent['calls'] / CALL_LIMIT, spent['charged'] / TOKEN_LIMIT
        return {'call': call, 'token': token, 'both': min(call, token)}[record['binding']]

    ratio = g3['spend']['charged'] / g1['spend']['charged']
    pi, control = utilization(g3), utilization(g1)
    return {'g3_vs_g1_tokens': ratio, 'g3_binding_fraction': pi, 'g1_binding_fraction': control,
            'pass': ratio <= 1.025 and min(pi, control) >= .9}


def slot_readout(blocks):
    diag, model = Counter(), Counter()
    for block in blocks:
        diag.update(block['diagnostics'])
        model.update(block['model_stats'])
    hits = {key: diag[f'hit_{key}'] for key in ('00', '01', '10', '11')}
    selected = sum(hits.values())
    def rate(num, denom):
        return num / denom if denom else None

    spend = blocks[-1]['cumulative']
    return dict(expenditure=dict(spend=spend, unused_tokens=TOKEN_LIMIT - spend['charged'],
                    unused_calls=CALL_LIMIT - spend['calls'], model_stats=dict(model),
                    complete_trees=sum(b['trees'] for b in blocks), assisted_slots_filled=diag['assisted_slots'],
                    distinct_questions=blocks[-1]['distinct_questions'], wall_seconds=sum(b['seconds'] for b in blocks),
                    peak_reserved_bytes=max(b['peak_reserved_bytes'] for b in blocks)),
                teacher_vs_bm25=dict(hit_counts=hits, selected_nodes=selected,
                    signed_hit_delta=rate(hits['01'] - hits['10'], selected),
                    mean_teacher_delta=rate(diag['teacher_delta_sum'], selected)),
                delivered_query_credit=dict(counts=dict(diag),
                    eligible_per_decision=rate(diag['eligible'], diag['decisions']),
                    active_per_eligible=rate(diag['active'], diag['eligible']),
                    pi_positive_per_k_zero=rate(diag['k_zero_pi'], diag['k_zero']),
                    supervised_body_per_charged=rate(diag['supervised_body_tokens'], spend['charged']),
                    supervised_body_per_candidate=rate(diag['supervised_body_tokens'], diag['candidate_body_tokens']),
                    norm_ratios_by_block=[dict(block=b['block'], ratio=b['optimization']['ratio'],
                                               calibrated_at=b['optimization']['calibrated']) for b in blocks]))


def summarize(run, cfg):
    index = Path(cfg['index'])
    splits = dict(main=read(index / 'main_panel.json'), hard=read(run / 'hard_panel.json')['ids'])
    expected = {q: split for split, ids in splits.items() for q in ids}
    if len(splits['main']) != 400 or len(splits['hard']) != 80 or len(expected) != 480:
        raise RuntimeError('frozen main/hard panel coverage or disjointness mismatch')
    splits.update({f'main_{h}hop': [q for q in splits['main'] if q.startswith(str(h))] for h in (2, 3, 4)})
    trained, evals, pred, by_slot, blocks, readouts, delivery = {}, {}, {}, {}, {}, {}, {}
    for slot in SLOTS:
        sid = slot['slot_id']
        for key, target in [('train', trained), ('eval', evals)]:
            p = run / f'{sid}_{key}.json'
            if p.exists():
                target[sid] = read(p)
        p = run / f'{sid}_blocks.jsonl'
        if p.exists() and (rows := [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines()]):
            blocks[sid] = rows
            readouts[sid] = slot_readout(rows)
        if slot['arm'] == 'G3':
            delivery[sid] = {b: read(p) for b in (8, 32) if (p := run / f'{sid}_delivery_{b}.json').exists()}
        if sid not in evals:
            continue
        if sid not in trained or trained[sid]['pid'] != evals[sid]['pid']:
            raise RuntimeError(f'{sid} eval was not resident')
        pp = run / f'{sid}_predictions.jsonl'
        rows = [json.loads(line) for line in pp.read_text(encoding='utf-8').splitlines()]
        if len(rows) != len(expected) or {r['id']: r['panel'] for r in rows} != expected:
            raise RuntimeError(f'{sid} eval panel mismatch')
        pred[sid] = {r['id']: r for r in rows}
        by_slot[sid] = {split: dict(n=len(ids), **{m: float(np.mean([pred[sid][q][m] for q in ids])) if ids else None
                                                for m in ('em', 'f1', 'calls', 'truncated')})
                        for split, ids in splits.items()}
    contrasts = {split: {m: paired_two_seed(pred, ids, m) for m in ('em', 'f1')} for split, ids in splits.items()}
    primary = contrasts['main']['em']
    budget = {s: budget_pair(trained[g3], trained[g1]) for s, (g3, g1) in PAIRS.items()
              if g3 in trained and g1 in trained}
    root_overlap = {f'{a}-{b}': len(set(trained[a]['root_counts']) & set(trained[b]['root_counts']))
                    for i, a in enumerate(trained) for b in list(trained)[i + 1:]}
    strong = (primary['both_seeds_positive'] and
              (primary['pooled']['ci95_pp'][0] > 0 or
               any(p['exact_mcnemar_p'] < .05 for p in primary['by_seed'].values())))
    hard_preselection = {i: read(p) for i in range(4) if (p := run / f'hard_slot_{i}.json').exists()}
    dump(run / 'summary.json', dict(panel_seed=cfg['panel_seed'], bootstrap_resamples=RESAMPLES,
        bootstrap_unit='question within hop with both seed outcomes attached', delta_units='percentage points',
        training_seeds={s: SLOTS[i * 2]['train_seed'] for i, s in enumerate(PAIRS)}, slots=SLOTS,
        missing_slots=[slot['slot_id'] for slot in SLOTS if slot['slot_id'] not in evals],
        trained=trained, evals=evals, blocks=blocks, slot_readouts=readouts, hard_preselection=hard_preselection,
        by_slot=by_slot, contrasts=contrasts, primary=primary, confirmatory_budget=budget,
        delivery=delivery, root_overlap=root_overlap,
        package_evidence=bool(strong and len(budget) == 2 and all(b['pass'] for b in budget.values())
                              and all(delivery[g3].get(b, {}).get('passed')
                                      for g3, _ in PAIRS.values() for b in (8, 32)))))
