"""Blind evaluation. Family is the sampling unit, even with several seeds and views."""
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

from .tasks import references, values


SEEDS = (20261213, 20261214, 20261215)
ARMS = 'ABPH'
JOBS = (('gate', 'A0', 'B1', 'P2', 'H0', 'A2', 'P1'), ('B0', 'A1', 'H2', 'P0', 'B2', 'H1'))


def atomic(path, payload):
    path = Path(path)
    part = path.with_name(path.name + '.part')
    if not isinstance(payload, str):
        payload = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    part.write_text(payload + '\n', encoding='utf-8')
    os.replace(part, path)


def read(path):
    return json.loads(Path(path).read_bytes())


def scored(case, root, post):
    direct, cap, now = values(case, post)
    current = np.r_[direct, now]
    feasible = np.r_[direct, cap]
    # Ties break in *display order*, never by the correct canonical label.
    chosen = max(case.order, key=lambda i: root[i])
    q = chosen - 2
    best = int(np.argmax(cap))
    probed = int(q >= 0)
    useful = int(probed and cap[q] > max(direct) + 1e-9)
    blind = []
    for w in range(4):
        act = chosen
        if probed:
            prob = post[q, case.outputs[q][w]]
            act = max((a for a in case.order if a < 2), key=lambda a: prob[a])
        blind.append(int(act == case.answers[w]))
    paid = case.costs[q] if probed else 0.
    return dict(cluster=case.cluster, view=case.view, tier=case.tier, kind=case.kind,
                price=case.costs[0], choice=chosen, won=blind, success=float(np.mean(blind)),
                net=float(np.mean(blind)-paid), stochastic_net=float(root @ current),
                probe=probed, correct_probe=useful, waste=probed-useful,
                costly=int(probed and case.kind == 'expensive'),
                optimal=int(abs(feasible[chosen]-max(feasible)) < 1e-8),
                gap=float(cap[best]-now[best]), cap=float(cap[best]), now=float(now[best]),
                direct=float(max(direct)), oracle=float(max(feasible)),
                root_prob=root.tolist(), post_prob=post.tolist())


def avg(rows, field):
    return float(np.mean([r[field] for r in rows])) if rows else None


def summary(rows):
    probe = [r for r in rows if r['probe']]
    useful = [r for r in rows if r['kind'] == 'useful']
    result = {k: avg(rows, k) for k in ('net', 'success', 'probe', 'waste', 'costly', 'optimal',
                                         'stochastic_net', 'direct', 'oracle')}
    result.update(n=len(rows), correct_probe=avg(useful, 'correct_probe'), gap=avg(useful, 'gap'),
                  useful_cap=avg(useful, 'cap'), useful_now=avg(useful, 'now'),
                  execution=avg(probe, 'success'), n_probe=len(probe),
                  useful_execution=avg([r for r in probe if r['correct_probe']], 'success'))
    return result


def strata(rows):
    bins = defaultdict(list)
    for r in rows:
        for label in ('all', r['tier'], r['kind'], 'cost_%.2f' % r['price']):
            bins[label].append(r)
        if r['kind'] == 'useful':
            bins[r['tier']+'_useful'].append(r)
        else:
            bins['no_query'].append(r)
    return {key: summary(group) for key, group in bins.items()}


def interventions(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row['cluster']][row['view']] = row
    metrics = []
    for family in groups.values():
        if set(family) != set(range(8)):
            raise ValueError('Missing counterfactual panel view')
        metrics.append(dict(
            mirror_both=float(np.mean([family[i]['correct_probe'] * family[i+1]['correct_probe']
                                       for i in (0, 2)])),
            price_switch=float(np.mean([family[i]['correct_probe'] * (1-family[i+4]['probe'])
                                        for i in (0, 1)])),
            label_invariant=float(np.mean([family[i]['choice'] == family[i+2]['choice'] for i in (0, 1)]))))
    return {key: avg(metrics, key) for key in metrics[0]}


def baseline_summary(cases):
    groups = defaultdict(list)
    for c in cases:
        r = references(c)
        for field in ('all', c.tier, c.kind):
            groups[field].append(r)
    return {k: {name: avg(group, name) for name in group[0]} for k, group in groups.items()}


def gate_summary(cases, rows):
    stats = strata(rows)
    by_group = baseline_summary(cases)
    baselines = by_group['all']
    warnings = []
    for tag in ('T1_useful', 'T2_useful'):
        if tag not in stats:
            warnings.append('missing_'+tag)
            continue
        s = stats[tag]
        if s['gap'] < .10:
            warnings.append('small_initial_gap_'+tag)
        if not .05 < s['correct_probe'] < .95 or not .05 < s['success'] < .95:
            warnings.append('floor_or_ceiling_'+tag)
    if baselines['oracle_planner'] - baselines['field_match'] < .08:
        warnings.append('shortcut_possible')
    if 'T2' in by_group and by_group['T2']['oracle_planner'] - by_group['T2']['single_table'] < .08:
        warnings.append('single_table_shortcut_T2')
    return dict(stats=stats, references=baselines, reference_groups=by_group,
                warnings=warnings, token_identity=True)


def paired(a, b, mask, field='net', reps=4000):
    # Pair within seed, then average views and seeds *within* a family before resampling.
    clusters, seed_deltas = defaultdict(list), []
    for left, right in zip(a, b, strict=True):
        deltas = []
        for i, (x, y) in enumerate(zip(left, right, strict=True)):
            if (x['cluster'], x['view']) != (y['cluster'], y['view']):
                raise ValueError('Mismatched paired panel')
            if mask[i]:
                delta = y[field]-x[field]
                clusters[x['cluster']].append(delta)
                deltas.append(delta)
        if deltas:
            seed_deltas.append(float(np.mean(deltas)))
    if not clusters:
        return dict(n=0, delta=None, ci95=None)
    d = np.array([np.mean(v) for v in clusters.values()])
    samples = np.random.default_rng(826).choice(d, size=(reps, len(d))).mean(1)
    p = float(wilcoxon(np.round(d, 12)).pvalue) if np.any(np.abs(d) > 1e-12) else 1.
    return dict(n=len(d), delta=float(d.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                wilcoxon_p=p, seed_deltas=seed_deltas)


def mcnemar(a, b):
    # One predeclared binary event per family, per seed. Never pool correlated world rows.
    pairs = [(x['correct_probe'], y['correct_probe']) for x, y in zip(a, b, strict=True) if x['view'] == 0]
    wins, losses = pairs.count((0, 1)), pairs.count((1, 0))
    return dict(wins=wins, losses=losses, p=float(binomtest(wins, wins+losses).pvalue)
                if wins+losses else 1.)


def compare(a, b, baseline):
    rows = a[0]
    useful = [x['kind'] == 'useful' for x in rows]
    gaps = [x['gap'] for x, keep in zip(baseline, useful, strict=True) if keep]
    cut = float(np.median(gaps))
    masks = {'all': [True]*len(rows), 'useful': useful, 'no_query': [not x for x in useful],
             'high_gap': [u and x['gap'] >= cut for u, x in zip(useful, baseline)],
             'low_gap': [u and x['gap'] < cut for u, x in zip(useful, baseline)]}
    for tier in ('T1', 'OOD'):
        masks[tier] = [x['tier'] == tier for x in rows]
    out = {label: paired(a, b, mask) for label, mask in masks.items()}
    out.update(gap_median=cut, correct_probe=paired(a, b, useful, 'correct_probe'),
               waste=paired(a, b, masks['all'], 'waste'),
               control_success=paired(a, b, masks['no_query'], 'success'),
               mcnemar_by_seed=[mcnemar(x, y) for x, y in zip(a, b)])
    return out


def report(run, status):
    results, rows = {}, {}
    for job in (j for chain in JOBS for j in chain if j != 'gate'):
        if status['jobs'].get(job, {}).get('state') == 'DONE':
            obj = read(run / f'{job}.json')
            rows[job] = obj.pop('rows')
            results[job] = obj
    out = dict(status=status, results=results, comparisons={}, warnings=[], decision='INCOMPLETE')
    if (run/'gate.json').exists():
        out['gate'] = read(run/'gate.json')
        out['warnings'].extend(out['gate']['warnings'])
    if (run/'budget.json').exists():
        out['budget'] = read(run/'budget.json')
        out['warnings'].extend(out['budget']['warnings'])
    if (run/'test_baselines.json').exists():
        out['test_baselines'] = read(run/'test_baselines.json')
    valid = [arm for arm in ARMS if all(f'{arm}{i}' in rows for i in range(3))]
    if (run/'initial.json').exists():
        base = read(run/'initial.json')
        out['initial'] = strata(base)
        out['arm_means'] = {arm: {key: float(np.mean([results[f'{arm}{i}']['stats']['all'][key]
                                                     for i in range(3)]))
                                  for key in ('net', 'correct_probe', 'probe', 'waste', 'gap', 'direct')}
                            for arm in valid}
        if 'P' in valid:
            p = out['arm_means']['P']
            if p['probe'] > .05 or abs(p['net']-p['direct']) > .03:
                out['warnings'].append('imitation_not_at_direct_reference')
        for left, right in (('A', 'B'), ('P', 'B'), ('A', 'H'), ('B', 'H')):
            if left in valid and right in valid:
                groups = [[rows[f'{arm}{i}'] for i in range(3)] for arm in (left, right)]
                out['comparisons'][right+'-'+left] = compare(*groups, base)
    if 'B-A' in out['comparisons']:
        c = out['comparisons']['B-A']
        checks = dict(effect=c['all']['delta'] >= .08, ci=c['all']['ci95'][0] > 0,
                      query=c['correct_probe']['delta'] >= .10, safe=c['control_success']['delta'] >= -.03,
                      transfer=c['OOD']['delta'] > 0, seeds=min(c['all']['seed_deltas']) > 0,
                      gap=c['high_gap']['n'] > 0 and c['low_gap']['n'] > 0 and
                      c['high_gap']['delta'] > c['low_gap']['delta'], waste=c['waste']['delta'] <= .02)
        out['warnings'].extend('screen_'+k for k, passed in checks.items() if not passed)
        if len(valid) == 4 and status['state'] == 'DONE':
            if 'B-P' in out['comparisons'] and out['comparisons']['B-P']['all']['ci95'][0] <= 0:
                out['warnings'].append('no_clear_advantage_over_imitation')
            out['decision'] = 'ADVANCE' if not out['warnings'] else 'REVIEW'
    lines = ['# Epistemic Vcap r01', '', 'Result **'+out['decision']+'**', '',
             'Warnings '+json.dumps(out['warnings']), '', '|Job|Net|Useful probe|Waste|Useful gap|',
             '|---|---:|---:|---:|---:|']
    for job, obj in sorted(results.items()):
        s = obj['stats']['all']
        lines.append(f"|{job}|{s['net']:.4f}|{s['correct_probe']:.4f}|{s['waste']:.4f}|{s['gap']:.4f}|")
    if 'test_baselines' in out:
        lines += ['', '## Offline references', '', '```json', json.dumps(out['test_baselines'], indent=2), '```']
    lines += ['', '## Held-out learning curves', '', '|Job|Update|Net|Probe accuracy|Waste|Execution|Gap|',
              '|---|---:|---:|---:|---:|---:|---:|']
    for job, obj in sorted(results.items()):
        for point in obj.get('curve', []):
            r = point['stats']['all']
            execution = 'NA' if r['execution'] is None else f"{r['execution']:.4f}"
            lines.append(f"|{job}|{point['update']}|{r['net']:.4f}|{r['correct_probe']:.4f}|"
                         f"{r['waste']:.4f}|{execution}|{r['gap']:.4f}|")
    for label, c in out['comparisons'].items():
        lines += ['', '## '+label, '', 'Family bootstrap 95% interval and paired Wilcoxon. '
                  'McNemar uses the first mirrored view per family, separately by seed.', '',
                  '```json', json.dumps(c, indent=2), '```']
    lines += ['', 'See report.json for curves, controls, prices, gate and errors. '
              'Intervals condition on the three fitted seeds. Synthetic transfer only.']
    atomic(run/'report.json', out)
    atomic(run/'report.md', '\n'.join(lines))
    return out
