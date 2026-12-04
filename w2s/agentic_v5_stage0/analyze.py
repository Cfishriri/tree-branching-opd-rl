from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
import scipy

from .roster import SEED, digest, h, require, write_json

Z = ('d', 'remaining', 'parse_failures', 'invalid_or_no_effect', 'obs_repeats', 'action_obs_cycles', 'is_root')
S = ('H_S_entry', 'H_S_action_lag', 'H_S_full_lag')
T = ('H_T_entry', 'D_entry', 'D_action_lag', 'D_full_lag', 'H_T_action_lag', 'H_T_full_lag')
SETS = dict(position_only=(Z[0], Z[1], Z[-1]), z_d=Z, H_S=S, cheap=Z + S,
            teacher_only=T, full=Z + S + T)
SPANS = ('Action', 'Full')


def nearest(values, p):
    ordered = sorted(values)
    return ordered[max(0, int(np.ceil(p * len(ordered))) - 1)] if ordered else None


def bin_index(d):
    return 0 if d <= 2 else 1 if d <= 5 else 2


def matrix(rows, columns, transform=None):
    data = np.asarray([[row['features'][key] for key in columns] for row in rows], dtype=np.float64)
    missing = np.isnan(data)
    if transform is None:
        med = np.array([np.median(col[np.isfinite(col)]) if np.any(np.isfinite(col)) else 0.0 for col in data.T])
    else:
        med = np.array(transform['median'])
    data = np.where(missing, med, data)
    if transform is None:
        center, scale = data.mean(axis=0), data.std(axis=0, ddof=0)
        scale[np.all(data == data[0], axis=0)] = 1
        if 'is_root' in columns:
            center[columns.index('is_root')], scale[columns.index('is_root')] = 0, 1
        transform = dict(median=med.tolist(), mean=center.tolist(), scale=scale.tolist())
    data = (data - transform['mean']) / transform['scale']
    with_flags = []
    for index, key in enumerate(columns):
        with_flags.append(data[:, index])
        if key in S + T:
            with_flags.append(missing[:, index].astype(float))
    return np.column_stack(with_flags), transform


def model_fit(rows, name):
    x, transform = matrix(rows, SETS[name])
    y = np.array([row['y_mix'] for row in rows], dtype=np.float64)
    v = np.array([row['v'] for row in rows], dtype=np.float64)
    constant = None
    if len(set(y)) == 1:
        w, b = np.zeros(x.shape[1]), 0.0
        constant = float((sum(y) + 1) / (len(y) + 2))
    else:
        def objective(theta):
            weight, intercept = theta[:-1], theta[-1]
            linear = x @ weight + intercept
            residual = expit(linear) - y
            loss = (np.logaddexp(0, linear) - y * linear).sum() + 0.5 * (weight @ weight)
            return loss / len(y), np.r_[x.T @ residual + weight, residual.sum()] / len(y)

        result = minimize(objective, np.zeros(x.shape[1] + 1), method='L-BFGS-B', jac=True,
                          options=dict(maxiter=1000, gtol=1e-8, ftol=64 * np.finfo(float).eps, maxls=50))
        require(result.success and np.isfinite(result.x).all(), f'logistic convergence {name}: {result.message}')
        w, b = result.x[:-1], float(result.x[-1])
    mean = x.mean(axis=0)
    u, singular, vt = np.linalg.svd(x - mean, full_matrices=False)
    ridge = vt.T @ (singular / (singular**2 + 1) * (u.T @ (v - v.mean())))
    return dict(transform=transform, constant=constant, logistic=w.tolist(), intercept=b,
                ridge=ridge.tolist(), ridge_intercept=float(v.mean() - mean @ ridge))


def predict(rows, name, model):
    x, _ = matrix(rows, SETS[name], model['transform'])
    probabilities = (expit(x @ model['logistic'] + model['intercept']) if model['constant'] is None
                     else np.full(len(rows), model['constant']))
    return probabilities, x @ model['ridge'] + model['ridge_intercept']


def direction(rows, span, *, auxiliary=False):
    values = {}
    for row in rows:
        if not row.get('group') or (not auxiliary and row['K'] in (0, 4)):
            continue
        first = [next(step for step in leaf if step['k'] == 0) for leaf in row['scores']]
        labels = row['first_progress'] if auxiliary else row['rewards']
        observed = [(label, step[span]['direction']) for label, step in zip(labels, first)]
        high = [score for label, score in observed if label and score is not None]
        low = [score for label, score in observed if not label and score is not None]
        pairs = [1.0 if a > b else .5 if a == b else 0.0 for a in high for b in low]
        if pairs:
            values[row['task_id']] = (sum(pairs) / len(pairs), len(pairs))
    return values


def span_report(rows, calibration):
    report = {}
    directions = {}
    for span in SPANS:
        all_steps = [step[span] for row in rows if row.get('group') for leaf in row['scores']
                     for step in leaf if '3B' in step['purposes']]
        valid = [step for step in all_steps if step['count']]
        floor = nearest([abs(step['self_mean']) for step in valid], .99)
        signals = sum(step['mean'] >= max(.001, 10 * floor) for step in valid) if valid else 0
        success, aux = direction(rows, span), direction(rows, span, auxiliary=True)
        directions[span] = (success, aux)
        coverage = len(valid) / len(all_steps) if all_steps else 0
        signal_fraction = signals / len(valid) if valid else 0
        report[span] = dict(coverage=coverage, signal_fraction=signal_fraction, steps=len(all_steps),
                            nonempty=len(valid), signals=signals, self_floor=floor,
                            eligible=coverage >= .8 and signal_fraction >= .2 and calibration.get(span) is not None)
        for label, evidence in [('success', success), ('progress', aux)]:
            report[span][label] = dict(auc=float(np.mean([x[0] for x in evidence.values()])) if evidence else None,
                                       forests=len(evidence), pairs=sum(x[1] for x in evidence.values()))
    common = sorted(set(directions['Action'][0]) & set(directions['Full'][0]))
    paired = {span: float(np.mean([directions[span][0][key][0] for key in common])) if common else None
              for span in SPANS}
    prefer_full = len(common) >= 12 and paired['Full'] > .55 and paired['Full'] - paired['Action'] >= .05
    adverse = all(report[s][c]['forests'] >= 12 and report[s][c]['auc'] < .45
                  for s in SPANS for c in ('success', 'progress'))
    unresolved = len(common) < 12 or any(report[s]['progress']['auc'] is None for s in SPANS)
    return dict(spans=report, common_forests=len(common), paired_success=paired, prefer_full=prefer_full,
                veto=adverse, direction='unresolved' if unresolved else 'adverse' if adverse else 'measured')


def early(rows, split):
    require(all(row['split'] == split for row in rows), f'{split} label isolation')
    require(len({row['task_id'] for row in rows}) == len(rows), f'{split} duplicate forest')
    return [row for row in rows if row.get('group') and row['depth'] <= 10]


def fit_lock(run, fit_rows, calibration, roster_sha):
    path = run / 'fit_lock.json'
    require(not path.exists(), 'fit already locked')
    rows = early(fit_rows, 'fit')
    scenes = sorted({r['scene_group'] for r in rows}, key=lambda s: (h('cv', s), s))
    folds = min(4, len(scenes))
    report = span_report(fit_rows, calibration)
    have_fit = folds >= 2 and len({r['y_mix'] for r in rows}) == 2
    eligible = report['spans']
    span = ('Full' if eligible['Full']['eligible'] and (report['prefer_full'] or not eligible['Action']['eligible'])
            else 'Action' if eligible['Action']['eligible'] else None)
    lock = dict(version=dict(numpy=np.__version__, scipy=scipy.__version__, logistic='scipy L-BFGS-B'),
                fit_input_sha=digest(fit_rows), roster_sha=roster_sha, fit_early_count=len(rows),
                models={}, tau=None, feasible=False, span=span, lambda_init=calibration.get(span),
                span_report=report, medians=[], fit_sufficient=have_fit)
    if have_fit:
        assignments = {scene: index % folds for index, scene in enumerate(scenes)}
        oof = {name: {} for name in SETS}
        for fold in range(folds):
            train = [r for r in rows if assignments[r['scene_group']] != fold]
            val = [r for r in rows if assignments[r['scene_group']] == fold]
            for name in SETS:
                probabilities, ridge = predict(val, name, model_fit(train, name))
                oof[name].update({r['task_id']: [float(p), float(v)] for r, p, v in zip(val, probabilities, ridge)})
        p = np.array([oof['full'][r['task_id']][0] for r in rows])
        candidates = [(float(t), float(np.mean(p >= t))) for t in np.unique(np.r_[p, 0, 1])]
        valid = [item for item in candidates if .25 <= item[1] <= .75]
        tau, fraction = min(valid or candidates, key=lambda item: (abs(round(item[1] * len(p)) * 2 - len(p)), -item[0]))
        pooled = [r['features']['H_S_entry'] for r in rows]
        medians = [float(np.median([r['features']['H_S_entry'] for r in rows if bin_index(r['depth']) == b]
                                  or pooled)) for b in range(3)]
        lock.update(models={name: model_fit(rows, name) for name in SETS}, tau=tau, oof_fraction=fraction,
                    feasible=bool(valid), medians=medians, cv_folds=assignments, oof=oof)
    write_json(path, dict(sha256=digest(lock), lock=lock))
    return lock


def auc(y, p, weights=None):
    weights = np.ones(len(y)) if weights is None else weights
    pos, neg = y == 1, y == 0
    if not (pos.any() and neg.any()):
        return None
    comparison = p[pos, None] - p[None, neg]
    return float(weights[pos] @ ((comparison > 0) + .5 * (comparison == 0)) @ weights[neg]
                 / (weights[pos].sum() * weights[neg].sum()))


def metrics(y, v, p, prediction):
    if not len(y):
        return {'reason': 'no_early_rows', **{key: None for key in ('auc','auprc','brier','rmse','spearman')},
                'reliability': []}
    roc = auc(y, p)
    positives = y.sum()
    ap = None
    if positives:
        precision, recall = [], []
        for threshold in sorted(set(p), reverse=True):
            selected = y[p >= threshold]
            precision.append(selected.mean())
            recall.append(selected.sum() / positives)
        ap = float(np.dot(precision, np.diff(np.r_[0, recall])))
    reliability = []
    for lo, hi in [(0, .25), (.25, .5), (.5, .75), (.75, 1.0)]:
        sel = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        reliability.append(dict(lo=lo, hi=hi, n=int(sel.sum()), prediction=float(p[sel].mean()) if sel.any() else None,
                                mixed=float(y[sel].mean()) if sel.any() else None))
    rank_v, rank_pred = rankdata(v), rankdata(prediction)
    spearman = float(np.corrcoef(rank_v, rank_pred)[0, 1]) if rank_v.std() and rank_pred.std() else None
    return dict(auc=roc, auprc=ap, brier=float(np.mean((p-y)**2)), rmse=float(np.sqrt(np.mean((prediction-v)**2))),
                spearman=spearman, reliability=reliability,
                undefined={key: reason for key, value, reason in [('auc', roc, 'single_class'),
                    ('auprc', ap, 'no_positives'), ('spearman', spearman, 'constant_rank')] if value is None})


def bootstrap(rows, y, cheap, full, draws=2000):
    differences = dict(brier=[], auc=[])
    if rows:
        scenes = sorted({r['scene_group'] for r in rows})
        kinds = sorted({r['task_type'] for r in rows})
        scene_index = np.array([scenes.index(r['scene_group']) for r in rows])
        type_index = np.array([kinds.index(r['task_type']) for r in rows])
        expected = np.bincount(type_index)
        rng = np.random.Generator(np.random.PCG64(SEED))
        delta = (cheap-y)**2 - (full-y)**2
        for _ in range(draws):
            counts = np.bincount(rng.integers(len(scenes), size=len(scenes)), minlength=len(scenes))
            multiplicity = counts[scene_index]
            observed = np.bincount(type_index, weights=multiplicity, minlength=len(kinds))
            if not observed.all():
                continue
            weights = multiplicity * (expected / observed)[type_index]
            differences['brier'].append(float(weights @ delta / weights.sum()))
            sampled = weights > 0
            if len(set(y[sampled])) == 2:
                a, b = (auc(y[sampled], p[sampled], weights[sampled]) for p in (cheap, full))
                differences['auc'].append(b-a)
    return {name: dict(usable=len(values), draws=draws, interval=np.percentile(values, [10, 90]).tolist() if values else None)
            for name, values in differences.items()}


def verdict(*, winners, mixed, nonmixed, lock, span, shadow, teacher, hard=None, resource=None):
    flags = dict(insufficient_winners=winners < 5, zero_wins_actor_task_review=winners == 0,
                 insufficient_heldout_class=mixed < 12 or nonmixed < 12,
                 insufficient_fit=not lock['fit_sufficient'], no_eligible_span=lock['span'] is None,
                 directional_veto=lock['span_report']['veto'] or span['veto'], infeasible_oof=not lock['feasible'])
    def between(x):
        return x is not None and .25 <= x <= .75
    flags.update(heldout_trigger=not between(teacher['heldout_trigger']), shadow_trigger=not between(shadow['trigger']),
                 prefill_saving=shadow['saving'] is None or shadow['saving'] < .50,
                 direction_retention=shadow['retention'] is None or shadow['retention'] < .80,
                 cost_ratio=shadow['ratio'] is not None and shadow['ratio'] > 1.50,
                 undefined_cost_ratio=shadow['ratio'] is None,
                 auc_increment=teacher['delta_auc'] is None or teacher['delta_auc'] < .05,
                 brier_increment=teacher['delta_brier'] is None or teacher['delta_brier'] < .01,
                 brier_interval=teacher['interval'] is None or teacher['interval'][0] <= 0,
                 rmse_ratio=not teacher['rmse_pass'])
    opd = not any(flags[key] for key in ('insufficient_fit', 'no_eligible_span', 'directional_veto'))
    increment = not any(flags[key] for key in ('auc_increment', 'brier_increment', 'brier_interval', 'rmse_ratio'))
    if hard:
        decision = 'STOP'
    elif resource or flags['cost_ratio']:
        decision = 'MODIFY_TEACHER_OR_LAYOUT'
    elif flags['insufficient_winners'] or flags['insufficient_heldout_class'] or not opd:
        decision = 'STOP'
    elif any(flags.values()):
        decision = 'MODIFY_CHEAP_GATE_OPD'
    else:
        decision = 'GO_STAGE1'
    return dict(verdict=decision, reason_codes=[x for x in [hard, resource] if x] + [k for k, v in flags.items() if v],
                complete=not (hard or resource), opd_usable=opd, teacher_increment_pass=increment,
                counts=dict(winners=winners, heldout_mixed=mixed, heldout_nonmixed=nonmixed),
                shadow=shadow, teacher=teacher, span=lock['span'], lambda_init=lock['lambda_init'],
                auto_stage1=False, retry=False, auto_extend=False)


def evaluate(run, heldout, fit, shadow, roster_sha):
    lock_record = json.loads((run / 'fit_lock.json').read_bytes())
    lock = lock_record['lock']
    require(digest(lock) == lock_record['sha256'] and lock['fit_input_sha'] == digest(fit)
            and lock['roster_sha'] == roster_sha, 'fit lock integrity')
    require(not (run / 'heldout_unsealed.json').exists(), 'heldout already unsealed')
    rows = early(heldout, 'heldout')
    write_json(run / 'heldout_unsealed.json', dict(sha256=digest(heldout), fit_sha256=lock_record['sha256']))
    y = np.array([r['y_mix'] for r in rows])
    v = np.array([r['v'] for r in rows])
    predictions, reports = {}, {}
    if lock['fit_sufficient']:
        for name in SETS:
            p, rv = predict(rows, name, lock['models'][name]) if rows else (np.empty(0), np.empty(0))
            predictions[name], reports[name] = p, metrics(y, v, p, rv)
    cheap, full = (predictions.get(name, np.empty(0)) for name in ('cheap', 'full'))
    intervals = bootstrap(rows if lock['fit_sufficient'] else [], y, cheap, full)
    a, b = reports.get('cheap', {}), reports.get('full', {})
    delta_auc = b['auc'] - a['auc'] if a.get('auc') is not None and b.get('auc') is not None else None
    delta_brier = a['brier'] - b['brier'] if a.get('brier') is not None and b.get('brier') is not None else None
    hits = int(np.sum(full >= lock['tau'])) if len(full) else 0
    teacher = dict(heldout_trigger=hits/len(full) if len(full) else None, hits=hits, trigger_denominator=len(full),
                   delta_auc=delta_auc, delta_brier=delta_brier, interval=intervals['brier']['interval'],
                   rmse_pass=a.get('rmse') is not None and b['rmse'] <= 1.10 * a['rmse'],
                   rmse_cheap=a.get('rmse'), rmse_full=b.get('rmse'))
    span = span_report(heldout, {s: lock['lambda_init'] if s == lock['span'] else None for s in SPANS})
    winners = sum(bool(row.get('won') or row.get('K')) for row in fit + heldout)
    mixed = int(y.sum())
    result = verdict(winners=winners, mixed=mixed, nonmixed=len(y)-mixed, lock=lock,
                     span=span, shadow=shadow, teacher=teacher)
    write_json(run / 'heldout_report.json', dict(models=reports, intervals=intervals,
        predictions={name: {row['task_id']: float(p) for row, p in zip(rows, values)} for name, values in predictions.items()},
        counts={key: dict(Counter(str(r[key]) for r in rows)) for key in ('task_type', 'scene_group', 'depth')},
        teacher=teacher, fit_span=lock['span_report'], heldout_span=span,
        descriptive=[dict(task_id=r['task_id'], depth=r['depth'], reason=r.get('reason'), K=r.get('K'))
                     for r in heldout if r not in rows]))
    write_json(run / 'verdict.json', result)
    return result
