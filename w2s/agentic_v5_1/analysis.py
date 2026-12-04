"""Stage 0 scene bootstrap and task-paired Stage 1 comparisons."""
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest, rankdata

from .protocol import SEED, require

SPANS = ('Action', 'Full', 'Thought')


def reduce_direction(student, teacher, masks):
    require(len(student) == len(teacher) and np.isfinite(student).all() and np.isfinite(teacher).all(),
            'invalid aligned scores')
    result = {}
    for span in SPANS:
        indices = masks[span]
        require(len(indices) == len(set(indices)) and all(0 <= i < len(student) for i in indices), 'mask integrity')
        logs = [sum(scores[i] for i in indices) if indices else None for scores in (student, teacher)]
        result[span] = dict(count=len(indices), student=logs[0], teacher=logs[1],
                            direction=logs[1] - logs[0] if indices else None)
    return result


def auc(win, scores):
    wins = int(win.sum())
    losses = len(win) - wins
    if not wins or not losses:
        return None
    ranks = rankdata(scores, method='average')
    return (ranks[win].sum() - wins * (wins + 1) / 2) / (wins * losses)


def endpoint(rows):
    scenes = defaultdict(list)
    for idx, row in enumerate(rows):
        scenes[row['scene']].append(idx)
    groups = list(scenes.values())
    wins = np.array([r['won'] for r in rows], dtype=bool)
    base = np.array([r['student'] for r in rows])
    direction = np.array([r['direction'] for r in rows])
    a, b = auc(wins, direction), auc(wins, base)
    draws, single_class = [], 0
    rng = np.random.default_rng(SEED)
    if groups:
        for picks in rng.integers(0, len(groups), size=(2000, len(groups))):
            idx = [j for pick in picks for j in groups[pick]]
            w = wins[idx]
            if not w.any() or w.all():
                single_class += 1
            else:
                x, y = auc(w, direction[idx]), auc(w, base[idx])
                draws.append((x, y, x - y))
    ci = np.quantile(draws, [.1, .9], axis=0).T.tolist() if draws else [None] * 3
    return dict(n=len(wins), wins=int(wins.sum()), losses=int((~wins).sum()), scenes=len(scenes),
                direction_auc=a, student_auc=b, difference=a - b if a is not None else None,
                direction_ci80=ci[0], student_ci80=ci[1], difference_ci80=ci[2],
                bootstrap_requested=2000, usable_draws=len(draws), single_class_draws=single_class,
                other_undefined_draws=2000 - len(draws) - single_class)


def stage0(forests, calibration):
    eligible = defaultdict(list)
    denominators = defaultdict(Counter)
    distributions = defaultdict(lambda: defaultdict(list))
    for row in forests:
        for event in row['prefix'] + [event for leaf in row['suffixes'] for event in leaf]:
            for span in SPANS:
                for name in ('student', 'teacher', 'direction'):
                    score = event['scores'][span][name]
                    if score is not None:
                        distributions[span][name].append(score)
        for name, depth in [('k0', 0), ('k_div', row['k_div'])]:
            counts = denominators[name]
            counts['forests'] += 1
            if depth is None or any(len(leaf) <= depth for leaf in row['suffixes']) or not row['suffixes']:
                counts['missing'] += 1
                continue
            events = [leaf[depth] for leaf in row['suffixes']]
            if len({(e['prompt_sha'], e['env_digest']) for e in events}) != 1:
                require(depth != 0, 'k=0 sibling prefix mismatch')
                counts['unmatched'] += 1
                continue
            counts['matched'] += 1
            counts['command_unique_total'] += len({e['command'] for e in events})
            counts['next_state_unique_total'] += len({e['next_state_hash'] for e in events})
            counts['command_collapsed_forests'] += len({e['command'] for e in events}) == 1
            counts['state_collapsed_forests'] += len({e['next_state_hash'] for e in events}) == 1
            valid = [e for e in events if e['valid']]
            counts['invalid_candidates'] += len(events) - len(valid)
            if len({e['command'] for e in valid}) < 2:
                counts['insufficient_distinct_admissible'] += 1
                continue
            for event, terminal in zip(events, row['terminals']):
                score = event['scores']['Action']
                if event['valid'] and score['count']:
                    eligible[name].append(dict(scene=row['task']['scene_group'], won=terminal['won'],
                                               student=score['student'], direction=score['direction']))
                    counts['eligible_candidates'] += 1
                elif event['valid']:
                    counts['missing_action_mask'] += 1
    spans = {}
    events_seen = sum(len(row['prefix']) + sum(map(len, row['suffixes'])) for row in forests)
    for span in SPANS:
        spans[span] = {name: (dict(count=len(scores), missing=events_seen-len(scores), mean=float(np.mean(scores)),
                                      quantiles=np.quantile(scores, [.1, .5, .9]).tolist()) if scores else
                             dict(count=0, missing=events_seen, mean=None, quantiles=None))
                       for name in ('student', 'teacher', 'direction')
                       for scores in [distributions[span][name]]}
    primary, secondary = endpoint(eligible['k0']), endpoint(eligible['k_div'])
    report = dict(primary=primary, secondary=secondary, denominators=denominators, spans=spans,
                  kl_mean=calibration['kl_mean'], kl_scope='12 disjoint calibration roots',
                  calibration=calibration, first_divergent_steps=[r['first_divergent_step'] for r in forests])
    ci = primary['difference_ci80']
    verdict, reason = 'INCONCLUSIVE', 'paired_ci_undefined_or_crosses_zero'
    if ci and ci[0] > 0:
        verdict, reason = 'GO_STAGE1', 'positive_paired_ci'
    elif ci and ci[1] < 0:
        verdict, reason = 'STOP', 'negative_paired_ci'
    verdict = dict(verdict=verdict, reason_codes=[reason], hard_checks_pass=True, endpoint=primary,
                   denominators=denominators, calibration=calibration,
                   scientific_rule='sign of paired scene-bootstrap 80% CI for AUC difference')
    return report, verdict


def paired(left, right):
    a = {r['task_id']: r['won'] for r in left}
    b = {r['task_id']: r['won'] for r in right}
    require(len(a) == len(left) == len(b) == len(right) and a.keys() == b.keys() and a, 'unpaired evaluation tasks')
    items = [dict(task_id=key, left=a[key], right=b[key]) for key in sorted(a)]
    n01 = sum(a[k] == 0 and b[k] == 1 for k in a)
    n10 = sum(a[k] == 1 and b[k] == 0 for k in a)
    return dict(n=len(a), left_wins=sum(a.values()), right_wins=sum(b.values()), n01=n01, n10=n10,
                p=float(binomtest(n10, n01 + n10, .5).pvalue) if n01 + n10 else 1.0, paired=items)


def holm(results):
    highest = 0.0
    for index, result in enumerate(sorted(results.values(), key=lambda r: r['p'])):
        highest = min(1.0, max(highest, (len(results) - index) * result['p']))
        result['holm_p'] = highest
    return results
