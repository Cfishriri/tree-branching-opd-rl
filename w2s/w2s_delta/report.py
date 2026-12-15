import numpy as np

from .common import ARMS, MODELS, atomic, now, read


def paired(a, b):
    if a.keys() != b.keys():
        raise ValueError('Mismatched paired questions')
    diff = np.array([a[k]-b[k] for k in sorted(a)])
    rng = np.random.default_rng(0)
    means = np.concatenate([rng.choice(diff, (500, len(diff))).mean(1) for _ in range(20)])
    return dict(pp=100*float(diff.mean()), ci95_pp=(100*np.quantile(means, [.025, .975])).tolist(),
                improved=int((diff > 0).sum()), regressed=int((diff < 0).sum()))


def report(run, state):
    panels, comparisons, curves = {}, {}, {}
    for key in MODELS:
        scores = run/'ref_scores'/key/'scores.json'
        if scores.is_file():
            panels[key] = read(scores)
    for job in ARMS:
        if state['jobs'].get(job, {}).get('state') != 'DONE':
            continue
        panels[job] = read(run/job/'final/scores.json')
        curves[job] = {str(mark): read(run/job/f'dev_{mark}/scores.json')['dev']['pass1']
                       for mark in (25, 50, 75)}
    for left, right in [('W+', 'W0'), ('S0', 'W+')] + [(j, base) for j in ARMS for base in ('D', 'S0') if j != base]:
        if left in panels and right in panels:
            comparisons[left+' vs '+right] = {k: paired(row['scores'], panels[right][k]['scores'])
                                             for k, row in panels[left].items()}
    scores = {j: {k: obj['pass1'] for k, obj in rows.items()} for j, rows in panels.items()}
    summary = dict(at=now(), state=state['state'], sha=state['sha'], jobs=state['jobs'], pass1=scores,
                   dev_curves=curves, paired=comparisons, seed=0, code='HumanEval standard 164, not EvalPlus')
    if MODELS.keys() <= panels.keys():
        summary['strict_w2s_dev'] = all(comparisons[k]['dev']['ci95_pp'][0] > 0
                                        for k in ('W+ vs W0', 'S0 vs W+'))
        if not summary['strict_w2s_dev']:
            summary['warnings'] = [dict(level='WARNING', code='strict_order_not_established')]
    atomic(run/'report.json', summary)
    text = ['# W2S Delta r02 | '+state['state'], '', 'Exploratory seed 0. Standard HumanEval, not EvalPlus.',
            '', '|Model|Dev|MATH-500|AIME24|AIME25|HumanEval|', '|---|---:|---:|---:|---:|---:|']
    for j, row in scores.items():
        text.append('|'+j+'|'+''.join(f'{row[k]:.2%}|' for k in ('dev','math500','aime24','aime25','human')))
    if 'strict_w2s_dev' in summary:
        text += ['', 'Strict W2S development ordering supported: '+str(summary['strict_w2s_dev'])]
    text += ['', 'Paired differences (pp, 95% bootstrap intervals by question):', '']
    for key, groups in comparisons.items():
        text.append('- '+key+': '+', '.join(f"{k} {x['pp']:+.2f} [{x['ci95_pp'][0]:.2f}, {x['ci95_pp'][1]:.2f}]"
                                            for k, x in groups.items()))
    atomic(run/'report.md', '\n'.join(text)+'\n')
