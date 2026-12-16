"""Only the supervisor publishes global reports; workers publish small atomic summaries."""
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from w2s.w2s_delta.common import atomic, now, read
from w2s.w2s_delta.report import paired
from .common import ARMS, PANELS, SEED

COMPARISONS = [('CR','D'), ('CR','S0'), ('CA','D')]


def scores(rows, cap=None, metric='strict_correct'):
    by_id = defaultdict(list)
    for r in rows:
        by_id[r['id']].append(int(r[metric] and (cap is None or r['tokens'] <= cap)))
    return {i:mean(s) for i,s in by_id.items()}


def summary(rows, cap):
    strict = scores(rows)
    return dict(n=len(strict), attempts=len(rows), strict=mean(strict.values()),
                legacy=mean(scores(rows, metric='legacy_correct').values()),
                mean_tokens=mean(r['tokens'] for r in rows), truncated=mean(int(r['truncated']) for r in rows),
                curve={str(k):mean(scores(rows,k).values()) for k in (2048,4096,6144,8192,12288,16384,24576,cap)
                       if k <= cap}, scores=strict)


def continuation(old, new, ids):
    def tag(data, i):
        d, cr = (data[a][i]['strict_correct'] for a in ('D','CR'))
        return 'both' if d and cr else 'D_only' if d else 'CR_only' if cr else 'neither'
    flips = {k:Counter() for k in ('D_only','CR_only','neither','both')}
    for i in ids:
        flips[tag(old,i)][tag(new,i)] += 1
    curve = {}
    for cap in (8192,12288,16384,24576,32768):
        cr,d = (scores([new[a][i] for i in ids], cap) for a in ('CR','D'))
        curve[str(cap)] = dict(CR=mean(cr.values()), D=mean(d.values()), **paired(cr,d))
    return dict(n=len(ids), curve=curve, flips=flips)


def stratified(a, b):
    result = paired(a,b)
    diffs = defaultdict(list)
    for k in sorted(a):
        diffs[k.split(':')[0]].append(a[k]-b[k])
    rng = np.random.default_rng(SEED)
    means = sum(rng.choice(v, (10000,len(v))).sum(1) for v in diffs.values())/len(a)
    result['ci95_pp'] = (100*np.quantile(means,[.025,.975])).tolist()
    return result


def pilot_c(run, groups):
    rows = {a:[] for a in ARMS}
    n = 0
    for index, group in enumerate(groups,1):
        files = {a:run/('pilot_C_'+a)/f'block-{index:02}.summary.json' for a in ARMS}
        if not all(f.is_file() for f in files.values()):
            break
        for a,f in files.items():
            data = read(f)
            if [x['id'] for x in data] != group or any(x['rep'] != 0 for x in data):
                raise ValueError('Unpaired C block')
            rows[a].extend(data)
        n = index
    if not n:
        return dict(blocks=0)
    models = {a:summary(v,31744) for a,v in rows.items()}
    pairs = {a+'-'+b:stratified(models[a]['scores'],models[b]['scores']) for a,b in COMPARISONS}
    return dict(blocks=n, n=len(rows['D']), models=models, paired=pairs, cap=31744,
                by_benchmark={name:{a:summary([r for r in v if r['id'].startswith(name+':')],31744)
                                    for a,v in rows.items()}
                              for name in sorted({r['id'].split(':')[0] for r in rows['D']})})


def refresh(run, state, groups):
    def optional(file):
        return read(file) if file.is_file() else {}
    main = {a:optional(run/('eval_'+a)/'scores.json') for a in (*ARMS, 'W0','Wp')}
    pairs = {a+'-'+b:{k:paired(main[a][k]['scores'],main[b][k]['scores'])
                      for k in PANELS if k in main[a] and k in main[b]}
             for a,b in COMPARISONS+[('D','S0'),('Wp','W0'),('S0','Wp')]}
    a = optional(run/'pilot_A/scores.json')
    b = optional(run/'pilot_B/scores.json')
    c = pilot_c(run, groups)
    data = dict(at=now(), sha=state['sha'], jobs=state['jobs'], state=state['state'],
                main=main, paired=pairs, pilot_A=a, pilot_B=b, pilot_C=c)
    lines = ['# W2S vLLM pilot | '+state['state'], '', 'Exploratory. Strict / legacy; HumanEval standard 164.',
             '', '|Arm|Dev|MATH-500|AIME24|AIME25|HumanEval|', '|---|---|---|---|---|---|']
    for arm,panels in main.items():
        lines.append('|'+arm+'|'+''.join(f"{panels[k]['strict']:.2%} / {panels[k]['legacy']:.2%}|"
                                        if k in panels else '-|' for k in PANELS))
    for name, panels in pairs.items():
        if panels:
            lines.append('\n'+name+' (pp): '+', '.join(f"{k} {v['pp']:+.2f}" for k,v in panels.items()))
    lines += ['', '## A: fixed S0 trajectories, question bootstrap', '',
              '|Comparison set|n|D gain|CR gain|CA gain|CR-D MSE [95% CI]|', '|---|---|---|---|---|---|']
    for k,v in a.get('metrics',{}).items():
        d = v['CR-D_mse']
        lines.append(f"|{k}|{v['n']}|"+'|'.join(str(v[arm]['gain']) for arm in ('D','CR','CA'))+
                     f"|{d['delta']:.5g} [{d['ci95'][0]:.5g},{d['ci95'][1]:.5g}]|")
    lines += ['', '## B: conditional HF-prefix / vLLM continuation', '',
              'Selected cohorts are not a full dev estimate until all 256 are resolved.']
    for k,v in b.get('cohorts',{}).items():
        lines.append(f"\n{k} n={v['n']}: "+', '.join(f"{t}: {u['pp']:+.2f} pp" for t,u in v['curve'].items()))
        lines.append('\n8K to 32K flips: '+str({x:dict(y) for x,y in v['flips'].items()}))
    lines += ['',f"## C: 2026, {c['blocks']}/8 complete four-arm blocks (31,744 token cap)", '']
    for arm,v in c.get('models',{}).items():
        lines.append(f"- {arm}: {v['strict']:.2%}, n={v['n']}, mean {v['mean_tokens']:.0f}, "
                     f"truncated {v['truncated']:.2%}, curve {v['curve']}")
    for k,v in c.get('paired',{}).items():
        lines.append(f"- {k}: {v['pp']:+.2f} pp, CI {v['ci95_pp']}, wins {v['improved']}, losses {v['regressed']}")
    atomic(run/'report.json', data)
    atomic(run/'report.md', '\n'.join(lines)+'\n')
