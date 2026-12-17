"""The supervisor is the sole publisher; only compare complete matched panels."""
from statistics import mean

from w2s.w2s_delta.common import atomic, now, read
from w2s.w2s_delta.report import paired
from .rd_data import QUOTAS
from .report import scores


def contrast(left,right):
    result = {}
    for k in ('strict','semantic'):
        a,b = [scores(x,metric=k+'_correct') for x in (left,right)]
        diff = paired(a,b)
        result[k] = dict(**diff,n=len(a),q=(diff['improved']+diff['regressed'])/len(a))
    return result


def summary(rows):
    out = {k:mean(int(r[k]) for r in rows) for k in
           ('strict_correct','semantic_correct','low_vocab_collapse','truncated')}
    return dict(**out,n=len({r['id'] for r in rows}),attempts=len(rows),mean_tokens=mean(x['tokens'] for x in rows),
                ambiguous=sum(x['semantic_status'] in ('ambiguous_or_missing','unparsed') for x in rows),
                continued=sum(bool(x['prefix_tokens']) for x in rows),
                recovered=sum(bool(x['prefix_tokens']) and x['semantic_correct'] for x in rows))


def refresh(run,state):
    data = {p.parent.name[5:]:read(p) for p in sorted(run.glob('diag_*/scores.json'))}
    rank = data.pop('rank',{})
    lines = ['# Step-100 RL diagnostics | '+state['state'],'',
             'Exploratory. Answer cap 31,744. Strict / final-only semantic. Question bootstrap, not training variance.',
             'AIME repeats are clustered by question. Pilot uses rep 0 only. Collapse = <=32 unique IDs in last 2,048.',
             'No pilot item matches the 19,200 planned prompts. Omni >=6 matches unused pool rows; see outside_pool separately.',
             'Polaris and Qwen3 have different native RoPE settings; this is not a pure RL intervention.','']
    panels = {}
    for panel in ('aime','aime24','aime25','pilot','outside_pool','smallmath','omni'):
        rows = {}
        for k,v in data.items():
            source = 'aime' if panel.startswith('aime') else 'pilot'
            if source in v:
                rows[k] = [r for r in v[source] if source==panel or r['stratum'].split(':')[0]==panel
                           or (panel=='outside_pool' and not r.get('unused_pool_match',False))]
        if not rows:
            continue
        table = {k:summary(x) for k,x in rows.items()}
        diffs = {a+'-'+b:contrast(rows[a],rows[b]) for a,b in
                 [('Wp','W0'),('P17','Q17'),('CR100','D100'),('CR100','S0'),('D100','S0'),('CA100','D100'),('B100','D100')]
                 if a in rows and b in rows}
        panels[panel] = dict(models=table,paired=diffs)
        lines += ['## '+panel,'','|Model|N / draws|Strict|Semantic|Truncated|Collapse|Mean tokens|Recovered / extended|',
                  '|---|---|---|---|---|---|---|---|']
        for k,x in table.items():
            lines.append(f"|{k}|{x['n']} / {x['attempts']}|{x['strict_correct']:.2%}|{x['semantic_correct']:.2%}|"
                         f"{x['truncated']:.2%}|{x['low_vocab_collapse']:.2%}|{x['mean_tokens']:.0f}|"
                         f"{x['recovered']} / {x['continued']}|")
        lines.append('')
        for name,metrics in diffs.items():
            for metric,x in metrics.items():
                lo,hi = x['ci95_pp']
                lines.append(f"- {name} {metric}: {x['pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}], "
                             f"wins/losses {x['improved']}/{x['regressed']}, q={x['q']:.2%}")
        lines.append('')
    strata = {}
    if 'S0' in data:
        lines += ['## S0 calibration (small strata; exploratory only)','',
                  '|Band|N|Strict|Semantic|Truncated|Strict in 45–60%|','|---|---|---|---|---|---|']
        for tag in QUOTAS:
            x = summary([r for r in data['S0']['pilot'] if r['stratum']==tag])
            x['target'] = .45<=x['strict_correct']<=.60
            strata[tag] = x
            lines.append(f"|{tag}|{x['n']}|{x['strict_correct']:.2%}|{x['semantic_correct']:.2%}|"
                         f"{x['truncated']:.2%}|{'yes' if x['target'] else 'no'}|")
    if rank:
        lines += ['','## Early route discrimination','',f"Mixed strict outcomes: {rank['mixed']}/64. "
                  'Ties count half; margin = correct minus incorrect. Relation score = D MSE minus CR MSE.',
                  '', '|Tokens|Signal|N / pairs|Question AUROC (95% CI)|Mean margin (95% CI)|','|---|---|---|---|---|']
        for n,methods in rank['windows'].items():
            if not methods:
                lines.append(f'|{n}|No eligible pairs|0|NA|NA|')
            for key,x in methods.items():
                a,b = x['auc_ci95']
                c,d = x['margin_ci95']
                lines.append(f"|{n}|{key}|{x['n']} / {x['pairs']}|{x['auc']:.3f} [{a:.3f}, {b:.3f}]|"
                             f"{x['margin']:.4g} [{c:.4g}, {d:.4g}]|")
    atomic(run/'report.json',dict(at=now(),sha=state['sha'],state=state['state'],jobs=state['jobs'],
                                  panels=panels,S0_strata=strata,rank=rank,pair17=state['pair17']))
    atomic(run/'report.md','\n'.join(lines)+'\n')
