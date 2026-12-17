"""Single-writer summaries; bootstrap only fully paired panels, never individual responses."""
from w2s.w2s_delta.common import atomic, now, read
from w2s.w2s_delta.report import paired
from .direct import ARMS, CAP, EVAL_CAP, MARKS, MAX_TOKENS, PANELS, QUESTIONS, REPS, RUN, SOURCE_RUN, STEPS


def compare(models,pairs):
    return {a+'-'+b:{k:paired(models[a][k]['scores'],models[b][k]['scores'])
                     for k in PANELS if k in models[a] and k in models[b]}
            for a,b in pairs if a in models and b in models}


def refresh(run,state):
    def find(rel):
        p = run/rel
        if p.is_file():
            return p
        if run==RUN and (SOURCE_RUN/rel).is_file():
            return SOURCE_RUN/rel
        return None
    def available(rels):
        out = {}
        for arm,rel in rels.items():
            p = find(f'{rel}/scores.json')
            if p is not None:
                out[arm] = read(p)
        return out
    refs = available({a:'ref_'+a.replace('+','p') for a in ('W0','W+','S0')})
    contrasts = {'refs':compare(refs,[('W+','W0'),('W+','S0')])}
    training,marks,probes = {},{},{}
    for arm in ARMS:
        files = sorted((run/arm/'updates').glob('*.json'))
        if files:
            training[arm] = read(files[-1])
    for step in MARKS:
        probes[str(step)] = {}
        for a in ARMS:
            p = find(f'{a}/probe_{step}.json')
            if p is not None:
                probes[str(step)][a] = read(p)['summary']
        models = available({a:f'{a}/eval_{step}' for a in ARMS})
        if models:
            marks[str(step)] = models
            contrasts[str(step)] = compare({**refs,**models},[('CR','D'),('CR','S0'),('D','S0'),
                                                          ('CA','D'),('B','D'),('CR','W+')])
    data = dict(at=now(),sha=state['sha'],state=state['state'],jobs=state['jobs'],training=training,
                refs=refs,marks=marks,paired=contrasts,fixed_trajectory=probes,train_cap=CAP,eval_cap=EVAL_CAP,
                questions=QUESTIONS,repeats=REPS,steps=STEPS,token_ceiling=MAX_TOKENS)
    lines = ['# Direct-OPD budget | '+state['state'],'',
             'Primary: MATH-500 CR-D at update 300. Earlier looks exploratory. One training seed.',
             'Strict / legacy / truncation. Dev and MATH-500 only. Answer cap 31,744.',
             '','|Step|Model|Dev|MATH-500|','|---|---|---|---|']
    for tag,models in {'refs':refs,**marks}.items():
        for arm,panels in models.items():
            cells = []
            for k in PANELS:
                x = panels.get(k)
                cells.append(f"{x['strict']:.2%} / {x['legacy']:.2%} / {x['truncated']:.2%}" if x else '-')
            lines.append(f'|{tag}|{arm}|'+ '|'.join(cells)+'|')
    lines += ['','## Paired strict differences (pp, 95% question bootstrap, wins/losses)','']
    for tag,pairs in contrasts.items():
        for label,panels in pairs.items():
            for k,x in panels.items():
                lo,hi = x['ci95_pp']
                lines.append(f"- {tag} {k} {label}: {x['pp']:+.2f} [{lo:+.2f}, {hi:+.2f}], {x['improved']}/{x['regressed']}")
    lines += ['','## Latest updates','']
    for arm,x in training.items():
        lines.append(f"- {arm}: {x['step']}/{STEPS}, {x['tokens']} tokens, {x['tok_s']:.1f} tok/s, "
                     f"{x['eos_count']}/{QUESTIONS*REPS} EOS; {x['remaining_training_hours']:.2f} train hours left")
    atomic(run/'report.json',data)
    atomic(run/'report.md','\n'.join(lines)+'\n')
