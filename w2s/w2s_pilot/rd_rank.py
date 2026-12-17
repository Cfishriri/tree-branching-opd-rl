"""Within-question ranking on causally truncated S0 thoughts."""
from collections import defaultdict
from statistics import mean
import re

import numpy as np

from w2s.w2s_delta.common import CACHE, MODELS, atomic, log, now, read
from . import direct, rd_eval as rd
from .common import SEED, stop

WINDOWS = (512,1024,2048)


def eligible(ids,n,tok,controls):
    if len(ids)<n or set(ids[:n]).intersection(controls):
        return False
    text = tok.decode(ids[:n],skip_special_tokens=False)
    return not re.search(r'</?think>|\\(?:boxed|fbox)|\bfinal\s+answer\b|\banswer\s*(?::|is\b)',text,re.I)


def compare(good,bad):
    diffs = [a-b for a in good for b in bad]
    return dict(auc=mean((v>0)+.5*(v==0) for v in diffs),margin=mean(diffs),pairs=len(diffs))


def aggregate(rows):
    by_id = defaultdict(list)
    for row in rows:
        by_id[row['id']].append(row)
    result = {}
    for key in ('weak','polaris','relation'):
        stats = []
        for group in by_id.values():
            good,bad = ([r[key] for r in group if key in r and r['correct']==v] for v in (True,False))
            if good and bad:
                stats.append(compare(good,bad))
        if stats:
            out = dict(n=len(stats),pairs=sum(t['pairs'] for t in stats))
            for name in ('auc','margin'):
                x = [r[name] for r in stats]
                draws = np.random.default_rng(SEED).choice(x,(10000,len(x))).mean(1)
                out[name] = mean(x)
                out[name+'_ci95'] = np.quantile(draws,[.025,.975]).tolist()
            result[key] = out
    return result


def trajectories(c):
    from w2s.w2s_delta.evaluation import seeded
    from w2s.w2s_delta.tokens import paired
    pilot = read(CACHE/'pilot128.json')[:64]
    folder = rd.RUN/'diag_S0'
    groups = defaultdict(list)
    legal = set(c.actions['S0'])
    for rep in range(4):
        for i in range(0,64,rd.BLOCK):
            dest = folder/f'pilot{rep}-{i//rd.BLOCK:02}'
            records = read(dest.with_suffix('.raw.json'))['records']
            marks = read(dest.with_suffix('.summary.json'))
            for r,x,t in zip(pilot[i:i+rd.BLOCK],records,marks,strict=True):
                s,w = paired(c,r['text'])
                ids = x['output_token_ids']
                if (r['id']!=x['id'] or t['id']!=x['id'] or t['rep']!=rep or x['rep']!=rep
                        or x['prompt_token_ids']!=s[0] or set(ids)-legal or len(ids)!=t['tokens']
                        or x['seed']!=seeded(f"{SEED}:{r['id']}:{rep}")):
                    raise ValueError('Unpaired S0 ranking artifact')
                groups[r['id']].append((rep,t['strict_correct'],s,w,ids[:max(WINDOWS)]))
    if len(groups)!=64 or any(len(g)!=4 for g in groups.values()):
        raise ValueError('Incomplete route panel')
    return groups


def infer(tasks,models,c,actions,index,n):
    import torch
    from w2s.w2s_delta.engine import pack
    from w2s.w2s_delta.objective import backbone, relational, states
    from .direct_probe import logp
    rows = []
    for batch in pack((s,w,y) for tag,s,w,y in tasks):
        stop(rd.RUN)
        strong,weak,ys = zip(*batch)
        yw = [c.translate(y) for y in ys]
        values,hidden = {},{}
        for key,model in models.items():
            teacher = key in ('W0','W+')
            family = 'W0' if teacher else 'S0'
            features = states(model,weak if teacher else strong,yw if teacher else ys,
                              hidden=key not in rd.MODELS17,controls=c.info['think_close_eos'][family])
            if key not in rd.MODELS17:
                hidden[key] = [(f[2],f[3]) for f in features]
            if teacher or key in rd.MODELS17:
                head = backbone(model).lm_head.weight
                values[key] = [logp(f[0],head,actions[family],torch.tensor([index[t] for t in y],device=head.device)).mean()
                               for f,y in zip(features,ys,strict=True)]
        for i in range(len(batch)):
            tag = tasks[len(rows)][0]
            anchors = hidden['S0'][i][1]
            if not anchors or any(v[i][1]!=anchors or len(v[i][0][0])!=anchors+n//32 for v in hidden.values()):
                raise ValueError('Unexpected prefix anchor shape')
            def error(arm):
                return torch.stack([relational([hidden[k][i][0][layer] for k in ('W0','W+','S0',arm)],anchors)
                                    for layer in range(3)]).mean().item()
            d,cr = error('D'),error('CR')
            row = dict(**tag,weak=(values['W+'][i]-values['W0'][i]).item(),relation=d-cr,mse_D=d,mse_CR=cr)
            if 'P17' in values:
                row['polaris'] = (values['P17'][i]-values['Q17'][i]).item()
            rows.append(row)
    return rows


def diagnose(path,pair17,sha):
    import torch
    from transformers import AutoModelForCausalLM
    from w2s.w2s_delta.engine import load
    from w2s.w2s_delta.tokens import contract
    from .backend import restore_adapter
    models = {'W0':load('W0')}
    atomic(path/'loaded.json',dict(at=now()))
    models.update({'W+':load('W+'),'S0':load('S0')})
    for arm in ('D','CR'):
        models[arm] = restore_adapter(load('S0'),rd.checkpoint(arm))
    if pair17:
        for k,p in rd.MODELS17.items():
            models[k] = AutoModelForCausalLM.from_pretrained(str(p),local_files_only=True,torch_dtype=torch.bfloat16,
                         use_safetensors=True,attn_implementation='sdpa').requires_grad_(False).eval().to('cuda')
    c = contract({**MODELS,**rd.MODELS17} if pair17 else MODELS)
    actions = {k:torch.tensor(c.actions[k],device='cuda') for k in ('S0','W0')}
    index = {v:i for i,v in enumerate(c.actions['S0'])}
    mixed = {k:g for k,g in trajectories(c).items() if len({r[1] for r in g})==2}
    output = dict(questions=64,mixed=len(mixed),windows={})
    for n in WINDOWS:
        tasks = []
        for k,group in mixed.items():
            group = [(dict(id=k,rep=rep,correct=ok),s,w,y[:n]) for rep,ok,s,w,y in group
                     if eligible(y,n,c.tok['S0'],c.info['think_close_eos']['S0'])]
            if len({r[0]['correct'] for r in group})==2:
                tasks.extend(group)
        with torch.inference_mode():
            records = infer(tasks,models,c,actions,index,n)
        atomic(path/f'routes-{n}.json',records)
        stats = aggregate(records)
        if not stats:
            log(level='WARNING',code='no_mixed_eligible_questions',window=n)
        output['windows'][str(n)] = stats
        atomic(path/'scores.json',output)
    direct.finish(path,sha)
