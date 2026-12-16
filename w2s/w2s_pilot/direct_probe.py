"""Read-only, teacher-forced checks on fixed S0 prefixes, never used in an update."""
from statistics import mean

import torch

from w2s.w2s_delta.common import CACHE, atomic, read, stop
from w2s.w2s_delta.engine import pack
from w2s.w2s_delta.objective import backbone, distribution, states
from w2s.w2s_delta.tokens import paired
from .common import RUN as R03
from .latent import gram, measure

SOURCE = R03/'eval_S0/dev-0-0.raw.json'
SHA = '10e297ab6f70b8fc8de3075766c89f61423c2b386b50aa5ee4b01fbac23e1449'


def samples(c):
    raw = read(SOURCE)['records'][:64]
    for row,r in zip(read(CACHE/'dev.json')[:64],raw,strict=True):
        s,w = paired(c,row['text'])
        y = r['output_token_ids']
        if r['id']!=row['id'] or r['prompt_token_ids']!=s[0] or r['rep']!=0 or not 0<len(y)<=8192:
            raise ValueError('Fixed trajectory identity mismatch')
        c.translate(y)
        yield s,w,y


def logp(x,head,actions,ids):
    return torch.cat([distribution(x[i:i+64],head,actions).gather(1,ids[i:i+64,None]).flatten()
                      for i in range(0,len(ids),64)])


@torch.no_grad()
def diagnose(path,run,models,c,actions):
    w,plus,student = models
    student.eval()
    controls = c.info['think_close_eos']
    heads = [backbone(m).lm_head.weight for m in (w,plus,student,student)]
    index = {v:i for i,v in enumerate(c.actions['S0'])}
    records = []
    for batch in pack(samples(c)):
        stop(run)
        ps,pw,ys = zip(*batch)
        yw = [c.translate(y) for y in ys]
        before,after = [states(m,pw,yw,controls=controls['W0']) for m in (w,plus)]
        with student.disable_adapter():
            ref = states(student,ps,ys,controls=controls['S0'])
        active = states(student,ps,ys,controls=controls['S0'])
        for y,features in zip(ys,zip(before,after,ref,active,strict=True),strict=True):
            ids = torch.tensor([index[v] for v in y],device=actions[0].device)
            a,b,s,t = [logp(f[0],h,actions[i//2],ids) for i,(f,h) in enumerate(zip(features,heads))]
            anchors = features[-1][3]
            gw,gp,gs,gt = [gram(f[2],anchors) for f in features]
            body = [j+1 for j,v in enumerate(y) if v not in controls['S0']]
            relation = measure(gt-gs,gp-gw,anchors,body[31:-1:32]+body[-1:])
            output = {}
            for group,r in [('0-2K',slice(0,2048)),('2K-8K',slice(2048,None)),('all',slice(None))]:
                if len(y[r]):
                    dw,ds = (b[r]-a[r]).sum().item(),(t[r]-s[r]).sum().item()
                    output[group] = dict(weak=dw,student=ds,aligned=dw*ds>0,tokens=len(y[r]))
            records.append(dict(relation=relation,output=output))
    rows = read(CACHE/'dev.json')[:64]
    for r,row in zip(records,rows,strict=True):
        r['id'] = row['id']
    summary = {}
    for key in ('0-2K','2K-8K','all'):
        available = [r['output'][key] for r in records if key in r['output']]
        if not available:
            continue
        entry = dict(n=len(available),same_sign=mean(r['aligned'] for r in available))
        for part in ('all','PA','AA'):
            label = key+'/'+part
            terms = [r['relation'][label] for r in records if label in r['relation']]
            energy = sum(t['target_energy'] for t in terms)
            entry['gain_'+part] = 1-sum(t['mse'] for t in terms)/energy if energy else None
        summary[key] = entry
    atomic(path,dict(source_sha256=SHA,summary=summary,records=records))
