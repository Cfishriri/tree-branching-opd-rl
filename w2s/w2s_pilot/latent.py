"""Teacher-forced diagnostics; the frozen bridge is used only for the vector diagnostic."""
from collections import defaultdict
from statistics import mean
import math

import numpy as np
import torch

from w2s.w2s_delta.common import CACHE, atomic, log, read
from w2s.w2s_delta.engine import load, pack
from w2s.w2s_delta.objective import states, unit, vector
from w2s.w2s_delta.tokens import paired
from .backend import restore_adapter, weights
from .common import R02, RUN, SEED, stop

STUDENTS = ('D','CR','CA')


def gram(layers, anchors):
    return torch.stack([z[anchors:] @ z.T for z in map(unit,layers)])


def measure(delta, target, anchors, steps):
    # As in relational(): weight anchors equally, not long rows more heavily.
    if delta.shape != target.shape or delta.shape[1:] != (len(steps),len(steps)+anchors):
        raise ValueError('Incompatible relation tensors')
    x, y = delta.double(), target.double()
    columns = torch.arange(x.shape[-1],device=x.device)
    visible = columns[None,:] < (anchors+torch.arange(len(steps),device=x.device))[:,None]
    early = torch.tensor(steps,device=x.device) <= 2048
    out = {}
    for part,mask in (('all',visible),('PA',visible & (columns < anchors)),('AA',visible & (columns >= anchors))):
        count = mask.sum(-1)
        moments = torch.stack([((v*mask).sum(-1)/count.clamp_min(1)).mean(0)
                               for v in ((x-y).square(),y.square(),x.square(),x*y)])
        for region,segment in (('all',torch.ones_like(early)),('0-2K',early),('2K-8K',~early)):
            selected = (count > 0) & segment
            if not selected.any():
                continue
            mse, energy, student, dot = moments[:,selected].mean(1).tolist()
            norm = math.sqrt(energy*student)
            out[region+'/'+part] = dict(mse=mse, target_energy=energy, student_energy=student,
                                        dot=dot, cosine=dot/norm if norm else None,
                                        gain=1-mse/energy if energy else None,
                                        pairs=int(count[selected].sum())*x.shape[0])
    return out


def paired_ci(deltas):
    rng = np.random.default_rng(SEED)
    diffs = np.array(deltas)
    draws = rng.choice(diffs,(10000,len(diffs))).mean(1)
    return dict(delta=float(diffs.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())


def summarize(records):
    groups = defaultdict(list)
    for data in records:
        for k in data['D']:
            groups[k].append({a:data[a][k] for a in STUDENTS})
    metrics = {}
    for k,rows in groups.items():
        stats = dict(n=len(rows))
        for a in STUDENTS:
            mse,energy,student,dot = [mean(x[a][v] for x in rows) for v in
                                      ('mse','target_energy','student_energy','dot')]
            norm = math.sqrt(energy*student)
            stats[a] = dict(mse=mse, target_energy=energy, cosine=dot/norm if norm else None,
                            gain=1-mse/energy if energy else None, pairs=sum(r[a]['pairs'] for r in rows))
        stats['CR-D_mse'] = paired_ci([x['CR']['mse']-x['D']['mse'] for x in rows])
        metrics[k] = stats
    return metrics


def diagnostics(items):
    # Pair adjacent trajectories after length sorting, never a question with itself.
    ordered = sorted(items,key=lambda k:(items[k]['anchors'], len(items[k]['steps']),k))
    records = []
    for i,k in enumerate(ordered):
        r = items[k]
        other_id = ordered[i ^ 1]
        other = items[other_id]
        anchors = r['anchors']
        shared = min(anchors,other['anchors'])
        n = min(len(r['steps']),len(other['steps']))
        def crop(x, count):
            return torch.cat((x[:,:n,:shared],x[:,:n,count:count+n]),dim=-1)
        row = dict(id=k, mismatched_id=other_id, vector_mse=r['vector_mse'])
        for a in STUDENTS:
            row[a] = {'true/'+j:v for j,v in measure(r[a],r['target'],anchors,r['steps']).items()}
            for label,t in (('common',r),('permuted',other)):
                result = measure(crop(r[a],anchors),crop(t['target'],t['anchors']),shared,r['steps'][:n])
                row[a].update({label+'/'+j:v for j,v in result.items()})
        records.append(row)
    return records


def extract(models, maps, c, batch):
    ps, pw, ys = zip(*batch)
    controls = c.info['think_close_eos']
    data = {}
    for key,model in models.items():
        weak = key in ('W0','W+')
        data[key] = states(model, pw if weak else ps, [c.translate(y) for y in ys] if weak else ys,
                           controls=controls['W0' if weak else 'S0'])
    for i,y in enumerate(ys):
        anchors = data['S0'][i][3]
        body = [j+1 for j,t in enumerate(y) if t not in controls['S0']]
        steps = body[31:-1:32]+body[-1:]
        g = {k:gram(d[i][2],anchors) for k,d in data.items()}
        vector_mse = {}
        for a in STUDENTS:
            xs = zip(*(data[k][i][1] for k in ('W0','W+','S0',a)))
            vector_mse[a] = torch.stack([vector(x,p) for x,p in zip(xs,maps,strict=True)]).mean().item()
        result = dict(steps=steps, anchors=anchors, vector_mse=vector_mse, target=(g['W+']-g['W0']).cpu())
        result.update({k:(g[k]-g['S0']).cpu() for k in STUDENTS})
        yield result


@torch.inference_mode()
def pilot_a(path,c):
    raw = read(RUN/'eval_S0/dev-0-0.raw.json')['records']
    rows = read(CACHE/'dev.json')[:128]
    samples = []
    for row,r in zip(rows,raw,strict=True):
        s,w = paired(c,row['text'])
        if r['id'] != row['id'] or r['prompt_token_ids'] != s[0] or r['rep'] != 0:
            raise ValueError('Wrong S0 trajectory')
        samples.append((s,w,r['output_token_ids']))
    maps = torch.load(R02/'bridge_calib/bridge.pt',map_location='cuda:0',weights_only=True)
    models = {k:load(k) for k in ('W0','W+','S0')}
    for a in STUDENTS:
        models[a] = restore_adapter(load('S0','cpu'),weights(a)).to('cuda:0')
    items = {}
    for batch in pack(samples,limit=16384):
        stop()
        for result in extract(models,maps,c,batch):
            items[rows[len(items)]['id']] = result
        log(trajectories=len(items),peak_bytes=torch.cuda.max_memory_allocated())
    records = diagnostics(items)
    atomic(path/'questions.json',records)
    summary = dict(n=len(records), metrics=summarize(records),
                   vector_mse={a:mean(r['vector_mse'][a] for r in records) for a in STUDENTS},
                   mismatch='length-adjacent swap, common support, no self-match', seed=SEED)
    atomic(path/'scores.json',summary)
