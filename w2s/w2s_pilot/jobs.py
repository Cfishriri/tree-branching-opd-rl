import os
import random
import subprocess
import sys

from w2s.w2s_delta.common import CACHE, atomic, log, read
from w2s.w2s_delta.tokens import prompt, contract
from .common import PANELS, R02, RUN, SEED, stop
from .report import continuation, summary


def request(tok, row, rep, cap, prefix=None):
    ids = prompt(tok,row['text'],'entry' in row)[0]
    return dict(id=row['id'], rep=rep, prompt_token_ids=ids, prefix=prefix or [], cap=cap)


def evaluate(path, arm, *, names=tuple(PANELS), model=None):
    from .backend import engine
    panels = {}
    with engine(arm,20480,model=model,run=path.parent) as (generate,c):
        tok = c.tok[arm if arm in c.tok else 'S0']
        for panel in names:
            n,cap,reps = PANELS[panel]
            rows = read(CACHE/(panel+'.json'))
            if len(rows) != n or len({r['id'] for r in rows}) != n:
                raise ValueError('Panel identities')
            scores = []
            for rep in range(reps):
                for i in range(0,n,128):
                    group = rows[i:i+128]
                    reqs = [request(tok,r,rep,cap) for r in group]
                    scores.extend(generate(path/f'{panel}-{rep}-{i}',group,reqs))
            panels[panel] = summary(scores,cap)
            atomic(path/'scores.json',panels)
            log(panel=panel, arm=arm, strict=panels[panel]['strict'], legacy=panels[panel]['legacy'])


def pilot_c(path, arm, *, numbers=range(1,9), model=None):
    from .backend import engine
    table = {r['id']:r for name in ('aime26','hmmt26') for r in read(CACHE/(name+'.json'))}
    summaries = []
    blocks = read(CACHE/'pilot_c_blocks.json')
    with engine(arm,36864,model=model,run=path.parent) as (generate,c):
        for i in numbers:
            ids = blocks[i-1]
            group = [table[k] for k in ids]
            reqs = [request(c.tok['S0'],r,0,31744) for r in group]
            summaries.extend(generate(path/f'block-{i:02}',group,reqs))
            atomic(path/'scores.json',summary(summaries,31744))


def partition(old):
    if old['D'].keys() != old['CR'].keys():
        raise ValueError('Unpaired r02 dev ids')
    one, both = [], []
    for k in old['D']:
        d,cr = (old[a][k]['truncated'] for a in ('D','CR'))
        if d and cr:
            both.append(k)
        elif d != cr:
            one.append(k)
    random.Random(SEED).shuffle(both)
    return one,both


def original(c):
    from .backend import compact, score
    tok = c.tok['S0']
    legal = set(c.actions['S0'])
    dev = read(CACHE/'dev.json')
    old, prefixes = {}, {}
    for arm in ('D','CR'):
        path = R02/arm/'final'
        old[arm], prefixes[arm] = {}, {}
        if len(list(path.glob('dev-0-*.raw.json'))) != 16:
            raise ValueError('Missing dev shards')
        for i in range(0,256,16):
            outputs = read(path/f'dev-0-{i}.raw.json')['outputs']
            scored = read(path/f'dev-0-{i}.json')
            for r,y,x in zip(dev[i:i+16],outputs,scored,strict=True):
                k = r['id']
                truncated = y[-1] != tok.eos_token_id
                if (k != x['id'] or x['rep'] != 0 or len(y) != x['tokens'] or x['truncated'] != truncated
                        or (truncated and len(y) != 8192) or len(y) > 8192 or set(y)-legal
                        or tok.eos_token_id in y[:-1]):
                    raise ValueError('Inconsistent r02 prefix')
                text = tok.decode(y, skip_special_tokens=False).removesuffix(tok.eos_token)
                if text != x['text']:
                    raise ValueError('r02 tokenizer drift')
                raw = dict(output_token_ids=y, rep=0, finish_reason='length' if truncated else 'stop')
                old[arm][k] = compact(score(tok,r,raw))
                if truncated:
                    prefixes[arm][k] = y
        if len(old[arm]) != 256:
            raise ValueError('Incomplete r02 dev')
    return old,prefixes


def b_report(path, old, one, both, n):
    new = {a:dict(v) for a,v in old.items()}
    for arm in ('D','CR'):
        files = [path/f'B1-{arm}.summary.json']+[path/f'B2-{i:03}-{arm}.summary.json' for i in range(0,n,16)]
        for f in files:
            for r in read(f):
                if not old[arm][r['id']]['truncated'] or r['tokens'] <= 8192:
                    raise ValueError('Wrong continuation cohort')
                new[arm][r['id']] = r
        if any(new[arm][k]['truncated'] and new[arm][k]['tokens'] == 8192 for k in one+both[:n]):
            raise ValueError('Partial B pair')
    cohorts = {'B1':continuation(old,new,one)}
    if n:
        cohorts['B2'] = continuation(old,new,both[:n])
    if n == len(both):
        cohorts['full_dev'] = continuation(old,new,list(old['D']))
    result = dict(cohorts=cohorts, both_completed=n, both_total=len(both))
    if not n:
        atomic(path/'B1-report.json',result)
    atomic(path/'scores.json',result)


def b_stage(stage):
    from .backend import engine
    path = RUN/'pilot_B'
    arm = 'CR' if stage == 'CR' else 'D'
    with engine(arm,36864) as (generate,c):
        dev = read(CACHE/'dev.json')
        table = {r['id']:r for r in dev}
        if stage == 'D1':
            old,saved = original(c)
            prefixes = saved[arm]
            one,both = partition(old)
            atomic(path/'plan.json',dict(one=one,both=both,seed=SEED))
            atomic(path/'original.json',old)
        else:
            plan = read(path/'plan.json')
            old = read(path/'original.json')
            one,both = plan['one'],plan['both']
            prefixes = {}
            for i in range(0,256,16):
                ys = read(R02/arm/'final'/f'dev-0-{i}.raw.json')['outputs']
                prefixes.update({r['id']:y for r,y in zip(dev[i:i+16],ys,strict=True)})
        def resume(label, keys):
            rows = [table[k] for k in keys]
            reqs = [request(c.tok['S0'],r,0,32768,prefixes[r['id']]) for r in rows]
            if any(len(x['prefix']) != 8192 for x in reqs):
                raise ValueError('Unexpected B prefix')
            if rows:
                generate(path/(label+'-'+arm),rows,reqs)
            else:
                atomic(path/(label+'-'+arm+'.summary.json'),[])
        if stage != 'D2':
            resume('B1',[k for k in one if old[arm][k]['truncated']])
            if stage == 'CR':
                b_report(path,old,one,both,0)
        if stage != 'D1':
            for i in range(0,len(both),16):
                resume(f'B2-{i:03}',both[i:i+16])
                if stage == 'D2':
                    b_report(path,old,one,both,min(i+16,len(both)))


def pilot_b():
    # Exit each V1 process before changing weights. CR B1 and B2 share one engine.
    for stage in ('D1','CR','D2'):
        stop()
        subprocess.run([sys.executable,'-B','-u',sys.argv[0],'--b-stage',stage], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ['PILOT_B_GPU']),
                       pass_fds=(int(os.environ['PILOT_LEASE']),int(os.environ['PILOT_SUPERVISOR'])))


def execute(job, sha):
    path = RUN/job
    path.mkdir()
    if job == 'pilot_A':
        from .latent import pilot_a
        pilot_a(path,contract())
    elif job == 'pilot_B':
        pilot_b()
    elif job.startswith('pilot_C_'):
        pilot_c(path,job.split('_')[-1])
    else:
        evaluate(path,job[5:].replace('Wp','W+'))
    atomic(path/'complete.json',dict(sha=sha,job=job))
