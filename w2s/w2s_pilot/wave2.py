"""Wave 2: one train process, one fresh V1 process and one lease per arm."""
import os
import shutil
import tempfile
import time
from pathlib import Path

from w2s.w2s_delta.common import BUDGET, CACHE, MODELS, ROOT, atomic, digest, log, now, read
from .common import PANELS, R02, R02_SHA, RUN as R03, stop
from .report import summary

NAME = 'w2s_wave2_jban_20261216_r01'
RUN = ROOT/'runs'/NAME
TMP = ROOT/'tmp'/NAME
BRIDGE = R02/'bridge_calib'
R03_SHA = '69abc24d1d80c66e35f38f0a85f6820e6e312efe'
ARMS = ('J','B','A','N')
WEAK = {'eval_2026_W0':'W0','eval_2026_Wp':'W+'}
DEPS = {'eval_'+a:'train_'+a for a in ARMS}
TITLES = {'eval_2026_W0':'w2s_w2_W0_26','eval_2026_Wp':'w2s_w2_Wp_26',
          **{'train_'+a:'w2s_w2_tr'+a for a in ARMS},**{'eval_'+a:'w2s_w2_ev'+a for a in ARMS}}
JOBS = tuple(TITLES)
QUEUE_TITLE = 'w2s_w2_queue'
FRESH = {'aime26':30,'hmmt26':33}


def calibration(arm,device):
    import torch
    stats = read(BRIDGE/'complete.json')
    if stats['sha']!=R02_SHA:
        raise ValueError('Wrong r02 bridge')
    maps = None
    if arm=='A':
        maps = torch.load(BRIDGE/'bridge.pt',map_location=device,weights_only=True)
        if len(maps)!=3 or any(w.shape!=(1536,256) or s.shape!=(2560,256) or
                any(t.requires_grad or not t.isfinite().all() for t in (w,s)) for w,s in maps):
            raise ValueError('Invalid frozen bridge')
    return {'J':0.,'A':1.,'B':1.,'N':stats['weights']['CR']}[arm],maps


def merge(path, ledger, tok):
    import torch
    from w2s.w2s_delta.engine import load
    from .backend import restore_adapter
    from .premerge import inventory
    arm = ledger['role']
    target = TMP/('merged_'+arm)
    if (arm not in ARMS or path!=RUN/('train_'+arm) or target.exists() or
            not 0<=BUDGET-ledger['tokens']<32 or ledger['marks']!=[25,50,75]):
        raise ValueError('Wrong merge target or incomplete training')
    saved = torch.load(path/'latest.pt',map_location='cpu',weights_only=True,mmap=True)
    if saved['ledger']!=ledger:
        raise ValueError('Wrong final adapter')
    log(event='cpu_merge_start',arm=arm)
    base = restore_adapter(load('S0','cpu'),saved['adapter'])
    model = base.merge_and_unload(safe_merge=True).to(torch.bfloat16).eval()
    with tempfile.TemporaryDirectory(dir=TMP,prefix=target.name+'.',suffix='.part') as temp:
        folder = Path(temp)
        model.save_pretrained(folder,safe_serialization=True,max_shard_size='4GB')
        tok.save_pretrained(folder)
        files = inventory(folder)
        if not {'config.json','tokenizer.json','tokenizer_config.json'}<=files.keys() or not any(
                k.endswith('.safetensors') for k in files):
            raise ValueError('Incomplete model publication')
        manifest = dict(ledger=ledger,base=str(MODELS['S0']),dtype='bfloat16',files=files,
                        checkpoint_sha256=digest(path/'latest.pt'))
        atomic(folder/'manifest.json',manifest)
        os.replace(folder,target)
    atomic(path/'merged_manifest.json',manifest)
    log(event='cpu_merge_published',arm=arm)


def merged(arm,sha):
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    folder = TMP/('merged_'+arm)
    m = read(RUN/('train_'+arm)/'merged_manifest.json')
    if (folder.is_symlink() or folder.resolve().parent!=TMP.resolve() or m!=read(folder/'manifest.json')
            or (m['ledger']['role'],m['ledger']['sha'],m['dtype'],m['base'])!=(arm,sha,'bfloat16',str(MODELS['S0']))
            or {f.name for f in folder.iterdir()}!=set(m['files'])|{'manifest.json'}
            or any((folder/f).is_symlink() or (folder/f).stat().st_size!=v['bytes'] for f,v in m['files'].items())):
        raise ValueError('Untrusted merged artifact')
    return folder


def finish(job,sha,**detail):
    path = RUN/job
    atomic(path/'complete.json',dict(job=job,sha=sha,**detail))
    # Keep model references live until the supervisor grants this specific handoff.
    while not (path/'exit.ok').exists():
        if os.getppid()!=int(os.environ['WAVE_PARENT']):
            raise InterruptedError('Controller exited')
        time.sleep(.1)


def collect(path,groups):
    panels = {}
    for name,(n,cap,reps) in PANELS.items():
        records = []
        for rep in range(reps):
            for i in range(0,n,128):
                f = path/f'{name}-{rep}-{i}.summary.json'
                if f.is_file():
                    block = read(f)
                    if len(block)!=min(128,n-i) or any(r['rep']!=rep for r in block):
                        raise ValueError('Invalid panel block')
                    records.extend(block)
        if records:
            panels[name] = summary(records,cap)
    rows = []
    for i,ids in enumerate(groups,1):
        f = path/f'block-{i:02}.summary.json'
        if f.is_file():
            block = read(f)
            if [r['id'] for r in block]!=ids or any(r['rep']!=0 for r in block):
                raise ValueError('Wrong 2026 block')
            rows.extend(block)
    for name in FRESH:
        part = [r for r in rows if r['id'].startswith(name+':')]
        if part:
            panels[name] = summary(part,31744)
    return panels


def evaluate(job,sha):
    from .backend import engine
    from .jobs import request
    arm = WEAK.get(job,job[-1])
    model = None if job in WEAK else merged(arm,sha)
    path = RUN/job
    with engine(arm,36864,model=model,run=RUN,ready=lambda:atomic(path/'loaded.json',dict(at=now()))) as (batch,c):
        tok = c.tok['W0' if job in WEAK else 'S0']
        if model:
            for name,(n,cap,reps) in PANELS.items():
                rows = read(CACHE/(name+'.json'))
                if len(rows)!=n or len({r['id'] for r in rows})!=n:
                    raise ValueError('Panel identity drift')
                for rep in range(reps):
                    for i in range(0,n,128):
                        group = rows[i:i+128]
                        batch(path/f'{name}-{rep}-{i}',group,[request(tok,r,rep,cap) for r in group])
        groups = read(CACHE/'pilot_c_blocks.json')
        table = {r['id']:r for name in FRESH for r in read(CACHE/(name+'.json'))}
        rows = [table[k] for ids in groups for k in ids]
        batch(path,rows,[request(tok,r,0,31744) for r in rows],list(map(len,groups)))
        panels = collect(path,groups)
        expected = {k:(n,n) for k,n in FRESH.items()}
        if model:
            expected.update({k:(n,n*r) for k,(n,_,r) in PANELS.items()})
        if {k:(v['n'],v['attempts']) for k,v in panels.items()}!=expected:
            raise ValueError('Incomplete evaluation')
        atomic(path/'scores.json',panels)
        if model:
            shutil.rmtree(merged(arm,sha))
        finish(job,sha)


def execute(job,sha):
    stop(RUN)
    path = RUN/job
    path.mkdir()
    if job.startswith('train_'):
        from w2s.w2s_delta.engine import train
        from w2s.w2s_delta.tokens import contract
        def publish(folder,ledger,tok):
            merge(folder,ledger,tok)
            finish(job,sha,ledger=ledger)
        train(path,contract(),job[-1],sha,calibration=calibration(job[-1],'cuda'),publish=publish,
              ready=lambda:atomic(path/'loaded.json',dict(at=now())))
    else:
        evaluate(job,sha)


def reference():
    r03 = read(R03/'report.json')
    if r03['sha']!=R03_SHA or r03['state']!='DONE' or r03['pilot_C']['blocks']!=8:
        raise ValueError('Wrong r03 results')
    main = r03['main']
    for name in FRESH:
        for a,panel in r03['pilot_C']['by_benchmark'][name].items():
            main[a][name] = panel
    return main


def refresh(run,state,groups,baseline):
    main = {a:dict(panels) for a,panels in baseline.items()}
    training = {}
    for job in JOBS:
        path = run/job
        if job.startswith('train_'):
            files = sorted((path/'updates').glob('*.json'))
            if files:
                training[job[-1]] = read(files[-1])
            continue
        label = job.split('_')[-1]
        main.setdefault(label,{}).update(collect(path,groups))
    data = dict(at=now(),sha=state['sha'],state=state['state'],jobs=state['jobs'],r03_sha=R03_SHA,
                main=main,training=training)
    lines = ['# W2S Wave 2 | '+state['state'],'','Strict / legacy, n questions (partial until all attempts finish).',
             '', '|Arm|Dev|MATH-500|AIME24|AIME25|HumanEval|AIME26|HMMT26|','|---|---|---|---|---|---|---|---|']
    for a in ('W0','Wp','S0','D','CR','CA',*ARMS):
        cells = []
        for name in (*PANELS,*FRESH):
            s = main[a].get(name)
            cells.append(f"{s['strict']:.2%} / {s['legacy']:.2%} ({s['n']}, {s['attempts']} attempts)" if s else '-')
        lines.append('|'+a.replace('Wp','W+')+'|'+'|'.join(cells)+'|')
    lines += ['','## Latest training updates','','|Arm|Step|Tokens|tok/s|Grad|D|Latent|','|---|---|---|---|---|---|---|']
    for a,r in training.items():
        lines.append(f"|{a}|{r['step']}|{r['tokens']}|{r['tok_s']:.1f}|{r['grad']:.5g}|{r['output']}|{r['hidden']}|")
    atomic(run/'report.json',data)
    atomic(run/'report.md','\n'.join(lines)+'\n')
