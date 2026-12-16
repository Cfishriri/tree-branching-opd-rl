"""Frozen Qwen3-8B S0: independent run, paired r03 prompts and scoring."""
from pathlib import Path
import shutil

from w2s.w2s_delta.common import CACHE, MODELS, ROOT, atomic, digest, log, now, read
from .common import PANELS, stop
from .report import summary

NAME = 'w2s_qwen3_8b_base_20261216_r01'
MODEL = Path('/public/huggingface-models/Qwen/Qwen3-8B')
RUN = ROOT/'runs'/NAME
TMP = ROOT/'tmp'/NAME
QUEUE_TITLE = 'w2s_q8_queue'
TITLES = {'q8_c_h1':'w2s_q8_c1','q8_c_h2':'w2s_q8_c2','q8_dev_human':'w2s_q8_dev',
          'q8_math500':'w2s_q8_math','q8_aime2425':'w2s_q8_aime'}
JOBS = tuple(TITLES)
HALVES = {'q8_c_h1':range(1,5),'q8_c_h2':range(5,9)}
PANEL_JOBS = {'q8_dev_human':('dev','human'),'q8_math500':('math500',),'q8_aime2425':('aime24','aime25')}
FRESH = {'aime26':30,'hmmt26':33}


def execute(job,sha):
    from .jobs import evaluate, pilot_c
    stop(RUN)
    path = RUN/job
    path.mkdir()
    if job in HALVES:
        pilot_c(path,'S0',numbers=HALVES[job],model=MODEL)
    else:
        evaluate(path,'S0',names=PANEL_JOBS[job],model=MODEL)
    atomic(path/'complete.json',dict(sha=sha,job=job))


def refresh(run,state,groups):
    main,blocks,rows = {},{},[]
    for job,names in PANEL_JOBS.items():
        file = run/job/'scores.json'
        if file.is_file():
            panels = read(file)
            for name,s in panels.items():
                if name not in names or s['n'] != PANELS[name][0] or s['attempts'] != s['n']*PANELS[name][2]:
                    raise ValueError('Panel mismatch: '+name)
                main[name] = s
    # Either half can finish first. Preserve original block numbers and weight by question.
    for job,numbers in HALVES.items():
        for i in numbers:
            file = run/job/f'block-{i:02}.summary.json'
            if not file.is_file():
                continue
            part = read(file)
            if [r['id'] for r in part] != groups[i-1] or any(r['rep'] != 0 for r in part):
                raise ValueError('Invalid 2026 block: '+str(i))
            blocks[str(i)] = summary(part,31744)
            rows.extend(part)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate 2026 question')
    for name in FRESH:
        part = [r for r in rows if r['id'].startswith(name+':')]
        if part:
            main[name] = summary(part,31744)
    if state['state'] == 'DONE' and (not PANELS.keys() <= main.keys() or
            any(main.get(k,{}).get('n') != n for k,n in FRESH.items())):
        raise ValueError('Incomplete baseline report')
    combined = summary(rows,31744) if rows else {}
    c = dict(blocks=blocks,combined=combined,cap=31744,complete=len(rows)==63)
    data = dict(at=now(),sha=state['sha'],jobs=state['jobs'],state=state['state'],model=str(MODEL),
                main=main,pilot_C=c)
    lines = ['# Qwen3-8B S0 | '+state['state'],'',
             'Strict primary; legacy comparison. Repeats averaged per question. HumanEval standard tests.',
             '', '|Panel|Questions|Attempts|Strict|Legacy|Mean tokens|Truncated|', '|---|---|---|---|---|---|---|']
    for name,label in [('dev','Dev'),('math500','MATH-500'),('aime24','AIME24'),('aime25','AIME25'),
                       ('human','HumanEval'),('aime26','AIME26'),('hmmt26','HMMT26'),('combined','2026 combined')]:
        s = combined if name == 'combined' else main.get(name)
        if s:
            lines.append(f"|{label}|{s['n']}|{s['attempts']}|{s['strict']:.2%}|{s['legacy']:.2%}|"
                         f"{s['mean_tokens']:.0f}|{s['truncated']:.2%}|")
        else:
            lines.append(f'|{label}|-|-|-|-|-|-|')
    lines += ['',f'## 2026: {len(blocks)}/8 blocks, {len(rows)}/63 questions',
              '', 'Strict replay by answer token budget:']
    curves = {**main,'combined':combined,**{f'Block {k}':v for k,v in blocks.items()}}
    for name,s in curves.items():
        if s:
            lines.append(f"- {name} (n={s['n']}): "+', '.join(f'{k}: {v:.2%}' for k,v in s['curve'].items()))
    atomic(run/'report.json',data)
    atomic(run/'report.md','\n'.join(lines)+'\n')


def dry_run(cfg,scheduler):
    from .preflight import check_sampler, cpu_only
    if RUN.exists():
        raise FileExistsError('Expected a fresh Qwen3-8B run')
    torch,attempted = cpu_only()
    import vllm.platforms
    from vllm.platforms.interface import UnspecifiedPlatform
    vllm.platforms._current_platform = UnspecifiedPlatform()
    from vllm import LLM
    from safetensors import safe_open
    from w2s.w2s_delta.evaluation import sandbox, seeded
    from w2s.w2s_delta.tokens import contract
    from .backend import inputs
    from .jobs import request
    assert vllm.__version__ == '0.11.0' and callable(LLM)
    sampler = check_sampler()
    config = read(MODEL/'config.json')
    assert (config['model_type'],config['torch_dtype'],config['vocab_size'],config['max_position_embeddings']) == (
        'qwen3','bfloat16',151936,40960)
    index = read(MODEL/'model.safetensors.index.json')['weight_map']
    keys = {}
    for shard in MODEL.glob('*.safetensors'):
        with safe_open(shard,framework='pt',device='cpu') as file:
            for key in file.keys():
                assert key not in keys and file.get_slice(key).get_dtype() == 'BF16'
                keys[key] = shard.name
    assert keys == index and len(set(keys.values())) == 5
    old = contract()
    new = contract(dict(MODELS,S0=MODEL))
    allowed = new.actions['S0']
    tok = new.tok['S0']
    assert old.actions['S0'] == allowed and len(allowed) == 151646 and max(allowed) < config['vocab_size']
    assert new.info == old.info and new.info['think_close_eos']['S0'] == [151667,151668,151645]
    assert tok.eos_token_id == config['eos_token_id'] and old.tok['S0'].chat_template == tok.chat_template
    groups = read(CACHE/'pilot_c_blocks.json')
    assert list(map(len,groups)) == [8]*7+[7]
    ids = [k for numbers in HALVES.values() for i in numbers for k in groups[i-1]]
    assert len(ids) == len(set(ids)) == 63
    datasets = dict(PANELS,**{k:(n,31744,1) for k,n in FRESH.items()})
    seeds,panels = {},{}
    manifest = read(CACHE/'manifest.json')['files']
    for name,(n,cap,reps) in datasets.items():
        file = CACHE/(name+'.json')
        if name in PANELS:
            assert cfg['cache'][file.name] == manifest[str(file)]['sha256']
        rows = read(file)
        assert len(rows) == len({r['id'] for r in rows}) == n
        longest = 0
        for row in rows:
            req = request(tok,row,0,cap)
            assert req['prompt_token_ids'] == request(old.tok['S0'],row,0,cap)['prompt_token_ids']
            longest = max(longest,len(req['prompt_token_ids']))
            if name in FRESH:
                p,params = inputs(vllm,req,tok,allowed)
                assert p['prompt_token_ids'] == req['prompt_token_ids'] and params.allowed_token_ids == allowed
                assert params.seed == seeded(f"20261216:{row['id']}:0") and params.max_tokens == cap
                assert params.stop_token_ids == [tok.eos_token_id] and params.top_k == -1
                seeds[row['id']] = params.seed
        limit = 36864 if name in FRESH else 20480
        assert longest+cap <= limit
        panels[name] = dict(n=n,reps=reps,cap=cap,max_prompt=longest,context=limit)
    assert set(ids) == seeds.keys() and scheduler['state'] == 'DONE'
    assert sandbox('assert 1+1==2')[0] and not sandbox('assert False')[0]
    if attempted or torch.cuda.is_initialized() or RUN.exists():
        raise ValueError('Not a CPU-only preflight')
    log(git_commit_sha=cfg['GIT_COMMIT_SHA'],cuda_initialized=torch.cuda.is_initialized(),run_exists=RUN.exists(),
        run_started=False,nvml_queried=False,driver_load_attempts=attempted,scheduler=scheduler,
        admission='NVML idle + UUID flock + recheck',vllm=vllm.__version__,sampler=sampler,model=str(MODEL),
        config_sha256=digest(MODEL/'config.json'),index_sha256=digest(MODEL/'model.safetensors.index.json'),
        tensors=len(keys),shards=len(set(keys.values())),dtype=config['torch_dtype'],vocab_size=config['vocab_size'],
        max_context=config['max_position_embeddings'],allowed=len(allowed),think_close_eos=new.info['think_close_eos']['S0'],
        paired_seeds=len(seeds),paired_prompts=sum(v['n'] for v in panels.values()),panels=panels,
        halves=[sum(len(groups[i-1]) for i in numbers) for numbers in HALVES.values()],sandbox='PASS',
        free_gib=round(shutil.disk_usage(ROOT).free/2**30,2),queue_title=QUEUE_TITLE)
