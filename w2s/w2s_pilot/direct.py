"""Short on-policy prefixes, long held-out answers. One resident V1 engine per lease."""
import gc
import os
import random
import time

from w2s.w2s_delta.common import CACHE, MODELS, ROOT, atomic, log, now, read, stop
from w2s.w2s_delta.tokens import paired
from .common import SEED
from .wave2 import BRIDGE, calibration

NAME = 'w2s_direct_budget_20261217_r02'
SOURCE_RUN = ROOT/'runs/w2s_direct_budget_20261216_r01'
SOURCE_SHA = '0b4bc73b0879087ecb0994a56ecc965114af0af8'
RUN = ROOT/'runs'/NAME
TMP = ROOT/'tmp'/NAME
ARMS = ('D','CR','CA','B')
WEAK = {'ref_Wp':'W+','ref_W0':'W0'}
JOBS = ('D','CR','CA','B')
DEPS = {}
TITLES = {k:'w2s_db_'+k for k in JOBS}
QUEUE_TITLE = 'w2s_db_queue'
QUESTIONS,REPS,CAP,STEPS = 64,4,2048,300
MAX_TOKENS = QUESTIONS*REPS*CAP*STEPS
MARKS = (40,100,200,300)
PANELS = {'dev':256,'math500':500}
EVAL_CAP,CONTEXT = 31744,36864
V1_SETTINGS = dict(dtype='bfloat16',tensor_parallel_size=1,generation_config='vllm',seed=SEED,
                   max_model_len=CONTEXT,max_num_seqs=64,enable_prefix_caching=False,
                   gpu_memory_utilization=.47,disable_log_stats=True,trust_remote_code=False)


def training_data():
    rows = read(CACHE/'train.json')
    if any(set(r)!={'id','text'} for r in rows) or len(rows)<QUESTIONS*STEPS:
        raise ValueError('Training information leak or insufficient pool')
    random.Random(0).shuffle(rows)
    return rows[:QUESTIONS*STEPS]


def rollout(rows,step,c,generate):
    from w2s.w2s_delta.evaluation import seeded
    group = rows[QUESTIONS*step:QUESTIONS*(step+1)]
    if (any(set(r)!={'id','text'} for r in group) or len({r['id'] for r in group})!=QUESTIONS
            or len({r['text'] for r in group})!=QUESTIONS):
        raise ValueError('Invalid training batch')
    pairs = [p for r in group for p in [paired(c,r['text'])]*REPS]
    seeds = [seeded(f'direct:0:{step}:{r["id"]}:{rep}') for r in group for rep in range(REPS)]
    ys = generate([p[0][0] for p in pairs],seeds)
    return group,[(s,w,y) for (s,w),y in zip(pairs,ys,strict=True)]


def sampling(api,tok,allowed,seed):
    return api.SamplingParams(temperature=1.,top_p=1.,top_k=-1,seed=seed,max_tokens=CAP,
                              detokenize=False,stop_token_ids=[tok.eos_token_id],allowed_token_ids=allowed)


def sampler(llm,c):
    import vllm
    from .backend import completed_blocks, unpack
    tok,allowed = c.tok['S0'],c.actions['S0']
    legal = set(allowed)
    def generate(ids,seeds):
        prompts = [vllm.TokensPrompt(prompt_token_ids=x) for x in ids]
        params = [sampling(vllm,tok,allowed,s) for s in seeds]
        blocks = list(completed_blocks(llm.llm_engine,prompts,params,[len(ids)],RUN))
        results = blocks[0][1]
        return [unpack(dict(id=i,rep=0,cap=CAP,prompt_token_ids=x,prefix=[]),o,tok,legal)['output_token_ids']
                for i,(x,o) in enumerate(zip(ids,results,strict=True))]
    return generate


def packed(name):
    parent,projection,_ = name.rsplit('.',2)
    if projection in ('q_proj','k_proj','v_proj'):
        projection = 'qkv_proj'
    elif projection in ('gate_proj','up_proj'):
        projection = 'gate_up_proj'
    return f'{parent}.{projection}.weight'


def sync_policy(llm,student):
    import torch
    if llm.llm_engine.has_unfinished_requests():
        raise ValueError('Cannot change a policy with live requests')
    model = student.get_base_model()
    layers = len(model.model.layers)
    projections = {k+'.weight':m for k,m in model.named_modules() if hasattr(m,'lora_A')}
    expected = {packed(name) for name in projections}
    if len(projections)!=7*layers or len(expected)!=4*layers:
        raise ValueError('Incomplete Qwen3 LoRA projection coverage')

    @torch.inference_mode()
    def replace(target):
        def tensors():
            for name,m in projections.items():
                # Never accumulate into the last merged policy. V1 packs Q/K/V and gate/up.
                base = m.get_base_layer().weight
                yield name,(base+m.get_delta_weight('default')).to(base.dtype)
        if target.load_weights(tensors())!=expected:
            raise ValueError('V1 failed to replace all policy weights')
        return len(projections)
    count, = llm.apply_model(replace)
    return count


def has_scores(rel):
    for root in (RUN,SOURCE_RUN):
        p = root/rel/'scores.json'
        if p.is_file() and set(read(p))==set(PANELS):
            return True
    return False


def restore_arm(path,student,opt,sha,arm):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from w2s.w2s_delta import engine
    if (path/'latest.pt').is_file():
        return engine.restore(path,student,opt,sha,arm)
    src = SOURCE_RUN/arm/'latest.pt'
    if src.is_file():
        saved = torch.load(src,map_location='cpu',weights_only=True)
        state = dict(saved['ledger'])
        if (state['sha'],state['role'])!=(SOURCE_SHA,arm):
            raise ValueError('Source checkpoint identity mismatch')
        if set(saved['adapter'])!=set(get_peft_model_state_dict(student)):
            raise ValueError('Source adapter mismatch')
        set_peft_model_state_dict(student,saved['adapter'])
        opt.load_state_dict(saved['opt'])
        state['resumed_from'] = SOURCE_SHA
        state['sha'] = sha
        engine.save(path,student,opt,state)
        return state
    return engine.restore(path,student,opt,sha,arm)


def train_to(path,arm,sha,mark,rows,c,llm):
    import torch
    from peft import get_peft_model_state_dict
    from w2s.w2s_delta import engine
    from .direct_probe import diagnose
    weight,maps = (0.,None)
    if arm in ('CR','CA'):
        weight = read(BRIDGE/'complete.json')['weights'][arm]
        if arm=='CA':
            _,maps = calibration('A','cuda')
    student = engine.adapter(engine.load('S0'))
    models = (engine.load('W0'),engine.load('W+'),student)
    device = next(student.parameters()).device
    actions = tuple(torch.tensor(c.actions[k],device=device) for k in ('W0','S0'))
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=1e-5,
                            betas=(.9,.95),weight_decay=.01)
    ledger = restore_arm(path,student,opt,sha,arm)
    if not 0<=ledger['step']<=mark or ledger['marks']!=[i for i in MARKS if i<=ledger['step']]:
        raise ValueError('Inconsistent update checkpoint')
    generate = sampler(llm,c)
    sync_policy(llm,student)
    log(event='policy_ready',arm=arm,step=ledger['step'],target=mark)
    try:
        while ledger['step']<mark:
            stop(RUN)
            start = time.monotonic()
            step = ledger['step']+1
            group,samples = rollout(rows,step-1,c,generate)
            lengths = [len(y) for _,_,y in samples]
            generated = sum(lengths)
            sampled = time.monotonic()
            log(event='rollout',step=step,arm=arm,tokens=generated,seconds=sampled-start)
            metrics = engine.update(models,c,samples,actions,arm,maps,weight,ledger,opt,RUN,total_steps=STEPS)
            ledger['step'] = step
            ledger['tokens'] += generated
            if step==mark:
                ledger['marks'].append(step)
            sync_policy(llm,student)
            if device.type=='cuda':
                torch.cuda.synchronize()
            elapsed = time.monotonic()-start
            ledger['seconds'] += elapsed
            if step==1 or step%4==0 or step==mark:
                engine.save(path,student,opt,ledger)
            if step==mark:
                atomic(path/f'ckpt_{step}.pt',dict(adapter=get_peft_model_state_dict(student),ledger=ledger))
            metrics.update(ledger,ids=[r['id'] for r in group],generation_lengths=lengths,
                           eos_count=sum(y[-1]==c.tok['S0'].eos_token_id for _,_,y in samples),
                           closed_count=sum(c.info['think_close_eos']['S0'][1] in y for _,_,y in samples),
                           tok_s=ledger['tokens']/ledger['seconds'],step_s=elapsed,rollout_s=sampled-start,
                           max_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,
                           free_bytes=torch.cuda.mem_get_info()[0] if device.type=='cuda' else 0,
                           remaining_training_hours=(STEPS-step)*ledger['seconds']/step/3600)
            atomic(path/'updates'/f'{step:03}.json',metrics)
            log(**{k:v for k,v in metrics.items() if k not in ('ids','generation_lengths')})
    except InterruptedError:
        engine.save(path,student,opt,ledger)
        raise
    diagnose(path/f'probe_{mark}.json',RUN,models,c,actions)
    return ledger


def evaluate(path,model,batch,c):
    from .jobs import request
    from .report import summary
    tok = c.tok['S0' if model not in ('W0','W+') else 'W0']
    panels = {}
    for name,n in PANELS.items():
        rows = read(CACHE/(name+'.json'))
        records = []
        for i in range(0,n,64):
            stop(RUN)
            group = rows[i:i+64]
            dest = path/f'{name}-{i}'
            if dest.with_suffix('.summary.json').is_file():
                block = read(dest.with_suffix('.summary.json'))
            else:
                block = batch(dest,group,[request(tok,r,0,EVAL_CAP) for r in group])
            if [r['id'] for r in block]!=[r['id'] for r in group] or any(r['rep'] for r in block):
                raise ValueError('Unpaired evaluation records')
            records.extend(block)
        panels[name] = summary(records,EVAL_CAP)
        if panels[name]['n']!=n or len(rows)!=n:
            raise ValueError('Incomplete benchmark')
        atomic(path/'scores.json',panels)
        log(event='evaluation',model=model,panel=name,step=path.name,strict=panels[name]['strict'],
            legacy=panels[name]['legacy'],truncated=panels[name]['truncated'])


def finish(path,sha):
    atomic(path/'complete.json',dict(job=path.name,sha=sha))
    while not (path/'exit.ok').exists():
        if os.getppid()!=int(os.environ['WAVE_PARENT']):
            raise InterruptedError('Supervisor exited')
        time.sleep(.1)


def execute(job,sha):
    import torch
    import vllm
    from .backend import engine
    stop(RUN)
    path = RUN/job
    path.mkdir(exist_ok=True)
    key = WEAK.get(job,'S0')
    llm = None
    if job in ARMS:
        llm = vllm.LLM(model=str(MODELS[key]),**V1_SETTINGS)
        if llm.llm_engine.vllm_config.cache_config.enable_prefix_caching:
            raise ValueError('Stale policy KV risk')
    with engine(key,CONTEXT,run=RUN,resident=llm,ready=lambda:atomic(path/'loaded.json',dict(at=now()))) as (batch,c):
        if job in WEAK:
            evaluate(path,key,batch,c)
        else:
            if job=='CA' and not has_scores('ref_S0'):
                evaluate(RUN/'ref_S0','S0',batch,c)
            rows = training_data()
            for mark in MARKS:
                if has_scores(f'{job}/eval_{mark}'):
                    continue
                stop(RUN)
                train_to(path,job,sha,mark,rows,c,llm)
                gc.collect()
                torch.cuda.empty_cache()
                log(event='training_state_released',arm=job,step=mark,free_bytes=torch.cuda.mem_get_info()[0])
                evaluate(path/f'eval_{mark}',job,batch,c)
        finish(path,sha)
