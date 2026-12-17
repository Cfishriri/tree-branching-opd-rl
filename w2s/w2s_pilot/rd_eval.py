"""Frozen step-100 pilot; target-blind final extraction, no training or disk merge."""
import re
from pathlib import Path
from types import SimpleNamespace

from w2s.w2s_delta.common import CACHE, MODELS, ROOT, atomic, log, now, read
from . import direct
from .common import RUN as R03, SEED, stop
from .rd_data import POLARIS

NAME = 'w2s_rl_diag_20261217_r01'
RUN,TMP = ROOT/'runs'/NAME, ROOT/'tmp'/NAME
QUEUE_TITLE = 'w2s_rd_queue'
JOBS = tuple('diag_'+k for k in ('W0','Wp','S0','D100','CR100','CA100','B100','Q17','P17','rank'))
TITLES = {j:'w2s_rd_'+j[5:] for j in JOBS}
DEPS = {'diag_rank':'diag_S0'}
MODELS17 = {'Q17':Path('/public/huggingface-models/Qwen/Qwen3-1.7B'),'P17':POLARIS}
TEACHERS = {'W0':'W0','Wp':'W+'}
DIRECT_SHA = '0b4bc73b0879087ecb0994a56ecc965114af0af8'
CAP = direct.EVAL_CAP
BLOCK = 16


def profile(pair):
    jobs = tuple(j for j in JOBS if pair or j[5:] not in MODELS17)
    return SimpleNamespace(JOBS=jobs,TITLES=TITLES,DEPS=DEPS,TMP=TMP,RUN=RUN)


def collapse(ids):
    return len(ids)>=2048 and len(set(ids[-2048:]))<=32


def normalize(value):
    value = value.strip().strip('* ').removesuffix('.').replace('\u2212','-').strip('$ ')
    for a,b in ((r'\[',r'\]'),(r'\(',r'\)')):
        if value.startswith(a) and value.endswith(b):
            value = value[2:-2].strip()
    if re.fullmatch(r'[+-]?[0-9]{1,3}(?:,[0-9]{3})+',value):
        value = value.replace(',','')
    return value


def extract(text):
    if '</think>' not in text:
        return None
    final = text.rsplit('</think>',1)[1].strip()
    if not final or '<think>' in final:
        return None
    candidates = set()
    for match in re.finditer(r'\\boxed\s*\{',final):
        depth = 1
        for i in range(match.end(),len(final)):
            if final[i-1]!='\\':
                depth += int(final[i]=='{')-int(final[i]=='}')
            if not depth:
                candidates.add(normalize(final[match.end():i]))
                break
        if depth:
            return None
    for m in re.finditer(r'(?im)\b(?:final\s+)?answer\s*\**\s*(?::|is\b)\s*\**\s*([^\n]+)',final):
        v = normalize(m[1])
        if '\\boxed' not in v:
            candidates.add(v)
        elif re.search(r'\d|\bor\b',v.split('\\boxed',1)[0],re.I) or re.search(r'\bor\b',v,re.I):
            return None
    last = normalize(final.splitlines()[-1])
    if re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+|[0-9]+/[0-9]+|\\[dt]?frac\{.+\}\{.+\})',last) or not candidates:
        candidates.add(last)
    if len(candidates)!=1:
        return None
    v, = candidates
    if not v or len(v)>256 or re.search(r'[,;=]|\b(?:or|and)\b',v,re.I):
        return None
    if not re.fullmatch(r'[0-9+\-*/.(){}^ \t]+',re.sub(r'\\(?:[dt]?frac|sqrt|cdot|times|left|right)\b','',v)):
        return None
    return v


def semantic(text,truncated,gold):
    if truncated:
        return False,'truncated'
    pred = extract(text)
    if pred is None:
        return False,'ambiguous_or_missing'
    if re.fullmatch(r'[+-]?[0-9]+',pred) and re.fullmatch(r'[+-]?[0-9]+',gold):
        return int(pred)==int(gold),'integer'
    from math_verify import parse, verify
    def expr(s):
        return parse(r'\boxed{'+s+'}',fallback_mode='no_fallback',parsing_timeout=4)
    p,g = expr(pred),expr(gold)
    return (bool(p and g and verify(g,p,timeout_seconds=4)), 'expression' if p and g else 'unparsed')


def grade(tok,row,raw):
    from .backend import score
    result = score(tok,row,raw)
    valid,status = semantic(result['text'],result['truncated'],row['gold'][0])
    result.update(semantic_correct=valid,semantic_status=status,low_vocab_collapse=collapse(raw['output_token_ids']),
                  unused_pool_match=row.get('unused_pool_match',False),
                  seed=raw['seed'],prefix_tokens=raw['prefix_tokens'],stratum=row.get('stratum',row['id'].split(':')[0]))
    return result


def checkpoint(arm):
    import torch
    obj = torch.load(direct.RUN/arm/'ckpt_100.pt',map_location='cpu',mmap=True,weights_only=True)
    x = obj['ledger']
    if (x['role'],x['step'],x['sha'],x['marks'])!=(arm,100,DIRECT_SHA,[40,100]):
        raise ValueError('Wrong Direct checkpoint')
    return obj['adapter']


def resume(raw):
    if raw['finish_reason']!='length' or len(raw['output_token_ids'])!=15360:
        raise ValueError('Invalid AIME prefix')
    return dict(id=raw['id'],rep=raw['rep'],prompt_token_ids=raw['prompt_token_ids'],
                prefix=raw['output_token_ids'],cap=CAP)


def original(label,tok,legal):
    from w2s.w2s_delta.evaluation import seeded
    from w2s.w2s_delta.tokens import prompt
    from .wave2 import R03_SHA
    if read(R03/'release.json')['GIT_COMMIT_SHA']!=R03_SHA:
        raise ValueError('Wrong AIME source')
    fixed,pending = [],[]
    for panel in ('aime24','aime25'):
        rows = read(CACHE/(panel+'.json'))
        for rep in range(2):
            data = read(R03/('eval_'+label)/f'{panel}-{rep}-0.raw.json')['records']
            for r,x in zip(rows,data,strict=True):
                y = x['output_token_ids']
                if (not y or len(y)>15360 or set(y)-legal or x['prefix_tokens'] or x['cap']!=15360
                        or x['rep']!=rep or x['id']!=r['id'] or x['prompt_token_ids']!=prompt(tok,r['text'])[0]
                        or x['seed']!=seeded(f"{SEED}:{r['id']}:{rep}") or tok.eos_token_id in y[:-1]):
                    raise ValueError('AIME identity or action drift')
                if x['finish_reason']=='stop' and y[-1]==tok.eos_token_id:
                    fixed.append((r,x))
                elif y[-1]!=tok.eos_token_id:
                    pending.append((r,resume(x)))
                else:
                    raise ValueError('Invalid original EOS')
    if len(fixed)+len(pending)!=120 or len(pending)!={'W0':63,'Wp':37}[label]:
        raise ValueError('AIME source changed')
    return fixed,pending


def publish(path,pairs,tok):
    from .backend import compact
    atomic(path.with_suffix('.raw.json'),dict(records=[x for r,x in pairs]))
    rows = [grade(tok,r,x) for r,x in pairs]
    atomic(path.with_suffix('.json'),rows)
    small = list(map(compact,rows))
    atomic(path.with_suffix('.summary.json'),small)
    log(block=path.name,n=len(rows),strict=sum(r['strict_correct'] for r in rows),
        semantic=sum(r['semantic_correct'] for r in rows),truncated=sum(r['truncated'] for r in rows))
    return small


def generate(llm,path,pairs,tok,allowed):
    import vllm
    from .backend import completed_blocks, inputs, unpack
    from w2s.w2s_delta.evaluation import seeded
    stop(RUN)
    legal = set(allowed)
    prompts,params = zip(*(inputs(vllm,req,tok,allowed) for _,req in pairs))
    for (row,req),p,sp in zip(pairs,prompts,params,strict=True):
        if len(p['prompt_token_ids'])+sp.max_tokens>direct.CONTEXT:
            raise ValueError('Context overflow')
        if req['prefix']:
            sp.seed = seeded(f"rd:continue:{req['id']}:{req['rep']}")
        elif not req['rep'] and row['seed']!=sp.seed:
            raise ValueError('Frozen question seed mismatch')
    sizes = [min(BLOCK,len(pairs)-i) for i in range(0,len(pairs),BLOCK)]
    results = []
    for idx,block in completed_blocks(llm.llm_engine,prompts,params,sizes,RUN):
        offset = idx*BLOCK
        ready = []
        for i,res in enumerate(block,offset):
            row,req = pairs[i]
            raw = unpack(req,res,tok,legal)
            if req['prefix']:
                raw['continuation_seed'] = params[i].seed
            ready.append((row,raw))
        results.extend(publish(path.parent/f'{path.name}-{idx:02}',ready,tok))
    return results


def execute(job,cfg):
    path = RUN/job
    path.mkdir()
    stop(RUN)
    if job=='diag_rank':
        from .rd_rank import diagnose
        diagnose(path,cfg['pair17'],cfg['GIT_COMMIT_SHA'])
        return
    import torch
    import vllm
    from w2s.w2s_delta.tokens import contract
    from .jobs import request
    from .backend import restore_adapter
    from w2s.w2s_delta.engine import load
    label = job[5:]
    key = TEACHERS.get(label,label if label in MODELS17 else 'S0')
    model = {**MODELS,**MODELS17}[key]
    hot = label.endswith('100')
    settings = dict(direct.V1_SETTINGS,max_num_seqs=128,gpu_memory_utilization=.75 if hot else .88)
    llm = vllm.LLM(model=str(model),**settings)
    atomic(path/'loaded.json',dict(at=now()))
    if hot:
        if llm.llm_engine.vllm_config.cache_config.enable_prefix_caching:
            raise ValueError('Unsafe KV caching at hot load')
        student = restore_adapter(load('S0'),checkpoint(label[:-3]))
        count = direct.sync_policy(llm,student)
        log(event='hot_load',arm=label,projections=count,packed=4*student.config.num_hidden_layers)
        del student
        torch.cuda.empty_cache()
    c = contract({**MODELS,**MODELS17} if key in MODELS17 else MODELS)
    tok,allowed = c.tok[key],c.actions[key]
    output = {}
    if label in TEACHERS:
        fixed,pending = original(label,tok,set(allowed))
        complete = publish(path/'fixed',fixed,tok)
        output['aime'] = complete+generate(llm,path/'continued',pending,tok,allowed)
        atomic(path/'scores.json',output)
    pilot = read(CACHE/'pilot128.json')
    def evaluate(group,rep):
        reqs = [(r,request(tok,r,rep,CAP)) for r in group]
        return generate(llm,path/f'pilot{rep}',reqs,tok,allowed)
    output['pilot'] = evaluate(pilot,0)
    atomic(path/'scores.json',output)
    if label=='S0':
        for rep in (1,2,3):
            output[f'rep{rep}'] = evaluate(pilot[:64],rep)
            atomic(path/'scores.json',output)
    # Keep the live engine on its lease until the supervisor grants this single handoff.
    direct.finish(path,cfg['GIT_COMMIT_SHA'])
