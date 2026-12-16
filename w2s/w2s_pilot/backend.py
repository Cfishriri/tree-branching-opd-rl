"""One offline vLLM V1 engine per process. No HF generation in any pilot."""
from contextlib import contextmanager
import re
import time

import torch

from w2s.w2s_delta.common import MODELS, atomic, log
from w2s.w2s_delta.evaluation import grade, seeded
from .common import ARMS, MERGED, R02, R02_SHA, RUN, SEED, stop


def weights(arm):
    data = torch.load(R02/arm/'latest.pt', map_location='cpu', mmap=True, weights_only=True)
    ledger = data['ledger']
    if (ledger['role'], ledger['step'], ledger['sha']) != (arm, 98, R02_SHA):
        raise ValueError('Wrong adapter identity: '+arm)
    return data['adapter']


def restore_adapter(base, state):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from w2s.w2s_delta.engine import adapter
    model = adapter(base)
    model.gradient_checkpointing_disable()
    expected = get_peft_model_state_dict(model)
    if expected.keys() != state.keys() or any(state[k].shape != v.shape for k,v in expected.items()):
        raise ValueError('LoRA contract mismatch')
    result = set_peft_model_state_dict(model, state)
    if result.unexpected_keys or any('lora_' in k for k in result.missing_keys):
        raise ValueError('Incomplete adapter')
    return model.requires_grad_(False).eval()


def model_path(arm):
    if arm in MODELS:
        return MODELS[arm]
    folder = MERGED/arm
    if arm not in ARMS or not any(folder.glob('*.safetensors')):
        raise ValueError('Missing premerged model: '+arm)
    return folder


def inputs(api, req, tok, allowed):
    ids = req['prompt_token_ids']+req['prefix']
    seed = seeded(f"{SEED}:{req['id']}:{req['rep']}")
    params = api.SamplingParams(temperature=.6, top_p=.95, top_k=-1, seed=seed,
                                max_tokens=req['cap']-len(req['prefix']), detokenize=False,
                                stop_token_ids=[tok.eos_token_id], allowed_token_ids=allowed)
    return api.TokensPrompt(prompt_token_ids=ids), params


def unpack(req, result, tok, allowed):
    if list(result.prompt_token_ids) != req['prompt_token_ids']+req['prefix'] or len(result.outputs) != 1:
        raise ValueError('Prompt token drift or request order mismatch')
    out = result.outputs[0]
    tokens = req['prefix']+list(out.token_ids)
    eos = tok.eos_token_id
    if not out.token_ids or len(tokens) > req['cap'] or set(tokens)-allowed or eos in tokens[:-1]:
        raise ValueError('Illegal output token or invalid generation length')
    if out.finish_reason not in ('length','stop') or (out.finish_reason == 'stop' and tokens[-1] != eos):
        raise ValueError('Unexpected termination')
    if out.finish_reason == 'length' and len(tokens) != req['cap']:
        raise ValueError('Premature context exhaustion')
    return dict(id=req['id'], rep=req['rep'], prompt_token_ids=req['prompt_token_ids'],
                prefix_tokens=len(req['prefix']), output_token_ids=tokens, finish_reason=out.finish_reason,
                seed=seeded(f"{SEED}:{req['id']}:{req['rep']}"), cap=req['cap'])


def has_box(text):
    for match in re.finditer(r'\\boxed\s*\{', text):
        depth = 1
        for i in range(match.end(),len(text)):
            if text[i-1] != '\\':
                depth += int(text[i] == '{')-int(text[i] == '}')
            if not depth:
                if text[match.end():i].strip():
                    return True
                break
    return False


def score(tok, row, raw):
    ids = raw['output_token_ids']
    end = ids[-1] == tok.eos_token_id
    text = tok.decode(ids[:-1] if end else ids, skip_special_tokens=False)
    closed = '</think>' in text
    truncated = not (end and raw['finish_reason'] == 'stop')
    legacy, status = grade(text, row)
    final = text.rsplit('</think>', 1)[-1]
    valid = 'entry' in row or has_box(final)
    strict = bool(closed and not truncated and valid and legacy)
    return dict(id=row['id'], rep=raw['rep'], strict_correct=strict, legacy_correct=bool(legacy),
                has_end_think=closed, truncated=truncated, finish_reason=raw['finish_reason'],
                tokens=len(ids), status=status, text=text)


def compact(row):
    return {k:v for k,v in row.items() if k != 'text'}


def completed_blocks(core, prompts, params, sizes, run):
    # vLLM 0.11 V1, matching LLM.generate FINAL_ONLY. Run all 63 concurrently, publish by original block.
    from vllm.sampling_params import RequestOutputKind
    if sum(sizes)!=len(prompts):
        raise ValueError('Incomplete block plan')
    keys = {}
    results = [[None]*n for n in sizes]
    for i,n in enumerate(sizes):
        for j in range(n):
            k = len(keys)
            key = f'fresh-{k}'
            keys[key] = i,j
            params[k].output_kind = RequestOutputKind.FINAL_ONLY
            core.add_request(key,prompts[k],params[k])
    step = 0
    while core.has_unfinished_requests():
        if step%128 == 0:
            stop(run)
        step += 1
        for output in core.step():
            if output.finished:
                i,j = keys.pop(output.request_id)
                results[i][j] = output
                if all(x is not None for x in results[i]):
                    yield i,results[i]
    if keys:
        raise ValueError('Missing vLLM outputs')


@contextmanager
def engine(arm, length, *, model=None, run=RUN, ready=None, resident=None):
    import vllm
    from w2s.w2s_delta.tokens import contract
    if vllm.__version__ != '0.11.0':
        raise ValueError('Unexpected vLLM version')
    stop(run)
    llm = resident if resident is not None else vllm.LLM(model=str(model or model_path(arm)), tensor_parallel_size=1, dtype='bfloat16',
                   gpu_memory_utilization=.88, enable_prefix_caching=True, max_model_len=length,
                   generation_config='vllm', max_num_seqs=128, disable_log_stats=True,
                   seed=SEED, trust_remote_code=False)
    if ready is not None:
        ready()
    c = contract(dict(MODELS,S0=model)) if model else contract()
    key = arm if arm in MODELS else 'S0'
    tok, allowed = c.tok[key], c.actions[key]
    legal = set(allowed)

    def batch(path, rows, requests, sizes=None):
        stop(run)
        if any(len(r['prompt_token_ids'])+r['cap'] > length for r in requests):
            raise ValueError('Request exceeds context')
        prompts, params = zip(*(inputs(vllm, r, tok, allowed) for r in requests))
        start = time.monotonic()
        if sizes:
            total = 0
            for i,results in completed_blocks(llm.llm_engine,prompts,params,sizes,run):
                span = slice(sum(sizes[:i]),sum(sizes[:i+1]))
                save(path/f'block-{i+1:02}',rows[span],requests[span],results,time.monotonic()-start,True)
                total += sum(len(r.outputs[0].token_ids) for r in results)
            elapsed = time.monotonic()-start
            log(batch='all_2026',arm=arm,n=len(rows),generated=total,seconds=elapsed,tokens_s=total/elapsed)
            return
        results = llm.generate(list(prompts), sampling_params=list(params), use_tqdm=False)
        return save(path,rows,requests,results,time.monotonic()-start)

    def save(path,rows,requests,results,seconds,concurrent=False):
        raw = [unpack(x,y,tok,legal) for x,y in zip(requests,results,strict=True)]
        timing = dict(elapsed_since_submit=seconds) if concurrent else dict(seconds=seconds)
        atomic(path.with_suffix('.raw.json'), dict(**timing, records=raw))
        if [r['id'] for r in rows] != [x['id'] for x in raw]:
            raise ValueError('Gold/response mismatch')
        records = [score(tok,row,x) for row,x in zip(rows,raw,strict=True)]
        atomic(path.with_suffix('.json'), records)
        small = list(map(compact, records))
        atomic(path.with_suffix('.summary.json'), small)
        total = sum(len(x['output_token_ids'])-x['prefix_tokens'] for x in raw)
        log(batch=path.name, arm=arm, n=len(raw), generated=total, **timing,
            tokens_s=total/seconds if not concurrent and seconds > 0 else None, truncated=sum(x['truncated'] for x in records))
        return small
    yield batch,c
