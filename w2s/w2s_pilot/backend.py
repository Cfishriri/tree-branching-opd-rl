"""One offline vLLM V1 engine per process. No HF generation in any pilot."""
from contextlib import contextmanager
import gc
import os
import re
import tempfile
import time
from pathlib import Path

import torch

from w2s.w2s_delta.common import MODELS, atomic, log
from w2s.w2s_delta.evaluation import grade, seeded
from .common import R02, R02_SHA, SEED, stop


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


@contextmanager
def model_path(arm, tok):
    from w2s.w2s_delta.engine import load
    if arm in MODELS:
        yield MODELS[arm]
        return
    # TemporaryDirectory owns only this job's fresh subdirectory, never a source path.
    with tempfile.TemporaryDirectory(prefix='merged_'+arm+'_', dir=os.environ['TMPDIR']) as folder:
        model = restore_adapter(load('S0','cpu'), weights(arm))
        merged = model.merge_and_unload(safe_merge=True).to(torch.bfloat16).eval()
        merged.save_pretrained(folder, safe_serialization=True)
        tok.save_pretrained(folder)
        del model, merged
        gc.collect()
        yield Path(folder)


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


@contextmanager
def engine(arm, contract, length):
    import vllm
    if vllm.__version__ != '0.11.0':
        raise ValueError('Unexpected vLLM version')
    key = arm if arm in MODELS else 'S0'
    tok, allowed = contract.tok[key], contract.actions[key]
    legal = set(allowed)
    with model_path(arm, tok) as folder:
        stop()
        llm = vllm.LLM(model=str(folder), tensor_parallel_size=1, dtype='bfloat16',
                       gpu_memory_utilization=.88, enable_prefix_caching=True, max_model_len=length,
                       generation_config='vllm', max_num_seqs=128, disable_log_stats=True,
                       seed=SEED, trust_remote_code=False)

        def batch(path, rows, requests):
            stop()
            if any(len(r['prompt_token_ids'])+r['cap'] > length for r in requests):
                raise ValueError('Request exceeds context')
            prompts, params = zip(*(inputs(vllm, r, tok, allowed) for r in requests))
            start = time.monotonic()
            results = llm.generate(list(prompts), sampling_params=list(params), use_tqdm=False)
            seconds = time.monotonic()-start
            raw = [unpack(x,y,tok,legal) for x,y in zip(requests,results,strict=True)]
            atomic(path.with_suffix('.raw.json'), dict(seconds=seconds, records=raw))
            if [r['id'] for r in rows] != [x['id'] for x in raw]:
                raise ValueError('Gold/response mismatch')
            records = [score(tok,row,x) for row,x in zip(rows,raw,strict=True)]
            atomic(path.with_suffix('.json'), records)
            small = list(map(compact, records))
            atomic(path.with_suffix('.summary.json'), small)
            total = sum(len(x['output_token_ids'])-x['prefix_tokens'] for x in raw)
            log(batch=path.name, arm=arm, n=len(raw), generated=total, seconds=seconds,
                tokens_s=total/seconds if seconds > 0 else None, truncated=sum(x['truncated'] for x in records))
            return small
        yield batch
