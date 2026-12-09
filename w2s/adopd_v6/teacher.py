"""Resident BF16 Qwen3-32B teacher, one forward at a time."""
import json
import time

from .ipc import BENCHMARKS, ROWS, SUPERVISOR, serve
from .model import TEACHER, model_fingerprint, token_contract

MIN_FREE = 2 << 30


def run_teacher(run, contract, *, expected_clients=BENCHMARKS, forward_clients=BENCHMARKS, warn_low_headroom=False):
    import pynvml as nv
    import torch
    from transformers import AutoModelForCausalLM

    if torch.cuda.device_count() != 1:
        raise RuntimeError('Teacher must see only GPU 0')
    tokenizer, tokenizer_sha = token_contract(TEACHER)
    if (tokenizer_sha, model_fingerprint(TEACHER)) != (contract['tokenizer_sha'], contract['model_sha']):
        raise RuntimeError('Teacher fingerprint does not match staging')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    from .model import project

    nv.nvmlInit()
    try:
        import os
        handle = nv.nvmlDeviceGetHandleByUUID(os.environ['CUDA_VISIBLE_DEVICES'])
        model = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map={'': 0}, local_files_only=True)
        model.requires_grad_(False).eval()
        model.config.use_cache = False
        if any(p.dtype != torch.bfloat16 or p.device.type != 'cuda' for p in model.parameters()):
            raise RuntimeError('Teacher parameters must all be CUDA BF16')
        head = model.get_output_embeddings()
        first = True

        def metrics():
            torch.cuda.synchronize()
            mem = nv.nvmlDeviceGetMemoryInfo(handle)
            if mem.free < MIN_FREE and not warn_low_headroom:
                raise RuntimeError(f'Teacher has only {mem.free / (1 << 30):.3f} GiB device headroom')
            return dict(nvml_free=mem.free, nvml_used=mem.used, allocated=torch.cuda.memory_allocated(),
                        reserved=torch.cuda.memory_reserved(), peak_allocated=torch.cuda.max_memory_allocated(),
                        peak_reserved=torch.cuda.max_memory_reserved(),
                        **({'warning': 'teacher_headroom_below_2_gib'} if mem.free < MIN_FREE else {}))

        def record(row):
            with (run / 'teacher_server_metrics.jsonl').open('a', encoding='utf-8') as output:
                output.write(json.dumps(dict(at=time.time(), **row), allow_nan=False) + '\n')

        @torch.inference_mode()
        def project_turn(req):
            nonlocal first
            start = time.monotonic()
            if first:
                torch.cuda.reset_peak_memory_stats()
            prompt, raw, rows = (req[key] for key in ('prompt', 'raw', 'rows'))
            ids = torch.tensor([prompt + raw[:rows[-1]]], device='cuda', dtype=torch.long)
            hidden = model.model(input_ids=ids, use_cache=False, output_hidden_states=False,
                                 output_attentions=False).last_hidden_state[0]
            prefill = time.monotonic() - start
            samples = []
            for offset in range(0, len(rows), ROWS):
                block = rows[offset:offset + ROWS]
                selected = hidden[[len(prompt) - 1 + row for row in block]]
                values = project(selected, head, req['temperature'])
                if first:
                    samples.append(metrics())
                yield block, values.cpu().numpy()
                del values
            if first:
                worst = min(samples, key=lambda row: row['nvml_free'])
                record(dict(event='first_request', request_id=req['request_id'], benchmark=req['benchmark'],
                            context_tokens=ids.numel(), latency_s=time.monotonic() - start,
                            prefill_s=prefill, **worst))
                first = False

        @torch.inference_mode()
        def propose_action(req):
            from .eaf_wave2 import candidate_trie, constrained_greedy
            from .action import parse_action

            trie, candidates = candidate_trie(tokenizer, req['legal_commands'], req['excluded_command'],
                                               tokenizer.eos_token_id, max_tokens=96 - len(req['thought_prefix']))
            if candidates is None:
                return dict(no_deviation=True, command=None, raw_ids=[], action_rows=[], teacher_gen_tokens=0)
            prefix = req['prompt'] + req['thought_prefix']

            def next_logits(generated):
                ids = torch.tensor([prefix + generated], device='cuda', dtype=torch.long)
                return model(input_ids=ids, use_cache=False).logits[0, -1].float().cpu().tolist()

            command, raw = constrained_greedy(next_logits, trie)
            parsed = parse_action(tokenizer, raw, {tokenizer.eos_token_id}, benchmark='alfworld', legal=candidates)
            if not parsed.valid or not parsed.rows or parsed.command != command:
                raise ValueError('Constrained teacher action failed legal-action parsing')
            return dict(no_deviation=False, command=command, raw_ids=raw,
                        action_rows=list(parsed.rows), teacher_gen_tokens=len(raw))

        record(dict(event='startup', **metrics()))
        serve(run / 'ipc' / 't.sock', contract, project_turn, record=record,
              propose_action=propose_action if expected_clients == (SUPERVISOR,) else None,
              ready=lambda: (run / 'teacher.ready').touch(exist_ok=False), expected_clients=expected_clients,
              forward_clients=forward_clients, stopped=lambda: (run / 'STOP').exists())
    finally:
        nv.nvmlShutdown()
