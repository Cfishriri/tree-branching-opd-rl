"""Fixed-token engineering audit; never replaces stored behavior log probabilities."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from transformers import DynamicCache

from .core import grpo_loss, probability_audit, relative_advantages, selected_logps
from .gpu_queue import atomic_json
from .gpu_admission import PROJECT, admit_gpu
from .rollout import Sample
from .train import load_models, sequence_logps




@torch.no_grad()
def forced_cached_logps(model, prefix, suffixes, *, batch_prefill=False, dummy=0):
    """Replay fixed actions with Backend.sample's cache and finished-row layout."""
    device = next(model.parameters()).device
    count = len(suffixes)
    model.eval()
    ids = torch.tensor([prefix] * (count if batch_prefill else 1), device=device)
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    if batch_prefill:
        cache, logits = out.past_key_values, out.logits[:, -1]
    else:
        cache = DynamicCache.from_legacy_cache(tuple(
            (k.repeat(count, 1, 1, 1), v.repeat(count, 1, 1, 1))
            for k, v in out.past_key_values.to_legacy_cache()))
        logits = out.logits[:, -1].expand(count, -1)
    result = [[] for _ in suffixes]
    for step in range(max(map(len, suffixes))):
        tokens = torch.tensor([s[step] if step < len(s) else dummy for s in suffixes], device=device)
        values = selected_logps(logits, tokens).cpu().tolist()
        for i, suffix in enumerate(suffixes):
            if step < len(suffix):
                result[i].append(values[i])
        if step + 1 < max(map(len, suffixes)):
            out = model(input_ids=tokens[:, None], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache, logits = out.past_key_values, out.logits[:, -1]
    return [torch.tensor(row) for row in result]


@torch.no_grad()
def full_logps(model, sample, *, keep_all=False):
    model.eval()
    if not keep_all:
        return sequence_logps(model, sample).cpu()
    device = next(model.parameters()).device
    ids = torch.tensor([sample.prompt + sample.completion], device=device)
    out = model(input_ids=ids, use_cache=False, logits_to_keep=0)
    start = len(sample.prompt) + sample.train_start - 1
    suffix = sample.completion[sample.train_start:]
    return selected_logps(out.logits[0, start:-1], torch.tensor(suffix, device=device)).cpu()


def summarize(actual, reference, rewards):
    if len(actual) != len(reference) or len(actual) != len(rewards):
        raise ValueError('Row counts differ')
    if any(a.shape != b.shape or not a.numel() for a, b in zip(actual, reference)):
        raise ValueError('Token alignment differs or an empty suffix was supplied')
    deltas = torch.cat([a.float() - b.float() for a, b in zip(actual, reference)])
    advantages = relative_advantages(rewards)
    signs = torch.cat([torch.full_like(row, float(a)) for row, a in zip(actual, advantages)])
    result = probability_audit(deltas, signs, .2)
    result.update({f'abs_logp_{name}': float(deltas.abs().quantile(q))
                   for name, q in [('p50', .5), ('p95', .95), ('p99', .99), ('max', 1.)]})
    return result


def gradient_comparison(model, samples, rewards):
    """Compare real cached denominators with a ratio-one diagnostic, never update."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    advantages = relative_advantages(rewards)
    vectors, logps = [], []
    model.train()
    for ratio_one in [False, True]:
        model.zero_grad(set_to_none=True)
        rows = []
        for sample, advantage in zip(samples, advantages):
            new = sequence_logps(model, sample)
            rows.append(new.detach().cpu())
            old = new.detach() if ratio_one else torch.tensor(sample.old_logps, device=new.device)
            (grpo_loss(new, old, advantage.to(new.device), .2) / len(samples)).backward()
        vectors.append(torch.cat([(p.grad.detach().float().cpu() if p.grad is not None
                                  else torch.zeros_like(p, device='cpu', dtype=torch.float32)).flatten()
                                 for p in parameters]))
        logps.append(rows)
    model.zero_grad(set_to_none=True)
    model.eval()
    left, right = vectors
    norm = left.norm() * right.norm()
    return dict(cached_gradient_norm=float(left.norm()), ratio_one_gradient_norm=float(right.norm()),
                cosine=float(left.dot(right) / norm) if norm > 0 else None,
                relative_l2_difference=float((left - right).norm() / right.norm()) if right.norm() > 0 else None,
                repeated_train_forward=summarize(logps[0], logps[1], rewards),
                note='Ratio-one is a clipping sensitivity control, not a replacement behavior policy'), logps[0]


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = args.output / 'status.json'
    atomic_json(status, dict(status='loading', formal_training_ready=False))
    try:
        snapshot = json.loads(args.snapshot.read_text(encoding='utf-8'))
        groups = [json.loads(line) for line in args.groups.read_text(encoding='utf-8').splitlines()]
        entries = {e['record']['example_id']: e['record'] for e in snapshot['entries']}
        torch.manual_seed(1729)
        torch.backends.cuda.matmul.allow_tf32 = False
        setup = SimpleNamespace(smoke=False, strong_model=snapshot['strong_model'], strong_revision='main',
                                lora_rank=16, device='cuda', method='random')
        model, _, _, _ = load_models(setup)
        model.config._attn_implementation = args.attention
        if args.precision == 'fp32':
            model.float()
        model.eval()
        records, tensors = [], {}
        for group in groups:
            features = entries[group['example_id']]['features']
            suffixes, rewards = group['suffix_tokens'], group['rewards']
            prefix = features['prompt_tokens'] + features['prefix_tokens']
            samples = [Sample(features['prompt_tokens'], features['prefix_tokens'] + suffix,
                              len(features['prefix_tokens']), old, ended)
                       for suffix, old, ended in zip(suffixes, group['cached_logps'], group['ended'])]
            values = dict(stored_behavior=[torch.tensor(s.old_logps) for s in samples])
            values['cached_batch'] = forced_cached_logps(model, prefix, suffixes)
            values['cached_dummy_one'] = forced_cached_logps(model, prefix, suffixes, dummy=1)
            values['cached_batch_prefill'] = forced_cached_logps(model, prefix, suffixes, batch_prefill=True)
            values['cached_single'] = [forced_cached_logps(model, prefix, [s])[0] for s in suffixes]
            values['full_trimmed'] = [full_logps(model, s) for s in samples]
            # Keep-all emits [sequence,vocabulary] logits; bound this control's memory.
            values['full_all_first32'] = []
            trimmed32 = []
            for sample in samples:
                short = Sample(sample.prompt, sample.completion[:sample.train_start + 32],
                               sample.train_start, [], False)
                values['full_all_first32'].append(full_logps(model, short, keep_all=True))
                trimmed32.append(full_logps(model, short))
            pairs = [('cached_batch', 'stored_behavior'), ('cached_batch', 'cached_single'),
                     ('cached_dummy_one', 'cached_batch'), ('cached_batch_prefill', 'cached_batch'),
                     ('full_trimmed', 'cached_batch'), ('full_trimmed', 'stored_behavior')]
            comparisons = {f'{a}_vs_{b}': summarize(values[a], values[b], rewards) for a, b in pairs}
            comparisons['all_vs_trimmed_first32'] = summarize(values['full_all_first32'], trimmed32, rewards)
            gradient = None
            if args.gradient_check and group['mixed']:
                gradient, train_rows = gradient_comparison(model, samples, rewards)
                comparisons['train_vs_eval'] = summarize(train_rows, values['full_trimmed'], rewards)
            record = dict(example_id=group['example_id'], rewards=rewards, comparisons=comparisons, gradient=gradient)
            records.append(record)
            tensors[group['example_id']] = values
            atomic_json(args.output / 'results.json', records)
            atomic_json(status, dict(status='running', groups=len(records), formal_training_ready=False))
            print(json.dumps(record), flush=True)
        torch.save(tensors, args.output / 'logps.pt')
        atomic_json(args.output / 'manifest.json', dict(
            precision=args.precision, attention=args.attention, gradient_check=args.gradient_check,
            torch_version=torch.__version__,
            source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
            input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.snapshot, args.groups]},
            generated_tokens=0, optimizer_updates=0,
            limitations=['First-32-token logits_to_keep control only',
                         'Across-precision comparisons require matching saved tensors',
                         'FP32 control promotes loaded BF16 weights; it tests arithmetic, not original weight precision']))
        atomic_json(status, dict(status='completed', groups=len(records), formal_training_ready=False,
                                 seconds=time.perf_counter() - started,
                                 peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30))
    except Exception as error:
        atomic_json(status, dict(status='failed', error=str(error), formal_training_ready=False))
        raise


def guarded_run(args):
    paths = [args.output, args.snapshot, args.groups] if args is not None else []
    with admit_gpu(paths, root=PROJECT):
        run(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--groups', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    parser.add_argument('--attention', choices=['sdpa', 'eager'], default='sdpa')
    parser.add_argument('--gradient-check', action='store_true')
    guarded_run(parser.parse_args())
