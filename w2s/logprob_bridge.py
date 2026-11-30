"""Fixed-action precision control; replay references never replace behavior logps."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from .gpu_admission import PROJECT, admit_gpu
from .gpu_queue import atomic_json
from .logprob_audit import forced_cached_logps, full_logps, gradient_comparison, summarize
from .rollout import Sample
from .train import load_models


def validate_group(group):
    suffixes = group['suffix_tokens']
    if (len(suffixes) != 4 or any(len(group[key]) != 4
            for key in ['rewards', 'ended', 'cached_logps'])
            or any(not suffix or len(suffix) != len(old)
                   for suffix, old in zip(suffixes, group['cached_logps']))):
        raise ValueError('Require four siblings with nonempty token/logprob alignment')
    if any(not torch.isfinite(torch.tensor(old)).all() for old in group['cached_logps']):
        raise ValueError('Stored behavior logprobs must be finite')
    if any(reward not in (0., 1.) for reward in group['rewards']):
        raise ValueError('Require binary rewards')
    if bool(group['mixed']) != (min(group['rewards']) < max(group['rewards'])):
        raise ValueError('Mixed flag disagrees with rewards')


def analyze_group(model, features, group, *, gradient_check=False):
    validate_group(group)
    prompt, prefix = features['prompt_tokens'], features['prefix_tokens']
    samples = [Sample(list(prompt), list(prefix) + list(suffix), len(prefix),
                      list(old), ended)
               for suffix, old, ended in zip(group['suffix_tokens'],
                   group['cached_logps'], group['ended'])]
    rewards = group['rewards']
    values = dict(stored_behavior=[torch.tensor(s.old_logps) for s in samples],
                  cached_replay=forced_cached_logps(model, prompt + prefix, group['suffix_tokens']))
    values['full'] = [full_logps(model, sample) for sample in samples]
    comparisons = dict(
        full_vs_cached_replay=summarize(values['full'], values['cached_replay'], rewards),
        full_vs_stored_behavior=summarize(values['full'], values['stored_behavior'], rewards),
        cached_replay_vs_stored_behavior=summarize(values['cached_replay'], values['stored_behavior'], rewards))
    gradients = None
    if gradient_check and group['mixed']:
        stored, _ = gradient_comparison(model, samples, rewards)
        control_samples = [Sample(list(sample.prompt), list(sample.completion),
            sample.train_start, replay.tolist(), sample.ended)
            for sample, replay in zip(samples, values['cached_replay'])]
        control, _ = gradient_comparison(model, control_samples, rewards)
        gradients = dict(stored_behavior=stored, matched_replay_control=control)
    return dict(example_id=group['example_id'], rewards=list(rewards),
                comparisons=comparisons, gradient=gradients), values


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status_path = args.output/'status.json'
    state = dict(status='loading', groups=0, formal_training_ready=False,
                 generated_tokens=0, optimizer_updates=0)
    atomic_json(status_path, state)
    try:
        snapshot = json.loads(args.snapshot.read_text(encoding='utf-8'))
        groups = [json.loads(line) for line in args.groups.read_text(encoding='utf-8').splitlines()]
        if not groups or len({g['example_id'] for g in groups}) != len(groups):
            raise ValueError('Require nonempty, distinct fixed groups')
        entries = {entry['record']['example_id']: entry['record'] for entry in snapshot['entries']}
        for group in groups:
            validate_group(group)
            features = entries[group['example_id']]['features']
            if not features['prompt_tokens']:
                raise ValueError('Prompt must be nonempty')
        torch.manual_seed(1729)
        torch.backends.cuda.matmul.allow_tf32 = False
        setup = SimpleNamespace(smoke=False, strong_model=snapshot['strong_model'],
            strong_revision='main', lora_rank=16, device='cuda', method='random')
        model, _, _, _ = load_models(setup)
        model.config._attn_implementation = args.attention
        if args.precision == 'fp32':
            model.float()
        model.eval()
        records, tensors = [], {}
        for group in groups:
            record, values = analyze_group(model, entries[group['example_id']]['features'],
                group, gradient_check=args.gradient_check)
            records.append(record)
            tensors[group['example_id']] = values
            atomic_json(args.output/'results.json', records)
            state.update(status='running', groups=len(records), seconds=time.perf_counter() - started)
            atomic_json(status_path, state)
            print(json.dumps(record), flush=True)
        torch.save(tensors, args.output/'logps.pt')
        atomic_json(args.output/'manifest.json', dict(
            precision=args.precision, attention=args.attention, gradient_check=args.gradient_check,
            torch_version=torch.__version__, reference_role='fixed_action_numerical_control_only',
            formal_training_ready=False, generated_tokens=0, optimizer_updates=0,
            source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in Path(__file__).parent.glob('*.py')},
            input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [args.snapshot, args.groups]},
            limitations=[
                'Matched replay is a fixed-action numerical reference, not the original behavior policy',
                'Stored behavior logprobs remain unchanged and are reported separately',
                'No optimizer updates, generation or formal training certification',
                'FP32 promotes loaded BF16 weights; it tests arithmetic, not original weight precision']))
        state.update(status='completed', seconds=time.perf_counter() - started,
                     peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30)
        atomic_json(status_path, state)
    except Exception as error:
        state.update(status='failed', error=str(error), seconds=time.perf_counter() - started)
        atomic_json(status_path, state)
        raise


def guarded_run(args):
    with admit_gpu([args.output, args.snapshot, args.groups], root=PROJECT):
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
