"""Prefix-only 7B LoRA scorer for four-branch mixed rewards and expected cost."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import torch
from torch import nn
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM

from .gpu_queue import atomic_json


def training_target(record):
    features, labels = record['features'], record['labels']
    maximum_cost = 4 * features['remaining_limit']
    return [float(labels['mixed_group']), labels['branch_generated_tokens'] / maximum_cost]


class NodeScorer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.forward_tokens = 0
        self.forward_slots = 0
        self.head = nn.Linear(model.config.hidden_size + 3, 2, dtype=torch.float32,
                              device=next(model.parameters()).device)

    @property
    def config(self):
        return self.model.config

    def forward(self, features):
        single = isinstance(features, dict)
        features = [features] if single else features
        device = self.head.weight.device
        # Explicit feature allow-list: answers and branch outcomes cannot enter this path.
        sequences = [f['prompt_tokens'] + f['prefix_tokens'] for f in features]
        lengths = torch.tensor([len(s) for s in sequences], device=device)
        width = max(map(len, sequences))
        pad = self.config.pad_token_id if self.config.pad_token_id is not None else 0
        ids = torch.tensor([s + [pad] * (width - len(s)) for s in sequences], device=device)
        mask = torch.arange(width, device=device)[None, :] < lengths[:, None]
        self.forward_tokens += sum(map(len, sequences))
        self.forward_slots += ids.numel()
        backbone = self.model.get_base_model().model
        hidden = backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(features), device=device), lengths - 1].float()
        auxiliary = torch.tensor([f['strong_features'] for f in features], device=device, dtype=torch.float32)
        logits = self.head(torch.cat([last, auxiliary], dim=-1))
        return logits[0] if single else logits

    @torch.no_grad()
    def predict(self, features, main_tokens):
        self.eval()
        prediction = self(features).sigmoid().cpu().tolist()
        cost = max(1., prediction[1] * 4 * features['remaining_limit'])
        return dict(mixed_probability=prediction[0], expected_branch_tokens=cost,
                    score=prediction[0] / (main_tokens + cost))

    def save(self, path, metadata):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        torch.save(self.head.state_dict(), path / 'head.pt')
        atomic_json(path / 'scorer.json', metadata)

    @classmethod
    def load(cls, path, device='cuda'):
        path = Path(path)
        info = json.loads((path / 'scorer.json').read_text())
        base = AutoModelForCausalLM.from_pretrained(info['base_model'], local_files_only=True,
                   torch_dtype=torch.float32 if device == 'cpu' else torch.bfloat16,
                   attn_implementation='sdpa').to(device)
        scorer = cls(PeftModel.from_pretrained(base, path))
        scorer.head.load_state_dict(torch.load(path / 'head.pt', map_location=device, weights_only=True))
        return scorer.requires_grad_(False).eval()


def objective(logits, target):
    target = torch.as_tensor(target, device=logits.device, dtype=torch.float32)
    mixed = nn.functional.binary_cross_entropy_with_logits(logits[..., 0], target[..., 0])
    cost = nn.functional.mse_loss(logits[..., 1].sigmoid(), target[..., 1])
    return mixed + cost


def backward_batch(scorer, records, microbatch_size):
    """Accumulate the sample-mean gradient of one unchanged optimizer batch."""
    total_loss = 0.
    for start in range(0, len(records), microbatch_size):
        part = records[start:start + microbatch_size]
        loss = objective(scorer([r['features'] for r in part]), [training_target(r) for r in part])
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite scorer loss')
        (loss * (len(part) / len(records))).backward()
        total_loss += float(loss.detach()) * len(part)
    return total_loss


@torch.no_grad()
def evaluate(scorer, records, main_lengths, batch_size=1):
    scorer.eval()
    brier = cost_error = 0.
    grouped = defaultdict(list)
    for start in range(0, len(records), batch_size):
        part = records[start:start + batch_size]
        predictions = scorer([r['features'] for r in part]).sigmoid().cpu().tolist()
        for record, prediction in zip(part, predictions):
            cost = max(1., prediction[1] * 4 * record['features']['remaining_limit'])
            p = dict(mixed_probability=prediction[0], expected_branch_tokens=cost,
                     score=prediction[0] / (main_lengths[record['example_id']] + cost))
            y, _ = training_target(record)
            brier += (p['mixed_probability'] - y) ** 2
            cost_error += abs(cost - record['labels']['branch_generated_tokens'])
            grouped[record['example_id']].append((p, record))
    selected = [max(rows, key=lambda r: r[0]['score'])[1] for rows in grouped.values()]
    hits = sum(r['labels']['mixed_group'] for r in selected)
    selected_tokens = sum(main_lengths[r['example_id']] + r['labels']['branch_generated_tokens'] for r in selected)
    return dict(nodes=len(records), questions=len(grouped), brier=brier / len(records),
                cost_mae_tokens=cost_error / len(records), selected_mixed_rate=hits / len(selected),
                selected_mixed_per_1000_tokens=1000 * hits / selected_tokens)


def load_records(label_dir):
    label_dir = Path(label_dir)
    status = json.loads((label_dir / 'status.json').read_text())
    if status['status'] != 'completed':
        raise ValueError('Only completed label runs may train the scorer')
    records = [json.loads(line) for line in (label_dir / 'nodes.jsonl').read_text().splitlines()]
    questions = [json.loads(line) for line in (label_dir / 'questions.jsonl').read_text().splitlines()]
    by_split = {s: [r for r in records if r['split'] == s] for s in ['train', 'validation', 'test']}
    ids = {s: {r['example_id'] for r in rows} for s, rows in by_split.items()}
    if any(not rows for rows in by_split.values()) or any(
            ids[a] & ids[b] for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]):
        raise ValueError('Need nonempty, question-disjoint train/validation/test splits')
    if {r['labels']['mixed_group'] for r in by_split['train']} != {0, 1}:
        raise ValueError('Training labels contain only one class; inspect collection before fitting')
    return by_split, {q['example_id']: len(q['main_tokens']) for q in questions}


def benchmark_batches(scorer, records, effective_batch, maximum, autotune, seed):
    """Bounded capacity/throughput preflight, without optimizer updates."""
    candidates = sorted({1, min(4, maximum), maximum}) if autotune else [maximum]
    longest = max(records, key=lambda r: len(r['features']['prompt_tokens']) + len(r['features']['prefix_tokens']))
    sample = random.Random(seed).sample(records, min(effective_batch, len(records)))
    results = []
    scorer.train()
    for size in candidates:
        scorer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            # A batch of longest prefixes bounds training padding without truncation.
            backward_batch(scorer, [longest] * size, size)
            scorer.zero_grad(set_to_none=True)
            backward_batch(scorer, sample, size)  # warm-up
            scorer.zero_grad(set_to_none=True)
            durations, losses = [], []
            before_tokens, before_slots = scorer.forward_tokens, scorer.forward_slots
            for _ in range(3):
                torch.cuda.synchronize()
                started = time.perf_counter()
                losses.append(backward_batch(scorer, sample, size) / len(sample))
                torch.cuda.synchronize()
                durations.append(time.perf_counter() - started)
                scorer.zero_grad(set_to_none=True)
            seconds = statistics.median(durations)
            results.append(dict(microbatch_size=size, status='passed', batch_seconds=seconds,
                                sample_count=len(sample), loss=statistics.mean(losses),
                                examples_per_second=len(sample) / seconds,
                                real_tokens_per_second=(scorer.forward_tokens - before_tokens) / sum(durations),
                                padding_fraction=1 - (scorer.forward_tokens - before_tokens) /
                                (scorer.forward_slots - before_slots),
                                peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30))
        except torch.cuda.OutOfMemoryError:
            # This rejects a planned capacity candidate, never restarts training.
            results.append(dict(microbatch_size=size, status='capacity_rejected'))
            scorer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break
    passed = [r for r in results if r['status'] == 'passed']
    if not passed:
        raise RuntimeError('No batch size passed the longest-prefix preflight')
    selected = min(passed, key=lambda r: r['batch_seconds'])
    report = dict(candidates=results, selected_microbatch=selected['microbatch_size'],
                  effective_batch=effective_batch, optimizer_updates=0,
                  longest_prefix_tokens=len(longest['features']['prompt_tokens']) + len(longest['features']['prefix_tokens']),
                  peak_cuda_gib=max(r['peak_cuda_gib'] for r in passed),
                  estimated_training_seconds_per_epoch=len(records) / selected['examples_per_second'])
    print(json.dumps(dict(phase='batch_preflight', **report)), flush=True)
    return report


def run(args):
    maximum = getattr(args, 'microbatch_size', 1)
    if not 1 <= maximum <= args.accumulation or args.epochs < 1:
        raise ValueError('Require 1 <= microbatch_size <= effective batch (accumulation), epochs >= 1')
    args.output.mkdir(parents=True, exist_ok=False)
    status_path = args.output / 'status.json'
    atomic_json(status_path, dict(status='loading', phase='scorer_specialization'))
    started = time.perf_counter()
    try:
        rows, main_lengths = load_records(args.labels)
        torch.manual_seed(args.seed)
        base = AutoModelForCausalLM.from_pretrained(args.base_model, local_files_only=True,
                   torch_dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True).to('cuda')
        wrapped = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=2 * args.rank,
                  lora_dropout=0., target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'], task_type='CAUSAL_LM'))
        wrapped.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        wrapped.enable_input_require_grads()
        scorer = NodeScorer(wrapped)
        parameters = [p for p in scorer.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.)
        label_manifest = json.loads((args.labels / 'manifest.json').read_text())
        metadata = dict(base_model=args.base_model, rank=args.rank, branches=4,
                        strong_model=label_manifest['args']['strong_model'],
                        max_new_tokens=label_manifest['args']['max_new_tokens'],
                        score_window=label_manifest['args']['score_window'],
                        feature_schema=label_manifest['strong_feature_schema'], args=vars(args),
                        labels_sha256=hashlib.sha256((args.labels / 'nodes.jsonl').read_bytes()).hexdigest(),
                        excluded_question_ids=label_manifest['question_ids'],
                        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in sorted(Path(__file__).parent.glob('*.py'))})
        metadata = json.loads(json.dumps(metadata, default=str))
        atomic_json(args.output / 'manifest.json', metadata)
        best = float('inf')
        best_weights = best_head = None
        updates = forward_tokens = 0
        atomic_json(status_path, dict(status='running', phase='batch_preflight'))
        preflight = benchmark_batches(scorer, rows['train'], args.accumulation, maximum,
                                      getattr(args, 'autotune_batch', False), args.seed)
        microbatch = preflight['selected_microbatch']
        metadata.update(selected_microbatch=microbatch, effective_batch=args.accumulation)
        atomic_json(args.output / 'preflight.json', preflight)
        atomic_json(args.output / 'manifest.json', metadata)
        initial = evaluate(scorer, rows['validation'], main_lengths, microbatch)
        atomic_json(args.output / 'initial_validation.json', initial)
        rng = random.Random(args.seed)
        training_slots = 0
        atomic_json(status_path, dict(status='running', phase='scorer_specialization',
                    microbatch_size=microbatch, effective_batch=args.accumulation,
                    estimated_training_seconds=args.epochs * preflight['estimated_training_seconds_per_epoch']))
        with (args.output / 'epochs.jsonl').open('x') as log:
            for epoch in range(args.epochs):
                order = list(rows['train'])
                rng.shuffle(order)
                total_loss = 0.
                epoch_started = time.perf_counter()
                scorer.train()
                for start in range(0, len(order), args.accumulation):
                    batch = order[start:start + args.accumulation]
                    optimizer.zero_grad(set_to_none=True)
                    before_tokens, before_slots = scorer.forward_tokens, scorer.forward_slots
                    total_loss += backward_batch(scorer, batch, microbatch)
                    forward_tokens += scorer.forward_tokens - before_tokens
                    training_slots += scorer.forward_slots - before_slots
                    norm = nn.utils.clip_grad_norm_(parameters, 1.)
                    if not bool(torch.isfinite(norm)):
                        raise FloatingPointError('Nonfinite scorer gradient')
                    optimizer.step()
                    updates += 1
                    if updates % 10 == 0:
                        progress = dict(status='running', phase='scorer_specialization', epoch=epoch + 1,
                                        updates=updates, training_forward_tokens=forward_tokens,
                                        training_forward_slots=training_slots, microbatch_size=microbatch,
                                        effective_batch=args.accumulation,
                                        wall_seconds=time.perf_counter() - started)
                        atomic_json(status_path, progress)
                        print(json.dumps(progress), flush=True)
                training_seconds = time.perf_counter() - epoch_started
                validation = evaluate(scorer, rows['validation'], main_lengths, microbatch)
                entry = dict(epoch=epoch + 1, loss=total_loss / len(order), validation=validation,
                             training_seconds=training_seconds, examples_per_second=len(order) / training_seconds,
                             microbatch_size=microbatch, effective_batch=args.accumulation,
                             wall_seconds=time.perf_counter() - started)
                log.write(json.dumps(entry) + '\n')
                log.flush()
                print(json.dumps(entry), flush=True)
                if validation['brier'] < best:
                    best = validation['brier']
                    best_weights = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(wrapped).items()}
                    best_head = {k: v.detach().cpu().clone() for k, v in scorer.head.state_dict().items()}
                    scorer.save(args.output / 'best', dict(metadata, selected_epoch=epoch + 1, validation=validation))
        set_peft_model_state_dict(wrapped, best_weights)
        scorer.head.load_state_dict(best_head)
        test = evaluate(scorer, rows['test'], main_lengths, microbatch)
        result = dict(status='completed', phase='scorer_specialization', updates=updates,
                      training_forward_tokens=forward_tokens, initial_validation=initial, best_validation_brier=best,
                      total_scorer_forward_tokens=scorer.forward_tokens,
                      training_forward_slots=training_slots, total_scorer_forward_slots=scorer.forward_slots,
                      microbatch_size=microbatch, effective_batch=args.accumulation,
                      test=test, wall_seconds=time.perf_counter() - started,
                      peak_cuda_gib=max(preflight['peak_cuda_gib'], torch.cuda.max_memory_allocated() / 2**30))
        atomic_json(status_path, result)
        print(json.dumps(result), flush=True)
    except Exception as error:
        atomic_json(status_path, dict(status='failed', error=str(error)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--base-model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--accumulation', type=int, default=8)
    parser.add_argument('--microbatch-size', type=int, default=1)
    parser.add_argument('--autotune-batch', action='store_true',
                        help='Preflight microbatches 1, 4, and maximum; select fastest fitting size')
    parser.add_argument('--seed', type=int, default=42)
    run(parser.parse_args())
