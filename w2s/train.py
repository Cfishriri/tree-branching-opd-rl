"""Single GPU LoRA GRPO with an auditable, exact exploration-token budget."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from .backend import Backend
from .core import Ledger, exact_reward, grpo_loss, probability_audit, relative_advantages, selected_logps
from .data import load_examples
from .rollout import Collector


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['grpo', 'random', 'entropy', 'weak', 'learned'], required=True)
    p.add_argument('--scorer-path', type=Path)
    p.add_argument('--sibling-groups', action='store_true', help='Four fresh siblings; main used only for node selection')
    p.add_argument('--train-offset', type=int, default=0, help='Skip fixed shuffled training examples used for scorer/dev')
    p.add_argument('--development-eval', action='store_true',
                   help='Evaluate the next eval-size train examples after the fitting subset; engineering preflight only')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--strong-model', default='Qwen/Qwen2.5-3B-Instruct')
    p.add_argument('--weak-model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--strong-revision', default='main')
    p.add_argument('--weak-revision', default='main')
    p.add_argument('--data-revision', default='main')
    p.add_argument('--data-dir', type=Path, help='Offline GSM8K main directory containing train/test parquet files')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data-seed', type=int, default=123)
    p.add_argument('--total-tokens', type=int, default=131072)
    p.add_argument('--eval-every-tokens', type=int, default=32768)
    p.add_argument('--max-new-tokens', type=int, default=512)
    p.add_argument('--eval-max-new-tokens', type=int, default=512)
    p.add_argument('--max-prompt-tokens', type=int, default=512)
    p.add_argument('--train-size', type=int, default=1024)
    p.add_argument('--eval-size', type=int, default=64)
    p.add_argument('--eval-batch-size', type=int, default=1)
    p.add_argument('--group-size', type=int, default=5)
    p.add_argument('--top-k', type=int, default=1)
    p.add_argument('--node-stride', type=int, default=32)
    p.add_argument('--min-suffix', type=int, default=32)
    p.add_argument('--max-candidates', type=int, default=8)
    p.add_argument('--score-window', type=int, default=32)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--lora-rank', type=int, default=16)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--smoke', action='store_true', help='Offline random tiny model, synthetic reward; no benchmark claim')
    a = p.parse_args()
    if a.smoke:
        a.device, a.total_tokens, a.eval_every_tokens = 'cpu', 256, 128
        a.max_new_tokens = a.eval_max_new_tokens = 16
        a.node_stride, a.min_suffix, a.score_window = 4, 4, 4
        a.group_size, a.top_k, a.lora_rank, a.learning_rate = 5, 1, 4, 1e-3
        if a.sibling_groups:
            a.group_size = 4
    for name in ['total_tokens', 'eval_every_tokens', 'max_new_tokens', 'eval_max_new_tokens',
                 'max_prompt_tokens', 'train_size', 'eval_size', 'node_stride', 'min_suffix',
                 'max_candidates', 'score_window', 'lora_rank', 'eval_batch_size']:
        if getattr(a, name) <= 0:
            p.error(f'--{name.replace("_", "-")} must be positive')
    if a.group_size < 2 or not 1 <= a.top_k < a.group_size or a.top_k > a.max_candidates:
        p.error('Require group_size >= 2 and 1 <= top_k <= max_candidates, top_k < group_size')
    if a.learning_rate <= 0 or not 0 < a.clip < 1:
        p.error('Require positive learning rate and 0 < clip < 1')
    if a.node_stride + a.min_suffix > a.max_new_tokens:
        p.error('max_new_tokens must accommodate at least one candidate and min_suffix')
    if a.train_offset < 0 or (a.sibling_groups and (a.group_size != 4 or a.top_k != 1)):
        p.error('Require nonnegative offset; sibling mode requires group-size=4, top-k=1')
    if a.method == 'learned' and (not a.scorer_path or not a.sibling_groups):
        p.error('Learned scoring requires --scorer-path and --sibling-groups')
    return a


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def tiny_model():
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, attention_dropout=0.0,
        use_sliding_window=False, sliding_window=None,
    ))


def load_models(a):
    if a.smoke:
        torch.set_num_threads(2)
        strong, tokenizer = tiny_model(), None
    else:
        if not torch.cuda.is_available() or not a.device.startswith('cuda'):
            raise RuntimeError('Benchmark runs require CUDA. Use --smoke for offline CPU verification.')
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('This preset requires BF16 (A100/A800 or equivalent).')
        tokenizer = AutoTokenizer.from_pretrained(a.strong_model, revision=a.strong_revision)
        strong = AutoModelForCausalLM.from_pretrained(
            a.strong_model, revision=a.strong_revision, torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', low_cpu_mem_usage=True,
        ).to(a.device)
    model = get_peft_model(strong, LoraConfig(
        r=a.lora_rank, lora_alpha=2 * a.lora_rank, lora_dropout=0.0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'], task_type='CAUSAL_LM',
    ), revision=getattr(strong.config, '_commit_hash', None) or (None if a.smoke else a.strong_revision))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    weak = None
    if a.method == 'weak':
        if a.smoke:
            with torch.random.fork_rng():
                torch.manual_seed(a.seed + 1)
                weak = tiny_model()
        else:
            weak_tokenizer = AutoTokenizer.from_pretrained(a.weak_model, revision=a.weak_revision)
            if weak_tokenizer.get_vocab() != tokenizer.get_vocab():
                raise ValueError('Action log-probability scoring requires identical token->ID vocabularies')
            weak = AutoModelForCausalLM.from_pretrained(
                a.weak_model, revision=a.weak_revision, torch_dtype=torch.bfloat16,
                attn_implementation='sdpa', low_cpu_mem_usage=True,
            ).to(a.device)
        weak.requires_grad_(False).eval()
    if a.method == 'learned':
        from .node_scorer import NodeScorer
        info = json.loads((a.scorer_path / 'scorer.json').read_text())
        if info['max_new_tokens'] != a.max_new_tokens or info['score_window'] != a.score_window:
            raise ValueError('Scorer and policy must use matching response cap and feature window')
        other = AutoTokenizer.from_pretrained(info['base_model'], local_files_only=True)
        if tokenizer.get_vocab() != other.get_vocab():
            raise ValueError('Scorer and policy token IDs differ')
        weak = NodeScorer.load(a.scorer_path, device=a.device)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    return model, weak, tokenizer, eos


def sequence_logps(model, sample):
    """Prefix tokens condition the suffix but receive no likelihood loss."""
    device = next(model.parameters()).device
    ids = torch.tensor([sample.prompt + sample.completion], device=device)
    suffix = sample.completion[sample.train_start:]
    # Last L+1 logits align with L suffix targets after causal shift.
    out = model(input_ids=ids, use_cache=False, logits_to_keep=len(suffix) + 1)
    return selected_logps(out.logits[0, :-1], torch.tensor(suffix, device=device))


def update(model, optimizer, samples, rewards, ledger, clip):
    advantages = relative_advantages(rewards) if len(samples) >= 2 else torch.zeros(0)
    if len(samples) < 2 or not bool(advantages.abs().any()):
        return {'loss': 0.0, 'grad_norm': 0.0, 'updated': False, 'ratio_error': 0.0}
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_value, ratio_error = 0.0, 0.0
    deltas, signs = [], []
    for sample, advantage in zip(samples, advantages):
        if float(advantage) == 0:
            continue
        new = sequence_logps(model, sample)
        old = torch.tensor(sample.old_logps, device=new.device)
        ratio_error = max(ratio_error, float((new.detach() - old).abs().max()))
        deltas.append(new.detach() - old)
        signs.append(torch.full_like(old, float(advantage)))
        loss = grpo_loss(new, old, advantage.to(new.device), clip) / len(samples)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Non-finite GRPO loss')
        loss.backward()
        loss_value += float(loss.detach())
        ledger.train_forward_tokens += len(sample.prompt) + len(sample.completion)
        ledger.train_loss_tokens += sample.loss_tokens
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not bool(torch.isfinite(norm)):
        raise FloatingPointError('Non-finite gradient')
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    return {'loss': loss_value, 'grad_norm': float(norm), 'updated': True, 'ratio_error': ratio_error,
            **probability_audit(torch.cat(deltas), torch.cat(signs), clip)}


def reward(a, tokenizer, tokens, answer):
    if a.smoke:
        # Deliberately nonsemantic, provides mixed rewards to exercise actual backprop.
        return float(sum(tokens) % 2 == 0)
    return exact_reward(tokenizer.decode(tokens, skip_special_tokens=True), answer)


def evaluate(a, backend, tokenizer, examples, path, checkpoint):
    correct, ended = 0, 0
    def predictions():
        size = getattr(a, 'eval_batch_size', 1)
        for start in range(0, len(examples), size):
            part = examples[start:start + size]
            draws = (backend.greedy_batch([item['prompt'] for item in part], a.eval_max_new_tokens)
                     if size > 1 else [backend.sample(part[0]['prompt'], 1, a.eval_max_new_tokens,
                                                     evaluation=True, greedy=True)[0]])
            yield from zip(part, draws)
    with path.open('a', encoding='utf-8') as f:
        for item, result in predictions():
            r = reward(a, tokenizer, result.tokens, item['answer'])
            correct += r
            ended += result.ended
            f.write(json.dumps({
                'rollout_tokens': checkpoint, 'example_id': item['id'], 'reward': r,
                'ended': result.ended, 'generated_tokens': len(result.tokens),
                'prediction': result.tokens if a.smoke else tokenizer.decode(result.tokens, skip_special_tokens=True),
                'answer': item['answer'],
            }, ensure_ascii=False) + '\n')
    n = len(examples)
    accuracy = correct / n
    z = 1.96
    center = (accuracy + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((accuracy * (1 - accuracy) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return {'accuracy': accuracy, 'accuracy_low': center - half, 'accuracy_high': center + half,
            'eval_n': n, 'eval_truncated_rate': 1 - ended / n}


def run(a):
    begin = time.perf_counter()
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite run: {a.output}')
    a.output.mkdir(parents=True, exist_ok=True)
    write_json(a.output / 'status.json', {'status': 'loading'})
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, weak, tokenizer, eos = load_models(a)
    train, test, data_manifest = load_examples(a, tokenizer)
    if a.method == 'learned':
        scorer_info = json.loads((a.scorer_path / 'scorer.json').read_text())
        if set(x['id'] for x in train) & set(scorer_info['excluded_question_ids']):
            raise ValueError('Policy training pool overlaps scorer label pool')
    sources = {f'w2s/{p.name}': hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(Path(__file__).parent.glob('*.py'))}
    manifest = {
        'kind': ('synthetic_smoke' if a.smoke else 'gsm8k_development_preflight'
                 if getattr(a, 'development_eval', False) else 'gsm8k_benchmark'), 'args': vars(a),
        'packages': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'peft', 'datasets']},
        'data': data_manifest, 'source_sha256': sources,
        'strong_commit': getattr(model.config, '_commit_hash', None),
        'weak_commit': getattr(weak.config, '_commit_hash', None) if weak else None,
        'device': str(next(model.parameters()).device),
        'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'gpu_memory_gib': torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else None,
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'train_ids': [x['id'] for x in train], 'test_ids': [x['id'] for x in test],
        'sample_sha256': hashlib.sha256(json.dumps([train, test], sort_keys=True).encode()).hexdigest(),
        'budget_definition': 'new exploration tokens incl EOS, discarded and truncated; eval reported separately',
        'loss': ('same-parent four-sibling clipped GRPO; main excluded; beta=0; suffix-only'
                 if getattr(a, 'sibling_groups', False) else
                 'question-normalized clipped GRPO; beta=0; one optimizer update/group; suffix-only for branches'),
        'limitations': ['branch outcomes correlated', 'allocation not differentiated', 'equal tokens are not equal FLOPs'],
    }
    try:
        manifest['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        manifest['git_commit'] = None
    write_json(a.output / 'manifest.json', manifest)
    ledger = Ledger(a.total_tokens)
    backend = Backend(model, ledger, eos, a.seed)
    collector = Collector(backend, weak, a)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.learning_rate, weight_decay=0)
    train_start = time.perf_counter()
    setup_seconds = train_start - begin
    training_seconds = 0.0
    groups, updates = 0, 0
    fields = ['method', 'seed', 'kind', 'rollout_tokens', 'total_generated_tokens', 'eval_tokens',
              'accuracy', 'accuracy_low', 'accuracy_high', 'eval_n', 'eval_truncated_rate',
              'wall_seconds', 'end_to_end_seconds', 'setup_seconds', 'training_seconds',
              'generation_seconds', 'scoring_seconds', 'strong_forward_tokens', 'weak_forward_tokens',
              'train_forward_tokens', 'train_loss_tokens', 'groups', 'updates', 'peak_cuda_gb']
    with (a.output / 'metrics.csv').open('w', newline='', encoding='utf-8') as metrics, \
            (a.output / 'train.jsonl').open('w', encoding='utf-8') as log:
        writer = csv.DictWriter(metrics, fieldnames=fields)
        writer.writeheader()

        def checkpoint():
            result = evaluate(a, backend, tokenizer, test, a.output / 'eval.jsonl', ledger.rollout_tokens)
            row = dict(method=a.method, seed=a.seed, kind=manifest['kind'], **result,
                       **{k: v for k, v in asdict(ledger).items() if k != 'limit'},
                       total_generated_tokens=ledger.total_generated_tokens,
                       wall_seconds=time.perf_counter() - train_start,
                       end_to_end_seconds=time.perf_counter() - begin, setup_seconds=setup_seconds,
                       training_seconds=training_seconds, generation_seconds=backend.generation_seconds,
                       scoring_seconds=backend.scoring_seconds, groups=groups, updates=updates,
                       peak_cuda_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0)
            writer.writerow(row)
            metrics.flush()
            print(json.dumps(row), flush=True)
            model.save_pretrained(a.output / f'adapter_tokens_{ledger.rollout_tokens}')
            write_json(a.output / 'status.json', {'status': 'running', 'rollout_tokens': ledger.rollout_tokens})

        checkpoint()
        while ledger.rollout_tokens < a.total_tokens:
            ledger.limit = min(a.total_tokens, ledger.rollout_tokens + a.eval_every_tokens)
            while ledger.remaining:
                backend.sync()
                start = time.perf_counter()
                item = train[groups % len(train)]
                before = ledger.rollout_tokens
                samples, metadata = collector.collect(item['prompt'])
                if ledger.rollout_tokens == before:
                    raise RuntimeError('Collector made no budget progress')
                rewards = [reward(a, tokenizer, s.completion, item['answer']) for s in samples]
                incomplete = getattr(a, 'sibling_groups', False) and len(samples) != a.group_size
                metadata['incomplete_group'] = incomplete
                stats = update(model, optimizer, [] if incomplete else samples, [] if incomplete else rewards, ledger, a.clip)
                backend.sync()
                training_seconds += time.perf_counter() - start
                groups += 1
                updates += int(stats['updated'])
                entry = dict(group=groups, example_id=item['id'], rollout_tokens=ledger.rollout_tokens,
                             rewards=rewards, loss_tokens=[s.loss_tokens for s in samples],
                             train_starts=[s.train_start for s in samples],
                             completion_lengths=[len(s.completion) for s in samples],
                             completion_token_ids=[s.completion for s in samples],
                             ended=[s.ended for s in samples], **metadata, **stats)
                log.write(json.dumps(entry) + '\n')
                log.flush()
                if groups % 10 == 0:
                    print(f'group={groups} tokens={ledger.rollout_tokens}/{a.total_tokens} updates={updates}', flush=True)
            checkpoint()
    if tokenizer:
        tokenizer.save_pretrained(a.output / 'tokenizer')
    write_json(a.output / 'status.json', {'status': 'completed', 'rollout_tokens': ledger.rollout_tokens,
                                        'total_generated_tokens': ledger.total_generated_tokens, 'updates': updates})


if __name__ == '__main__':
    args = arguments()
    try:
        run(args)
    except Exception as error:
        # Only update a run created by this invocation, never a pre-existing run.
        if not isinstance(error, FileExistsError) and args.output.exists():
            write_json(args.output / 'status.json', {'status': 'failed', 'error': str(error)})
        raise
