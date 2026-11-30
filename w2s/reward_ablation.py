"""Outcome-informed reward calibration, not an online controller trial."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch

from .answers import verify_rational
from .backend import Backend
from .candidates import step_candidates
from .core import Ledger
from .gpu_admission import admit_gpu
from .gpu_queue import atomic_json
from .hard_math_rl import checked_update, load
from .process_progress import ProcessProgress
from .rollout import Sample
from .train import sequence_logps

ARMS = ('proxy', 'proxy_mixed', 'proxy_grad', 'proxy_both', 'static_random')


def snapshot(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def restore(model, initial):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad:
                p.copy_(initial[name])
    model.zero_grad(set_to_none=True)
    model.eval()


def displacement_dot(model, initial, reference):
    return math.fsum(float(torch.sum((p.detach().cpu().double()-initial[n].double())
                                    *reference[n].double()))
                     for n, p in model.named_parameters() if p.requires_grad)


def scales_from(records):
    if not records:
        raise ValueError('Need calibration records independent of validation')
    return dict(phi=max(math.sqrt(statistics.mean(r['phi']**2 for r in records)), 1e-8),
                grad=max(math.sqrt(statistics.mean(r['grad_norm']**2 for r in records)), 1e-8),
                cost=max(statistics.median(r['suffix_tokens'] for r in records), 1))


def score_record(record, scales, arm):
    if arm not in ARMS or arm == 'static_random':
        raise ValueError('Use a fixed random draw for static_random')
    value = record['phi']/scales['phi'] - .1*record['suffix_tokens']/scales['cost']
    if arm in ('proxy_mixed', 'proxy_both'):
        value += .25*4*record['success_rate']*(1-record['success_rate'])
    if arm in ('proxy_grad', 'proxy_both'):
        value += .25*record['grad_norm']/scales['grad']
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite selection score')
    return value


def choose(records, scales, arm, rng):
    if arm == 'static_random':
        return rng.randrange(len(records))
    return max(range(len(records)), key=lambda i: (score_record(records[i], scales, arm), -i))


def new_optimizer(model, lr):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.)


def candidate_update(model, initial, reference, samples, rewards, ledger, lr):
    restore(model, initial)
    optimizer = new_optimizer(model, lr)
    try:
        stats = checked_update(model, optimizer, samples, rewards, ledger)
        stats['phi'] = displacement_dot(model, initial, reference)
        if not math.isfinite(stats['phi']):
            raise FloatingPointError('Nonfinite displacement proxy')
        return stats
    finally:
        restore(model, initial)
        del optimizer


def reference_gradient(model, backend, examples, cap, verify, ledger, persist):
    """Ascent gradient of expected reward, with independent leave-one-out baseline."""
    model.zero_grad(set_to_none=True)
    normalizer = 4*len(examples)
    maximum = 0.
    try:
        for item in examples:
            draws = backend.sample(item['prompt'], 4, cap)
            if len(draws) != 4:
                raise ValueError('Reference sampling budget exhausted')
            samples = [Sample(item['prompt'], d.tokens, 0, d.logps, d.ended) for d in draws]
            results = [verify(s.completion, item['answer']) for s in samples]
            rewards = [v['reward'] for v in results]
            persist(dict(kind='reference', example_id=item['id'], samples=[asdict(s) for s in samples],
                         rewards=rewards, verification=results))
            model.train()
            for sample, reward in zip(samples, rewards):
                new = sequence_logps(model, sample)
                old = torch.tensor(sample.old_logps, device=new.device, dtype=new.dtype)
                delta = (new.detach()-old).abs()
                maximum = max(maximum, float(delta.max()))
                if maximum > .1 or float(delta.quantile(.99)) > .02:
                    raise FloatingPointError('Reference sampling log-probability audit failed')
                advantage = reward - (sum(rewards)-reward)/3
                # Sum, not token mean: score-function gradient of sequence correctness.
                (advantage*new.sum()/normalizer).backward()
                ledger.train_forward_tokens += len(sample.prompt)+len(sample.completion)
                ledger.train_loss_tokens += sample.loss_tokens
            model.eval()
        reference = {n: (p.grad.detach().cpu().clone() if p.grad is not None else torch.zeros_like(p, device='cpu'))
                     for n, p in model.named_parameters() if p.requires_grad}
        norm = math.sqrt(math.fsum(float(v.double().square().sum()) for v in reference.values()))
        if not math.isfinite(norm):
            raise FloatingPointError('Nonfinite reference gradient')
        return reference, dict(norm=norm, max_logp_delta=maximum, informative=norm>0.)
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()


def collect_pool(backend, tokenizer, item, cap, smoke):
    main = backend.sample(item['prompt'], 1, cap)[0]
    options = dict(first=4, gap=4, tail=4) if smoke else {}
    candidates = step_candidates(main.tokens, tokenizer, ended=main.ended, maximum=2, **options)
    nodes = [0] + [c['node'] for c in candidates if c['node'] > 0]
    groups = []
    for node in nodes:
        prefix = main.tokens[:node]
        draws = backend.sample(item['prompt']+prefix, 4, cap-node)
        if len(draws) != 4:
            raise ValueError('Incomplete candidate group')
        groups.append([Sample(item['prompt'], prefix+d.tokens, node, d.logps, d.ended) for d in draws])
    return main, nodes, groups


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    progress = ProcessProgress('reward', args.blocks)
    state = dict(status='loading', scope='oracle_reward_calibration', blocks_completed=0, blocks=args.blocks)
    def save(**kw):
        state.update(kw, wall_seconds=time.perf_counter()-started)
        atomic_json(args.output/'status.json', state)
        progress.update(dict(state, rollout_tokens=state.get('blocks_completed', 0),
                             phase='development_evaluation',
                             evaluation_processed=state.get('processed', 0),
                             evaluation_target=state.get('target', args.blocks)))
    save()
    engine = None
    try:
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        args.method = 'grpo'
        model, _, tokenizer, eos, train, dev, data = load(args)
        random.Random(args.seed).shuffle(train)
        random.Random(args.seed+71).shuffle(dev)
        needed = args.reference_questions+args.calibration_blocks+args.blocks
        if len(train) < needed or len(dev) < args.blocks*args.eval_limit:
            raise ValueError('Need disjoint reference/calibration/train and per-block evaluation questions')
        reference_examples = train[:args.reference_questions]
        calibration = train[args.reference_questions:args.reference_questions+args.calibration_blocks]
        validation = train[args.reference_questions+args.calibration_blocks:needed]
        if set(r['id'] for r in train)&set(r['id'] for r in dev):
            raise ValueError('Training/development identity overlap')
        if ({r['problem_sha256'] for r in train if 'problem_sha256' in r}
                & {r['problem_sha256'] for r in dev if 'problem_sha256' in r}):
            raise ValueError('Training/development content overlap')
        if data['contract'] == 'B':
            from .sympy_verifier import SymbolicVerifier
            engine = SymbolicVerifier()
        def verify(tokens, answer):
            if args.smoke:
                return dict(reward=float(sum(tokens)%2 == 0), status='synthetic_parity')
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            result = engine.verify(text, answer) if engine else verify_rational(text, answer)
            if result.status in ('verifier_error', 'timeout', 'unknown'):
                raise RuntimeError('Unresolved verifier result; no implicit zero reward')
            return dict(reward=float(result.reward), **asdict(result))
        initial = snapshot(model)
        reference_ledger = Ledger(args.reference_questions*4*args.max_new_tokens)
        sampling_ledger = Ledger((args.calibration_blocks+args.blocks)*13*args.max_new_tokens)
        score_ledger, evaluation_ledger, update_ledger = Ledger(0), Ledger(0), Ledger(0)
        sample_backend = Backend(model, sampling_ledger, eos, args.seed+1)
        eval_backend = Backend(model, evaluation_ledger, eos, args.seed+2)
        ref_backend = Backend(model, reference_ledger, eos, args.seed+3)
        manifest = dict(kind='synthetic_plumbing_only' if args.smoke else 'oracle_reward_calibration',
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            arms=list(ARMS), weights=dict(mixed=.25, gradient=.25, length=.1),
            formula='phi/s_phi + a*4*p_hat*(1-p_hat) + b*grad/s_grad - 0.1*suffix_tokens/s_cost',
            phi='independent reference reward ascent gradient dot actual fresh-AdamW displacement',
            actor_reward='verified binary correctness, unchanged; same-parent GRPO',
            reference_ids=[r['id'] for r in reference_examples], calibration_ids=[r['id'] for r in calibration],
            validation_ids=[r['id'] for r in validation], eval_ids=[r['id'] for r in dev[:args.blocks*args.eval_limit]],
            learning_rate=args.learning_rate, optimizer='fresh AdamW state, zero decay; clip norm 1',
            limitations=['Outcome-informed oracle selector, not a deployable small controller',
                'Equal complete candidate-pool generation charged to every arm, including rejected samples',
                'One real update per independent block from the same base checkpoint; screening, not a power claim',
                'Reference/calibration data collection and gradient computation costs are additional',
                'No success/mixed-rate gate; zero reference gradient reported as uninformative'])
        atomic_json(args.output/'manifest.json', manifest)
        with (args.output/'samples.jsonl').open('x', encoding='utf-8') as raw:
            def persist(row):
                raw.write(json.dumps(row)+'\n'); raw.flush()
            save(phase='reference_gradient', processed=0, target=args.reference_questions)
            tick = time.perf_counter()
            reference, reference_stats = reference_gradient(model, ref_backend, reference_examples,
                args.max_new_tokens, verify, reference_ledger, persist)
            reference_seconds = time.perf_counter()-tick
            restore(model, initial)
            calibration_records, blocks, arm_results = [], [], {a: [] for a in ARMS}
            scales = None
            calibration_tokens = validation_tokens = 0
            scoring_seconds = update_seconds = evaluation_seconds = 0.
            def evaluate(pool, label):
                nonlocal evaluation_seconds
                tick = time.perf_counter(); before = evaluation_ledger.eval_tokens
                outcomes = []
                save(phase='independent_evaluation', processed=0, target=len(pool), current_eval=label)
                for offset in range(0, len(pool), args.eval_batch_size):
                    part = pool[offset:offset+args.eval_batch_size]
                    draws = eval_backend.greedy_batch([r['prompt'] for r in part], args.eval_max_new_tokens)
                    for item, draw in zip(part, draws):
                        result = verify(draw.tokens, item['answer'])
                        outcomes.append(dict(id=item['id'], correct=result['reward'], ended=draw.ended))
                        persist(dict(kind='evaluation', label=label, example_id=item['id'],
                                     tokens=draw.tokens, ended=draw.ended, verification=result))
                    save(processed=min(offset+len(part), len(pool)))
                elapsed = time.perf_counter()-tick; evaluation_seconds += elapsed
                return dict(accuracy=statistics.mean(r['correct'] for r in outcomes), outcomes=outcomes,
                            generated_tokens=evaluation_ledger.eval_tokens-before, seconds=elapsed)
            for index, item in enumerate(calibration+validation):
                is_calibration = index < len(calibration)
                block_index = index-len(calibration)
                restore(model, initial)
                save(phase='calibration_sampling' if is_calibration else 'validation_sampling',
                     processed=index, target=len(calibration)+len(validation))
                before = sampling_ledger.rollout_tokens
                main, nodes, groups = collect_pool(sample_backend, tokenizer, item, args.max_new_tokens, args.smoke)
                generated = sampling_ledger.rollout_tokens-before
                records, group_rewards = [], []
                for node, samples in zip(nodes, groups):
                    verification = [verify(s.completion, item['answer']) for s in samples]
                    rewards = [r['reward'] for r in verification]; group_rewards.append(rewards)
                    persist(dict(kind='candidate', calibration=is_calibration, example_id=item['id'], node=node,
                        main=asdict(main), samples=[asdict(s) for s in samples], verification=verification))
                    tick = time.perf_counter()
                    stats = candidate_update(model, initial, reference, samples, rewards, score_ledger, args.learning_rate)
                    scoring_seconds += time.perf_counter()-tick
                    records.append(dict(node=node, success_rate=statistics.mean(rewards),
                        mixed=0 < sum(rewards) < 4, suffix_tokens=sum(s.loss_tokens for s in samples), **stats))
                if is_calibration:
                    calibration_records.extend(records); calibration_tokens += generated
                    if index+1 == len(calibration):
                        scales = scales_from(calibration_records)
                        atomic_json(args.output/'calibration.json', dict(records=calibration_records, scales=scales))
                    continue
                validation_tokens += generated
                choices = {a: choose(records, scales, a, random.Random(args.seed+1000+block_index)) for a in ARMS}
                eval_pool = dev[block_index*args.eval_limit:(block_index+1)*args.eval_limit]
                restore(model, initial)
                baseline = evaluate(eval_pool, f'block{block_index}/base')
                evaluated = {}
                for choice in sorted(set(choices.values())):
                    restore(model, initial)
                    optimizer = new_optimizer(model, args.learning_rate)
                    tick = time.perf_counter()
                    stats = checked_update(model, optimizer, groups[choice], group_rewards[choice], update_ledger)
                    update_seconds += time.perf_counter()-tick
                    expected_phi = displacement_dot(model, initial, reference)
                    if not math.isclose(expected_phi, records[choice]['phi'], rel_tol=1e-5, abs_tol=1e-10):
                        raise FloatingPointError('Real versus scored optimizer displacement mismatch')
                    result = evaluate(eval_pool, f'block{block_index}/node{nodes[choice]}') if stats['updated'] else dict(baseline, shared_no_update=True)
                    evaluated[choice] = dict(result, update=stats)
                    del optimizer
                for arm, choice in choices.items():
                    result = evaluated[choice]
                    arm_results[arm].append(dict(block=block_index, selected_node=nodes[choice],
                        accuracy=result['accuracy'], baseline_accuracy=baseline['accuracy'],
                        accuracy_delta=result['accuracy']-baseline['accuracy'], outcomes=result['outcomes'],
                        standalone_eval_tokens=result['generated_tokens'], updated=result['update']['updated']))
                block = dict(block=block_index, example_id=item['id'], generated_tokens=generated,
                             records=records, choices=choices, baseline=baseline, evaluated=evaluated)
                blocks.append(block)
                atomic_json(args.output/f'block_{block_index}.json', block)
                save(blocks_completed=block_index+1, processed=block_index+1, target=args.blocks)
            summary = dict(scope=manifest['kind'], reference=reference_stats, scales=scales,
                calibration_generated_tokens=calibration_tokens, common_training_generated_tokens=validation_tokens,
                per_arm={a: dict(accuracy=statistics.mean(r['accuracy'] for r in rows),
                    accuracy_delta=statistics.mean(r['accuracy_delta'] for r in rows),
                    evaluation_questions=sum(len(r['outcomes']) for r in rows),
                    charged_training_generated_tokens=validation_tokens, records=rows) for a, rows in arm_results.items()},
                costs=dict(reference=asdict(reference_ledger), candidate_collection=asdict(sampling_ledger),
                    proxy_backwards=asdict(score_ledger), real_updates=asdict(update_ledger),
                    evaluation=asdict(evaluation_ledger), reference_seconds=reference_seconds,
                    scoring_seconds=scoring_seconds, update_seconds=update_seconds, evaluation_seconds=evaluation_seconds,
                    sampling_seconds=sample_backend.generation_seconds,
                    actual_total_generated_tokens=reference_ledger.rollout_tokens+sampling_ledger.rollout_tokens+evaluation_ledger.eval_tokens),
                n_blocks=args.blocks, no_controller_training=True, all_constant_groups_retained=True,
                weights=manifest['weights'], wall_seconds=time.perf_counter()-started,
                peak_cuda_gib=0. if args.smoke else torch.cuda.max_memory_allocated()/2**30)
            atomic_json(args.output/'summary.json', summary)
            save(status='completed', common_training_generated_tokens=validation_tokens, summary='summary.json')
            return summary
    except BaseException as error:
        save(status='failed', error=type(error).__name__, reason=str(error))
        raise
    finally:
        if engine is not None:
            engine.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', type=Path)
    p.add_argument('--data-manifest', type=Path)
    p.add_argument('--seed', type=int, default=20261127)
    p.add_argument('--blocks', type=int, default=4)
    p.add_argument('--calibration-blocks', type=int, default=4)
    p.add_argument('--reference-questions', type=int, default=8)
    p.add_argument('--eval-limit', type=int, default=64)
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--eval-max-new-tokens', type=int, default=2048)
    p.add_argument('--eval-batch-size', type=int, default=8)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if min(args.blocks, args.calibration_blocks, args.reference_questions, args.eval_limit,
           args.max_new_tokens, args.eval_max_new_tokens, args.eval_batch_size) <= 0:
        p.error('Counts must be positive')
    if not args.smoke and (args.model is None or args.data_manifest is None):
        p.error('Real trial requires a local model and data manifest')
    if args.smoke:
        run(args)
    else:
        with admit_gpu([args.output, args.data_manifest]):
            run(args)


if __name__ == '__main__':
    main()
