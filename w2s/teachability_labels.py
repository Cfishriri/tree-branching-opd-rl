"""Four-sibling GRPO opportunity labels from a frozen policy; no teacher answers as inputs."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backend import Backend
from .collect_labels import stratified_nodes
from .core import Ledger, candidate_nodes, exact_reward
from .data import load_examples
from .gpu_queue import atomic_json


def mixed_probability(p, branches=4):
    return 1 - p ** branches - (1 - p) ** branches


def branch_labels(rewards, lengths):
    if len(rewards) != 4 or len(lengths) != 4 or any(r not in (0, 1) for r in rewards):
        raise ValueError('Require exactly four binary-reward siblings')
    return dict(mixed_group=int(min(rewards) < max(rewards)),
                successes=int(sum(rewards)), trials=4, branch_success_rate=sum(rewards) / 4,
                branch_generated_tokens=sum(lengths))


def strong_features(main, node, window, max_new, vocab_size):
    start = max(0, node - window)
    return [sum(main.entropies[start:node]) / (node - start) / math.log(vocab_size),
            sum(main.max_probs[start:node]) / (node - start), node / max_new]


def collect_question(backend, item, split, args, rng, reward):
    before = backend.ledger.rollout_tokens
    main = backend.sample(item['prompt'], 1, args.max_new_tokens)[0]
    nodes = candidate_nodes(len(main.tokens) - int(main.ended), args.node_stride,
                            args.max_candidates, args.min_suffix)
    records = []
    for node, probability in stratified_nodes(nodes, args.nodes, rng):
        draws = backend.sample(item['prompt'] + main.tokens[:node], 4, args.max_new_tokens - node)
        rewards = [reward(main.tokens[:node] + d.tokens, item['answer']) for d in draws]
        labels = branch_labels(rewards, [len(d.tokens) for d in draws])
        records.append(dict(
            example_id=item['id'], split=split,
            features=dict(prompt_tokens=item['prompt'], prefix_tokens=main.tokens[:node], node=node,
                          remaining_limit=args.max_new_tokens - node,
                          strong_features=strong_features(main, node, args.score_window, args.max_new_tokens,
                                                          backend.model.config.vocab_size)),
            labels=labels, selection_probability=probability, candidate_nodes=nodes,
            evidence=dict(branch_rewards=rewards, suffix_tokens=[d.tokens for d in draws],
                          ended=[d.ended for d in draws]),
        ))
    generated = backend.ledger.rollout_tokens - before
    assert generated == len(main.tokens) + sum(r['labels']['branch_generated_tokens'] for r in records)
    question = dict(example_id=item['id'], split=split, main_tokens=main.tokens, main_ended=main.ended,
                    main_reward=reward(main.tokens, item['answer']), answer=item['answer'],
                    nodes_collected=len(records), generated_tokens=generated)
    return question, records


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    status_path = args.output / 'status.json'
    started = time.perf_counter()
    atomic_json(status_path, dict(status='loading', phase='frozen_14b_labels'))
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Label collection requires a BF16 CUDA GPU')
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        tokenizer = AutoTokenizer.from_pretrained(args.strong_model, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.strong_model, local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True
                ).to('cuda').requires_grad_(False).eval()
        data_args = SimpleNamespace(smoke=False, data_dir=args.data_dir, data_revision='local',
                        data_seed=args.data_seed, max_prompt_tokens=2048,
                        train_size=args.train_offset + args.questions, eval_size=1)
        all_items, _, data_info = load_examples(data_args, tokenizer)
        items = all_items[args.train_offset:]
        indices = list(range(len(items)))
        random.Random(args.split_seed).shuffle(indices)
        split_lookup = {index: ('train' if rank < len(items) * .75 else
                              'validation' if rank < len(items) * .875 else 'test')
                        for rank, index in enumerate(indices)}
        limit = args.questions * (1 + args.nodes * 4) * args.max_new_tokens
        ledger = Ledger(limit)
        eos = model.generation_config.eos_token_id
        backend = Backend(model, ledger, [eos] if isinstance(eos, int) else eos or [], args.seed)
        manifest = dict(kind='four_sibling_teachability_labels', args=vars(args), data=data_info,
            teacher='frozen base; no optimizer', question_ids=[x['id'] for x in items],
            splits={s: [items[i]['id'] for i in indices if split_lookup[i] == s]
                    for s in ['train', 'validation', 'test']}, max_generated_tokens=limit,
            label_definition='mixed among four fresh siblings only; main reward excluded',
            feature_contract='Only features permitted; labels/evidence/answer are not model inputs',
            strong_feature_schema=['past_window_entropy_div_log_vocab', 'past_window_max_probability',
                                   'node_div_response_cap'],
            sampling='unwarped temperature=1 categorical; independent sibling RNG draws',
            gpu=torch.cuda.get_device_name(), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(Path(__file__).parent.glob('*.py'))})
        atomic_json(args.output / 'manifest.json', json.loads(json.dumps(manifest, default=str)))
        rng = random.Random(args.seed + 1)
        reward = lambda tokens, answer: exact_reward(tokenizer.decode(tokens, skip_special_tokens=True), answer)
        count = mixed = truncated = branches = main_truncated = 0
        sampling_started = time.perf_counter()
        with (args.output / 'questions.jsonl').open('x') as qfile, (args.output / 'nodes.jsonl').open('x') as nfile:
            for i, item in enumerate(items):
                question, records = collect_question(backend, item, split_lookup[i], args, rng, reward)
                qfile.write(json.dumps(question) + '\n')
                for record in records:
                    nfile.write(json.dumps(record) + '\n')
                    count += 1
                    mixed += record['labels']['mixed_group']
                    branches += 4
                    truncated += sum(not ended for ended in record['evidence']['ended'])
                main_truncated += int(not question['main_ended'])
                qfile.flush()
                nfile.flush()
                elapsed = time.perf_counter() - sampling_started
                status = dict(status='running', phase='frozen_14b_labels', questions=i + 1,
                    target_questions=args.questions, nodes=count, mixed_groups=mixed,
                    branches=branches, truncated_branches=truncated, main_truncated=main_truncated,
                    generated_tokens=ledger.rollout_tokens, max_generated_tokens=limit, ledger=asdict(ledger),
                    generation_seconds=backend.generation_seconds, sampling_seconds=elapsed,
                    wall_seconds=time.perf_counter() - started,
                    remaining_seconds_estimate=elapsed / (i + 1) * (len(items) - i - 1),
                    peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30)
                atomic_json(status_path, status)
                print(json.dumps(status), flush=True)
        assert ledger.eval_tokens == 0
        status['status'] = 'completed'
        atomic_json(status_path, status)
    except Exception as error:
        atomic_json(status_path, dict(status='failed', error=str(error)))
        raise


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strong-model', required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--questions', type=int, default=512)
    parser.add_argument('--train-offset', type=int, default=0)
    parser.add_argument('--nodes', type=int, default=4)
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--node-stride', type=int, default=64)
    parser.add_argument('--min-suffix', type=int, default=128)
    parser.add_argument('--max-candidates', type=int, default=16)
    parser.add_argument('--score-window', type=int, default=32)
    parser.add_argument('--seed', type=int, default=31415)
    parser.add_argument('--data-seed', type=int, default=123)
    parser.add_argument('--split-seed', type=int, default=2718)
    args = parser.parse_args()
    if min(args.questions, args.nodes, args.node_stride, args.min_suffix, args.max_candidates, args.score_window) < 1:
        parser.error('Counts must be positive')
    if args.train_offset < 0 or args.max_new_tokens < args.node_stride + args.min_suffix:
        parser.error('Invalid offset or response length')
    return args


if __name__ == '__main__':
    run(arguments())
