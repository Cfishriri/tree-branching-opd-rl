"""Frozen strong-model branches for prefix-only node value supervision."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backend import Backend
from .core import Ledger, candidate_nodes, exact_reward, teachability
from .data import load_examples
from .gpu_queue import atomic_json


def stratified_nodes(nodes, count, rng):
    count = min(count, len(nodes))
    groups = [nodes[i * len(nodes) // count:(i + 1) * len(nodes) // count] for i in range(count)]
    return [(rng.choice(group), 1 / len(group)) for group in groups]


def collect_question(backend, weak, item, split, args, rng, reward):
    before = backend.ledger.rollout_tokens
    main = backend.sample(item['prompt'], 1, args.max_new_tokens)[0]
    main_reward = reward(main.tokens, item['answer'])
    nodes = candidate_nodes(len(main.tokens) - int(main.ended), args.node_stride, 8, args.min_suffix)
    weak_lp = backend.weak_logps(weak, item['prompt'], main.tokens[:max(nodes)]) if nodes else []
    scores = dict(zip(nodes, teachability(main.logps[:max(nodes)], weak_lp, nodes, args.score_window))) if nodes else {}
    records = []
    for n, probability in stratified_nodes(nodes, args.nodes, rng):
        branches = backend.sample(item['prompt'] + main.tokens[:n], args.branches, args.max_new_tokens - n)
        assert len(branches) == args.branches
        rewards = [reward(main.tokens[:n] + b.tokens, item['answer']) for b in branches]
        group = [main_reward] + rewards
        records.append({
            'example_id': item['id'], 'split': split,
            'features': {'prompt_tokens': item['prompt'], 'prefix_tokens': main.tokens[:n],
                         'node': n, 'remaining_limit': args.max_new_tokens - n},
            'labels': {'branch_success_rate': sum(rewards) / len(rewards),
                       'mixed_group': int(min(group) < max(group)),
                       'branch_generated_tokens': sum(len(b.tokens) for b in branches)},
            'baseline_weak_gap': scores[n],
            'baseline_entropy': sum(main.entropies[max(0, n - args.score_window):n]) / min(n, args.score_window),
            'selection_probability': probability, 'candidate_nodes': nodes,
            'evidence': {'main_reward': main_reward, 'branch_rewards': rewards,
                         'suffix_tokens': [b.tokens for b in branches], 'ended': [b.ended for b in branches]},
        })
    total = backend.ledger.rollout_tokens - before
    assert total == len(main.tokens) + sum(r['labels']['branch_generated_tokens'] for r in records)
    question = dict(example_id=item['id'], split=split, main_tokens=main.tokens,
                    main_reward=main_reward, main_ended=main.ended, answer=item['answer'],
                    nodes_collected=len(records), generated_tokens=total)
    return question, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    assets = json.loads(Path(plan['assets']).read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status_path = a.output / 'status.json'
    atomic_json(status_path, dict(status='loading'))
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Frozen label collection requires BF16 CUDA')
        torch.manual_seed(31415)
        torch.backends.cuda.matmul.allow_tf32 = False
        strong_path, weak_path = [assets['models'][name]['path'] for name in ['strong', 'weak']]
        tokenizer = AutoTokenizer.from_pretrained(strong_path, local_files_only=True)
        other = AutoTokenizer.from_pretrained(weak_path, local_files_only=True)
        assert tokenizer.get_vocab() == other.get_vocab()
        models = [AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                  torch_dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True
                  ).to('cuda').requires_grad_(False).eval() for path in [strong_path, weak_path]]
        strong, weak = models
        source_argv = plan['jobs'][0]['argv']
        data_dir = Path(source_argv[source_argv.index('--data-dir') + 1])
        args = SimpleNamespace(smoke=False, data_dir=data_dir, data_revision=assets['data_revision'],
                               data_seed=123, max_prompt_tokens=512, train_size=1088, eval_size=1,
                               max_new_tokens=512, node_stride=32, min_suffix=32, score_window=32,
                               nodes=4, branches=4)
        all_train, _, data_info = load_examples(args, tokenizer)
        items = all_train[1024:1088]
        excluded = {x['id'] for x in all_train[:1024]}
        assert len(items) == 64 and not excluded.intersection(x['id'] for x in items)
        split_rng = random.Random(2718)
        indices = list(range(64))
        split_rng.shuffle(indices)
        validation = set(indices[:16])
        maximum_tokens = len(items) * (1 + args.nodes * args.branches) * args.max_new_tokens
        ledger = Ledger(maximum_tokens)
        eos = strong.generation_config.eos_token_id
        backend = Backend(strong, ledger, [eos] if isinstance(eos, int) else eos or [], 31415)
        manifest = dict(kind='node_value_labels', teacher='frozen base, no optimizer',
                        seed=31415, split_seed=2718, assets=assets, data=data_info,
                        question_ids=[x['id'] for x in items],
                        validation_ids=[items[i]['id'] for i in sorted(validation)],
                        excluded_pilot_questions=1024, max_generated_tokens=maximum_tokens,
                        args=vars(args), feature_contract='Only features may be supplied to value scorer; labels/evidence are targets',
                        packages={n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'datasets']},
                        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))})
        atomic_json(a.output / 'manifest.json', json.loads(json.dumps(manifest, default=str)))
        rng, count, mixed = random.Random(31416), 0, 0
        reward = lambda tokens, answer: exact_reward(tokenizer.decode(tokens, skip_special_tokens=True), answer)
        with (a.output / 'nodes.jsonl').open('x') as nodes_file, (a.output / 'questions.jsonl').open('x') as questions_file:
            for i, item in enumerate(items):
                question, records = collect_question(backend, weak, item, 'validation' if i in validation else 'train', args, rng, reward)
                for record in records:
                    nodes_file.write(json.dumps(record) + '\n')
                questions_file.write(json.dumps(question) + '\n')
                nodes_file.flush()
                questions_file.flush()
                count += len(records)
                mixed += sum(r['labels']['mixed_group'] for r in records)
                status = dict(status='running', questions=i + 1, nodes=count, mixed_groups=mixed,
                              generated_tokens=ledger.rollout_tokens, max_generated_tokens=maximum_tokens,
                              wall_seconds=time.perf_counter() - started, ledger=asdict(ledger))
                atomic_json(status_path, status)
                print(json.dumps(status), flush=True)
        assert ledger.rollout_tokens <= maximum_tokens and ledger.eval_tokens == 0
        status['status'] = 'completed'
        atomic_json(status_path, status)
    except Exception as error:
        atomic_json(status_path, dict(status='failed', error=str(error)))
        raise


if __name__ == '__main__':
    main()
