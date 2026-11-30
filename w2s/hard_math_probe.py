"""Frozen G1 single-chain and G2 uniformly sampled four-sibling probes."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .answers import verify_rational
from .backend import Backend
from .candidates import VERSION as CANDIDATE_VERSION, step_candidates
from .core import Ledger, candidate_nodes
from .data import load_math_partition
from .gpu_admission import PROJECT, admit_gpu
from .gpu_queue import atomic_json


def wilson(successes, count, *, one_sided=False):
    if not count:
        return [0., 1.]
    z = 1.6448536269514722 if one_sided else 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0., center - radius), min(1., center + radius)]


def cluster_interval(values, *, seed=20261125, replicates=10000):
    if not values:
        return [0., 1.]
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.concatenate([values[rng.integers(0, len(values), (min(1000, replicates - start), len(values)))].mean(1)
                            for start in range(0, replicates, 1000)])
    return np.quantile(means, [.025, .975]).tolist()


def probe_summary(records, stage):
    count = len(records)
    if not count:
        raise ValueError('Probe must contain questions')
    if len({r['example_id'] for r in records}) != count:
        raise ValueError('Probe requires distinct question IDs')
    for row in records:
        if stage == 'g2':
            chosen = [b['node'] for b in row['branches']]
            if len(chosen) != min(2, len(row['candidates'])) or len(set(chosen)) != len(chosen):
                raise ValueError('G2 requires distinct min(2, candidates) sampled nodes')
            if not set(chosen).issubset({c['node'] for c in row['candidates']}):
                raise ValueError('Sampled node is outside candidate pool')
        for branch in row['branches']:
            if len(branch['ended']) != 4 or len(branch['verification_states']) != 4:
                raise ValueError('Every sampled node requires four complete siblings')
            states = branch['verification_states']
            if not set(states).issubset({'correct', 'incorrect', 'format_invalid', 'verifier_error', 'timeout', 'unknown'}):
                raise ValueError('Unknown verification state')
            if not set(states).intersection({'verifier_error', 'timeout', 'unknown'}):
                mixed = int(any(s == 'correct' for s in states) and any(s != 'correct' for s in states))
                if branch['mixed'] != mixed:
                    raise ValueError('Stored mixed label disagrees with verifier states')
    multi = sum(len(r['candidates']) >= 2 for r in records)
    no_nodes = sum(not r['candidates'] for r in records)
    invalid = sum(r['verification']['status'] == 'format_invalid' for r in records)
    main_truncated = sum(not r['main_ended'] for r in records)
    unresolved = sum(r['verification']['status'] in ('verifier_error', 'timeout', 'unknown') for r in records)
    result = dict(questions=count, multi_node_fraction=multi / count, multi_node_wilson95=wilson(multi, count),
                  no_node_fraction=no_nodes / count, main_truncated_fraction=main_truncated / count,
                  main_truncated_upper95=wilson(main_truncated, count, one_sided=True)[1],
                  format_invalid_fraction=invalid / count, unresolved_verifier=unresolved,
                  main_accuracy=sum(r['verification']['status'] == 'correct' for r in records) / count,
                  candidate_histogram=dict(Counter(str(min(4, len(r['candidates']))) for r in records)))
    failures = []
    if unresolved:
        failures.append('unresolved_verifier_result')
    if stage == 'g1':
        if count < 200:
            failures.append('g1_requires_200_independent_single_chains')
        if result['multi_node_fraction'] < .7 or result['multi_node_wilson95'][0] < .6:
            failures.append('multinode_coverage')
        if result['no_node_fraction'] > .1:
            failures.append('no_node_fraction')
        if result['main_truncated_fraction'] > .02 or result['main_truncated_upper95'] > .05:
            failures.append('main_truncation')
        if result['format_invalid_fraction'] > .02:
            failures.append('format_invalid')
        rules = sorted({name for row in records for name in row.get('coverage_counts', {})})
        result['offline_candidate_coverage'] = {name: dict(
            at_least_two=sum(r['coverage_counts'][name] >= 2 for r in records) / count,
            at_least_four=sum(r['coverage_counts'][name] >= 4 for r in records) / count,
            no_nodes=sum(r['coverage_counts'][name] == 0 for r in records) / count) for name in rules}
    else:
        grouped = [r['branches'] for r in records if r['branches']]
        eligible_means = [sum(b['mixed'] for b in group) / len(group) for group in grouped]
        question_means = [sum(b['mixed'] for b in r['branches']) / len(r['branches']) if r['branches'] else 0.
                          for r in records]
        all_branches = [b for group in grouped for b in group]
        branch_count = 4 * len(all_branches)
        branch_truncated = sum(sum(not x for x in b['ended']) for b in all_branches)
        branch_invalid = sum(sum(s == 'format_invalid' for s in b['verification_states']) for b in all_branches)
        branch_unresolved = sum(sum(s in ('verifier_error', 'timeout', 'unknown')
                                    for s in b['verification_states']) for b in all_branches)
        result.update(question_macro_mixed_rate=float(np.mean(question_means)) if question_means else 0.,
                      mixed_rate_denominator='all independent questions; no candidate means zero opportunity',
                      eligible_question_macro_mixed_rate=float(np.mean(eligible_means)) if eligible_means else 0.,
                      mixed_cluster95=cluster_interval(question_means),
                      mixed_questions=sum(any(b['mixed'] for b in group) for group in grouped),
                      eligible_questions=len(grouped), sampled_nodes=len(all_branches),
                      node_weighted_mixed_rate=sum(b['mixed'] for b in all_branches) / max(1, len(all_branches)),
                      branch_truncated_fraction=branch_truncated / max(1, branch_count),
                      branch_format_invalid_fraction=branch_invalid / max(1, branch_count),
                      branch_unresolved_verifier=branch_unresolved,
                      branch_truncation_cluster95=cluster_interval([
                          sum(sum(not x for x in b['ended']) for b in group) / (4 * len(group)) for group in grouped]))
        if count < 128:
            failures.append('g2_requires_128_independent_questions')
        if result['question_macro_mixed_rate'] < .15 or result['mixed_cluster95'][0] < .1:
            failures.append('question_macro_mixed_rate')
        if result['mixed_questions'] < 20:
            failures.append('fewer_than_20_mixed_questions')
        if result['branch_truncated_fraction'] > .02:
            failures.append('branch_truncation')
        if branch_unresolved:
            failures.append('unresolved_branch_verifier_result')
    return result, failures


class SmokeTokenizer:
    def decode(self, tokens, **kwargs):
        return 'step\n' if len(tokens) % 4 == 0 else 'step'


def question_seed(seed, example_id, stream):
    payload = json.dumps([seed, example_id, stream], ensure_ascii=False, separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') & ((1 << 63) - 1)


def shard_settings(args):
    index, count = getattr(args, 'shard_index', 0), getattr(args, 'shard_count', 1)
    if type(index) is not int or type(count) is not int or count < 1 or not 0 <= index < count:
        raise ValueError('Require shard_count >= 1 and 0 <= shard_index < shard_count')
    if args.stage != 'g2' and (count != 1 or getattr(args, 'wait_for_g1_state', None)):
        raise ValueError('Shards and G1 waiting are only supported for G2')
    return index, count


def wait_for_g1(path, *, root=None, sleep=time.sleep, process_alive=None):
    """Require completed worker, zero exit and a strict G1 gate before generation."""
    path = Path(path).resolve()
    root = Path(root).resolve() if root is not None else None
    if root is not None and not path.is_relative_to(root):
        raise ValueError('G1 state must remain under project root')
    if process_alive is None:
        process_alive = lambda pid: (Path('/proc') / str(pid)).is_dir()
    while True:
        state = json.loads(path.read_text(encoding='utf-8'))
        jobs = [job for job in state['jobs'] if job['kind'] == 'g1_probe']
        if len(jobs) != 1:
            raise ValueError('Require exactly one predecessor G1 job')
        job = jobs[0]
        for following in state['jobs']:
            if following['kind'] == 'g2_probe' and (following.get('status') != 'pending'
                                                   or Path(following['output']).exists()):
                raise RuntimeError('Predecessor already claimed or produced G2 output')
        output = Path(job['output']).resolve()
        if root is not None and not output.is_relative_to(root):
            raise ValueError('G1 output must remain under project root')
        status_path = output / 'status.json'
        status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.is_file() else {}
        if (state.get('status') in ('failed', 'stopped_by_gate')
                or job.get('status') in ('failed', 'blocked_by_gate')
                or status.get('status') == 'failed'):
            raise RuntimeError('Predecessor G1 failed or was blocked by its gate')
        if status.get('status') == 'completed' and status.get('gate_passed') is not True:
            raise RuntimeError('Predecessor G1 gate did not pass')
        if job.get('status') == 'completed':
            if (type(job.get('returncode')) is not int or job['returncode'] != 0
                    or status.get('status') != 'completed'
                    or status.get('gate_passed') is not True):
                raise RuntimeError('Incomplete predecessor G1 completion evidence')
            if state.get('status') == 'stopped':
                if not path.with_name('STOP').is_file():
                    raise RuntimeError('Predecessor requires an explicit handoff STOP request')
                return dict(state_file=str(path), output=str(output), supervisor_pid=state.get('pid'),
                            supervisor_status='stopped', exit_code=0, gate_passed=True)
        if state.get('status') in ('stopped', 'completed'):
            raise RuntimeError('Predecessor supervisor stopped before G1 completion')
        pid = state.get('pid')
        if type(pid) is not int or pid <= 0 or not process_alive(pid):
            raise RuntimeError('Predecessor supervisor is no longer running')
        sleep(5)


def run(args):
    shard_index, shard_count = shard_settings(args)
    args.output.mkdir(parents=True, exist_ok=False)
    status_path = args.output / 'status.json'
    started = time.perf_counter()
    state = dict(status='running', stage=args.stage, gate_passed=False, gate_failures=[], questions=0,
                 generated_tokens=0, wall_seconds=0., peak_cuda_gib=0., summary={})
    atomic_json(status_path, state)
    engine, ledger = None, None
    try:
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        if args.smoke:
            from .train import tiny_model
            torch.set_num_threads(2)
            model, tokenizer, eos = tiny_model().requires_grad_(False).eval(), SmokeTokenizer(), []
            items = [dict(id=f'synthetic/{i}', prompt=[1, 3, 4 + i], answer='#### 1') for i in range(4)]
            cap = 16
            manifest = dict(contract='A', kind='synthetic_plumbing_only')
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
            items, manifest = load_math_partition(args.data_manifest, args.partition or args.stage, tokenizer)
            model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').requires_grad_(False).eval()
            eos = model.generation_config.eos_token_id
            eos = [eos] if isinstance(eos, int) else list(eos or [])
            cap = args.max_new_tokens
        all_question_ids = [item['id'] for item in items]
        if len(set(all_question_ids)) != len(all_question_ids) or shard_count > len(items):
            raise ValueError('Shards require distinct question IDs and at least one question per shard')
        items = items[shard_index::shard_count]
        g1_gate = None
        waiting = getattr(args, 'wait_for_g1_state', None)
        if waiting is not None:
            state.update(status='waiting_for_g1', model_loaded=True,
                         g1_state_file=str(waiting), wall_seconds=time.perf_counter() - started)
            atomic_json(status_path, state)
            print(json.dumps(dict(event='model_loaded_waiting_for_g1', stage=args.stage,
                                  shard_index=shard_index, shard_count=shard_count)), flush=True)
            g1_gate = wait_for_g1(waiting, root=None if args.smoke else PROJECT)
            state.update(status='running', g1_gate=g1_gate, wall_seconds=time.perf_counter() - started)
            atomic_json(status_path, state)
        if manifest['contract'] == 'B':
            from .sympy_verifier import SymbolicVerifier
            engine = SymbolicVerifier()
        def verify(tokens, answer):
            if args.smoke:
                # Explicitly nonsemantic synthetic fixture; never a gold result.
                text = '#### ' + str(sum(tokens) % 2)
            else:
                text = tokenizer.decode(tokens, skip_special_tokens=True)
            result = engine.verify(text, answer) if engine else verify_rational(text, answer)
            if result.status in ('verifier_error', 'timeout', 'unknown'):
                raise RuntimeError('Unresolved reward; preserve tokens and reverify without regeneration')
            return result
        ledger = Ledger(len(items) * cap * (9 if args.stage == 'g2' else 1))
        backend = Backend(model, ledger, eos, args.seed)
        rng = random.Random(args.seed + 1)
        records = []
        for item in items:
            if args.stage == 'g2':
                backend = Backend(model, ledger, eos, question_seed(args.seed, item['id'], 'sampling'))
                rng = random.Random(question_seed(args.seed, item['id'], 'node_selection'))
            main = backend.sample(item['prompt'], 1, cap)[0]
            options = dict(first=4, gap=4, tail=4) if args.smoke else {}
            candidates = step_candidates(main.tokens, tokenizer, ended=main.ended, **options)
            record = dict(example_id=item['id'], main_tokens=main.tokens, main_ended=main.ended,
                          main_cached_logps=main.logps, candidates=candidates, branches=[], verification={})
            # Persist raw outputs before running a verifier that can fail.
            atomic_json(args.output / 'pending_verification.json', record)
            record['verification'] = asdict(verify(main.tokens, item['answer']))
            length = len(main.tokens) - int(main.ended)
            record['coverage_counts'] = dict(
                grid64_tail128=len(candidate_nodes(length, 64, 16, 128)),
                grid32_tail64=len(candidate_nodes(length, 32, 16, 64)),
                grid32_tail32=len(candidate_nodes(length, 32, 16, 32)),
                step_gap32_v1=len(candidates))
            if args.stage == 'g2':
                for chosen in rng.sample(candidates, min(2, len(candidates))):
                    node = chosen['node']
                    draws = backend.sample(item['prompt'] + main.tokens[:node], 4, cap - node)
                    branch = dict(node=node, selection_probability=min(2, len(candidates)) / len(candidates),
                                  suffix_tokens=[d.tokens for d in draws], cached_logps=[d.logps for d in draws],
                                  ended=[d.ended for d in draws])
                    record['branches'].append(branch)
                    atomic_json(args.output / 'pending_verification.json', record)
                    results = [verify(main.tokens[:node] + d.tokens, item['answer']) for d in draws]
                    rewards = [result.reward for result in results]
                    branch.update(rewards=rewards, verification_states=[r.status for r in results],
                                  mixed=int(min(rewards) < max(rewards)))
            records.append(record)
            with (args.output / 'questions.jsonl').open('a', encoding='utf-8') as file:
                file.write(json.dumps(record) + '\n')
            state.update(questions=len(records), generated_tokens=ledger.rollout_tokens,
                         wall_seconds=time.perf_counter() - started)
            atomic_json(status_path, state)
            print(json.dumps(dict(stage=args.stage, questions=len(records), total_questions=len(items),
                                  generated_tokens=ledger.rollout_tokens, wall_seconds=state['wall_seconds'])), flush=True)
        summary, failures = probe_summary(records, args.stage)
        if args.smoke:
            failures.append('synthetic_smoke_not_formal_gate_evidence')
        if args.partition in ('g1_debug', 'g2_reserve'):
            failures.append('debug_or_extension_requires_separate_predeclared_adjudication')
        if shard_count > 1:
            failures.append('partial_shard_requires_merge')
        state.update(status='completed', gate_passed=not failures, gate_failures=failures,
                     wall_seconds=time.perf_counter() - started, summary=summary,
                     peak_cuda_gib=0. if args.smoke else torch.cuda.max_memory_allocated() / 2**30)
        atomic_json(args.output / 'manifest.json', dict(stage=args.stage, partition=args.partition or args.stage,
            smoke=args.smoke, seed=args.seed, response_cap=cap, candidate_version=CANDIDATE_VERSION,
            data_manifest_sha256=None if args.smoke else hashlib.sha256(args.data_manifest.read_bytes()).hexdigest(),
            optimizer_updates=0, generated_tokens=ledger.rollout_tokens, ledger=asdict(ledger),
            question_ids=[item['id'] for item in items],
            all_question_ids=all_question_ids, shard_index=shard_index, shard_count=shard_count,
            seed_protocol='question_sha256_v1' if args.stage == 'g2' else 'sequential_v1',
            g1_gate=g1_gate,
            source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}))
        atomic_json(status_path, state)
        return state
    except Exception as error:
        state.update(status='failed', gate_passed=False, gate_failures=[str(error)],
                     generated_tokens=ledger.rollout_tokens if ledger else 0,
                     wall_seconds=time.perf_counter() - started)
        atomic_json(status_path, state)
        raise
    finally:
        if engine:
            engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['g1', 'g2'], required=True)
    parser.add_argument('--data-manifest', type=Path)
    parser.add_argument('--partition', choices=['g1_debug', 'g1', 'g2', 'g2_reserve'])
    parser.add_argument('--model')
    parser.add_argument('--max-new-tokens', type=int, choices=[2048, 4096], default=2048)
    parser.add_argument('--seed', type=int, default=20261125)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--wait-for-g1-state', type=Path)
    args = parser.parse_args()
    try:
        shard_settings(args)
    except ValueError as error:
        parser.error(str(error))
    if args.partition and not args.partition.startswith(args.stage):
        parser.error('Partition must match stage')
    if args.smoke:
        run(args)
    else:
        if not args.model or not args.data_manifest:
            parser.error('Real frozen probes require --model and --data-manifest')
        paths = [args.output, args.data_manifest]
        if args.wait_for_g1_state is not None:
            paths.append(args.wait_for_g1_state)
        with admit_gpu(paths):
            run(args)


if __name__ == '__main__':
    main()
