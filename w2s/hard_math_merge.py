"""Validate disjoint frozen G2 shards and apply the gate to all 128 questions."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

from .core import Ledger
from .gpu_queue import atomic_json
from .hard_math_probe import probe_summary


CONFIG = ('stage', 'partition', 'smoke', 'seed', 'response_cap', 'candidate_version',
          'data_manifest_sha256', 'all_question_ids', 'shard_count', 'seed_protocol', 'source_sha256')
STATES = {'correct', 'incorrect', 'format_invalid', 'verifier_error', 'timeout', 'unknown'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError('Invalid nonnegative integer: ' + name)
    return value


def finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Nonfinite or invalid number: ' + name)
    return value


def token_count(tokens, logps, name):
    if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError('Invalid token sequence: ' + name)
    if not isinstance(logps, list) or len(tokens) != len(logps):
        raise ValueError('Token/logprob alignment: ' + name)
    for value in logps:
        finite(value, name + ' logprob')
    return len(tokens)


def record_tokens(row, cap):
    count = token_count(row['main_tokens'], row['main_cached_logps'], 'main')
    if count > cap or type(row['main_ended']) is not bool or row['verification']['status'] not in STATES:
        raise ValueError('Invalid main chain metadata')
    candidates = row['candidates']
    nodes = [c['node'] for c in candidates]
    if (len(set(nodes)) != len(nodes) or
            any(type(n) is not int or not 0 < n < count for n in nodes)):
        raise ValueError('Invalid candidate nodes')
    for branch in row['branches']:
        node = branch['node']
        if type(node) is not int or node not in nodes:
            raise ValueError('Branch node outside candidates')
        for key in ('suffix_tokens', 'cached_logps', 'rewards', 'ended', 'verification_states'):
            if not isinstance(branch[key], list) or len(branch[key]) != 4:
                raise ValueError('Every node requires four complete siblings: ' + key)
        expected_probability = min(2, len(nodes)) / len(nodes)
        probability = finite(branch['selection_probability'], 'selection_probability')
        if abs(probability - expected_probability) > 1e-12:
            raise ValueError('Uniform node selection probability mismatch')
        for tokens, logps, reward, ended, state in zip(
                branch['suffix_tokens'], branch['cached_logps'], branch['rewards'],
                branch['ended'], branch['verification_states']):
            length = token_count(tokens, logps, 'suffix')
            if length > cap - node or type(ended) is not bool or state not in STATES:
                raise ValueError('Invalid suffix metadata')
            if finite(reward, 'reward') not in (0, 1):
                raise ValueError('Expected a binary reward')
            if state in ('correct', 'incorrect', 'format_invalid') and reward != int(state == 'correct'):
                raise ValueError('Reward disagrees with verification state')
            count += length
    return count


def merge(shards, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    state = dict(status='running', stage='g2', gate_passed=False, gate_failures=[], questions=0,
                 generated_tokens=0, wall_seconds=0., peak_cuda_gib=0., summary={},
                 wall_seconds_basis='CPU merge only; use supervisor elapsed time for parallel phase')
    atomic_json(output / 'status.json', state)
    try:
        shards = [Path(p).resolve() for p in shards]
        if len(set(shards)) != len(shards) or not shards:
            raise ValueError('Distinct shard directories are required')
        reference, seen, rows, inputs, durations = None, set(), {}, [], []
        ledger = asdict(Ledger(0))
        for path in shards:
            manifest, status = read(path / 'manifest.json'), read(path / 'status.json')
            if (status.get('status') != 'completed' or status.get('stage') != 'g2' or
                    status.get('gate_passed') is not False or
                    'partial_shard_requires_merge' not in status.get('gate_failures', [])):
                raise ValueError('Shard must be completed and awaiting merge')
            if reference is None:
                reference = {key: manifest[key] for key in CONFIG}
                ids = reference['all_question_ids']
                count = integer(reference['shard_count'], 'shard_count')
                if (reference['stage'] != 'g2' or reference['partition'] != 'g2' or
                        type(reference['smoke']) is not bool or
                        reference['seed_protocol'] != 'question_sha256_v1' or count < 2):
                    raise ValueError('Invalid G2 shard configuration')
                if (not isinstance(ids, list) or len(ids) != (4 if reference['smoke'] else 128) or
                        not all(isinstance(x, str) and x for x in ids) or len(set(ids)) != len(ids)):
                    raise ValueError('Expected complete distinct ordered question IDs')
                if count > len(ids):
                    raise ValueError('Every shard must contain questions')
                integer(reference['seed'], 'seed')
                cap = integer(reference['response_cap'], 'response_cap')
                if cap not in ((16,) if reference['smoke'] else (2048, 4096)):
                    raise ValueError('Invalid response cap')
                hashes = reference['source_sha256']
                if (not isinstance(hashes, dict) or not hashes or
                        not all(isinstance(k, str) and k and valid_hash(v) for k, v in hashes.items())):
                    raise ValueError('Source hashes are required')
                if not reference['smoke'] and not valid_hash(reference['data_manifest_sha256']):
                    raise ValueError('Data manifest hash is required')
                json.dumps(reference, allow_nan=False)
            elif any(manifest[key] != reference[key] for key in CONFIG):
                raise ValueError('Shard configuration/hash mismatch')
            index = integer(manifest['shard_index'], 'shard_index')
            if index >= count or index in seen:
                raise ValueError('Duplicate or invalid shard index')
            seen.add(index)
            if manifest.get('optimizer_updates') != 0 or type(manifest.get('optimizer_updates')) is not int:
                raise ValueError('Frozen shards cannot contain optimizer updates')
            expected = ids[index::count]
            records = [json.loads(line) for line in (path / 'questions.jsonl').read_text(encoding='utf-8').splitlines()]
            if (manifest['question_ids'] != expected or [r['example_id'] for r in records] != expected or
                    status.get('questions') != len(expected)):
                raise ValueError('Shard question IDs/order/coverage mismatch')
            actual = sum(record_tokens(row, cap) for row in records)
            if (integer(manifest['generated_tokens'], 'manifest tokens') != actual or
                    integer(status['generated_tokens'], 'status tokens') != actual):
                raise ValueError('Generated token count mismatch')
            local_ledger = manifest['ledger']
            if set(local_ledger) != set(ledger):
                raise ValueError('Ledger schema mismatch')
            for key, value in local_ledger.items():
                ledger[key] += integer(value, 'ledger ' + key)
            if (local_ledger['limit'] != len(expected) * cap * 9 or
                    local_ledger['rollout_tokens'] != actual or actual > local_ledger['limit'] or
                    any(local_ledger[k] for k in ('eval_tokens', 'weak_forward_tokens',
                                                 'train_forward_tokens', 'train_loss_tokens'))):
                raise ValueError('Frozen generation ledger mismatch')
            duration = finite(status['wall_seconds'], 'shard wall_seconds')
            peak = finite(status['peak_cuda_gib'], 'shard peak_cuda_gib')
            if min(duration, peak) < 0:
                raise ValueError('Negative timing or memory')
            durations.append(duration)
            state['peak_cuda_gib'] = max(state['peak_cuda_gib'], peak)
            rows.update((r['example_id'], r) for r in records)
            inputs.append(dict(path=str(path), manifest_sha256=digest(path / 'manifest.json'),
                               status_sha256=digest(path / 'status.json'),
                               questions_sha256=digest(path / 'questions.jsonl'), shard_index=index))
        if seen != set(range(count)) or len(shards) != count or set(rows) != set(ids):
            raise ValueError('Missing shard or incomplete question coverage')
        ordered = [rows[example_id] for example_id in ids]
        summary, failures = probe_summary(ordered, 'g2')
        if reference['smoke']:
            failures.append('synthetic_smoke_not_formal_gate_evidence')
        with (output / 'questions.jsonl').open('x', encoding='utf-8') as stream:
            for row in ordered:
                print(json.dumps(row, allow_nan=False), file=stream)
        atomic_json(output / 'manifest.json', dict(reference, question_ids=ids,
            optimizer_updates=0, generated_tokens=ledger['rollout_tokens'], ledger=ledger,
            merge_inputs=sorted(inputs, key=lambda x: x['shard_index']),
            merge_source_sha256=digest(Path(__file__)), shard_wall_seconds=durations,
            shard_max_wall_seconds=max(durations), shard_sum_wall_seconds=sum(durations)))
        state.update(status='completed', gate_passed=not failures, gate_failures=failures,
                     questions=len(ordered), generated_tokens=ledger['rollout_tokens'], summary=summary,
                     wall_seconds=time.perf_counter() - started)
        atomic_json(output / 'status.json', state)
        return state
    except Exception as error:
        state.update(status='failed', gate_passed=False, gate_failures=[str(error)],
                     wall_seconds=time.perf_counter() - started)
        atomic_json(output / 'status.json', state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shards', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(merge(args.shards, args.output)))


if __name__ == '__main__':
    main()
