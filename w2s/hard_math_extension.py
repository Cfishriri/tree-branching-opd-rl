"""One predeclared G2 boundary extension; never changes the original verdict."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from .core import Ledger
from .gpu_queue import atomic_json
from .hard_math_merge import digest, finite, integer, read, record_tokens, valid_hash
from .hard_math_probe import probe_summary


SHARED = ('stage', 'smoke', 'seed', 'response_cap', 'candidate_version',
          'data_manifest_sha256', 'shard_count', 'seed_protocol', 'source_sha256')


def records(path):
    return [json.loads(line) for line in (Path(path) / 'questions.jsonl').read_text(encoding='utf-8').splitlines()]


def partition_ids(data_manifest, partition):
    path = Path(data_manifest).resolve()
    asset = read(path)['partitions'][partition]
    source = (path.parent / asset['file']).resolve()
    if not source.is_relative_to(path.parent) or digest(source) != asset['sha256']:
        raise ValueError('Reserved partition path/hash mismatch')
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
    ids = [r['source_id'] for r in rows]
    hashes = [r['problem_sha256'] for r in rows]
    if (asset['questions'] != 128 or len(rows) != 128 or len(set(ids)) != 128
            or len(set(hashes)) != 128 or any(r['original_split'] != 'train' for r in rows)):
        raise ValueError('Require 128 distinct reserved train questions')
    return ids, hashes


def checked_records(path, manifest, status, ids):
    rows = records(path)
    if (manifest['question_ids'] != ids or [r['example_id'] for r in rows] != ids
            or integer(status['questions'], 'questions') != len(ids)):
        raise ValueError('Question order/coverage mismatch')
    cap = manifest['response_cap']
    actual = sum(record_tokens(r, cap) for r in rows)
    ledger = manifest['ledger']
    expected = asdict(Ledger(len(ids) * cap * 9, rollout_tokens=actual))
    # Frozen sampling still forwards the actor for prefills and cached slots.
    expected['strong_forward_tokens'] = integer(ledger.get('strong_forward_tokens'), 'strong forward tokens')
    if (set(ledger) != set(expected) or any(integer(ledger[k], k) != v for k, v in expected.items())
            or integer(manifest['generated_tokens'], 'manifest tokens') != actual
            or integer(status['generated_tokens'], 'status tokens') != actual
            or type(manifest.get('optimizer_updates')) is not int or manifest['optimizer_updates'] != 0):
        raise ValueError('Frozen token ledger mismatch')
    for key in ('wall_seconds', 'peak_cuda_gib'):
        if finite(status[key], key) < 0:
            raise ValueError('Negative timing/memory')
    return rows


def boundary_eligible(prior, data_manifest):
    """Recompute eligibility without accepting a failed original gate."""
    prior = Path(prior)
    manifest, status = read(prior / 'manifest.json'), read(prior / 'status.json')
    if (status.get('status') != 'completed' or status.get('gate_passed') is not False
            or status.get('gate_failures') != ['question_macro_mixed_rate']
            or manifest['partition'] != 'g2' or manifest['stage'] != 'g2'
            or manifest['smoke'] is not False or manifest['shard_count'] != 2
            or manifest['seed_protocol'] != 'question_sha256_v1'
            or manifest['candidate_version'] != 'step_gap32_v1'
            or manifest['response_cap'] not in (2048, 4096)
            or manifest['data_manifest_sha256'] != digest(data_manifest)):
        raise ValueError('Original result is not eligible for the single boundary extension')
    integer(manifest['seed'], 'seed')
    sources = manifest['source_sha256']
    if not sources or any(not valid_hash(h) for h in sources.values()):
        raise ValueError('Invalid original source hashes')
    ids, hashes = partition_ids(data_manifest, 'g2')
    reserve_ids, reserve_hashes = partition_ids(data_manifest, 'g2_reserve')
    if set(ids) & set(reserve_ids) or set(hashes) & set(reserve_hashes):
        raise ValueError('Original and reserved questions overlap')
    if manifest['all_question_ids'] != ids:
        raise ValueError('Original IDs do not match the fixed data manifest')
    rows = checked_records(prior, manifest, status, ids)
    summary, failures = probe_summary(rows, 'g2')
    if summary != status['summary'] or failures != ['question_macro_mixed_rate']:
        raise ValueError('Original summary/gate does not reproduce')
    if not summary['mixed_cluster95'][0] < .15 < summary['mixed_cluster95'][1]:
        raise ValueError('Original confidence interval does not cross the declared boundary')
    return manifest, rows, reserve_ids


def option(argv, name):
    if argv.count(name) != 1:
        raise ValueError('Require one command option: ' + name)
    return argv[argv.index(name) + 1]


def check_execution_state(plan_path, plan, expected_status, prior=None):
    state = read(Path(plan['state_dir']) / 'state.json')
    launch = read(Path(plan['run_dir']) / 'launch.json')
    if (state.get('status') != expected_status
            or type(state.get('pid')) is not int or state['pid'] <= 0
            or launch.get('submitted_pid') != state['pid']
            or launch.get('manifest_sha256') != digest(plan_path)
            or len(state.get('jobs', [])) != 2):
        raise ValueError('Supervisor state/launch receipt is not accepted')
    if prior is not None and Path(state.get('merge_output', '')).resolve() != prior:
        raise ValueError('Original merged output provenance mismatch')
    pids = set()
    for job, planned in zip(state['jobs'], plan['jobs']):
        if (job.get('status') != 'completed' or type(job.get('returncode')) is not int
                or job['returncode'] != 0 or type(job.get('pid')) is not int or job['pid'] <= 0
                or job['pid'] == state['pid'] or job['pid'] in pids
                or any(job.get(k) != planned.get(k) for k in ('name', 'kind', 'argv'))
                or Path(job.get('output', '')).resolve() != Path(planned['output']).resolve()):
            raise ValueError('Require two bound completed child processes with actual exit zero')
        pids.add(job['pid'])


def check_plans(original_plan, extension_plan, data_manifest, manifest, shards):
    original, extension = read(original_plan), read(extension_plan)
    for field in ('code_dir', 'python', 'working_dir', 'server'):
        if original[field] != extension[field]:
            raise ValueError('Extension execution identity changed: ' + field)
    model_assets = [[(a['path'], a['sha256'], a['bytes']) for a in p['assets'] if a['role'] == 'model']
                    for p in (original, extension)]
    if not model_assets[0] or sorted(model_assets[0]) != sorted(model_assets[1]):
        raise ValueError('Model asset identity changed')
    if any(not valid_hash(a[1]) for a in model_assets[0]):
        raise ValueError('Invalid model asset hashes')
    for plan, partition in ((original, 'g2'), (extension, 'g2_reserve')):
        if len(plan['jobs']) != 2:
            raise ValueError('Require exactly two shard launch commands')
        for index, job in enumerate(plan['jobs']):
            argv = job['argv']
            expected = {'--stage': 'g2', '--partition': partition, '--shard-index': str(index),
                        '--shard-count': '2', '--max-new-tokens': str(manifest['response_cap']),
                        '--seed': str(manifest['seed']), '--data-manifest': str(data_manifest)}
            if job['kind'] != 'g2_probe' or any(option(argv, k) != v for k, v in expected.items()):
                raise ValueError('Launch command violates extension contract')
            if option(argv, '--model') != option(original['jobs'][0]['argv'], '--model'):
                raise ValueError('Policy model changed')
            if partition == 'g2_reserve' and (Path(job['output']).resolve() != shards[index]
                    or Path(option(argv, '--output')).resolve() != shards[index]):
                raise ValueError('Extension output provenance mismatch')


def adjudicate(prior, shards, data_manifest, original_plan, extension_plan, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    state = dict(status='running', stage='g2_boundary_extension', gate_passed=False,
                 formal_training_ready=False, generated_tokens=0, questions=0, gate_failures=[])
    atomic_json(output / 'status.json', state)
    try:
        prior, data_manifest = Path(prior).resolve(), Path(data_manifest).resolve()
        shards = [Path(p).resolve() for p in shards]
        if len(shards) != 2 or len(set(shards)) != 2:
            raise ValueError('Require exactly two distinct reserve shards')
        reference, initial_rows, ids = boundary_eligible(prior, data_manifest)
        check_plans(original_plan, extension_plan, data_manifest, reference, shards)
        check_execution_state(original_plan, read(original_plan), 'stopped_by_gate', prior=prior)
        check_execution_state(extension_plan, read(extension_plan), 'awaiting_extension_adjudication')
        rows, inputs, seen = {}, [], set()
        for path in shards:
            manifest, status = read(path / 'manifest.json'), read(path / 'status.json')
            if (status.get('status') != 'completed' or status.get('gate_passed') is not False
                    or status.get('stage') != 'g2' or manifest['partition'] != 'g2_reserve'
                    or any(manifest[k] != reference[k] for k in SHARED)
                    or manifest['all_question_ids'] != ids):
                raise ValueError('Reserve shard configuration/source mismatch')
            index = integer(manifest['shard_index'], 'shard index')
            if index not in (0, 1) or index in seen:
                raise ValueError('Duplicate/invalid reserve shard index')
            seen.add(index)
            local_rows = checked_records(path, manifest, status, ids[index::2])
            summary, failures = probe_summary(local_rows, 'g2')
            failures += ['debug_or_extension_requires_separate_predeclared_adjudication',
                         'partial_shard_requires_merge']
            if status['summary'] != summary or status['gate_failures'] != failures:
                raise ValueError('Reserve shard summary/gate does not reproduce')
            rows.update((r['example_id'], r) for r in local_rows)
            inputs.append(dict(path=str(path), **{name + '_sha256': digest(path / (name + suffix))
                for name, suffix in [('manifest', '.json'), ('status', '.json'), ('questions', '.jsonl')]}))
        ordered = initial_rows + [rows[i] for i in ids]
        summary, failures = probe_summary(ordered, 'g2')
        actual = sum(record_tokens(r, reference['response_cap']) for r in ordered)
        ledgers = [reference['ledger']] + [read(path / 'manifest.json')['ledger'] for path in shards]
        combined_ledger = {key: sum(ledger[key] for ledger in ledgers) for key in asdict(Ledger(0))}
        with (output / 'questions.jsonl').open('x', encoding='utf-8') as stream:
            for row in ordered:
                print(json.dumps(row, allow_nan=False), file=stream)
        atomic_json(output / 'manifest.json', dict(stage='g2_boundary_extension',
            prior=str(prior), prior_status_sha256=digest(prior / 'status.json'),
            prior_manifest_sha256=digest(prior / 'manifest.json'),
            prior_questions_sha256=digest(prior / 'questions.jsonl'), reserve_inputs=inputs,
            data_manifest_sha256=digest(data_manifest), source_sha256=reference['source_sha256'],
            original_plan_sha256=digest(original_plan), extension_plan_sha256=digest(extension_plan),
            adjudication_source_sha256=digest(__file__), max_predeclared_questions=256,
            question_ids=[r['example_id'] for r in ordered], generated_tokens=actual, optimizer_updates=0,
            ledger=combined_ledger,
            formal_training_ready=False, limitations=['One predeclared boundary extension; no further extension',
                'Frozen probe opportunity only; does not unlock formal policy training']))
        state.update(status='completed', gate_passed=not failures, gate_failures=failures,
                     questions=256, generated_tokens=actual, summary=summary,
                     wall_seconds=time.perf_counter() - started, wall_seconds_basis='CPU adjudication only')
        atomic_json(output / 'status.json', state)
        return state
    except Exception as error:
        state.update(status='failed', gate_failures=[str(error)], wall_seconds=time.perf_counter() - started)
        atomic_json(output / 'status.json', state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prior', 'data-manifest', 'original-plan', 'extension-plan', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--shards', type=Path, nargs=2, required=True)
    args = parser.parse_args()
    print(json.dumps(adjudicate(args.prior, args.shards, args.data_manifest,
                              args.original_plan, args.extension_plan, args.output)))


if __name__ == '__main__':
    main()
