"""CPU census of both contracts on all 12500 pinned golds and disjoint pools."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from w2s.answers import VERSION as A_VERSION, final_region, verify_rational
from w2s.sympy_verifier import VERSION as B_VERSION, SymbolicVerifier
from w2s.data import MATH_REVISION, partition_math, read_math_source


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    rows, assets = read_math_source(args.source, args.source_manifest)
    counts = dict(A=Counter(), B=Counter())
    eligible = dict(A=[], B=[])
    reasons = dict(A=Counter(), B=Counter())
    with SymbolicVerifier() as engine, (args.output / 'gold_census.jsonl').open('x', encoding='utf-8') as log:
        for index, row in enumerate(rows):
            result_a = verify_rational(row['solution'], row['solution'])
            result_b = engine.verify(row['solution'], row['solution'])
            results = dict(A=result_a, B=result_b)
            level_match = re.fullmatch(r'Level ([1-5])', row['level'] or '')
            level = int(level_match.group(1)) if level_match else 0
            for contract, result in results.items():
                counts[contract][result.status] += 1
                reason = ('gold_outside_contract:' + result.reason if result.status != 'correct' else
                          'level_outside_3to5' if level not in (3, 4, 5) else
                          'asymptote_problem' if '[asy]' in row['problem'] else
                          'multiple_final_boxes' if len(re.findall(r'\\(?:boxed|fbox)\b', row['solution'])) != 1 else '')
                if reason:
                    reasons[contract][reason] += 1
                else:
                    raw = final_region(row['solution'])
                    eligible[contract].append(dict(source_id=row['source_id'], original_split=row['original_split'],
                        problem_sha256=row['problem_sha256'], problem=row['problem'], level=level,
                        topic=row['topic'], answer=r'\boxed{' + raw + '}', contract=contract))
            log.write(json.dumps(dict(source_id=row['source_id'], A=asdict(result_a), B=asdict(result_b))) + '\n')
            if (index + 1) % 500 == 0:
                print(json.dumps(dict(processed=index + 1, seconds=time.perf_counter() - started,
                                      counts={k: dict(v) for k, v in counts.items()})), flush=True)
        capabilities = engine.capabilities
    reports = {}
    for contract, records in eligible.items():
        partitions, duplicate_counts = partition_math(records, original_test_hashes={
            r['problem_sha256'] for r in rows if r['original_split'] == 'test'})
        partition_assets = {}
        for name, pool in partitions.items():
            filename = f'{contract}_{name}.jsonl'
            payload = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in pool).encode('utf-8')
            (args.output / filename).write_bytes(payload)
            partition_assets[name] = dict(file=filename, sha256=hashlib.sha256(payload).hexdigest(), questions=len(pool),
                strata=dict(Counter(f"{r['level']}/{r['topic']}" for r in pool)))
        manifest = dict(repo='EleutherAI/hendrycks_math', revision=MATH_REVISION, contract=contract,
                        verifier_version=A_VERSION if contract == 'A' else B_VERSION, source_assets=assets,
                        partitions=partition_assets, filter_reasons=dict(reasons[contract]), deduplication=duplicate_counts,
                        seed=20261125, exclusion_scope='Level 3–5, no Asymptote, exactly one final box',
                        test_hash_reservation='all 5000 original test questions, before eligibility filtering')
        (args.output / f'{contract}_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        reports[contract] = manifest
    summary = dict(status='completed', source_questions=len(rows), revision=MATH_REVISION,
                   counts={k: dict(v) for k, v in counts.items()}, sandbox=capabilities,
                   retained={k: {n: v['questions'] for n, v in m['partitions'].items()} for k, m in reports.items()},
                   wall_seconds=time.perf_counter() - started,
                   caveat='Self-consistency of gold parsing is not independent proof that source solutions are correct')
    (args.output / 'census_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args())
