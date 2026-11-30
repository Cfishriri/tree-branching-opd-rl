from types import SimpleNamespace
import pytest
from w2s.data import partition_math, read_math_source


def test_disjoint_source_ids_and_problem_hashes_with_test_priority():
    rows = [dict(source_id=f'train/{i}', original_split='train', problem_sha256=str(i),
                 level=3 + i % 3, topic=str(i % 2)) for i in range(30)]
    rows += [dict(rows[0], source_id='test/duplicate', original_split='test')]
    pools, counts = partition_math(rows, sizes=dict(g1=2, g2=2, g1_debug=1, g2_reserve=2, dev=3))
    assert len(pools['sealed_test']) == 1 and counts['duplicate_source_or_exact_problem'] == 1
    assert all(r['source_id'] != 'train/0' for name, pool in pools.items() if name != 'sealed_test' for r in pool)
    assert len({r['problem_sha256'] for pool in pools.values() for r in pool}) == 30
    assert partition_math(rows, sizes=dict(g1=2, g2=2, g1_debug=1, g2_reserve=2, dev=3))[0] == pools


def test_original_test_hash_reserved_even_when_test_gold_is_ineligible():
    rows = [dict(source_id=f'train/{i}', original_split='train', problem_sha256=str(i),
                 level=3, topic='algebra') for i in range(10)]
    pools, counts = partition_math(rows, sizes=dict(g1=2), original_test_hashes={'0'})
    assert counts['matches_original_test_problem'] == 1
    assert all(r['problem_sha256'] != '0' for pool in pools.values() for r in pool)
