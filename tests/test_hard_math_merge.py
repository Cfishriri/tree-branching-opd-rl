from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from w2s.core import Ledger
from w2s.hard_math_merge import merge
from w2s.hard_math_probe import run


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def row(index, mixed=True):
    rewards = [1., 0., 1., 0.] if mixed else [1.] * 4
    states = ['correct' if x else 'incorrect' for x in rewards]
    return dict(example_id=f'q/{index}', main_tokens=[1] * 8, main_cached_logps=[-.1] * 8,
        main_ended=True, verification=dict(status='correct', reward=1.),
        candidates=[dict(node=2), dict(node=4)], branches=[dict(
            node=node, selection_probability=1., suffix_tokens=[[1, 2] for _ in range(4)],
            cached_logps=[[-.1, -.2] for _ in range(4)], ended=[True] * 4,
            rewards=rewards, verification_states=states, mixed=int(mixed)) for node in (2, 4)])


@pytest.fixture
def shards(tmp_path):
    ids = [f'q/{i}' for i in range(128)]
    paths = []
    for index in range(2):
        path = tmp_path / f'shard{index}'
        path.mkdir()
        records = [row(i) for i in range(index, 128, 2)]
        manifest = dict(stage='g2', partition='g2', smoke=False, seed=20261125, response_cap=2048,
            candidate_version='step_gap32_v1', data_manifest_sha256='b' * 64,
            all_question_ids=ids, question_ids=ids[index::2], shard_index=index, shard_count=2,
            seed_protocol='question_sha256_v1', source_sha256={'hard_math_probe.py': 'a' * 64},
            optimizer_updates=0, generated_tokens=24 * len(records),
            ledger=asdict(Ledger(len(records) * 2048 * 9, rollout_tokens=24 * len(records))))
        write(path / 'manifest.json', manifest)
        write(path / 'status.json', dict(status='completed', stage='g2', gate_passed=False,
            gate_failures=['partial_shard_requires_merge'], questions=len(records),
            generated_tokens=manifest['generated_tokens'], wall_seconds=10. + index, peak_cuda_gib=28.))
        write_rows(path, records)
        paths.append(path)
    return paths


def write_rows(path, records):
    (path / 'questions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def change(path, name, edit):
    data = read(path / name)
    edit(data)
    write(path / name, data)


def records(path):
    return [json.loads(x) for x in (path / 'questions.jsonl').read_text(encoding='utf-8').splitlines()]


def test_merge_reorders_disjoint_shards_and_recomputes_full_gate(shards, tmp_path):
    before = [(p / 'questions.jsonl').read_bytes() for p in shards]
    output = tmp_path / 'merged'
    result = merge(shards[::-1], output)
    assert result['status'] == 'completed' and result['gate_passed'] is True
    assert result['questions'] == 128 and result['generated_tokens'] == 3072
    assert result['summary']['sampled_nodes'] == 256
    assert [r['example_id'] for r in records(output)] == [f'q/{i}' for i in range(128)]
    manifest = read(output / 'manifest.json')
    assert manifest['ledger']['rollout_tokens'] == 3072
    assert manifest['ledger']['limit'] == 128 * 2048 * 9
    assert manifest['shard_sum_wall_seconds'] == 21
    assert manifest['shard_max_wall_seconds'] == 11
    assert [i['shard_index'] for i in manifest['merge_inputs']] == [0, 1]
    assert [p.joinpath('questions.jsonl').read_bytes() for p in shards] == before


def test_only_combined_128_questions_control_the_gate(shards, tmp_path):
    for path in shards:
        write_rows(path, [row(int(r['example_id'].split('/')[1]), mixed=False) for r in records(path)])
    result = merge(shards, tmp_path / 'merged')
    assert result['status'] == 'completed' and result['gate_passed'] is False
    assert 'fewer_than_20_mixed_questions' in result['gate_failures']
    assert 'partial_shard_requires_merge' not in result['gate_failures']


@pytest.mark.parametrize('problem', ['missing', 'duplicate_path', 'duplicate_index', 'missing_question', 'overlap'])
def test_missing_or_duplicate_shards_and_question_coverage_fail_closed(shards, tmp_path, problem):
    if problem == 'missing':
        shards.pop()
    elif problem == 'duplicate_path':
        shards[1] = shards[0]
    elif problem == 'duplicate_index':
        change(shards[1], 'manifest.json', lambda x: x.update(shard_index=0))
    elif problem == 'missing_question':
        write_rows(shards[1], records(shards[1])[:-1])
    else:
        rows = records(shards[1])
        rows[0]['example_id'] = 'q/0'
        write_rows(shards[1], rows)
    output = tmp_path / 'merged'
    with pytest.raises(ValueError):
        merge(shards, output)
    assert read(output / 'status.json')['status'] == 'failed'
    assert not (output / 'questions.jsonl').exists()


@pytest.mark.parametrize('field,value', [('response_cap', 4096), ('seed', 42),
    ('data_manifest_sha256', 'c' * 64), ('source_sha256', {'hard_math_probe.py': 'd' * 64}),
    ('candidate_version', 'different'), ('seed_protocol', 'global_rng')])
def test_configuration_and_hash_mismatch_prevents_merging(shards, tmp_path, field, value):
    change(shards[1], 'manifest.json', lambda x: x.update({field: value}))
    with pytest.raises(ValueError, match='configuration/hash mismatch'):
        merge(shards, tmp_path / 'merged')


@pytest.mark.parametrize('field,value', [('status', 'failed'), ('gate_passed', True), ('gate_failures', [])])
def test_incomplete_or_individually_released_shard_cannot_merge(shards, tmp_path, field, value):
    change(shards[0], 'status.json', lambda x: x.update({field: value}))
    with pytest.raises(ValueError, match='awaiting merge'):
        merge(shards, tmp_path / 'merged')


@pytest.mark.parametrize('problem', ['nonfinite_main', 'nonfinite_suffix', 'alignment',
    'siblings', 'reward', 'mixed', 'selection_probability'])
def test_malformed_token_or_reward_evidence_is_rejected(shards, tmp_path, problem):
    rows = records(shards[0])
    if problem == 'nonfinite_main':
        rows[0]['main_cached_logps'][0] = float('nan')
    elif problem == 'nonfinite_suffix':
        rows[0]['branches'][0]['cached_logps'][0][0] = float('inf')
    elif problem == 'alignment':
        rows[0]['main_cached_logps'].pop()
    elif problem == 'siblings':
        rows[0]['branches'][0]['suffix_tokens'].pop()
    elif problem == 'reward':
        rows[0]['branches'][0]['rewards'][0] = 0.
    elif problem == 'mixed':
        rows[0]['branches'][0]['mixed'] = 0
    else:
        rows[0]['branches'][0]['selection_probability'] = .5
    write_rows(shards[0], rows)
    with pytest.raises(ValueError):
        merge(shards, tmp_path / 'merged')


@pytest.mark.parametrize('problem', ['manifest', 'status', 'ledger', 'limit', 'optimizer', 'evaluation'])
def test_generation_budget_is_recomputed_from_tokens(shards, tmp_path, problem):
    if problem == 'status':
        change(shards[0], 'status.json', lambda x: x.update(generated_tokens=0))
    else:
        def edit(data):
            if problem == 'manifest':
                data['generated_tokens'] *= 2
            elif problem == 'ledger':
                data['ledger']['rollout_tokens'] *= 2
            elif problem == 'limit':
                data['ledger']['limit'] *= 2
            elif problem == 'evaluation':
                data['ledger']['eval_tokens'] = 1
            else:
                data['optimizer_updates'] = 1
        change(shards[0], 'manifest.json', edit)
    with pytest.raises(ValueError):
        merge(shards, tmp_path / 'merged')


def test_existing_output_is_never_modified(shards, tmp_path):
    output = tmp_path / 'merged'
    output.mkdir()
    write(output / 'status.json', {'status': 'user_preserved'})
    before = (output / 'status.json').read_bytes()
    with pytest.raises(FileExistsError):
        merge(shards, output)
    assert (output / 'status.json').read_bytes() == before
    assert list(output.iterdir()) == [output / 'status.json']


def test_real_tiny_cpu_shards_merge_without_claiming_formal_success(tmp_path):
    paths = []
    for index in range(2):
        path = tmp_path / f'tiny{index}'
        args = SimpleNamespace(stage='g2', partition=None, output=path, smoke=True, seed=7,
                               shard_index=index, shard_count=2, wait_for_g1_state=None)
        run(args)
        paths.append(path)
    state = merge(paths, tmp_path / 'merged')
    assert state['status'] == 'completed' and state['gate_passed'] is False
    assert state['questions'] == 4 and state['generated_tokens'] > 0
    assert 'synthetic_smoke_not_formal_gate_evidence' in state['gate_failures']
