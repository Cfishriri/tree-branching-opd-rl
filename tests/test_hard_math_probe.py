import json
from types import SimpleNamespace
import pytest
from w2s.hard_math_probe import cluster_interval, probe_summary, run, wilson


def records(count, *, mixed=True):
    return [dict(example_id=f'q/{i}', candidates=[dict(node=64), dict(node=96)], main_ended=True,
                 verification=dict(status='correct'), coverage_counts=dict(step_gap32_v1=2),
                 branches=[dict(node=node, mixed=int(mixed), ended=[True] * 4,
                                verification_states=['correct', 'incorrect', 'correct', 'incorrect'] if mixed else ['correct'] * 4)
                           for node in (64, 96)]) for i in range(count)]


def test_gates_have_question_not_branch_denominators():
    summary, failures = probe_summary(records(200), 'g1')
    assert not failures and summary['multi_node_fraction'] == 1
    summary, failures = probe_summary(records(128), 'g2')
    assert not failures and summary['mixed_questions'] == 128 and summary['sampled_nodes'] == 256
    _, failures = probe_summary(records(128, mixed=False), 'g2')
    assert 'fewer_than_20_mixed_questions' in failures
    assert 'question_macro_mixed_rate' in failures
    assert wilson(0, 200, one_sided=True)[1] < .05
    assert cluster_interval([0., 1., 1.]) == cluster_interval([0., 1., 1.])


def test_macro_mixed_is_equal_question_weight():
    rows = records(2)
    rows[1]['candidates'] = rows[1]['candidates'][:1]
    rows[1]['branches'] = rows[1]['branches'][:1]
    rows[1]['branches'][0].update(mixed=0, verification_states=['correct'] * 4)
    summary, _ = probe_summary(rows, 'g2')
    assert summary['question_macro_mixed_rate'] == .5
    assert summary['node_weighted_mixed_rate'] == pytest.approx(2 / 3)


def test_duplicate_questions_and_incomplete_siblings_cannot_pass_gate():
    rows = records(200)
    rows[1]['example_id'] = rows[0]['example_id']
    with pytest.raises(ValueError, match='distinct question'):
        probe_summary(rows, 'g1')
    rows = records(128)
    rows[0]['branches'][0]['ended'].pop()
    with pytest.raises(ValueError, match='four complete'):
        probe_summary(rows, 'g2')


def test_g2_empty_candidate_questions_remain_in_gate_denominator():
    rows = records(128)
    for row in rows[20:]:
        row.update(candidates=[], branches=[])
    summary, failures = probe_summary(rows, 'g2')
    assert summary['question_macro_mixed_rate'] == 20 / 128
    assert summary['eligible_question_macro_mixed_rate'] == 1
    assert summary['eligible_questions'] == 20
    assert 'question_macro_mixed_rate' in failures
    rows = records(128)
    rows[0]['branches'].pop()
    with pytest.raises(ValueError, match='sampled nodes'):
        probe_summary(rows, 'g2')


@pytest.mark.parametrize('stage', ['g1', 'g2'])
def test_real_tiny_cpu_smoke_status_and_exclusive_output(tmp_path, stage):
    args = SimpleNamespace(stage=stage, output=tmp_path / stage, smoke=True, seed=7, partition=None)
    result = run(args)
    assert result['status'] == 'completed' and result['gate_passed'] is False
    assert result['generated_tokens'] > 0 and result['questions'] == 4
    assert result['peak_cuda_gib'] == 0 and isinstance(result['summary'], dict)
    assert json.loads((args.output / 'status.json').read_text()) == result
    rows = [json.loads(x) for x in (args.output / 'questions.jsonl').read_text().splitlines()]
    tokens = sum(len(r['main_tokens']) + sum(sum(map(len, b['suffix_tokens'])) for b in r['branches']) for r in rows)
    assert tokens == result['generated_tokens']
    assert all(len(b['rewards']) == 4 for r in rows for b in r['branches'])
    with pytest.raises(FileExistsError):
        run(args)
