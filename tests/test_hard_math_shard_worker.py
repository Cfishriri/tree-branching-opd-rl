import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from w2s import hard_math_probe as probe


def args(output, **changes):
    values = dict(stage='g2', output=output, smoke=True, seed=19, partition=None,
                  shard_index=0, shard_count=1, wait_for_g1_state=None)
    return SimpleNamespace(**dict(values, **changes))


def rows(output):
    return [json.loads(line) for line in (output / 'questions.jsonl').read_text().splitlines()]


def test_real_tiny_shards_match_unsharded_actions_and_budget(tmp_path):
    full = tmp_path / 'full'
    full_state = probe.run(args(full))
    by_id = {}
    total = 0
    for index in (1, 0):
        output = tmp_path / f'shard{index}'
        state = probe.run(args(output, shard_index=index, shard_count=2))
        manifest = json.loads((output / 'manifest.json').read_text())
        assert state['status'] == 'completed' and state['gate_passed'] is False
        assert 'partial_shard_requires_merge' in state['gate_failures']
        assert manifest['seed_protocol'] == 'question_sha256_v1'
        assert manifest['shard_count'] == 2 and manifest['shard_index'] == index
        assert manifest['question_ids'] == manifest['all_question_ids'][index::2]
        assert len(manifest['question_ids']) == state['questions'] == 2
        for row in rows(output):
            assert row['example_id'] not in by_id
            by_id[row['example_id']] = row
        total += state['generated_tokens']
    assert by_id == {row['example_id']: row for row in rows(full)}
    assert total == full_state['generated_tokens']


def test_per_question_seeds_are_stable_and_have_separate_streams():
    assert probe.question_seed(19, 'q/1', 'sampling') == probe.question_seed(19, 'q/1', 'sampling')
    seeds = {probe.question_seed(seed, item, stream)
             for seed in (19, 20) for item in ('q/1', 'q/2')
             for stream in ('sampling', 'node_selection')}
    assert len(seeds) == 8 and all(0 <= seed < 2**63 for seed in seeds)


@pytest.mark.parametrize('changes', [dict(shard_count=0), dict(shard_count=2, shard_index=2),
    dict(shard_count=1, shard_index=-1), dict(shard_count=True),
    dict(stage='g1', shard_count=2), dict(stage='g1', wait_for_g1_state=Path('state.json'))])
def test_invalid_shards_rejected_before_creating_output(tmp_path, changes):
    output = tmp_path / 'invalid'
    with pytest.raises(ValueError):
        probe.run(args(output, **changes))
    assert not output.exists()


def predecessor(tmp_path, *, job='running', queue='running', status='running', passed=False, code=None):
    output = tmp_path / 'g1'
    output.mkdir()
    status_path = output / 'status.json'
    status_path.write_text(json.dumps(dict(status=status, gate_passed=passed)))
    state = dict(status=queue, pid=12345, jobs=[dict(kind='g1_probe', output=str(output),
                                                status=job, returncode=code)])
    path = tmp_path / 'state.json'
    path.write_text(json.dumps(state))
    return path, status_path, state


def test_wait_requires_exit_evidence_after_model_completion_and_ignores_handoff_stop(tmp_path):
    path, status, state = predecessor(tmp_path, queue='stopping_after_job',
                                    status='completed', passed=True)
    path.with_name('STOP').touch()
    sleeps = []

    def finish(seconds):
        sleeps.append(seconds)
        state['status'] = 'stopped'
        state['jobs'][0].update(status='completed', returncode=0)
        path.write_text(json.dumps(state))

    evidence = probe.wait_for_g1(path, root=tmp_path, sleep=finish, process_alive=lambda pid: True)
    assert sleeps == [5]
    assert evidence['exit_code'] == 0 and evidence['gate_passed'] is True


@pytest.mark.parametrize('passed', [False, None, 1, 'true'])
def test_wait_requires_strict_true_gate(tmp_path, passed):
    path, _, _ = predecessor(tmp_path, job='completed', status='completed', passed=passed, code=0)
    with pytest.raises(RuntimeError, match='gate'):
        probe.wait_for_g1(path, sleep=lambda seconds: pytest.fail('must not wait'))


@pytest.mark.parametrize('changes', [dict(job='failed', code=1), dict(queue='failed'),
    dict(queue='stopped_by_gate'), dict(status='failed'), dict(queue='stopped'),
    dict(job='completed', code=1, status='completed', passed=True),
    dict(job='completed', code=0, status='running')])
def test_predecessor_failure_cannot_release_generation(tmp_path, changes):
    path, _, _ = predecessor(tmp_path, **changes)
    with pytest.raises(RuntimeError):
        probe.wait_for_g1(path, sleep=lambda seconds: pytest.fail('must not wait'),
                          process_alive=lambda pid: True)


def test_completed_g1_requires_explicit_stopped_handoff(tmp_path):
    path, _, state = predecessor(tmp_path, job='completed', queue='stopped',
                                 status='completed', passed=True, code=0)
    with pytest.raises(RuntimeError, match='STOP'):
        probe.wait_for_g1(path)
    path.with_name('STOP').touch()
    state['jobs'].append(dict(kind='g2_probe', status='running', output=str(tmp_path / 'g2')))
    path.write_text(json.dumps(state))
    with pytest.raises(RuntimeError, match='claimed'):
        probe.wait_for_g1(path)


def test_dead_supervisor_and_escaped_evidence_fail_closed(tmp_path):
    path, _, _ = predecessor(tmp_path)
    with pytest.raises(RuntimeError, match='no longer running'):
        probe.wait_for_g1(path, process_alive=lambda pid: False)
    with pytest.raises(ValueError, match='project root'):
        probe.wait_for_g1(path, root=tmp_path / 'another_project')
    with pytest.raises(ValueError, match='output'):
        probe.wait_for_g1(path, root=path)


def test_loaded_worker_waits_before_any_generation(tmp_path, monkeypatch):
    output = tmp_path / 'worker'
    path, _, _ = predecessor(tmp_path)
    seen = []

    def release(state_path, **kwargs):
        state = json.loads((output / 'status.json').read_text())
        assert state['status'] == 'waiting_for_g1' and state['model_loaded'] is True
        assert state['generated_tokens'] == 0 and state['questions'] == 0
        assert not (output / 'questions.jsonl').exists()
        seen.append(state_path)
        return dict(exit_code=0, gate_passed=True)

    monkeypatch.setattr(probe, 'wait_for_g1', release)
    state = probe.run(args(output, shard_count=2, wait_for_g1_state=path))
    assert seen == [path] and state['questions'] == 2


def test_failed_gate_preserves_zero_generation_state(tmp_path):
    output = tmp_path / 'worker'
    path, _, _ = predecessor(tmp_path, job='completed', status='completed', passed=False, code=0)
    with pytest.raises(RuntimeError, match='gate'):
        probe.run(args(output, shard_count=2, wait_for_g1_state=path))
    state = json.loads((output / 'status.json').read_text())
    assert state['status'] == 'failed' and state['gate_passed'] is False
    assert state['generated_tokens'] == 0 and not (output / 'questions.jsonl').exists()
