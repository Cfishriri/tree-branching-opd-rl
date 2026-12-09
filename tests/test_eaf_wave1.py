import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts import gpu02_eaf_wave1_smoke_and_e as supervisor
from w2s.adopd_v6 import eaf_wave1
from w2s.unified_disagreement_opd.train import Lane as TrainLane


def _task(task_id, split='valid_seen'):
    return SimpleNamespace(task_id=task_id, split=split, kind='pick_and_place')


def test_rollout_batch_splits_into_two_four_forest_updates(monkeypatch, tmp_path):
    tasks = [_task(i, 'train') for i in range(8)]
    bench = SimpleNamespace(train=tasks)
    leaves = [SimpleNamespace(complete=True, turns=[SimpleNamespace(valid=True, raw=[1, 2])],
                              current=SimpleNamespace(reward=1, won=True))
              for _ in range(4)]
    groups = [(None, None, leaves, None, None) for _ in range(8)]
    monkeypatch.setattr(eaf_wave1.student, 'forests', lambda *args, **kwargs: groups)
    optimizer_ids = []
    update_sizes = []

    def optimize(policy, *args, **kwargs):
        optimizer_ids.append(id(args[3]))
        update_sizes.append(len(args[1]))
        return dict(updated=True, g_R=1.0, grpo_loss=0.0, opd_loss=0.0)

    monkeypatch.setattr(eaf_wave1.student, 'optimize', optimize)
    monkeypatch.setattr(eaf_wave1, 'build_probe', lambda *args: [])
    monkeypatch.setattr(eaf_wave1, 'probe_metrics', lambda *args, **kwargs: {})
    policy = SimpleNamespace(model=torch.nn.Linear(1, 1))

    result = eaf_wave1.train_arm(tmp_path, policy, bench, tmp_path / 'arm', seed=1,
                                 learning_rate=1e-4, target_forests=8)

    rows = [json.loads(line) for line in (tmp_path / 'arm/updates.jsonl').read_text().splitlines()]
    assert result == tmp_path / 'arm'
    assert update_sizes == [4, 4]
    assert optimizer_ids[0] == optimizer_ids[1]
    assert [row['forests'] for row in rows] == [4, 8]
    assert [row['rollout_tokens'] for row in rows] == [32, 32]
    assert [row['cumulative_rollout_tokens'] for row in rows] == [64, 64]
    assert all(row['cumulative_wall_seconds'] >= 0 and row['wall_s_per_forest'] >= 0 for row in rows)
    assert all(row['delivered'] for row in rows)


def test_fixed_batch_eval_hashes_all_274_tasks_deterministically(monkeypatch, tmp_path):
    panels = dict(valid_seen=[_task(i) for i in range(140)],
                  valid_unseen=[_task(i + 140, 'valid_unseen') for i in range(134)])
    calls = []

    def make_lane(*args, **kwargs):
        state = SimpleNamespace(done=False, won=True, reward=1.0)
        lane = TrainLane(game=None, current=state, initial=state, rng=None, search=False)
        lane.tokens = 3
        return lane

    class Model:
        training = True

        def disable_adapter(self):
            return nullcontext()

        def eval(self):
            self.training = False

        def train(self, mode=True):
            self.training = mode

    def rollout(run, policy, lanes, **kwargs):
        calls.append(len(lanes))
        for index, lane in enumerate(lanes):
            assert lane.token_limit == eaf_wave1.NEW_TOKENS
            assert lane.max_turns == eaf_wave1.EVAL_TURNS
            lane.turns = [SimpleNamespace(raw=[index, 4, 5], valid=True)]

    monkeypatch.setattr(eaf_wave1.student, 'lane_for', make_lane)
    monkeypatch.setattr(eaf_wave1.student, 'rollout', rollout)
    policy = SimpleNamespace(model=Model())
    first = eaf_wave1.evaluate(None, policy, None, tmp_path / 'first', panels, label='0k', base_model=True)
    calls.clear()
    second = eaf_wave1.evaluate(None, policy, None, tmp_path / 'second', panels, label='0k', base_model=True)

    train_lane = make_lane()
    train_lane.max_turns = eaf_wave1.TRAIN_TURNS
    train_lane.turns = [None] * 34
    assert not train_lane.complete
    train_lane.turns.append(None)
    assert train_lane.complete

    left = [json.loads(line) for line in first.read_text().splitlines()]
    right = [json.loads(line) for line in second.read_text().splitlines()]
    assert calls == [32, 32, 32, 32, 32, 32, 32, 32, 18]
    assert len(left) == len(right) == 274
    assert [row['token_sha256'] for row in left] == [row['token_sha256'] for row in right]
    assert all({'task_id', 'split', 'family', 'won', 'reward', 'tokens', 'turns',
                'invalid_turns', 'token_sha256'} <= row.keys() for row in left)


def test_probe_metrics_compute_full_vocab_entropy_and_forward_kl(monkeypatch, tmp_path):
    class Model:
        disabled = False
        training = True

        def eval(self):
            self.training = False
            return self

        def train(self, mode=True):
            self.training = mode

        class AdapterContext:
            def __init__(self, model):
                self.model = model

            def __enter__(self):
                self.model.disabled = True

            def __exit__(self, *_):
                self.model.disabled = False

        def disable_adapter(self):
            return self.AdapterContext(self)

    model = Model()

    class Policy:
        def __init__(self):
            self.model = model

        def hidden_batch(self, turns):
            return [torch.tensor([1.0])]

        def project(self, hidden):
            logits = [0.0, 1.0, 2.0] if model.disabled else [1.0, 2.0, 0.0]
            return torch.tensor([logits, logits])

    records = [dict(blind='p', raw=[1, 2], rows=[0, 2], forest=0, leaf=0)]
    monkeypatch.setattr(eaf_wave1.student, 'Turn', lambda *args: SimpleNamespace())
    result = eaf_wave1.probe_metrics(Policy(), records, tmp_path, scheduled_update=0, forests=0)
    assert result['action_rows'] == 2
    assert result['action_entropy'] > 0
    assert result['kl_from_init'] >= 0
    assert json.loads((tmp_path / 'probe_metrics.jsonl').read_text())['scheduled_update'] == 0


def test_smoke_decision_continues_same_optimizer_and_lr_policy_selects_downshift(monkeypatch, tmp_path):
    tasks = [_task(i, 'train') for i in range(8)]
    bench = SimpleNamespace(train=tasks)
    leaves = [SimpleNamespace(complete=True, turns=[SimpleNamespace(valid=True, raw=[1, 2])],
                              current=SimpleNamespace(reward=1, won=True))
              for _ in range(4)]
    groups = [(None, None, leaves, None, None) for _ in range(8)]
    monkeypatch.setattr(eaf_wave1.student, 'forests', lambda *args, **kwargs: groups)
    monkeypatch.setattr(eaf_wave1, 'SMOKE_UPDATES', 1)
    monkeypatch.setattr(eaf_wave1, 'build_probe', lambda *args: [])
    monkeypatch.setattr(eaf_wave1, 'probe_metrics', lambda *args, **kwargs: {})
    optimizer_ids = []

    def optimize(policy, *args, **kwargs):
        optimizer_ids.append(id(args[3]))
        return dict(updated=True, g_R=1.0, grpo_loss=0.0, opd_loss=0.0)

    monkeypatch.setattr(eaf_wave1.student, 'optimize', optimize)
    policy = SimpleNamespace(model=torch.nn.Linear(1, 1))
    run = tmp_path / 'run'
    output = run / 'smoke_lr_5e5'
    run.mkdir()
    (run / 'smoke_lr_5e5.decision.json').write_text(json.dumps(dict(
        action='continue', role='smoke_lr_5e5', target_forests=12, selected_lr='5e-5', n_match=4)))

    result = eaf_wave1.train_arm(run, policy, bench, output, seed=1, learning_rate=5e-5,
                                 target_forests=128, smoke=True, decision_dir=run, n_match=4)
    assert result == run / 'E_s0'
    assert len(set(optimizer_ids)) == 1
    assert (run / 'E_s0/continuation.json').exists()

    decision = eaf_wave1.tripwire_summary({
        '1e-4': dict(updates=[dict(wall_s_per_forest=52.0, invalid_action_rate=0.0,
                                   leaf_success_rate=0.0)] * 24,
                     mean_wall_s_per_forest=52.0,
                     probe_metrics=[dict(scheduled_update=0, action_entropy=1.0),
                                    dict(scheduled_update=24, action_entropy=.4)], exit_code=0),
        '5e-5': dict(updates=[dict(wall_s_per_forest=51.0, invalid_action_rate=0.0,
                                   leaf_success_rate=0.2)] * 24, mean_wall_s_per_forest=51.0,
                      probe_metrics=[], exit_code=0),
    })
    assert decision['selected_lr'] == '5e-5'
    assert decision['n_match'] == 128
    assert decision['target_forests'] == 400
    assert all(warning['level'] == 'WARNING' for warning in decision['warnings'])

    tie = eaf_wave1.tripwire_summary({
        '1e-4': dict(updates=[], probe_metrics=[], exit_code=0),
        '5e-5': dict(updates=[], probe_metrics=[], exit_code=0),
    })
    assert tie['selected_lr'] == '1e-4'


def test_supervisor_gpu_lease_rejects_forbidden_gpu_before_nvml_access(tmp_path):
    assert supervisor.GPU_CUTOVER_ORDER == (2, 0)
    assert {gpu for gpu, _, _ in supervisor.ROLES.values()} == {0, 2}
    with pytest.raises(Exception):
        with supervisor.gpu_lease(None, 1):
            pass

    assert eaf_wave1.evaluation_gpu_allowed(tmp_path, 2)
    (tmp_path / 'evaluation_gpu0_only.json').touch()
    assert not eaf_wave1.evaluation_gpu_allowed(tmp_path, 2)
    assert eaf_wave1.evaluation_gpu_allowed(tmp_path, 0)


def test_training_stop_saves_checkpoint_without_starting_another_rollout(monkeypatch, tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'STOP').touch()
    monkeypatch.setattr(eaf_wave1, 'build_probe', lambda *args: [])
    monkeypatch.setattr(eaf_wave1, 'probe_metrics', lambda *args, **kwargs: {})
    monkeypatch.setattr(eaf_wave1.student, 'forests', lambda *args, **kwargs: pytest.fail('rollout started'))
    policy = SimpleNamespace(model=torch.nn.Linear(1, 1))

    result = eaf_wave1.train_arm(run, policy, SimpleNamespace(train=[]), run / 'arm', seed=1,
                                 learning_rate=1e-4, target_forests=8)

    assert result is None
    assert (run / 'arm/latest_checkpoint.pt').exists()
