import json
import os
from pathlib import Path
import sys

import pytest
import torch

from colab import alfworld_disagreement_opd as base
from w2s.unified_disagreement_opd.benchmarks import ScienceGame, Task
from w2s.unified_disagreement_opd.formats import response


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import unified_3bench_queue as queue
from musique_frontier_pi_watcher import App, GPU


class Pieces:
    all_special_ids = [99]

    def __init__(self, parts):
        self.parts = parts

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(self.parts[i] for i in ids if i != 99)


@pytest.mark.parametrize('benchmark', ['alfworld', 'scienceworld', 'musique'])
def test_masks_and_gradient(benchmark):
    search = benchmark == 'musique'
    pieces = (('Think about it. ', '<search>', 'var', 'iation', '</search>', '<information>', 'noise')
              if search else ('Thought: ', 'think', '\nAction:', ' look', '\nObservation:', 'more', 'noise'))
    raw = [*range(len(pieces)), 99]
    _, actor, rows, _ = response(Pieces(pieces), raw, {99}, search=search)
    assert rows == ([2, 3] if search else [3])
    assert not set(actor).intersection({5, 6, 7})
    coefficients = torch.arange(len(raw) * 2, dtype=torch.float32).reshape(len(raw), 2) / 8
    lora_a = torch.tensor([[0.5], [0.25]], dtype=torch.float32)
    lora_b = torch.zeros((1, 3), requires_grad=True)
    logits = coefficients @ lora_a @ lora_b
    target = torch.tensor([0., 1., -1.]).expand(len(rows), -1)
    loss = base.action_kl_sum(logits[rows], target) / len(rows)
    row_grad, lora_grad = torch.autograd.grad(loss, (logits, lora_b))
    assert row_grad[[i for i in range(len(raw)) if i not in rows]].count_nonzero() == 0
    assert lora_grad.dtype == torch.float32 and lora_grad.count_nonzero() > 0


def test_k_zero_gradients_use_opd_with_fixed_weight(monkeypatch):
    from types import SimpleNamespace
    from w2s.unified_disagreement_opd.train import Forest, OPD_WEIGHT

    p = torch.nn.Parameter(torch.zeros((1, 3)))
    model = torch.nn.Identity()
    student = SimpleNamespace(model=model, hidden=lambda *_: torch.ones((1, 1)) @ p,
                              project=lambda rows: rows, temperature=1.)
    teacher = SimpleNamespace(project=lambda rows: rows)
    monkeypatch.setattr(base, 'teacher_hidden', lambda *_: torch.tensor([[0., 2., -1.]]))
    monkeypatch.setattr(base, 'peak_vram', lambda: 0.)
    turn = base.Turn([], '', [0], [0.], [0], [0], [], 'look', None)
    leaf = SimpleNamespace(current=SimpleNamespace(won=False, reward=0.), turns=[turn])
    forest = Forest(SimpleNamespace(task_id='test'), [leaf] * 4, 0, (), [], 0., 4)
    optimizer = torch.optim.SGD([p], lr=1.)
    expected, = torch.autograd.grad(base.action_kl_sum(p, torch.tensor([[0., 2., -1.]]), 1.), p)
    metrics = base.optimize(student, teacher, [forest, forest], [p], optimizer, OPD_WEIGHT, apply=True)
    assert metrics['k_zero_rate'] == 1. and metrics['rl_grad_norm'] == 0.
    assert metrics['k_zero_opd_nonzero_count'] == 2 and metrics['action_tokens_supervised'] == 8
    assert p.dtype == torch.float32 and torch.allclose(p, -0.25 * expected)


def test_per_gpu_timer_and_holder():
    a, b = 'a', 'b'
    holder = App(10, 'python3', 4308, (10, 50, queue.HOLDER_ARGV))
    ray = App(11, 'ray::WorkerDict', 32000, (11, 80, (b'ray::WorkerDict',)))
    g1, g2 = GPU(0, a, 2, 4308, (holder,)), GPU(1, b, 0, 0, ())
    low = {}
    assert not queue.eligible((g1, g2), low, 0)
    assert not queue.eligible((g1, g2), low, 599)
    assert queue.eligible((g1, g2), low, 600) == [(a, {10: holder.identity}), (b, {})]
    assert queue.eligible((GPU(0, a, 3, 4308, (holder,)), g2), low, 615) == [(b, {})]
    assert low[a] is None and low[b] == 0
    assert queue.eligible((g1, GPU(1, b, 0, 32000, (ray,))), low, 630) == []
    assert low[a] == 630 and low[b] is None
    fake = App(10, 'python3', 4308, (10, 50, (b'/usr/bin/python3', *queue.HOLDER_ARGV[1:])))
    assert queue.holder_set((g1,), GPU(0, a, 0, 4308, (fake,))) is None


def test_stop_and_successor_dispatch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    q = queue.Queue(tmp_path, tmp_path)
    monkeypatch.setattr(queue, 'clear_gpu', lambda *args, **kwargs: True)
    released = []
    monkeypatch.setattr(queue, 'os', SimpleNamespace(path=os.path, getpid=os.getpid, close=released.append))
    launched = []

    def launch(uuid, fd):
        arm = q.pending.popleft()
        launched.append((uuid, arm, fd))
        q.active[uuid] = queue.Active(arm, SimpleNamespace(poll=lambda: None), fd)

    monkeypatch.setattr(q, 'launch', launch)
    for index in range(4):
        arm = q.pending.popleft()
        out = tmp_path / queue.arm_name(arm)
        out.mkdir()
        (out / 'summary.json').write_text(json.dumps({'train_gen_tokens': 160_000}), encoding='utf-8')
        (out / 'blind_eval.json').touch()
        q.active[str(index)] = queue.Active(arm, SimpleNamespace(poll=lambda: 0), index + 10)
    q.reap((), admit=True)
    assert launched == [('0', queue.ARMS[4], 10), ('1', queue.ARMS[5], 11)]
    assert released == [12, 13]
    (tmp_path / 'STOP').touch()
    assert queue.stopped(tmp_path)
    stopped = queue.Queue(tmp_path, tmp_path)
    stopped.run_loop(())
    assert len(stopped.pending) == 6
    assert json.loads((tmp_path / 'status.json').read_text())['state'] == 'stopped'


@pytest.mark.skipif(os.environ.get('UNIFIED_SCIENCEWORLD_TEST') != '1', reason='requires the project ScienceWorld JVM')
def test_real_scienceworld_replay():
    game = ScienceGame()
    child = game.env._gateway.java_process
    try:
        names = game.env.get_task_names()
        assert len(names) == 30 and 'boil' in names
        game.env.load('boil', 0, 'easy')
        train, dev = game.env.get_variations_train(), game.env.get_variations_dev()
        assert train and dev and not set(train).intersection(dev)
        training = Task(f'boil:{train[0]}', 'boil', 'train', train[0])
        start, facts = game.reset(training, 0, True)
        assert 'boil water' in facts[0].lower() and any(s.startswith('Initial location:') for s in facts)
        commands = ('look around', 'inventory')
        first = [game.step(a) for a in commands]
        assert game.reset(training, 0, False) == (start, ())
        assert [game.step(a) for a in commands] == first
        validation = Task(f'boil:{dev[0]}', 'boil', 'dev', dev[0])
        with pytest.raises(ValueError, match='training-only'):
            game.reset(validation, 0, True)
        assert game.reset(validation, 0, False)[1] == ()
    finally:
        game.close()
    assert child.returncode == 0
