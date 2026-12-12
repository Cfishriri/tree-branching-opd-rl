from contextlib import contextmanager, ExitStack
import json
import re
from types import SimpleNamespace

import pytest
import torch

from scripts import gpu13_eaf_eval256_and_p1f_hard_gate as queue
from w2s.adopd_v6 import eaf_wave1, eaf_wave2, ipc, optimization, student
from w2s.musique_frontier_pi.data import dump, read
from w2s.unified_disagreement_opd.train import Lane


def group(rewards=(1, 0, 0, 0), deviated=True):
    leaves = []
    for i, reward in enumerate(rewards):
        state = SimpleNamespace(done=True, reward=reward)
        turns = []
        for t in range(2):
            intervention = deviated and i >= 2 and t == 0
            raw = [0, 0] if intervention else [int(i in (0, 2))]
            turns.append(student.Turn([0], [0, 1], raw, [] if intervention else [-.69314718],
                                      tuple(range(len(raw))), True, 'look', state, 0, i*50+t, 0, False,
                                      is_teacher_intervention=intervention))
        leaves.append(Lane(None, state, state, None, False, turns=turns, max_turns=35))
    leaves[0].teacher_tokens = 2 if deviated else 0
    return 0, [], leaves, [], None


def tiny_policy():
    model = torch.nn.Linear(1, 2, bias=False)
    torch.nn.init.zeros_(model.weight)
    return SimpleNamespace(model=model, temperature=.8, project=model,
                           hidden_batch=lambda turns: [torch.ones(len(t.rows), 1) for t in turns])


def update(forest, hard_gate):
    data, credit, ledger = eaf_wave2.forest_input(forest, 'F', hard_gate=hard_gate)
    queried = []
    policy = tiny_policy()
    def query(turn, temperature):
        queried.append(turn.identifier)
        yield turn.rows, torch.tensor([[0., 1.]]).log_softmax(-1).expand(len(turn.rows), -1)
    opt = torch.optim.SGD(policy.model.parameters(), lr=.1)
    step = optimization.optimize(policy, query, [data], list(policy.model.named_parameters()), opt, None,
                                 credit=credit, turn_micro_batch=2)
    return step, credit, ledger, queried, policy.model.weight.detach().view(torch.int32)


def test_negative_gate_preserves_student_denominator_and_gradients():
    forest = group()
    step, credit, row, queried, bits = update(forest, True)
    assert row['hard_gated_zero'] and row['gated_teacher_rows'] == 2 and row['delta'] == -.5
    assert credit[id(forest[2][2].turns[0])] == (0., 0., 0.)
    assert queried == [0, 1, 50, 51, 101, 151]
    assert step['opd_rows'] == step['grpo_rows'] == 6 and step['action_rows'] == 8
    assert step['gated_opd_rows'] == 2 and not optimization.gate_hard_error(step)
    logp = torch.zeros(2).log_softmax(-1)
    q = torch.tensor([0., 1.]).log_softmax(-1)
    assert step['opd_loss'] == pytest.approx(float((logp.exp() * (logp-q)).sum()) * 6/8)
    assert step['changed'] and bits.any() and step['g_R'] > 0 and step['g_D'] > 0
    assert step['ratio'] == pytest.approx(1.)
    assert step['g_R'] == update(forest, False)[0]['g_R']
    # Even a different off-policy action cannot affect either gradient.
    forest[2][2].turns[0].raw[:] = [99, 99]
    other = update(forest, True)
    assert other[0] == step and torch.equal(bits, other[-1])
    queue.gate_check()


@pytest.mark.parametrize('rewards,deviated', [((0, 0, 1, 1), True), ((0, 0, 1, 0), True),
                                              ((1, 0, 1, 0), True), ((1, 1, 0, 0), False)])
def test_nonnegative_and_fallback_bitwise_f(rewards, deviated):
    forest = group(rewards, deviated)
    f, p = update(forest, False), update(forest, True)
    assert f[:-1] == p[:-1] and torch.equal(f[-1], p[-1])
    assert not p[2]['hard_gated_zero'] and p[0]['gated_opd_rows'] == 0
    if deviated:
        assert p[1][id(forest[2][2].turns[0])] == (0., p[2]['delta']/3)


def test_p1f_ipc_permissions():
    contract = dict(run_id='p1f', model_sha='m', tokenizer_sha='t')
    info = ipc.Client(None, contract, queue.STUDENT).header(0, 0)
    assert ipc.validate(dict(info, op='forward', prompt=[0], raw=[1], rows=[0], temperature=.8), contract, 4) == info
    assert ipc.validate(dict(info, op='propose_action', prompt=[0], thought_prefix=[], legal_commands=['go'],
                             excluded_command='look'), contract, 4) == info
    with pytest.raises(ValueError):
        ipc.validate(dict(info, op='done'), contract, 4)


def test_p1f_real_prefetch_and_ledger(tmp_path, monkeypatch):
    role = queue.STUDENT
    (tmp_path / role).mkdir()
    dump(tmp_path / 'lr_decision.json', dict(n_match=128, selected_lr=1e-4))
    dump(tmp_path / 'probe_64.json', [])
    queried, evaluated = [], []
    class Event:
        def wait(self): pass
        def record(self): pass
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(eaf_wave1, 'probe_metrics', lambda *a, **kw: None)
    monkeypatch.setattr(eaf_wave1, 'evaluate', lambda *a, **kw: evaluated.append(kw))
    def targets(turn, temp):
        assert not turn.is_teacher_intervention
        queried.append(turn.identifier)
        yield turn.rows, torch.tensor([[0., 1.]]).log_softmax(-1)
    def remote(run, contract, name, **kwargs):
        assert name == role and kwargs == dict(client_name=role)
        return object(), targets
    def forests(run, policy, bench, tasks, offset, budget, teacher, **kwargs):
        assert kwargs['seed'] == queue.SEED and kwargs['max_turns'] == 35 and callable(kwargs['intervene'])
        assert tasks == list(range(offset, offset+8))
        return [group() for _ in tasks]
    monkeypatch.setattr(student, 'remote_teacher', remote)
    monkeypatch.setattr(student, 'forests', forests)
    eaf_wave2.train(tmp_path, tiny_policy(), SimpleNamespace(train=list(range(128))), {}, role,
                    dict(seeds=[queue.SEED], contract={}))
    steps = list(map(json.loads, (tmp_path / role / 'updates.jsonl').read_text().splitlines()))
    assert len(steps) == 32 and queried == [0, 1, 50, 51, 101, 151]*128
    for n, row in enumerate(steps, 1):
        assert row['hard_gated_forests'] == 4 and row['hard_gated_rows'] == row['gated_opd_rows'] == 8
        assert row['cumulative_hard_gated_rows'] == n*8 and row['cumulative_hard_gated_forests'] == n*4
        assert row['opd_rows'] == 24 and row['action_rows'] == 32 and row['delivered']
        assert all(f['hard_gated_zero'] and f['gated_teacher_rows'] == 2 for f in row['forest_metrics'])
    assert evaluated == [dict(label='P1F_s0@128', observed_forests=128)]
    assert (tmp_path / role / 'latest_checkpoint.pt').is_file()


def test_e256_checkpoint(tmp_path):
    path = tmp_path / 'checkpoint_256.pt'
    model = torch.nn.Module()
    model.lora_A = torch.nn.Parameter(torch.ones(1))
    model.lora_B = torch.nn.Parameter(torch.zeros(1))
    def save(forests=256, seed=queue.SEED, b=1., dtype=torch.float32):
        torch.save(dict(state=dict(forests=forests, seed=seed),
                        adapter=dict(lora_A=torch.ones(1), lora_B=torch.tensor([b], dtype=dtype))), path)
    for kwargs in (dict(forests=128), dict(seed=0), dict(b=0.), dict(b=float('nan')), dict(dtype=torch.float16)):
        save(**kwargs)
        with pytest.raises(RuntimeError):
            queue.load_e256(path, model)
        assert not model.lora_B.item()
    save()
    assert queue.load_e256(path, model)['forests'] == 256 and model.lora_B.item() == 1.
    with pytest.raises(RuntimeError, match='identical'):
        queue.load_e256(path, model)


@pytest.mark.parametrize('first,second_free,lag', [(1, 2, 0), (1, 5, 0), (3, 2, 0), (3, 5, 0),
                                                   (1, 2, 1), (1, 6, 2)])
def test_staggered_queue(tmp_path, monkeypatch, first, second_free, lag):
    from test_eaf_wave1 import eval_fixture
    ev, teacher, student_role = queue.EVAL, queue.TEACHER, queue.STUDENT
    second = 4 - first
    monkeypatch.setattr(queue, 'RUN', tmp_path)
    eval_fixture(tmp_path, '0k')
    eval_fixture(tmp_path, 'E_s0@128', 128)
    def prepare(cfg):
        return (queue.records.eval_rows(tmp_path / 'eval_0k.jsonl', '0k'),
                queue.records.eval_rows(tmp_path / 'eval_E_s0@128.jsonl', 'E_s0@128', 128))
    monkeypatch.setattr(queue, 'prepare', prepare)
    tick = 0
    active, leases, launches, done = {}, set(), [], []
    def sleep(dt):
        nonlocal tick
        assert dt < 1 and tick < 10
        for gpu, release in ((first, 1), (second, second_free)):
            if tick >= release and not (gpu == first and 3 <= tick < 3+lag):
                assert gpu in active
        tick += 1
    monkeypatch.setattr(queue, 'time', SimpleNamespace(sleep=sleep))
    def snapshot(nv, gpu):
        assert gpu in (1, 3)
        if gpu == first and gpu not in active and 3 <= tick < 3+lag:
            return dict(uuid=f'GPU-{gpu}', pids=[100] if tick == 3 else [], used=3 << 30)
        busy = tick < (1 if gpu == first else second_free)
        pids = [999] if busy else ([active[gpu].pid] if gpu in active else [])
        return dict(uuid=f'GPU-{gpu}', pids=pids, used=1024)
    monkeypatch.setattr(queue, 'snapshot', snapshot)
    monkeypatch.setattr(queue, 'pid_token', lambda pid: None if pid == 100 else 'live')
    @contextmanager
    def lock(uuid):
        assert uuid not in leases
        leases.add(uuid)
        try:
            yield 42
        finally:
            leases.remove(uuid)
    monkeypatch.setattr(queue, 'uuid_lock', lock)
    class Child:
        def poll(self):
            if self.role == ev and tick >= 3:
                eval_fixture(tmp_path / ev, 'E_s0@256', 256)
            elif self.role == student_role and tick >= 7:
                eval_fixture(tmp_path / student_role, 'P1F_s0@128', 128)
                dump(tmp_path / student_role / 'complete.json', dict(forests=128))
                (tmp_path / student_role / 'latest_checkpoint.pt').touch()
            else:
                return None
            del active[self.gpu]
            return 0
        def wait(self, timeout):
            assert self.role == teacher and done == [queue.SUPERVISOR]
            del active[self.gpu]
            return 0
    def launch(run, tmp, entry, role, title, uuid, fd):
        assert uuid in leases and fd == 42 and len(title.encode()) <= 15
        if role == ev:
            assert title == 'E_s0_eval256'
        else:
            assert re.fullmatch('P1F_' + ('t' if role == teacher else 's') + r'_end_\d\d_\d\d', title)
        child = Child()
        child.gpu = int(uuid[-1])
        child.role, child.pid = role, 100 + len(launches)
        assert child.gpu not in active and read(run / 'gpu_plan.json')['assignments'][role] == child.gpu
        active[child.gpu] = child
        launches.append((role, child.gpu, tick))
        return child
    monkeypatch.setattr(queue, 'launch_worker', launch)
    monkeypatch.setattr(queue, 'Client', lambda path, contract, owner: SimpleNamespace(done=lambda: done.append(owner)))
    queue.supervise(None, dict(contract={}, git_commit_sha='abc'))
    assert launches == [(ev, first, 1), (teacher, second if second_free < 3 else first, min(3+lag, second_free)),
                        (student_role, first if second_free < 3 else second, max(3+lag, second_free))]
    status = read(tmp_path / 'status.json')
    assert status['phase'] == 'completed' and not status['retry'] and not active and not leases
    assert set(status['paired']) == {'E_s0@256_vs_0k', 'E_s0@256_vs_E_s0@128', 'P1F_s0@128_vs_0k'}
    assert all(p['count'] == 274 and p['p_value'] == 1. for p in status['paired'].values())
    assert not (tmp_path / 'STOP').exists()


def test_admission_rechecks_and_releases_on_race(monkeypatch):
    rows = iter([dict(uuid='GPU-1', pids=pids, used=0) for pids in ([], [123])])
    monkeypatch.setattr(queue, 'snapshot', lambda nv, gpu: next(rows))
    held = []
    @contextmanager
    def lock(uuid):
        held.append(uuid)
        try:
            yield 42
        finally:
            held.pop()
    monkeypatch.setattr(queue, 'uuid_lock', lock)
    with ExitStack() as stack:
        assert not queue.available(None, 1, {}, stack) and not held
    with pytest.raises(RuntimeError, match='Only GPUs'):
        queue.supervise(None, {}, (1, 2))


@pytest.mark.parametrize('uuid,pids,token', [('GPU-1', [100, 200], None), ('GPU-1', [100], 'reused'),
                                             ('GPU-3', [], None)])
def test_leased_gpu_rejects_foreign_or_reused_pid_and_uuid_change(monkeypatch, uuid, pids, token):
    monkeypatch.setattr(queue, 'snapshot', lambda nv, gpu: dict(uuid=uuid, pids=pids, used=0))
    monkeypatch.setattr(queue, 'pid_token', lambda pid: token)
    with pytest.raises(RuntimeError, match='Foreign|UUID'):
        queue.available(None, 1, {1: ('GPU-1', 42)}, None, 100)
