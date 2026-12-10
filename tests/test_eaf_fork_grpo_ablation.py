import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from scripts import gpu13_eaf_fork_grpo_ablation as sup
from w2s.adopd_v6 import eaf_wave1, eaf_wave2, ipc, student
from w2s.musique_frontier_pi.data import dump, read
from w2s.unified_disagreement_opd.train import Lane


def turn(leaf=0, action=0, index=0):
    return student.Turn([1], [1, 2], [action], [-.69314718], (0,), True, 'look', None, 0,
                        leaf*50+index, 0, False, True)


def forest(mixed):
    leaves = []
    for i in range(4):
        reward = float(mixed and i == 2)
        state = SimpleNamespace(done=True, reward=reward)
        leaves.append(Lane(None, state, state, None, False, turns=[turn(i), turn(i, int(reward), 1)], max_turns=35))
    return 1, [], leaves, [], None


def test_credit_and_no_intervention():
    group = forest(True)
    (turns, rewards), credit, row = eaf_wave2.forest_input(group, 'D')
    assert rewards == [0, 0, 1, 0] and [credit[id(t)][0] for t, _, _ in turns] == [0, -.25, -.25, .75, -.25]
    assert all(credit[id(t)][1] == 0 for t, _, _ in turns)
    assert row['qualifying'] == row['rescued'] == 1 and row['student_tokens'] == 5 and row['teacher_tokens'] == 0
    group[2][1].turns[0].is_teacher_intervention = True
    with pytest.raises(AssertionError, match='four blind'):
        eaf_wave2.forest_input(group, 'D')


def test_teacher_scores_only_first_eight_trunk_turns(monkeypatch, tmp_path):
    from colab import alfworld_disagreement_opd as base
    q_calls, replays = [], []
    def lane(bench, stack, task, index, leaf, **kw):
        state = SimpleNamespace(done=False)
        lane = Lane(None, state, state, None, False, max_turns=35)
        lane.forest, lane.leaf, lane.facts = index, leaf, ('teacher-only',)
        if leaf:
            assert not kw.get('privilege', False)
            replays.append(kw['fork'])
            lane.turns = kw['trunk'].turns[:kw['fork']]
        else:
            assert kw['privilege']
        return lane
    def rollout(run, policy, lanes, budget):
        for obj in lanes:
            assert obj.max_turns == 35
            if obj.leaf == 0:
                obj.turns = [turn(index=i) for i in range(9)]
        return {}
    def score(t, temperature):
        assert t.privileged != t.blind and temperature == .8
        q_calls.append(t.identifier)
        q = torch.tensor([[0., 6. if t.identifier == 3 else 0.]])
        yield t.rows, q.log_softmax(-1)
    policy = SimpleNamespace(tokenizer=SimpleNamespace(convert_ids_to_tokens=list), hidden=lambda *a: torch.zeros(1,2),
                             project=lambda h: h, contexts=lambda lane, facts: ([1], [1,2], 0, False))
    monkeypatch.setattr(student, 'lane_for', lane)
    monkeypatch.setattr(student, 'rollout', rollout)
    groups = student.forests(tmp_path, policy, SimpleNamespace(name='alfworld'), ['task'], 0, base.Budget(100, 100),
                             score, seed=20261207, max_turns=35, intervene=None)
    assert q_calls == list(range(8)) and replays == [3]*3 and groups[0][0] == 3


@pytest.mark.parametrize('bad_metric', [None, 'g_D', 'opd_rows', 'opd_loss', 'weight'])
def test_d_s0_training_entry_real_pure_grpo_steps(tmp_path, monkeypatch, bad_metric):
    role = sup.D
    out = tmp_path / role
    out.mkdir()
    dump(tmp_path / 'lr_decision.json', dict(selected_lr='1e-4', n_match=128))
    probe = list(range(64))
    dump(tmp_path / 'probe_64.json', probe)
    model = torch.nn.Linear(1, 2, bias=False)
    torch.nn.init.zeros_(model.weight)
    policy = SimpleNamespace(model=model, temperature=.8, project=model,
                             hidden_batch=lambda turns: [torch.ones(1,1) for _ in turns])
    calls, probes, evals = [], [], []
    def query(*args):
        calls.append('fork')
    def remote(run, contract, name, *, client_name):
        assert name == client_name == role
        return None, query
    def forests(run, policy, bench, tasks, offset, budget, teacher, **kw):
        assert teacher is query and len(tasks) == 8
        assert kw == dict(seed=20261207, max_turns=35, intervene=None)
        query()
        return [forest(i < 4) for i in range(8)]
    optimize = student.optimize
    def check_opt(policy, teacher, inputs, named, optimizer, previous, **kw):
        assert teacher is None and previous is None and len(inputs) == 4
        step = optimize(policy, teacher, inputs, named, optimizer, previous, **kw)
        if bad_metric:
            step[bad_metric] = .1
        return step
    def evaluate(run, policy, bench, output, panels, **kw):
        assert (out / 'latest_checkpoint.pt').is_file() and not (out / 'complete.json').exists()
        evals.append(kw)
    monkeypatch.setattr(student, 'remote_teacher', remote)
    monkeypatch.setattr(student, 'forests', forests)
    monkeypatch.setattr(student, 'optimize', check_opt)
    monkeypatch.setattr(eaf_wave1, 'probe_metrics', lambda p, data, path, **kw: probes.append((data, kw['scheduled_update'])))
    monkeypatch.setattr(eaf_wave1, 'evaluate', evaluate)
    args = (tmp_path, policy, SimpleNamespace(train=list(range(9))), {}, role, dict(seeds=[20261207], contract={}))
    if bad_metric:
        with pytest.raises(AssertionError, match='OPD'):
            eaf_wave2.train(*args)
        assert not (out / 'complete.json').exists()
        return
    eaf_wave2.train(*args)
    assert calls == ['fork']*16 and probes == [(probe, i) for i in range(0, 33, 4)]
    rows = [json.loads(line) for line in (out / 'updates.jsonl').read_bytes().splitlines()]
    assert [r['scheduled_update'] for r in rows] == list(range(1,33)) and rows[-1]['forests'] == 128
    assert all(len(r['forest_metrics']) == 4 and all(f['teacher_tokens'] == 0 for f in r['forest_metrics']) for r in rows)
    assert all(r['g_D'] == r['opd_rows'] == r['opd_loss'] == r['weight'] == 0. for r in rows)
    assert all(r['g_R'] > 0 and r['delivered'] for r in rows[::2]) and model.weight.abs().sum() > 0
    assert all(r['g_R'] == 0 and not r['delivered'] for r in rows[1::2])
    assert evals == [dict(label='D_s0@128', observed_forests=128)] and read(out / 'complete.json')['forests'] == 128


def test_d_ipc_operation_allowlist():
    contract = dict(run_id='D', model_sha='m', tokenizer_sha='t')
    hdr = ipc.Client(None, contract, sup.D).header(2, 7)
    req = dict(hdr, op='forward', prompt=[0], raw=[1], rows=[0], temperature=.8)
    assert ipc.validate(req, contract, 4) == hdr
    for bad in [dict(op='propose_action'), dict(op='done'), dict(turn=8), dict(turn=50), dict(temperature=1.)]:
        with pytest.raises(ValueError):
            ipc.validate(dict(req, **bad), contract, 4)


@pytest.mark.parametrize('result', ['completed', 'teacher_failed', 'collision', 'stopped'])
def test_supervisor_dual_gpu_release(tmp_path, monkeypatch, result):
    run = tmp_path / 'run'
    run.mkdir()
    monkeypatch.setattr(sup, 'RUN', run)
    monkeypatch.setattr(sup, 'TMP', tmp_path / 'tmp')
    monkeypatch.setattr(sup, 'FROZEN', ())
    monkeypatch.setattr(sup, 'frozen', lambda *a: None)
    events, children = [], {}
    @contextmanager
    def leases(nv, gpus):
        assert gpus == (1, 3)
        try:
            yield {1: ('GPU-1', 1), 3: ('GPU-3', 3)}
        finally:
            events.append('unlock')
    class Child:
        def __init__(self, role):
            self.pid = 50 + sup.GPUS[role]
            self.role = role
            self.returncode = None
        def poll(self):
            if (run/'STOP').exists(): self.returncode = 1
            elif self.role == sup.D: self.returncode = 0
            elif result == 'teacher_failed' and sup.D in children: self.returncode = 1
            elif 'done' in events: self.returncode = 0
            return self.returncode
        def wait(self):
            assert self.poll() is not None
            return self.returncode
    def launch(role, uuid, fd):
        events.append(role)
        children[role] = Child(role)
        if role == 'teacher':
            (run / 'teacher.ready').touch()
        else:
            (run / role).mkdir()
            dump(run / role / 'complete.json', dict(forests=128))
            (run / role / 'model.ready').touch()
            if result == 'stopped': (run / 'STOP').touch()
        return children[role]
    def snapshot(nv, gpu):
        assert gpu in (1, 3)
        return dict(uuid=f'GPU-{gpu}', pids=[1000] if result == 'collision' and len(children)==2 else [])
    monkeypatch.setattr(sup, 'acquire', leases)
    monkeypatch.setattr(sup, 'snapshot', snapshot)
    monkeypatch.setattr(sup, 'launch', launch)
    monkeypatch.setattr(sup, 'Client', lambda path, cfg, client: SimpleNamespace(done=lambda: events.append('done')))
    rows = [dict(task_id=i, won=False) for i in range(274)]
    monkeypatch.setattr(sup.eaf_records, 'baseline', lambda *a: rows)
    monkeypatch.setattr(sup.eaf_records, 'checkpoint_rows', lambda *a: rows)
    if result in ('teacher_failed', 'collision'):
        with pytest.raises(RuntimeError): sup.supervise(None, dict(contract={}))
    else: sup.supervise(None, dict(contract={}))
    assert events == ['teacher', sup.D] + (['done'] if result == 'completed' else []) + ['unlock']
    status = read(run / 'status.json')
    assert status['phase'] == ('failed' if result in ('collision', 'teacher_failed') else result)
    assert set(status['workers']) == {'teacher', sup.D} and all('exit_code' in w for w in status['workers'].values())
