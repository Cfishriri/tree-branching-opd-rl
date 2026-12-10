from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest
import torch

from scripts import gpu3_eaf_wave2_first_r07 as r07
from w2s.adopd_v6 import eaf_wave1 as e, ipc
from w2s.musique_frontier_pi.data import dump, read


def test_role_specific_teacher_protocol():
    contract = dict(run_id='r07', model_sha='m', tokenizer_sha='t')
    def request(role):
        c = ipc.Client('unused', contract, role)
        return ipc.validate(dict(c.header(0, 0), op='forward', prompt=[0], raw=[1], rows=[0], temperature=.8),
                            contract, 4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        answers = list(pool.map(request, ['A_s0', 'F_s0'] * 12))
    assert len({r['request_id'] for r in answers}) == 24
    assert {r['benchmark'] for r in answers} == {'A_s0', 'F_s0'}
    for role in ipc.EAF_CLIENTS:
        info = ipc.Client(None, contract, role).header(2, 1)
        with pytest.raises(ValueError):
            ipc.validate(dict(info, op='done'), contract, 4)
        proposal = dict(info, op='propose_action', prompt=[0], thought_prefix=[], legal_commands=['go'], excluded_command='stop')
        if role.startswith('F'):
            assert ipc.validate(proposal, contract, 4) == info
        else:
            with pytest.raises(ValueError):
                ipc.validate(proposal, contract, 4)


def test_exact_resume_matches_uninterrupted_adam_and_rng(tmp_path, monkeypatch):
    bench = SimpleNamespace(train=list(range(7)))
    calls = []
    def forests(run, policy, bench, tasks, cursor, *args, **kwargs):
        calls.append((cursor, tasks))
        leaf = SimpleNamespace(complete=True, turns=[SimpleNamespace(raw=[1, 2], valid=True)],
                               current=SimpleNamespace(reward=1., won=True))
        return [(0, [], [leaf]*4, [], None)]*8
    def optimize(policy, teacher, inputs, named, optimizer, previous, **kwargs):
        for _, p in named:
            p.grad = torch.rand_like(p)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return dict(updated=True, g_R=1., grpo_loss=0.)
    monkeypatch.setattr(e.student, 'forests', forests)
    monkeypatch.setattr(e.student, 'optimize', optimize)
    monkeypatch.setattr(e, 'probe_metrics', lambda policy, probe, out, **kw: e.append(out / 'probe_metrics.jsonl', kw))
    dump(tmp_path / 'probe_64.json', [1])
    def train(name, target, *, resume=False):
        torch.manual_seed(123)
        model = torch.nn.Linear(2, 1)
        out = tmp_path / name
        cp = out / 'latest_checkpoint.pt'
        e.train_arm(tmp_path, SimpleNamespace(model=model), bench, out, seed=2, learning_rate=.01,
                    target_forests=target, resume_checkpoint=cp if resume else None)
        return torch.load(cp, weights_only=True)
    expected = train('continuous', 24)
    saved = train('split', 16)
    assert saved['state']['scheduled_update'] == 4
    extra = dict(scheduled_update=5, forests=20, cumulative_rollout_tokens=9999, cumulative_wall_seconds=9999)
    e.append(tmp_path / 'split/updates.jsonl', extra)
    e.append(tmp_path / 'split/probe_metrics.jsonl', dict(scheduled_update=8, forests=32))
    actual = train('split', 24, resume=True)
    assert calls[-1] == (16, [i % 7 for i in range(16, 24)])
    for key in ('seed', 'forests', 'task_cursor', 'scheduled_update', 'learning_rate', 'cumulative_rollout_tokens'):
        assert actual['state'][key] == expected['state'][key]
    for key, p in actual['adapter'].items():
        assert torch.equal(p, expected['adapter'][key])
    assert torch.equal(actual['rng_state']['cpu'], expected['rng_state']['cpu'])
    for i, values in actual['optimizer']['state'].items():
        for k, v in values.items():
            assert torch.equal(v, expected['optimizer']['state'][i][k])
    rows = [json.loads(line) for line in (tmp_path / 'split/updates.jsonl').read_bytes().splitlines()]
    assert [r['scheduled_update'] for r in rows] == list(range(1, 7))
    assert rows[4]['cumulative_rollout_tokens'] == rows[3]['cumulative_rollout_tokens'] + rows[4]['rollout_tokens']
    assert rows[4]['cumulative_wall_seconds'] >= saved['state']['cumulative_wall_seconds']


def test_legacy_smoke_prefix_and_seed1_fallback(tmp_path):
    src, run = tmp_path / 'r06', tmp_path / 'r07'
    src.mkdir(); run.mkdir()
    win = 'smoke_lr_1e4'
    (run / win).mkdir()
    dump(run / 'lr_decision.json', dict(winner_role=win))
    for role in r07.E_ROLES:
        (src / role).mkdir()
        e.append(src / role / 'updates.jsonl', dict(scheduled_update=25, forests=100))
    (src / 'E_s0/latest_checkpoint.pt').write_bytes(b'weights')
    for i in range(25):
        row = dict(scheduled_update=i, forests=4*i, cumulative_rollout_tokens=10*i, cumulative_wall_seconds=i)
        if i:
            e.append(run / win / 'updates.jsonl', row)
        if i % 4 == 0:
            e.append(run / win / 'probe_metrics.jsonl', row)
    for role in r07.E_ROLES:
        r07.archive_e(src, run, role)
    assert read(run / 'E_s0/handoff.json')['mode'] == 'resume'
    assert read(run / 'E_s1/handoff.json')['seed'] == 20261208 and not (run / 'E_s1/updates.jsonl').exists()
    state = dict(scheduled_update=24, forests=96)
    tail = e.resume_ledgers(run / 'E_s0', state)
    assert tail['cumulative_rollout_tokens'] == 240 and tail['cumulative_wall_seconds'] == 24
    assert (run / 'E_s0/updates.jsonl').read_bytes() == b''
    assert (src / 'E_s0/updates.jsonl').read_bytes()


@pytest.mark.parametrize('failed', [None, 'F_s0', 'teacher'])
def test_handoff_and_parallel_pairs(tmp_path, monkeypatch, failed):
    run, source = tmp_path / 'run', tmp_path / 'source'
    run.mkdir(); source.mkdir()
    monkeypatch.setattr(r07, 'RUN', run)
    monkeypatch.setattr(r07, 'TMP', tmp_path / 'tmp')
    monkeypatch.setattr(r07, 'FROZEN', ())
    uuids = {str(i): f'GPU-{i}' for i in (1, 3)}
    dump(source / 'gpu_plan.json', dict(gpus=[1, 3], uuids=uuids))
    dump(source / 'status.json', dict(pid=700, workers={'E_s1':dict(pid=701)}))
    events, active, issued = [], set(), {}
    @contextmanager
    def lock(uuid):
        if uuid != 'GPU-2':
            assert (source / 'STOP').exists()
        events.append('lock ' + uuid)
        active.add(uuid)
        try:
            yield 3
        finally:
            active.remove(uuid)
            events.append('unlock ' + uuid)
    monkeypatch.setattr(r07, 'uuid_lock', lock)
    def snapshot(nv, gpu):
        assert gpu in (1, 2, 3)
        return dict(uuid=f'GPU-{gpu}', pids=[], used=767*2**20)
    monkeypatch.setattr(r07, 'snapshot', snapshot)
    monkeypatch.setattr(r07, 'pid_token', lambda pid: 'birth' if not (source / 'STOP').exists() else None)
    monkeypatch.setattr(r07, 'frozen', lambda *args: None)
    class Child:
        def __init__(self, role):
            self.role = role
            self.pid = 500 + len(events)
        def poll(self):
            if self.role == 'teacher':
                if failed == 'teacher': return 1
                return 0 if 'done' in events or (run / 'STOP').exists() else None
            return int(self.role == failed) if len([r for r in issued if r != 'teacher']) % 2 == 0 else None
        def wait(self):
            assert self.poll() is not None
    def launch(role, gpu, uuid, fd):
        assert uuid in active
        assert gpu == (2 if role == 'teacher' else 3 if role.startswith('F') or role == 'E_s1' else 1)
        events.append(role)
        if role == 'teacher':
            assert not (source / 'STOP').exists()
            (run / 'teacher.ready').touch()
        else:
            assert (source / 'STOP').is_file()
            if role.startswith('E'):
                assert 'GPU-2' not in active
            (run / role).mkdir(exist_ok=True)
            if role != failed:
                dump(run / role / 'complete.json', {})
        issued[role] = Child(role)
        return issued[role]
    monkeypatch.setattr(r07, 'launch', launch)
    monkeypatch.setattr(r07, 'Client', lambda *args: SimpleNamespace(done=lambda: events.append('done')))
    monkeypatch.setattr(r07, 'archive_e', lambda *args: events.append('copy ' + args[-1]))
    monkeypatch.setattr(r07, 'stage2_summary', lambda *args: events.append('summary'))
    monkeypatch.setattr(r07.records, 'final_report', lambda *args: dump(run / 'eaf_final_report.json', {}))
    if failed == 'teacher':
        with pytest.raises(RuntimeError, match='Teacher exited'):
            r07.supervise(None, {}, source, 2, (1, 3))
        assert not (source / 'STOP').exists() and not active
        return
    r07.supervise(None, dict(contract={}), source, 2, (1, 3))
    assert events == ['lock GPU-2', 'teacher', 'lock GPU-1', 'lock GPU-3', 'A_s0', 'F_s0', 'A_s1', 'F_s1',
                      'done', 'unlock GPU-2', 'copy E_s0', 'copy E_s1', 'E_s0', 'E_s1', 'summary', 'unlock GPU-3', 'unlock GPU-1']
    state = read(run / 'status.json')
    assert state['failures'] == ([failed] if failed else []) and not state['retry'] and not active
    assert (run / 'eaf_final_report.json').exists() == (failed is None)
    assert state['phase'] == ('incomplete' if failed else 'completed')


def test_busy_device_after_lock_rolls_back(monkeypatch):
    observed, locks = [], []
    @contextmanager
    def lock(uuid):
        locks.append(uuid)
        try:
            yield 3
        finally:
            locks.pop()
    def snap(nv, gpu):
        observed.append(gpu)
        return dict(uuid=f'GPU-{gpu}', used=767*2**20, pids=[9] if len(observed) == 4 else [])
    monkeypatch.setattr(r07, 'uuid_lock', lock)
    monkeypatch.setattr(r07, 'snapshot', snap)
    with pytest.raises(RuntimeError, match='unavailable'), r07.acquire(None, (1, 3)):
        pytest.fail('Foreign PID admitted')
    assert observed == [1, 1, 3, 3] and locks == []
