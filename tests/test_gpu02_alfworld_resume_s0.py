from contextlib import contextmanager, nullcontext
import json
from types import SimpleNamespace as NS

import pytest
import torch

from scripts import gpu02_alfworld_640k_resume_s0 as chain
from w2s.adopd_v6 import student
from w2s.adopd_v6.optimization import gate_error, gate_hard_error
from w2s.musique_frontier_pi.data import dump, read


def step():
    return dict(g_R=1., g_D=2., weight=.5, ratio=1., updated=True, changed=True,
                action_rows=8, opd_rows=8, forbidden_rows=0)


def test_budget_soft_gates_and_hard_breakers():
    row = dict(step(), tokens=146026, forest=16, batch=8)
    assert gate_error(row, 8, benchmark='alfworld', budget=640000) is None
    assert '144,000' in gate_error(row, 8, benchmark='alfworld', budget=160000)
    assert '240,000' in gate_error(dict(row, tokens=240001), 8, benchmark='alfworld', budget=640000)
    assert gate_hard_error(dict(row, ratio=1.11)) is None
    assert gate_hard_error(dict(row, forbidden_rows=1))
    assert gate_hard_error(dict(row, opd_rows=7))
    assert gate_hard_error(dict(row, g_D=0.))
    assert gate_hard_error(dict(row, g_R=float('nan')))


@pytest.mark.parametrize('starting_updates,starting_tokens', [(7, 126177), (8, 146026)])
def test_run_full_restores_checkpoint_and_filters_future_rows(tmp_path, monkeypatch, starting_updates, starting_tokens):
    source, output = tmp_path / 'adopd_s0', tmp_path / 'adopd_s0_resumed'
    source.mkdir()
    output.mkdir()
    (tmp_path / 'baseline').mkdir()
    param = torch.nn.Parameter(torch.tensor([1.25]))
    optimizer = torch.optim.AdamW([param], lr=1e-5, weight_decay=0)
    param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    adapter_value = param.detach().clone()
    cpu_rng = torch.random.get_rng_state()
    tasks = [NS(task_id=f'train:{i}') for i in range(40)]
    bench = NS(name='alfworld', train=tasks, final=[NS(task_id='unseen')])
    panels = dict(valid_unseen=bench.final, valid_seen=[NS(task_id='seen')])
    panel_ids = dict(train=[t.task_id for t in tasks], valid_unseen=['unseen'], valid_seen=['seen'])
    dump(source / 'panels.json', panel_ids)
    task_ids = [t.task_id for t in tasks[:starting_updates * 2]]
    state = dict(train_gen_tokens=starting_tokens, updates=starting_updates, full_forests=starting_updates * 2,
                 task_ids=task_ids, updated_at=starting_tokens, previous_weight=.06263,
                 completed_milestones=[], seed=20261207, arm='adopd_grpo', complete_batches=starting_updates,
                 gate_cases=dict(k_zero=2, equal_reward=3, dual_signal=4), rng_state=dict(cpu=cpu_rng, cuda=None))
    student.base.save_checkpoint(source / 'latest_checkpoint.pt', state, [('lora', param)], optimizer)
    historical = dict(step(), task=tasks[0].task_id, tokens=starting_tokens, forest=starting_updates * 2, batch=starting_updates)
    later = dict(historical, tokens=starting_tokens + 19849)
    (source / 'forests.jsonl').write_text(json.dumps(historical) + '\n' + json.dumps(later) + '\n', encoding='utf-8')
    original = (source / 'forests.jsonl').read_bytes()
    with torch.no_grad():
        param.zero_()
    fake_model = NS(named_parameters=lambda: [('lora', param)], disable_adapter=nullcontext)
    monkeypatch.setattr(student, 'Student', lambda *a, **kw: NS(model=fake_model, tokenizer=None))
    monkeypatch.setattr(student, 'load_alfworld_full', lambda *a: (bench, panels))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(student, 'remote_teacher', lambda *a, **kw: (None, object()))
    monkeypatch.setattr(student, 'file_lock', lambda *a: nullcontext())
    monkeypatch.setattr(student, 'heavy_phase', lambda *a: nullcontext())
    monkeypatch.setattr(student, 'evaluate_panels', lambda *a: None)
    (tmp_path / 'teacher.healthy').touch()
    checks = []

    def forests(_run, _policy, _bench, batch, index, window, _teacher, **kw):
        if not checks:
            assert index == len(task_ids)
            assert torch.equal(param.detach(), adapter_value)
            assert torch.equal(torch.random.get_rng_state(), cpu_rng)
        used = min(window.remaining, 19849)
        window.remaining -= used
        item = NS(raw=[0] * (used // 8), rows=(0,), valid=True, cropped=0)
        leaves = [NS(turns=[item], complete=True, current=NS(reward=float(i == 0))) for i in range(4)]
        return [(0, [], leaves, [{'raw': [0] * (used % 8)}], None), (0, [], leaves, [], None)]

    def optimize(_policy, _teacher, _inputs, named, restored_optimizer, previous, **kw):
        if not checks:
            assert restored_optimizer.state[param]['step'].item() == 1
            assert previous == .06263
        checks.append(True)
        param.grad = torch.ones_like(param)
        restored_optimizer.step()
        restored_optimizer.zero_grad(set_to_none=True)
        return dict(step(), ratio=1.11 if len(checks) == 1 else 1.)

    monkeypatch.setattr(student, 'forests', forests)
    monkeypatch.setattr(student, 'optimize', optimize)
    with pytest.warns(RuntimeWarning) if starting_updates == 7 else nullcontext():
        student.run_full_alfworld(tmp_path, tmp_path, output, {}, 20261207,
                                 client_name='alfworld_s0', heavy_lock_path=tmp_path / 'heavy', resume_from=source)
    summary = read(output / 'summary.json')
    assert summary['train_gen_tokens'] == 640000
    assert summary['task_ids'][:len(task_ids)] == task_ids
    assert summary['completed_milestones'] == [160000, 320000, 480000, 640000]
    rows = [json.loads(line) for line in (output / 'forests.jsonl').read_text().splitlines()]
    assert rows[0] == historical and sum(row == later for row in rows) == 0
    assert len({(row['tokens'], row['task']) for row in rows}) == len(rows)
    assert (source / 'forests.jsonl').read_bytes() == original
    assert read(output / 'panels.json') == panel_ids
    assert read(output / 'update8.json')['pass_gate'] is True
    if starting_updates == 7:
        assert read(output / 'update8.json')['warnings'][0]['level'] == 'WARNING'
        assert (output / 'warnings.jsonl').is_file()
    latest = torch.load(output / 'latest_checkpoint.pt', weights_only=True)
    assert latest['state']['previous_weight'] == .5
    assert latest['state']['train_gen_tokens'] == 640000
    assert latest['optimizer']['state'][0]['step'].item() == 1 + len(checks)
    assert all((output / f'checkpoint_{m}k.pt').is_file() for m in (160, 320, 480, 640))


def test_resume_colocation_and_staggered_handoff(tmp_path, monkeypatch):
    monkeypatch.setattr(chain, 'RUN', tmp_path)
    (tmp_path / 'locks').mkdir()
    dump(tmp_path / 'status.json', dict(workers={}))
    trace, processes = [], {}
    living = dict.fromkeys(chain.STARTS, True)
    monkeypatch.setattr(chain, 'alive', lambda pid: living[pid])
    monkeypatch.setattr(chain, 'verify', lambda role: trace.append(f'verify {role}'))

    def apps(_, gpu):
        assert gpu in {0, 2}
        pids = {chain.TEACHER: 64318} if gpu == 0 and living[chain.TEACHER] else {}
        if gpu == 2 and living[chain.STUDENT]:
            pids[chain.STUDENT] = 19014
        for role, child in processes.items():
            if child.returncode is None and chain.ROLES[role][0] == gpu:
                pids[child.pid] = 19000
        return gpu, pids
    monkeypatch.setattr(chain, 'gpu_apps', apps)
    nv = NS(nvmlDeviceGetMemoryInfo=lambda _: NS(free=61000 * 2**20))

    @contextmanager
    def lease(_, role):
        if role == chain.RESUME:
            assert living[chain.STUDENT] and living[chain.SUPERVISOR] and living[chain.TEACHER]
            chain.colocate_ready(nv)
        else:
            assert not living[chain.STUDENT] and not living[chain.SUPERVISOR]
        yield chain.ROLES[role][0]
    monkeypatch.setattr(chain, 'lease', lease)

    def launch(role, gpu):
        assert chain.ROLES[role][0] == gpu and gpu in {0, 2}
        trace.append(role)
        out = tmp_path / role
        out.mkdir()
        (out / 'model.ready').touch()
        child = processes[role] = NS(pid=200 + len(processes), returncode=None)
        child.poll = lambda: child.returncode
        return child
    monkeypatch.setattr(chain, 'launch', launch)

    def sleep(_):
        if chain.ROOT0 in processes:
            processes[chain.ROOT0].returncode = processes[chain.ROOT1].returncode = 0
        else:
            assert processes[chain.RESUME].returncode is None
            processes[chain.RESUME].returncode = 0
            living[chain.STUDENT] = living[chain.SUPERVISOR] = False
    monkeypatch.setattr(chain.time, 'sleep', sleep)

    def client(path, contract, owner):
        assert path == tmp_path / 'ipc/t.sock' and owner == 'supervisor'
        assert chain.ROOT1 in processes and chain.ROOT0 not in processes
        assert living[chain.TEACHER]
        def done():
            trace.append('teacher done')
            living[chain.TEACHER] = False
        return NS(done=done)
    monkeypatch.setattr(chain, 'Client', client)
    chain.supervise(nv, dict(contract={}, git_commit_sha='test'))
    assert trace.index(chain.RESUME) < trace.index(chain.ROOT1) < trace.index('teacher done') < trace.index(chain.ROOT0)
    assert read(tmp_path / 'resume_s0_status.json')['phase'] == 'completed'
    assert living[12091] and living[12092]
    assert set(chain.GPUS) == {0, 2}
