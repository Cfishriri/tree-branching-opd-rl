from contextlib import contextmanager
import sys
from types import SimpleNamespace as NS

import torch

from scripts import gpu02_alfworld_640k_2seed as chain
from w2s.adopd_v6 import benchmarks, student
from w2s.musique_frontier_pi.data import dump, read


def test_checkpoint_and_dual_eval_use_heavy_lock(tmp_path, monkeypatch):
    tasks = lambda split, n: [NS(task_id=f'{split}:{i}', kind='look') for i in range(n)]
    bench = NS(name='alfworld', train=tasks('train', 40), final=tasks('valid_unseen', 134))
    (tmp_path / 'data/alfworld/train').mkdir(parents=True)
    monkeypatch.setattr(benchmarks.existing, 'load', lambda *_: bench)
    monkeypatch.setattr(benchmarks.existing.base, 'roster', lambda _, split, count: tasks(split, count))
    _, panels = benchmarks.load_alfworld_full(tmp_path, None, 20261208)
    param = torch.nn.Parameter(torch.tensor([1.]))
    named = [('lora', param)]
    trace = []
    monkeypatch.setitem(sys.modules, 'fcntl', NS(LOCK_EX=1, flock=lambda *_: trace.append('lock')))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: trace.append('clear'))

    def forests(_run, _policy, _bench, batch, index, window, _teacher, *, seed, **_):
        assert seed == 20261208 and len(batch) == 2
        tokens = min(window.remaining, 19_000)
        window.remaining -= tokens
        if tokens < 19_000:
            return [(0, [], [], [{'raw': [0] * tokens}], None), (0, [], [], [], None)]
        item = NS(raw=[0] * 2375, valid=True, rows=(0,), cropped=0)
        leaves = [NS(turns=[item], complete=True, current=NS(reward=float(i == 0))) for i in range(4)]
        return [(0, [], leaves, [], None)] * 2

    def optimize(_, __, ___, named, optimizer, previous, *, turn_micro_batch):
        assert turn_micro_batch == 4 and trace[-2:] == ['lock', 'clear']
        named[0][1].grad = torch.ones_like(param)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return dict(g_R=1., g_D=2., weight=.5, ratio=1., updated=True, changed=True, opd_rows=8,
                    action_rows=8, forbidden_rows=0)

    def evaluate(_run, _policy, _bench, path, tasks, mark, observed):
        assert trace[-1] == 'lock' and observed == mark - 8000
        trace.append((mark, len(tasks)))
        path.touch()

    monkeypatch.setattr(student, 'forests', forests)
    monkeypatch.setattr(student, 'optimize', optimize)
    monkeypatch.setattr(student, 'evaluate', evaluate)
    monkeypatch.setattr(student, 'gate_error', lambda *_a, **_kw: None)
    marks = (160_000, 320_000)
    student.train(tmp_path, None, bench, tmp_path, named, object(), seed=20261208, budget=marks[-1],
                  milestones=marks, panels=panels, turn_micro_batch=4, heavy_lock_path=tmp_path / 'heavy.lock',
                  save_every_update=True)
    assert [event for event in trace if isinstance(event, tuple)] == [(m, n) for m in marks for n in (134, 140)]
    ckpt = torch.load(tmp_path / 'checkpoint_160k.pt', weights_only=True)
    latest = torch.load(tmp_path / 'latest_checkpoint.pt', weights_only=True)
    state = ckpt['state']
    assert (state['train_gen_tokens'], state['updates'], state['previous_weight']) == (160_000, 8, .5)
    assert state['completed_milestones'] == [160_000] and state['seed'] == 20261208 and state['arm'] == 'adopd_grpo'
    assert isinstance(state['rng_state']['cpu'], torch.Tensor)
    assert latest['state']['train_gen_tokens'] == 320_000 and latest['state']['completed_milestones'] == list(marks)
    assert not torch.equal(ckpt['adapter']['lora'], latest['adapter']['lora'])
    with torch.no_grad():
        param.copy_(latest['adapter']['lora'])
    optimizer = torch.optim.AdamW([param])
    optimizer.load_state_dict(latest['optimizer'])
    assert optimizer.state[param]['step'].item() == 16


def test_staggered_handoffs_wait_for_gpu2_load(tmp_path, monkeypatch):
    old, run = tmp_path / 'old', tmp_path / 'new'
    (old / 'scienceworld_32b_nopriv').mkdir(parents=True)
    run.mkdir()
    (run / 'prior_frozen.json').touch()
    dump(old / 'launch.json', dict(contract={}))
    monkeypatch.setattr(chain, 'OLD', old)
    monkeypatch.setattr(chain, 'RUN', run)
    trace, processes, old_teacher = [], {}, [True]
    monkeypatch.setattr(chain, 'verify', lambda _: None)
    monkeypatch.setattr(chain, 'health', lambda *_: trace.append('health'))

    def alive(pid):
        if pid == chain.OLD_STUDENT:
            return not (old / 'scienceworld_32b_nopriv/STOP').exists()
        return pid == chain.OLD_TEACHER and old_teacher[0]

    def apps(_, gpu):
        assert set(chain.GPUS) == {0, 2} and gpu in chain.GPUS
        if gpu == 0:
            return 0, {chain.OLD_TEACHER if old_teacher[0] else processes[chain.TEACHER].pid: 64318}
        roles = (chain.ROOT1,) if chain.ROOT1 in processes else chain.DUAL
        return 2, {processes[role].pid: 16_000 if trace[-1] == f'load {roles[-1]}' else 12_000 for role in roles}

    @contextmanager
    def lease(_, gpu):
        yield gpu

    def launch(role, gpu):
        assert gpu == chain.ROLES[role][0] and gpu in {0, 2}
        trace.append(role)
        (run / role).mkdir()
        if role == chain.TEACHER:
            (run / 'teacher.ready').touch()
        child = processes[role] = NS(pid=100 + len(trace), returncode=None)
        child.poll = lambda: child.returncode
        return child

    def sleep(_):
        if trace[-1] in (chain.DUAL[-1], chain.ROOT1):
            role = trace[-1]
            roles = chain.DUAL if role in chain.DUAL else (role,)
            assert old_teacher[0] if role in chain.DUAL else processes[chain.TEACHER].returncode is None
            for item in roles:
                (run / item / 'model.ready').touch()
            trace.append(f'load {role}')
        elif trace[-1] == 'health':
            for role in chain.DUAL:
                processes[role].returncode = 0
        elif trace[-1] == chain.ROOT0:
            for role in (chain.ROOT0, chain.ROOT1):
                processes[role].returncode = 0

    def client(path, _contract, owner):
        assert owner == 'supervisor'
        def done():
            if path == old / 'teacher32b/ipc/t.sock':
                assert trace[-1] == f'load {chain.DUAL[-1]}'
                old_teacher[0] = False
                trace.append('old done')
            else:
                assert trace[-1] == f'load {chain.ROOT1}'
                processes[chain.TEACHER].returncode = 0
                trace.append('new done')
        return NS(done=done)

    monkeypatch.setattr(chain, 'old_alive', alive)
    monkeypatch.setattr(chain, 'gpu_apps', apps)
    monkeypatch.setattr(chain, 'gpu_lease', lease)
    monkeypatch.setattr(chain, 'launch', launch)
    monkeypatch.setattr(chain, 'Client', client)
    monkeypatch.setattr(chain.time, 'sleep', sleep)
    nv = NS(nvmlDeviceGetMemoryInfo=lambda _: NS(used=32_000 * 2**20), nvmlDeviceGetUtilizationRates=lambda _: NS(gpu=0))
    chain.supervise(nv, dict(contract={}, git_commit_sha='test'))
    assert trace == [*chain.DUAL, f'load {chain.DUAL[-1]}', 'old done', chain.TEACHER, 'health', chain.ROOT1,
                     f'load {chain.ROOT1}', 'new done', chain.ROOT0]
    assert read(run / 'status.json')['phase'] == 'completed'
