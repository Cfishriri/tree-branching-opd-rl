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
    assert [row['cumulative_rollout_tokens'] for row in rows] == [32, 64]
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
        folder = tmp_path / ('second' if (tmp_path / 'first/eval_0k.jsonl').exists() else 'first')
        assert (folder / 'eval_0k.jsonl.part').is_file() and not (folder / 'eval_0k.jsonl').exists()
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
    with pytest.raises(AttributeError):
        train_lane.token_limit = 10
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


def eval_fixture(folder, label, forests=0, difference=False):
    folder.mkdir(parents=True, exist_ok=True)
    ids = range(140, 274) if label.startswith('smoke_') else range(274)
    rows = [dict(split='valid_seen' if i < 140 else 'valid_unseen', task_id=i, family='pick', tokens=1, turns=1, invalid_turns=0,
                 label=label, observed_forests=forests, won=i == 0, reward=int(i == 0),
                 token_sha256=('f' if difference and i == 3 else '0') * 64)
            for i in ids]
    (folder / f'eval_{label}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))


class NV:
    def __init__(self):
        self.processes = {0: [800], 1: [], 2: [900], 3: []}
        self.used = [2**30, 0, 1, 0]

    def nvmlDeviceGetCount(self):
        return 4

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetUUID(self, handle):
        return f'GPU-{handle}'

    def nvmlDeviceGetIndex(self, handle):
        return handle

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        return [SimpleNamespace(pid=p, usedGpuMemory=0) for p in self.processes[handle]]

    def nvmlDeviceGetMemoryInfo(self, handle):
        return SimpleNamespace(used=self.used[handle])

    def nvmlDeviceGetUtilizationRates(self, handle):
        return SimpleNamespace(gpu=0)


def test_wait_pair_rechecks_with_both_locks_and_releases_on_collision(monkeypatch, tmp_path):
    from contextlib import contextmanager
    nv = NV()
    held = []
    attempts = []
    sleeps = []
    @contextmanager
    def lock(uuid):
        if not attempts:
            nv.processes[3] = [123]
        attempts.append(uuid)
        held.append(uuid)
        try:
            yield 12
        finally:
            held.remove(uuid)
    def tick(seconds):
        assert not held and seconds == .25
        sleeps.append(seconds)
        nv.processes[3] = []
    monkeypatch.setattr(supervisor, 'uuid_lock', lock)
    monkeypatch.setattr(supervisor, 'RUN', tmp_path)
    monkeypatch.setattr(supervisor.time, 'sleep', tick)
    with supervisor.admit(nv, None, True) as (gpus, leases, protected):
        assert gpus == (1, 3) and set(held) == {'GPU-1', 'GPU-3'}
        assert set(leases) == {1, 3} and protected[2]['pids'] == [900]
    assert not held and sleeps == [.25]
    assert supervisor.idle(dict(pids=[], used=767 * 2**20, utilization=87))
    nv.used[1] = 2049 * 2**20
    with pytest.raises(RuntimeError, match='unavailable'):
        with supervisor.admit(nv, (1, 3), False):
            pass


@pytest.mark.parametrize('different,downshift', [(False, False), (True, True)])
def test_supervise_end_to_end(monkeypatch, tmp_path, different, downshift):
    from w2s.adopd_v6 import eaf_records, eaf_wave2
    s = supervisor
    run = tmp_path / 'run'
    run.mkdir()
    monkeypatch.setattr(s, 'RUN', run)
    monkeypatch.setattr(s, 'TMP', tmp_path / 'tmp')
    monkeypatch.setattr(s, 'uuid_lock', lambda uuid: nullcontext(77))
    cfg = dict(contract={}, retry=False)
    launches = []
    teacher_done = []
    winner = s.SMOKE_B if downshift else s.SMOKE_A
    monkeypatch.setattr(s, 'Client', lambda *args: SimpleNamespace(done=lambda: teacher_done.append(True)))
    def launch(role, gpu, uuid, fd, folder):
        assert folder.is_dir() and uuid == f'GPU-{gpu}' and fd == 77
        launches.append((role, gpu))
        output = run / role
        output.mkdir(exist_ok=True)
        if role in (s.SMOKE_A, s.SMOKE_B):
            eval_fixture(run / f'gpu{gpu}_base', '0k', difference=different and gpu == 3)
            (output / 'baseline.ready').touch()
            (output / 'smoke_ready.json').touch()
            (output / 'checkpoint_96.pt').touch()
            (output / 'probe_64.json').write_text('[]')
            (output / 'updates.jsonl').write_text('\n'.join(json.dumps(dict(wall_s_per_forest=1, invalid_action_rate=0,
                scheduled_update=u, forests=4*u, cumulative_wall_seconds=10*u, cumulative_rollout_tokens=10*u,
                leaf_success_rate=0)) for u in range(1,25)))
            probes = [dict(scheduled_update=0, action_entropy=1), dict(scheduled_update=1,
                     action_entropy=.1 if downshift and role == s.SMOKE_A else 1)]
            (output / 'probe_metrics.jsonl').write_text('\n'.join(map(json.dumps, probes)))
        elif role == 'teacher':
            (run / 'teacher.ready').touch()
        elif role in (s.E1, *eaf_wave2.WAVE2_CHAIN):
            for name in ((s.E0, s.E1) if role == s.E1 else (role,)):
                out = run / name
                for mark in ((128,400) if role == s.E1 else (128,)):
                    eval_fixture(out, f'{name}@{mark}', mark)
                first = 25 if name == s.E0 else 1
                (out / 'updates.jsonl').write_text('\n'.join(json.dumps(dict(scheduled_update=u, forests=4*u,
                    cumulative_wall_seconds=10*u, cumulative_rollout_tokens=10*u)) for u in range(first, 33)))
                (out / 'probe_metrics.jsonl').write_text('')
        def poll():
            if role == 'teacher' and not teacher_done:
                return None
            if role in (s.SMOKE_A, s.SMOKE_B):
                if not (run / f'{role}.decision.json').exists() or (role == winner and (s.E1, 1 if downshift else 3) not in launches):
                    return None
            return 0
        return SimpleNamespace(pid=1111+len(launches), poll=poll, wait=poll)
    monkeypatch.setattr(s, 'launch', launch)
    s.supervise(NV(), cfg, None, True)
    assert launches[:2] == [(s.SMOKE_A, 1), (s.SMOKE_B, 3)]
    assert (s.E1, 1 if downshift else 3) in launches
    assert launches[-5:] == [('teacher', 3), *((role, 1) for role in eaf_wave2.WAVE2_CHAIN)]
    assert (run / 'evaluation_gpu_only.json').exists() == different
    assert eaf_records.evaluation_gpu_allowed(run, 1)
    assert eaf_records.evaluation_gpu_allowed(run, 3) != different
    assert s.read(run / 'status.json')['phase'] == 'completed'
    assert s.read(run / 'wave1_complete.json')['completed']
    report = s.read(run / 'eaf_final_report.json')
    assert report['comparisons']['F_vs_A']['pooled']['count'] == 548
    assert report['comparisons']['A_vs_E']['s0']['splits']['valid_unseen']['count'] == 134
    assert not list((tmp_path / 'tmp').iterdir())


@pytest.mark.parametrize('stop', [True, False])
def test_supervise_terminal_states(tmp_path, monkeypatch, stop):
    monkeypatch.setattr(supervisor, 'RUN', tmp_path)
    if stop:
        (tmp_path / 'STOP').touch()
        supervisor.supervise(NV(), {})
    else:
        with pytest.raises(RuntimeError, match='unavailable'):
            supervisor.supervise(NV(), {})
    assert supervisor.read(tmp_path / 'status.json')['phase'] == ('stopped' if stop else 'failed')


def test_worker_env_and_batch_tmp_cleanup(tmp_path, monkeypatch):
    import tempfile
    from w2s.adopd_v6.eaf_runtime import batch_tmp
    from dataclasses import dataclass
    from w2s.adopd_v6.eaf_runtime import pooled_benchmark
    role = tmp_path / 'scratch'
    role.mkdir()
    other = tmp_path / 'unrelated'
    other.mkdir()
    marker = other / 'keep'
    marker.touch()
    monkeypatch.setattr(supervisor, 'RUN', tmp_path)
    monkeypatch.setattr(supervisor.subprocess, 'Popen', lambda argv, **kw: kw)
    env = supervisor.launch('teacher', 3, 'GPU-live', 9, role)['env']
    assert env['CUDA_VISIBLE_DEVICES'] == 'GPU-live' and env['TMPDIR'] == str(role)
    monkeypatch.setenv('EAF_ROLE_TMP', str(role))
    native_calls = []
    class Game:
        def reset(self, *args):
            if not native_calls:
                native_calls.append(Path(tempfile.mkdtemp()))
        def close(self):
            native_calls.append('closed')
    @dataclass
    class Bench:
        game: object
    with pooled_benchmark(Bench(Game), role) as bench:
        for _ in range(2):
            with batch_tmp():
                leftover = Path(tempfile.mkdtemp())
                game = bench.game()
                game.reset()
                game.close()
            assert not leftover.exists() and marker.exists()
    assert native_calls == [native_calls[0], 'closed'] and native_calls[0].parent == role / 'native'


def test_worker_wave1_and_wave2_routing(tmp_path, monkeypatch):
    from w2s.adopd_v6 import eaf_wave2
    s = supervisor
    cfg = dict(seeds=[12, 24], contract={})
    monkeypatch.setattr(s, 'RUN', tmp_path)
    captured = []
    def evaluate(run, policy, bench, output, panels, **kwargs):
        captured.append((output, kwargs))
    monkeypatch.setattr(eaf_wave1, 'evaluate', evaluate)
    monkeypatch.setattr(eaf_wave1, 'train_arm', lambda *args, **kw: captured.append(kw))
    monkeypatch.setattr(eaf_wave2, 'train', lambda *args: captured.append(args[-2]))
    (tmp_path / 'determinism_check.json').write_text('{}')
    policy = SimpleNamespace()
    s.student_work(s.SMOKE_B, 5, cfg, policy, None, None, 12)
    assert captured[0] == (tmp_path / 'gpu5_base', dict(label='0k', base_model=True, reuse=True))
    assert captured[1]['learning_rate'] == 5e-5 and captured[1]['target_forests'] == 96
    s.dump(tmp_path / 'lr_decision.json', dict(selected_lr='5e-5', target_forests=400, n_match=128))
    s.student_work(s.E1, 7, cfg, policy, None, None, 24)
    assert captured[-1]['seed'] == 24 and captured[-1]['n_match'] == 128
    s.student_work('F_s1', 5, cfg, policy, None, None, 24)
    assert captured[-1] == 'F_s1'



def test_actual_worker_entry_with_mock_devices(monkeypatch, tmp_path):
    import sys
    from dataclasses import dataclass
    from w2s.adopd_v6 import student, teacher
    s = supervisor
    run, scratch = tmp_path / 'run', tmp_path / 'tmp'
    run.mkdir()
    monkeypatch.setattr(s, 'RUN', run)
    monkeypatch.setattr(s, 'TMP', scratch)
    nv = NV()
    nv.nvmlInit = nv.nvmlShutdown = lambda: None
    monkeypatch.setitem(sys.modules, 'pynvml', nv)
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(flock=lambda *args: None, LOCK_EX=1, LOCK_NB=2))
    monkeypatch.setattr(s, 'process_title', lambda *args: None)
    s.dump(run / 'gpu_plan.json', dict(uuids={'3':'GPU-3'}))
    lock = tmp_path / 'GPU-3.lock'
    monkeypatch.setattr(s, 'lock_path', lambda _: lock)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-3')
    monkeypatch.setenv('EAF_GPU', '3')
    @dataclass
    class Bench:
        game: object
    mock_policy = SimpleNamespace(tokenizer=None)
    monkeypatch.setattr(student, 'Student', lambda *args, **kw: mock_policy)
    monkeypatch.setattr(student, 'load_alfworld_full', lambda *args: (Bench(None), {}))
    invoked = []
    monkeypatch.setattr(s, 'student_work', lambda role, gpu, cfg, policy, bench, panels, seed: invoked.append((role, gpu, seed)))
    monkeypatch.setattr(teacher, 'run_teacher', lambda *args, **kw: invoked.append(kw['expected_clients']))
    with lock.open('wb') as handle:
        monkeypatch.setenv('GPU02_LOCK_FD', str(handle.fileno()))
        for role in ('teacher', 'F_s1'):
            path = scratch / role
            path.mkdir(parents=True)
            monkeypatch.setenv('TMPDIR', str(path))
            s.worker(role, dict(contract={}, seeds=[7,9]))
        nv.processes[3] = [45678]
        with pytest.raises(RuntimeError, match='collision'):
            s.worker(role, dict(contract={}, seeds=[7,9]))
    assert invoked == [('supervisor',), ('F_s1',3,9)]


def test_atomic_failure_smoke_and_verified_reuse(tmp_path, monkeypatch):
    from w2s.adopd_v6 import eaf_records
    panels = dict(valid_seen=[_task(i) for i in range(140)],
                  valid_unseen=[_task(i,'valid_unseen') for i in range(140,274)])
    state = SimpleNamespace(done=True, won=True, reward=1.)
    policy = SimpleNamespace(model=torch.nn.Linear(1, 1))
    monkeypatch.setattr(eaf_wave1.student, 'lane_for', lambda *a, **kw: TrainLane(None,state,state,None,False))
    calls = []
    def rollout(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OSError('injected batch failure')
    monkeypatch.setattr(eaf_wave1.student, 'rollout', rollout)
    target = tmp_path / 'eval_smoke_x.jsonl'
    with pytest.raises(OSError):
        eaf_wave1.evaluate(tmp_path,policy,None,tmp_path,panels,label='smoke_x')
    assert not target.exists() and len((tmp_path/'eval_smoke_x.jsonl.part').read_text().splitlines()) == 32
    eaf_wave1.evaluate(tmp_path,policy,None,tmp_path,panels,label='smoke_x')
    assert len(eaf_records.eval_rows(target,'smoke_x')) == 134
    eval_fixture(tmp_path, '0k')
    before = len(calls)
    eaf_wave1.evaluate(tmp_path,policy,None,tmp_path,panels,label='0k',reuse=True)
    assert len(calls) == before
    (tmp_path/'eval_0k.jsonl').write_text('{}\n')
    eaf_wave1.evaluate(tmp_path,policy,None,tmp_path,panels,label='0k',reuse=True)
    assert len(calls) - before == 9
    assert len(eaf_records.eval_rows(tmp_path / 'eval_0k.jsonl', '0k')) == 274

