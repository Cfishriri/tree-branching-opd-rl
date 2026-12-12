import json
from contextlib import contextmanager
from threading import Lock, get_ident
from types import SimpleNamespace

import pytest
import torch

from scripts import gpu02_eaf_nopriv_and_opsd_ablation as queue
from scripts import gpu1_eaf_opsd_only_ablation as solo
from scripts import gpu3_eaf_wave2_first_r07 as r07
from w2s.adopd_v6 import eaf_wave1, eaf_wave2, ipc, student
from w2s.musique_frontier_pi.data import dump, read
from w2s.unified_disagreement_opd.train import Lane


def make_turn(leaf, privileged):
    action = int(leaf == 2)
    return student.Turn([1], [1, 2] if privileged else [1], [action], [-.69314718], (0,), True, 'look', None,
                        0, leaf*50, 0, False, privileged)


def group(privileged):
    leaves = []
    for i in range(4):
        state = SimpleNamespace(done=True, reward=float(i == 2))
        leaves.append(Lane(None, state, state, None, False, turns=[make_turn(i, privileged)], max_turns=35))
    return 0, [], leaves, [], None


@pytest.mark.parametrize('flag,prompt', [(True, [1]), (False, [1, 2])])
def test_n_rejects_privilege_including_shared_rows_before_ipc(tmp_path, monkeypatch, flag, prompt):
    forest = group(False)
    t = forest[2][3].turns[0]
    t.has_facts, t.privileged = flag, prompt
    with pytest.raises(AssertionError, match='privileged'):
        eaf_wave2.forest_input((1, *forest[1:]), 'N')
    client, query = eaf_wave2.training_teacher(tmp_path, None, queue.N, {})
    monkeypatch.setattr(client, 'request', lambda *a, **kw: pytest.fail('Leaked turn reached IPC'))
    with pytest.raises(AssertionError):
        list(query(t, .8))


def test_n_and_o_ipc_boundaries():
    contract = dict(run_id='r', model_sha='m', tokenizer_sha='t')
    hdr = ipc.Client(None, contract, queue.N).header(2, 173)
    req = dict(hdr, op='forward', prompt=[0], raw=[1], rows=[0], temperature=.8)
    assert ipc.validate(req, contract, 4) == hdr
    for bad in [dict(op='propose_action'), dict(op='done'), dict(benchmark=queue.O)]:
        with pytest.raises(ValueError):
            ipc.validate(dict(req, **bad), contract, 4)
    for arm in ('N', 'O'):
        f = group(arm == 'O')
        assert eaf_wave2.forest_input(f, arm)[1:] == eaf_wave2.forest_input(f, 'A')[1:]
        f[2][1].teacher_tokens = 2
        with pytest.raises(AssertionError):
            eaf_wave2.forest_input(f, arm)


class AdapterModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('base', torch.tensor([[-.6, .6]]))
        self.adapter = torch.nn.Parameter(torch.tensor([[.6, -.6]]))
        self.enabled = True
        self.visits = []

    @contextmanager
    def disable_adapter(self):
        assert self.enabled and not self.training and torch.is_inference_mode_enabled()
        self.visits.append(get_ident())
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def forward(self, x):
        return x @ (self.base + self.adapter if self.enabled else self.base)


@pytest.mark.parametrize('role', [queue.N, queue.O])
def test_normal_training_entry_real_rl_and_dense_reverse_kl(tmp_path, monkeypatch, role):
    out = tmp_path / role
    out.mkdir()
    dump(tmp_path / 'lr_decision.json', dict(selected_lr='1e-4', n_match=128))
    dump(tmp_path / 'probe_64.json', list(range(64)))
    model = AdapterModel().eval()
    initial = model.adapter.detach().clone()
    main_thread = get_ident()
    hidden_prompts, forwarded, probes, evals = [], [], [], []
    def hidden(prompt, raw, rows):
        assert not model.enabled
        hidden_prompts.append(prompt)
        return torch.ones(len(rows), 1)
    def hidden_batch(turns):
        assert model.enabled and model.training
        return [torch.ones(len(t.rows), 1) for t in turns]
    policy = SimpleNamespace(model=model, hidden=hidden, hidden_batch=hidden_batch, project=model, temperature=.8)
    def remote(run, contract, name, *, privileged, client_name):
        assert role == queue.N and name == client_name == role and privileged is False
        def query(t, temperature):
            assert t.blind == t.privileged and not t.has_facts and temperature == .8
            forwarded.append(get_ident())
            yield t.rows, torch.tensor([[-1., 1.]]).log_softmax(-1)
        return None, query
    monkeypatch.setattr(student, 'remote_teacher', remote)
    if role == queue.O:
        monkeypatch.setattr(eaf_wave2, 'ThreadPoolExecutor', lambda *a, **kw: pytest.fail('Local teacher used a pool'))
        monkeypatch.setattr(ipc, 'Client', lambda *a, **kw: pytest.fail('Local teacher constructed an IPC client'))
        monkeypatch.setattr(student, 'Client', ipc.Client)
    else:
        monkeypatch.setattr(torch.cuda, 'Event', lambda: SimpleNamespace(record=lambda: None, wait=lambda: None))
    def forests(run, policy, bench, tasks, offset, budget, query, *, privileged, seed, max_turns, intervene):
        assert privileged == (role == queue.O) and seed == 20261207 and max_turns == 35 and intervene is None
        assert len(tasks) == 8 and get_ident() == main_thread
        groups = [group(privileged) for _ in tasks]
        list(query(groups[0][2][0].turns[0], .8))
        return groups
    monkeypatch.setattr(student, 'forests', forests)
    monkeypatch.setattr(eaf_wave1, 'probe_metrics', lambda policy, probe, out, **kw: probes.append(kw['scheduled_update']))
    def eval_panel(run, policy, bench, output, panels, **kw):
        assert (out / 'latest_checkpoint.pt').is_file() and not (out / 'complete.json').exists()
        evals.append(kw)
    monkeypatch.setattr(eaf_wave1, 'evaluate', eval_panel)
    eaf_wave2.train(tmp_path, policy, SimpleNamespace(train=list(range(9))), {}, role, dict(seeds=[20261207], contract={}))
    rows = [json.loads(s) for s in (out / 'updates.jsonl').read_bytes().splitlines()]
    assert len(rows) == 32 and rows[-1]['forests'] == 128 and not torch.equal(initial, model.adapter)
    assert all(r['g_D'] > 0 and r['g_R'] > 0 and r['delivered'] and r['opd_rows'] == r['action_rows'] == 16
               and r['ratio'] == pytest.approx(1.) for r in rows)
    assert rows[-1]['qualifying'] == rows[-1]['rescued'] == 128
    assert probes == list(range(0,33,4)) and read(out / 'complete.json')['forests'] == 128
    assert evals == [dict(label=f'{role}@128', observed_forests=128)]
    if role == queue.O:
        assert set(model.visits) == {main_thread} and len(model.visits) == 16+512
        assert all(p == [1,2] for p in hidden_prompts) and model.enabled and not model.training
    else:
        assert forwarded.count(main_thread) == 16 and len(forwarded) == 16+512 and not model.visits


@pytest.mark.parametrize('scenario', ['completed', 'N_failed', 'missing_eval', 'O_failed', 'foreign', 'stopped'])
def test_queue_order_lock_release_and_failures(tmp_path, monkeypatch, scenario):
    run = tmp_path / 'run'
    run.mkdir()
    monkeypatch.setattr(queue, 'RUN', run)
    monkeypatch.setattr(queue, 'TMP', tmp_path / 'scratch')
    monkeypatch.setattr(queue, 'FROZEN', ())
    monkeypatch.setattr(queue, 'frozen', lambda *a: None)
    monkeypatch.setattr(queue, 'pid_token', lambda pid: None)
    locks = {0: Lock(), 2: Lock()}
    events, children = [], {}
    @contextmanager
    def acquire(nv, pair):
        gpu, = pair
        assert gpu in locks and locks[gpu].acquire(blocking=False)
        events.append(('lock',gpu))
        try:
            yield {gpu:(f'GPU-{gpu}', gpu+9)}
        finally:
            locks[gpu].release()
            events.append(('unlock',gpu))
    def snapshot(nv, gpu):
        assert locks[gpu].locked(), f'Queried unleased GPU {gpu}'
        assert not (queue.O in children and gpu == 0)
        return dict(uuid=f'GPU-{gpu}', pids=[100] if scenario == 'foreign' and queue.N in children else [], used=767*2**20)
    class Child:
        def __init__(self, role):
            self.role, self.pid = role, 200+len(children)
        def poll(self):
            if self.role == 'teacher':
                return 0 if 'DONE' in events or (run/'STOP').exists() else None
            return int(scenario == self.role[0]+'_failed')
        def wait(self):
            rc = self.poll()
            assert rc is not None
            return rc
    def launch(run, tmp, entry, role, title, uuid, fd):
        assert uuid == f'GPU-{queue.GPUS[role]}' and title == queue.TITLES[role]
        if role == queue.O:
            assert children['teacher'].poll() == 0 and ('unlock',0) in events
            assert locks[0].acquire(blocking=False), 'Third party could not take GPU 0 before O'
            events.append('third_party_takes_gpu0')  # Independent owner retains it to the end.
        events.append(role)
        if role != 'teacher':
            (run / role).mkdir()
            (run / role / 'latest_checkpoint.pt').touch()
            dump(run / role / 'complete.json', dict(forests=128))
        if role == queue.N and scenario == 'stopped': (run / 'STOP').touch()
        children[role] = Child(role)
        return children[role]
    def done():
        assert queue.O not in children and locks[0].locked() and children[queue.N].poll() == 0
        events.append('DONE')
    rows = [dict(task_id=i, won=False) for i in range(274)]
    def panel(run, role, forests):
        assert forests == 128
        if scenario == 'missing_eval': raise ValueError('Missing panel')
        return rows
    monkeypatch.setattr(queue, 'acquire', acquire)
    monkeypatch.setattr(queue, 'snapshot', snapshot)
    monkeypatch.setattr(queue, 'launch_worker', launch)
    monkeypatch.setattr(queue, 'Client', lambda path, contract, role: SimpleNamespace(done=done))
    monkeypatch.setattr(queue.eaf_records, 'baseline', lambda *a: rows)
    monkeypatch.setattr(queue.eaf_records, 'checkpoint_rows', panel)
    if scenario in ('completed','stopped'):
        queue.supervise(None, dict(contract={}))
    else:
        with pytest.raises((RuntimeError, ValueError)):
            queue.supervise(None, dict(contract={}))
    reached_o = scenario in ('completed','O_failed')
    assert (queue.O in children) == reached_o and not locks[2].locked() and locks[0].locked() == reached_o
    assert events.count(queue.N) == 1 and events.count('DONE') == int(reached_o)
    status = read(run / 'status.json')
    assert status['phase'] == (scenario if scenario in ('completed','stopped') else 'failed')
    assert status['held_gpus'] == [] and not status['retry']
    if reached_o:
        assert events.index('DONE') < events.index(('unlock',0)) < events.index(queue.O) < events.index(('unlock',2))
        locks[0].release()


def test_single_card_cli_and_worker_assignment(tmp_path, monkeypatch):
    assert solo.parse_args([]).student_gpu == 1
    assert solo.parse_args(['--dry-run', '--student-gpu', '3']).student_gpu == 3
    for bad in ('0', '2'):
        with pytest.raises(SystemExit):
            solo.parse_args(['--student-gpu', bad])
    monkeypatch.setattr(solo, 'RUN', tmp_path)
    calls = []
    monkeypatch.setattr(solo, 'verify_worker', lambda run, nv, gpu: calls.append(gpu))
    monkeypatch.setattr(solo, 'process_title', lambda short, full: calls.append(full))
    monkeypatch.setattr(solo, 'train_student', lambda run, role, cfg: calls.append((run, role)))
    dump(tmp_path / 'gpu_plan.json', dict(assignments={solo.O: 2}))
    with pytest.raises(RuntimeError, match='assignment'):
        solo.worker(None, {})
    assert calls == []
    dump(tmp_path / 'gpu_plan.json', dict(assignments={solo.O: 3}))
    solo.worker(None, {})
    assert calls == [3, 'GPU3_free_1700_O_s0', (tmp_path, solo.O)]


@pytest.mark.parametrize('gpu,scenario', [(1, 'complete'), (3, 'complete'), (1, 'foreign'),
                                           (3, 'busy_after_lock'), (1, 'wrong_roster')])
def test_single_card_supervisor(tmp_path, monkeypatch, gpu, scenario):
    run, source, tmp = (tmp_path / name for name in ('run', 'source', 'scratch'))
    run.mkdir()
    base = source / 'gpu1_base'
    base.mkdir(parents=True)
    rows = [dict(task_id=i, split='valid_seen' if i < 140 else 'valid_unseen', label='0k', observed_forests=0,
                 won=i < 92, reward=int(i < 92), family='pick', tokens=1, turns=1, invalid_turns=0, token_sha256='0'*64)
            for i in range(274)]
    def write_rows(path, data):
        path.write_text(''.join(json.dumps(row) + '\n' for row in data), encoding='utf-8')
    write_rows(base / 'eval_0k.jsonl', rows)
    monkeypatch.setattr(solo, 'RUN', run)
    monkeypatch.setattr(solo, 'SOURCE', source)
    monkeypatch.setattr(solo, 'TMP', tmp)
    monkeypatch.setattr(solo, 'FROZEN', ('gpu1_base/eval_0k.jsonl',))
    verified = []
    monkeypatch.setattr(solo, 'frozen', lambda where, cfg: verified.append(where))
    lease = Lock()
    @contextmanager
    def lock(uuid):
        assert uuid == f'GPU-{gpu}' and lease.acquire(blocking=False)
        try:
            yield 10
        finally:
            lease.release()
    monkeypatch.setattr(r07, 'uuid_lock', lock)
    polls, snapshots = [], []
    def snapshot(nv, device):
        assert device == gpu
        snapshots.append(lease.locked())
        pids = [555] if scenario == 'busy_after_lock' and lease.locked() else []
        if polls:
            pids = [111, 555] if scenario == 'foreign' else [111]
        return dict(uuid=f'GPU-{gpu}', pids=pids, used=767 * 2**20)
    monkeypatch.setattr(r07, 'snapshot', snapshot)
    monkeypatch.setattr(solo, 'snapshot', snapshot)
    monkeypatch.setattr(solo.time, 'sleep', lambda seconds: None)
    class Child:
        pid = 111
        def poll(self):
            polls.append(True)
            return None if len(polls) == 1 or scenario == 'foreign' else 0
        def wait(self):
            assert lease.locked() and (run / 'STOP').exists() == (scenario == 'foreign')
            return int(scenario == 'foreign')
    def launch(run, tmp, entry, role, title, uuid, fd):
        assert (role, title, uuid, fd) == (solo.O, f'GPU{gpu}_free_1700_O_s0', f'GPU-{gpu}', 10)
        assert lease.locked() and read(run / 'gpu_plan.json')['assignments'] == {solo.O: gpu}
        (run / role).mkdir()
        (tmp / role).mkdir(parents=True)
        (run / role / 'latest_checkpoint.pt').touch()
        dump(run / role / 'complete.json', dict(forests=128))
        evaluated = [dict(r, label='O_s0@128', observed_forests=128, won=r['task_id'] < 94,
                          reward=int(r['task_id'] < 94)) for r in rows]
        if scenario == 'wrong_roster':
            evaluated[-1]['task_id'] = 999
        write_rows(run / role / 'eval_O_s0@128.jsonl', evaluated)
        return Child()
    monkeypatch.setattr(solo, 'launch_worker', launch)
    if scenario == 'complete':
        solo.supervise(None, {}, gpu)
        status = read(run / 'status.json')
        assert status['phase'] == 'completed' and status['won'] == 94
        assert (status['versus_0k']['count'], status['versus_0k']['better_left'], status['versus_0k']['p_value']) == (274, 2, .5)
    else:
        reason = {'foreign': 'foreign compute', 'busy_after_lock': 'unavailable', 'wrong_roster': 'ordered task roster'}[scenario]
        with pytest.raises((ValueError, RuntimeError), match=reason):
            solo.supervise(None, {}, gpu)
        assert read(run / 'status.json')['phase'] == 'failed'
    assert verified == [source, run] and snapshots[:2] == [False, True] and not lease.locked()
    assert not (tmp / solo.O).exists() and not read(run / 'status.json')['retry']
