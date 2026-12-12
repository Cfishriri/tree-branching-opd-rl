from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import datetime
import json
from threading import get_ident
from types import SimpleNamespace

import pytest
import torch

from scripts import gpu13_eaf_dyn_opsd_256_queue as queue
from w2s.adopd_v6 import eaf_wave1, eaf_wave2, student
from w2s.musique_frontier_pi.data import dump, read
from w2s.unified_disagreement_opd.train import Lane


def test_cpu_preflight_sensitivity():
    check = queue.check_dynamic()
    assert check['max_logp_change'] > 0 and check['commands'] == ['open', 'go']
    assert check['frozen_unchanged'] and not check['requires_grad'] and not check['ipc']
    assert queue.check_root() == dict(role='dyn_OR_s0', fork=0, leaves=4, score_turn_calls=0,
                                      fork_mode='root', privileged=True)


def live_policy():
    from test_eaf_of_ablation import Tokenizer
    owner = get_ident()
    model = torch.nn.Linear(1, 6, bias=False)
    with torch.no_grad():
        model.weight[:, 0].copy_(torch.tensor([0., 0., 0., .4, 1., 0.]))

    def hidden(prompt, raw, rows):
        assert get_ident() == owner and prompt == [1, 4]
        assert not model.training and torch.is_inference_mode_enabled()
        return torch.full((len(rows), 1), 2.)

    def backbone(input_ids, *, use_cache, output_hidden_states, output_attentions):
        assert get_ident() == owner and not model.training and torch.is_inference_mode_enabled()
        assert not any((use_cache, output_hidden_states, output_attentions))
        assert input_ids.tolist()[0][:3] == [1, 4, 5]
        h = torch.full((*input_ids.shape, 1), -1.)
        h[:, -1] = 1.
        return SimpleNamespace(last_hidden_state=h)

    return SimpleNamespace(model=model, project=model, weight=model.weight, temperature=.8, hidden=hidden,
                           base=SimpleNamespace(model=backbone), tokenizer=Tokenizer(), eos={0},
                           hidden_batch=lambda turns: [torch.ones(len(t.rows), 1) for t in turns])


@pytest.mark.parametrize('training', [True, False])
def test_live_teacher_detached_and_restored_on_errors(training, monkeypatch):
    policy = live_policy()
    policy.model.train(training)
    query = student.local_dynamic_self_teacher(policy)
    propose = eaf_wave2.local_dynamic_self_proposer(policy).propose_action
    turn = student.Turn([1], [1, 4], [2], [], (0,), True, 'look', None, 0, 0, 0, False, True)
    args = dict(prompt=[1, 4], thought_prefix=[5], legal_commands=['look', 'go', 'open'], excluded_command='look')
    target = list(query(turn, .8))[0][1]
    assert not target.requires_grad and not target.is_inference() and target.grad_fn is None
    assert propose(0, 0, **args)['command'] == 'go' and policy.model.training == training
    with pytest.raises(ValueError, match='privileged'):
        list(query(replace(turn, privileged=turn.blind), .8))

    def fail(*args):
        raise ValueError('projection failed')
    monkeypatch.setattr(policy, 'project', fail)
    with pytest.raises(ValueError, match='projection failed'):
        list(query(turn, .8))
    assert policy.model.training == training
    with pytest.raises(ValueError, match='projection failed'):
        propose(0, 0, **args)
    assert policy.model.training == training


def test_root_four_independent_blind_trajectories_and_all_turn_credit(tmp_path, monkeypatch):
    policy = live_policy()
    policy.name = 'alfworld'
    role = eaf_wave2.DYN_OPSD_ROOT_ROLE
    client, query = eaf_wave2.training_teacher(tmp_path, policy, role, {})
    assert client is None
    seeds, decoded = [], []
    state = SimpleNamespace(done=False, legal=['go', 'open'], reward=0.)

    def reset(game, task, seed, lane_seed, search, *, privilege, trunk, fork):
        assert privilege and seed == 20261207 and trunk is None and fork == 0
        seeds.append(lane_seed)
        return Lane(game, state, state, None, False), ('private',)

    def game():
        steps = 0
        def step(command):
            nonlocal steps
            steps += 1
            return SimpleNamespace(done=steps == 2, legal=state.legal, reward=float(command == 'go'))
        return SimpleNamespace(close=lambda: None, step=step)

    def contexts(lane, facts):
        assert facts == ('private',) and lane.max_turns == 35
        return [1], [1, 4], 0, False

    logp = (policy.model.weight.detach().flatten()/.8).log_softmax(-1)
    q = (policy.model.weight.detach().flatten()*2/.8).log_softmax(-1)
    def decode(prompts, lanes, budget, greedy):
        assert prompts == [[1]]*4 and not greedy
        decoded.append([lane.leaf for lane in lanes])
        for lane in lanes:
            token = 4 if lane.leaf == 0 else 3
            yield [1, token, 0], [0., logp[token].item(), 0.], True

    policy.contexts, policy.decode = contexts, decode
    monkeypatch.setattr(student, 'reset_lane', reset)
    monkeypatch.setattr(student, 'score_turn', lambda *a: pytest.fail('Root rollout must not score forks'))
    bench = SimpleNamespace(search=False, game=game)
    group, = student.forests(tmp_path, policy, bench, [0], 0, None, query, seed=20261207,
                             max_turns=35, intervene=None, **eaf_wave2.rollout_options(role))
    assert len(set(seeds)) == 4 and decoded == [[0, 1, 2, 3]]*2
    data, credit, ledger = eaf_wave2.forest_input(group, 'O')
    assert ledger['fork'] == 0 and not group[1] and not ledger['teacher_tokens']
    assert len(data[0]) == 8
    for turn, leaf, shared in data[0]:
        assert turn.has_facts and turn.blind != turn.privileged and not turn.is_teacher_intervention
        assert not shared and credit[id(turn)] == (.75 if leaf == 0 else -.25, 0.)
    optimizer = torch.optim.AdamW(policy.model.parameters(), lr=1e-4, weight_decay=0)
    step = student.optimize(policy, query, [data], list(policy.model.named_parameters()), optimizer, None,
                            credit=credit)
    assert step['action_rows'] == step['grpo_rows'] == step['opd_rows'] == 8
    assert step['changed'] and step['g_R'] > 0 and step['g_D'] > 0 and step['ratio'] == pytest.approx(1.)
    assert step['opd_loss'] == pytest.approx((logp.exp()*(logp-q)).sum().item())


@pytest.mark.parametrize('role', eaf_wave2.DYNAMIC_ROLES)
@pytest.mark.parametrize('short', [True, False])
def test_milestones_and_live_training(tmp_path, monkeypatch, role, short):
    out = tmp_path / role
    out.mkdir()
    dump(tmp_path / 'lr_decision.json', dict(selected_lr=1e-4, n_match=128))
    dump(tmp_path / 'probe_64.json', list(range(64)))
    policy = live_policy()
    is_f = role == 'dyn_OF_s0'
    marks = [8, 16] if short else [128, 256]
    kwargs = dict(target_forests=16, milestone_forests=(8,), checkpoint_interval_updates=2) if short else {}
    seen, evaluations, saves, targets = [], [], [], []

    def forbidden(*a, **kw):
        pytest.fail('Dynamic self-teaching cannot use a remote teacher or a thread pool')
    monkeypatch.setattr(student, 'remote_teacher', forbidden)
    monkeypatch.setattr(student, 'Client', forbidden)
    monkeypatch.setattr(eaf_wave2, 'ThreadPoolExecutor', forbidden)
    monkeypatch.setattr(eaf_wave1, 'probe_metrics', lambda *a, **kw: None)
    real_save = eaf_wave1.save_eaf_checkpoint
    def save(path, *args):
        real_save(path, *args)
        if path.name == 'latest_checkpoint.pt':
            saves.append(torch.load(path, map_location='cpu', weights_only=True)['state']['forests'])
    monkeypatch.setattr(eaf_wave1, 'save_eaf_checkpoint', save)

    def evaluate(run, p, bench, folder, panels, *, label, observed_forests):
        assert folder == out and len(seen) == observed_forests and label == f'{role}@{observed_forests}'
        cp = torch.load(folder / f'checkpoint_{observed_forests}.pt', map_location='cpu', weights_only=True)
        assert cp['state']['forests'] == cp['state']['task_cursor'] == observed_forests
        assert cp['state']['scheduled_update'] == observed_forests // 4
        assert torch.equal(cp['adapter']['weight'], p.model.weight)
        assert cp['optimizer']['state'][0]['step'].item() == observed_forests // 4
        evaluations.append(observed_forests)
    monkeypatch.setattr(eaf_wave1, 'evaluate', evaluate)

    def forests(run, p, bench, tasks, offset, budget, query, *, privileged, seed, max_turns, intervene,
                fork_mode='disagreement'):
        assert privileged and seed == 20261207 and max_turns == 35 and callable(intervene) == is_f
        assert fork_mode == ('root' if role == 'dyn_OR_s0' else 'disagreement')
        if role == 'dyn_OR_s0':
            assert intervene is None
        assert len(tasks) == 8 and offset == len(seen)
        if offset == marks[0]:
            assert evaluations == marks[:1]
        seen.extend(tasks)
        groups = []
        for n in tasks:
            state = SimpleNamespace(done=False, legal=['look', 'go', 'open'], reward=0.)
            turn = student.Turn([1], [1, 4], [5, 1, 2, 0], [-2.]*4, (2,), True, 'look', state, n, 0, 0, False, True)
            if n == offset:
                targets.append(list(query(turn, .8))[0][1])
            leaves = []
            for i in range(4):
                game = SimpleNamespace(step=lambda cmd: state)
                lane = Lane(game, state, state, None, False, max_turns=35)
                lane.forest, lane.leaf = n, i
                if not is_f or i < 2:
                    lane.turns.append(replace(turn, identifier=i*50))
                leaves.append(lane)
            if is_f:
                intervene(leaves[0], leaves[1:], 0)
                assert leaves[2].turns[0].command == 'go'
            for i, lane in enumerate(leaves):
                lane.current = SimpleNamespace(done=True, reward=float(i == (2 if n % 2 else 0)))
            groups.append((0, [], leaves, [], None))
        return groups
    monkeypatch.setattr(student, 'forests', forests)
    eaf_wave2.train(tmp_path, policy, SimpleNamespace(train=list(range(256))), {}, role,
                    dict(seeds=[20261207], contract={}), **kwargs)
    assert evaluations == marks and seen == list(range(marks[-1]))
    assert saves == (marks if short else [64, 128, 192, 256])
    assert not torch.equal(targets[0], targets[-1]) and not any(t.requires_grad for t in targets)
    assert read(out / 'complete.json')['milestones'] == marks and not list(out.glob('*.part'))
    updates = list(map(json.loads, (out / 'updates.jsonl').read_text().splitlines()))
    assert len(updates) == marks[-1] // 4
    for row in updates:
        assert row['g_D'] > 0 and row['delivered'] and row['hard_gated_rows'] == 0
        assert row['opd_rows'] == (12 if is_f else 16) and row['grpo_rows'] == (8 if is_f else 16)
        assert [f['delta'] for f in row['forest_metrics']] == ([-.5, .5]*2 if is_f else [0.]*4)


@pytest.mark.parametrize('first,second,fail_first', [(0, 2, False), (3, 0, False), (2, 1, False),
                                                     (1, 3, False), (1, 2, True)])
def test_independent_admission_exit_and_release(tmp_path, monkeypatch, capsys, first, second, fail_first):
    from test_eaf_wave1 import eval_fixture
    run, tmp = tmp_path / 'run', tmp_path / 'scratch'
    run.mkdir()
    eval_fixture(run / 'gpu1_base', '0k')
    monkeypatch.setattr(queue, 'RUN', run)
    monkeypatch.setattr(queue, 'TMP', tmp)
    monkeypatch.setattr(queue, 'frozen', lambda *a: None)
    monkeypatch.setattr(queue, 'FROZEN', ())
    fixed = datetime(2026, 12, 12, 20, 30, tzinfo=queue.BJ)
    monkeypatch.setattr(queue, 'datetime', SimpleNamespace(now=lambda tz: fixed))
    tick = 0
    locks, launched = set(), []
    of, root = 'dyn_OF_s0', 'dyn_OR_s0'

    @contextmanager
    def lock(uuid):
        assert uuid in {f'GPU-{first}', f'GPU-{second}'}
        assert tick >= (1 if uuid == f'GPU-{first}' else 3)
        if uuid in locks:
            raise BlockingIOError
        locks.add(uuid)
        try:
            yield 33
        finally:
            locks.remove(uuid)
    monkeypatch.setattr(queue, 'uuid_lock', lock)

    def sleep(dt):
        nonlocal tick
        assert dt == .25 and tick < 8
        if tick == 2:
            status = read(run / 'status.json')
            assert status['phase'] == 'running' and status['warnings'][0]['foreign_pids'] == [888]
        if tick == 4:
            assert locks == {f'GPU-{second}'}
            assert read(run / 'status.json')['held_gpus'] == [second]
            plan = read(run / 'gpu_plan.json')
            assert plan['assignments'] == {root: second} and set(plan['titles']) == {root}
            assert plan['uuids'] == {str(second): f'GPU-{second}'}
            with lock(f'GPU-{first}'):
                assert len(locks) == 2
            assert not (tmp / launched[0][0]).exists() and (tmp / launched[1][0]).exists()
        tick += 1
    monkeypatch.setattr(queue, 'time', SimpleNamespace(sleep=sleep))

    def snapshot(nv, gpu):
        assert gpu in (0, 1, 2, 3) and not (gpu == first and tick > 4)
        if any(g == gpu for _, g, _ in launched):
            # The first warning arrives while our model is loading, before our own PID appears.
            pids = [888] if tick == 2 else [100+gpu, 888]
        else:
            busy = gpu not in (first, second) or tick < (1 if gpu == first else 3)
            pids = [777] if busy else []
        return dict(uuid=f'GPU-{gpu}', used=0, pids=pids)
    monkeypatch.setattr(queue, 'snapshot', snapshot)

    def launch(where, scratch, entry, role, title, uuid, fd):
        gpu = first if role == of else second
        assert where == run and entry == queue.ENTRY and uuid == f'GPU-{gpu}' and uuid in locks and fd == 33
        assert title == ('dynOF_end_06_18' if role == of else 'dynOR_end_06_18') and len(title.encode()) == 15
        expected = {of: first} if role == of else {of: first, root: second}
        assert read(run / 'gpu_plan.json')['assignments'] == expected
        launched.append((role, gpu, tick))
        (scratch / role).mkdir(parents=True)
        out = run / role
        for mark in (128, 256):
            eval_fixture(out, f'{role}@{mark}', mark)
            (out / f'checkpoint_{mark}.pt').touch()
        (out / 'latest_checkpoint.pt').touch()
        dump(out / 'complete.json', dict(forests=256, milestones=[128, 256]))
        def poll():
            if tick < (4 if gpu == first else 6):
                return None
            return int(fail_first and gpu == first)
        def forbidden():
            pytest.fail('A foreign PID must never terminate or kill a healthy worker')
        return SimpleNamespace(pid=100+gpu, poll=poll, terminate=forbidden, kill=forbidden)
    monkeypatch.setattr(queue, 'launch_worker', launch)
    if fail_first:
        with pytest.raises(RuntimeError, match='retry=false'):
            queue.supervise(None, dict(git_commit_sha='abc'))
    else:
        queue.supervise(None, dict(git_commit_sha='abc'))
    assert launched == [(of, first, 1), (root, second, 3)]
    status = read(run / 'status.json')
    assert read(run / 'gpu_plan.json') == dict(allowed_gpus=[0, 1, 2, 3], assignments={}, titles={}, uuids={})
    assert status['warnings'] == list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert [(w['role'], w['gpu'], w['level'], w['foreign_pids']) for w in status['warnings']] == [
        (of, first, 'WARNING', [888]), (root, second, 'WARNING', [888])]
    assert status['phase'] == ('failed' if fail_first else 'completed') and not status['retry']
    assert not status['held_gpus'] and not locks and not list(tmp.iterdir()) and not (run / 'STOP').exists()
    assert len(status['results']) == (2 if fail_first else 4)
    for result in status['results'].values():
        assert result['count'] == 274 and result['versus_0k']['p_value'] == 1.
        assert result['versus_0k']['splits']['valid_unseen']['count'] == 134


def test_worker_verifies_actual_assignment(tmp_path, monkeypatch):
    role = 'dyn_OF_s0'
    calls = []
    monkeypatch.setattr(queue, 'RUN', tmp_path)
    monkeypatch.setattr(queue, 'verify_worker', lambda run, nv, gpu: calls.append(gpu))
    monkeypatch.setattr(queue, 'process_title', lambda short, full: calls.append(short))
    monkeypatch.setattr(queue, 'train_student', lambda run, name, cfg: calls.append(name))
    cfg = dict(allowed_student_gpus=[0, 1, 2, 3])
    plan = dict(allowed_gpus=[0, 2], assignments={role: 2}, titles={role: 'dynOF_end_06_18'})
    dump(tmp_path / 'gpu_plan.json', plan)
    queue.worker(role, None, cfg)
    assert calls == [2, 'dynOF_end_06_18', role]
    plan['assignments'][role] = 1
    dump(tmp_path / 'gpu_plan.json', plan)
    with pytest.raises(RuntimeError, match='assignment'):
        queue.worker(role, None, cfg)
    assert len(calls) == 3


def test_prelaunch_race_releases_lease(monkeypatch):
    events = []
    @contextmanager
    def lock(uuid):
        events.append('lock')
        try:
            yield 33
        finally:
            events.append('unlock')
    rows = iter([dict(uuid='GPU-0', pids=[], used=0), dict(uuid='GPU-0', pids=[777], used=0)])
    monkeypatch.setattr(queue, 'uuid_lock', lock)
    monkeypatch.setattr(queue, 'snapshot', lambda nv, gpu: next(rows))
    with ExitStack() as held:
        assert queue.try_lock(None, 0, held) is None
        assert events == ['lock', 'unlock']
