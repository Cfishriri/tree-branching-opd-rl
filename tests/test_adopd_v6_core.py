from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import adopd_v6_chain as chain
from w2s.adopd_v6.action import alias_patterns, parse_action, reject_leak, scrub_passage
from w2s.adopd_v6 import ipc
from w2s.adopd_v6 import optimization, student
from w2s.adopd_v6.ipc import BENCHMARKS, Client, serve
from w2s.adopd_v6.model import project
from w2s.adopd_v6.optimization import gate_error, optimize, parity
from w2s.adopd_v6.student import Student
from w2s.musique_frontier_pi.data import dump
from w2s.musique_frontier_pi.policy import V2_INSTRUCTION
from w2s.musique_frontier_pi.supervisor import idle


class Pieces:
    all_special_ids = [0]

    def __init__(self, *pieces):
        self.pieces = ('', *pieces)

    def decode(self, ids, **kwargs):
        return ''.join(self.pieces[i] for i in ids)

    def encode(self, value, **kwargs):
        return value.split()


@pytest.mark.parametrize('bench', ['alfworld', 'scienceworld'])
def test_simulator_action_mask(bench):
    t = Pieces('Thought: plan\n', 'Action: open', ' fridge', '\n')
    assert parse_action(t, [1, 2, 3, 4, 0], [0], benchmark=bench, legal=['open fridge']).rows == (2,)
    assert not parse_action(t, [1, 2, 3, 4, 0], [0], benchmark=bench, legal=['look']).valid


def test_musique_search_answer_and_boundaries():
    t = Pieces('Think. ', '<search>fused', ' query', '?</search>', '<answer>', ' New', ' York', '.','</answer>', '<search>')
    assert parse_action(t, [1, 2, 3, 4, 0], [0], benchmark='musique').rows == (2,)
    answer = parse_action(t, [1, 5, 6, 7, 8, 9, 0], [0], benchmark='musique')
    assert answer.command == ('answer', 'New York.') and answer.rows == (2, 3)
    assert not parse_action(t, [2, 3, 4, 5, 7, 9], [0], benchmark='musique').valid


def test_public_only_teacher_receives_blind_prompt_for_fork_and_opd(tmp_path, monkeypatch):
    class Game:
        def reset(self, task, seed, privilege):
            assert privilege is False
            return SimpleNamespace(observation='public question', legal=[], done=False), ()

        def step(self, command):
            return SimpleNamespace(observation='done', legal=[], done=True, reward=0.)

        def close(self):
            pass

    calls = []
    target = torch.tensor([[.1, .8, .1]]).log()

    class ClientStub:
        def __init__(self, path, contract, benchmark):
            assert path == tmp_path / 'ipc/t.sock' and benchmark == 'musique'

        def request(self, op, forest, identifier, *, prompt, raw, rows, temperature):
            assert (op, prompt, raw, rows) == ('forward', [1, 2], [1], [0])
            calls.append(temperature)
            yield rows, target, {}

    model = torch.nn.Linear(1, 3, bias=False)
    tokenizer = SimpleNamespace(convert_ids_to_tokens=list, apply_chat_template=lambda messages, **_: (
        [1, 2] if messages[-1]['content'].strip() == 'public question' else [3]))
    policy = SimpleNamespace(name='musique', system='system', model=model, tokenizer=tokenizer,
        temperature=1., eos=(), project=model, hidden=lambda *_: torch.ones(1, 1),
        hidden_batch=lambda turns: [torch.ones(1, 1) for _ in turns])
    policy.contexts = lambda lane, facts: Student.contexts(policy, lane, facts)

    def decode(prompts, lanes, budget, greedy):
        budget.remaining -= len(lanes)
        return [([1], [-1.], True) for _ in lanes]

    policy.decode = decode
    reset = student.reset_lane
    monkeypatch.setattr(student, 'reset_lane', lambda game, task, seed, rng, search, **kw:
                        reset(game, task, seed, None, search, **kw))
    monkeypatch.setattr(student, 'parse_action', lambda *_, **__: SimpleNamespace(
        command=('answer', 'result'), rows=(0,), valid=True))
    monkeypatch.setattr(student, 'Client', ClientStub)
    monkeypatch.setattr(torch, 'from_numpy', lambda tensor: SimpleNamespace(to=lambda _: tensor))
    (tmp_path / 'musique').mkdir()
    _, teacher = student.remote_teacher(tmp_path, {}, 'musique', privileged=False)
    bench = SimpleNamespace(name='musique', search=True, game=Game)
    [(_, candidates, leaves, _, _)] = student.forests(tmp_path, policy, bench,
        [SimpleNamespace(task_id='test')], 0, student.base.Budget(8, 8), teacher, privileged=False)
    turns = [(lane.turns[0], i, False) for i, lane in enumerate(leaves)]
    assert candidates[0]['raw_jsd'] > 0
    assert all(turn.privileged == turn.blind == [1, 2] for turn, _, _ in turns)
    result = optimize(policy, teacher, [(turns, [0.] * 4)], list(model.named_parameters()),
                      torch.optim.SGD(model.parameters(), lr=.01), None)
    assert result['opd_rows'] == 4 and result['g_D'] > 0 and calls == [.8, 1., 1., 1., 1.]


def test_unicode_alias_redaction_and_residual_rejection():
    class Characters:
        def encode(self, text, **kwargs):
            return list(text)

        def decode(self, ids, **kwargs):
            return ''.join(ids)

    patterns = alias_patterns(['strasse', 'new york', 'Café', ''])
    text = scrub_passage('Die Straße, ＮＥＷ\u00a0YORK & Cafe\u0301! New Yorker.', Characters(), patterns)
    assert 'New Yorker' in text and 'Die' in text and 'Straße' not in text and 'Cafe' not in text
    with pytest.raises(ValueError, match='Residual'):
        reject_leak('Ｎｅｗ\t\nyork', patterns)


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux memfd and SCM_RIGHTS')
def test_memfd_fifo_and_fp32(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path('t.sock')
    contract = dict(run_id='run', tokenizer_sha='tok', model_sha='teacher')
    ready, first, released = Event(), Event(), Event()
    order = []
    arr = np.arange(60, dtype='<f4').reshape(10, 6) / 17
    sent = {bench: Event() for bench in BENCHMARKS}
    send = ipc.send

    def record_send(connection, body, fd=None):
        send(connection, body, fd)
        if body['op'] == 'forward':
            sent[body['benchmark']].set()

    monkeypatch.setattr(ipc, 'send', record_send)

    def forward(request):
        order.append(request['benchmark'])
        if len(order) == 1:
            first.set()
            assert released.wait(2)
        for off in (0, 8):
            yield request['rows'][off:off + 8], arr[off:off + 8]

    def begin(bench):
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.connect(str(path))
        conn.close()
        return Client(path, contract, bench, 6)

    def request(client):
        response = list(client.request('forward', prompt=[1], raw=[1] * 10, rows=list(range(10)), temperature=.8))
        assert np.concatenate([q for _, q, _ in response]).tobytes() == arr.tobytes()
        client.done()

    with ThreadPoolExecutor(max_workers=4) as pool:
        server = pool.submit(serve, path, contract, forward, ready=ready.set, vocab=6)
        assert ready.wait(2)
        # AF_UNIX accept order is pinned by real connect order while request 1 is blocked.
        clients = [begin(bench) for bench in BENCHMARKS]
        tasks = [pool.submit(request, clients[0])]
        assert first.wait(2)
        for client in clients[1:]:
            tasks.append(pool.submit(request, client))
            assert sent[client.benchmark].wait(2)
        released.set()
        for task in tasks:
            task.result(timeout=2)
        server.result(timeout=2)
    assert order == list(BENCHMARKS) and not path.exists()


def test_projection_dense_parity():
    g = torch.Generator().manual_seed(4)
    h = torch.randn((8, 17), generator=g).to(torch.bfloat16)
    head = torch.nn.Linear(17, 51, dtype=torch.bfloat16)
    expected = (torch.nn.functional.linear(h.float(), head.weight.float(), head.bias.float()) / .8).log_softmax(-1)
    torch.testing.assert_close(project(h, head, .8, 11), expected, atol=1e-6, rtol=1e-6)


def test_pure_opd_and_update8():
    assert parity(0.0, 4., None) == 1. and parity(0.0, 4., .25) == .25
    assert parity(2., 4., .25) == .5
    row = dict(forest=8, tokens=68_000, updated=True, changed=True, g_D=4., g_R=0., weight=1., ratio=None,
               opd_rows=8, action_rows=8, forbidden_rows=0)
    assert all(gate_error(dict(row, forest=i, tokens=i * 8500), i) is None for i in range(1, 9))
    assert gate_error(dict(row, changed=False), 8) and gate_error(dict(row, opd_rows=7), 8)
    assert gate_error(dict(row, g_R=2., ratio=2.), 8) and gate_error(dict(row, tokens=96_001), 8)
    assert gate_error(dict(row, forest=10, tokens=85_000), 8) is None
    assert gate_error(dict(row, forest=10, tokens=85_000), 7)
    batched = dict(row, forest=16, batch=8, tokens=144_000)
    assert gate_error(batched, 8, benchmark='alfworld') is None
    assert gate_error(dict(batched, tokens=144_001), 8, benchmark='alfworld')
    assert gate_error(batched, 8, benchmark='scienceworld')


def test_zero_action_rows_skip_but_zero_opd_gradient_raises(monkeypatch):
    teacher = lambda *_: [((0,), None)]
    empty = SimpleNamespace(rows=(), valid=False)
    rewards = [0.] * 4
    row = optimize(None, teacher, [([(empty, 0, False)], rewards)], [], None, None)
    assert (row['updated'], row['changed'], row['skipped_zero_valid_turns']) == (False, False, True)
    assert gate_error(dict(row, forest=2, tokens=17_000), 1) is None
    policy = SimpleNamespace(model=torch.nn.Module(), temperature=1., hidden_batch=lambda _: [torch.ones(1, 1)])
    turn = SimpleNamespace(rows=(0,), blind=[], raw=[1])
    monkeypatch.setattr('w2s.adopd_v6.optimization.checkpoint', lambda *_args, **_kwargs: torch.zeros(()))
    monkeypatch.setattr('w2s.adopd_v6.optimization.add_gradients', lambda *_args, **_kwargs: None)
    with pytest.raises(RuntimeError, match='finite nonzero OPD gradient'):
        optimize(policy, teacher, [([(turn, 0, False)], rewards)], [('lora', torch.zeros(1))], None, None)


def test_scienceworld_large_factored_legal_context():
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **_: messages[-1]['content'].split())
    policy = SimpleNamespace(name='scienceworld', system='system', tokenizer=tokenizer)
    binary = [f'connect terminal{i} to contact{j}' for i in range(40) for j in range(40)]
    commands = [f'examine conductivity apparatus number {i:04}' for i in range(1000)]
    lane = SimpleNamespace(search=False, turns=[], token_limit=96,
                           initial=SimpleNamespace(observation='Test conductivity'),
                           current=SimpleNamespace(observation='Workshop', legal=binary + commands))
    blind, privileged, cropped, truncated = Student.contexts(policy, lane, ())
    assert 4096 < len(blind) + 96 + 768 <= ipc.CONTEXT == 6144
    assert blind == privileged and cropped == 0 and not truncated and blind[-1] == '0999'
    lane.current.legal += [f'examine conductivity sample number {i:04}' for i in range(1000)]
    blind, privileged, cropped, truncated = Student.contexts(policy, lane, ())
    assert blind == privileged and cropped == 0 and truncated and len(blind) + 96 + 768 <= 6144
    assert blind[-1].isdigit() and int(blind[-1]) < 999


def test_v2_prompt_and_verified_holder_only():
    assert '<think>' not in V2_INSTRUCTION and '12 tokens' in V2_INSTRUCTION
    row = dict(pids=[27911], util=2, used_mib=8192, free_mib=70_000)
    assert idle(row, allow_signals=False, holder_pids=[27911])
    assert not idle(row, allow_signals=False) and not idle(dict(row, util=3), allow_signals=False, holder_pids=[27911])


def test_batched_evaluation_preserves_task_order(monkeypatch):
    batches, logged = [], []
    state = SimpleNamespace(reward=1., won=True)
    monkeypatch.setattr(student, 'lane_for', lambda b, s, task, i, leaf, **kw: SimpleNamespace(
        tokens=i, current=state))
    monkeypatch.setattr(student, 'rollout', lambda r, p, lanes, *, greedy: batches.append(len(lanes)))
    monkeypatch.setattr(student.base, 'append_log', lambda _, item: logged.append((item['task_id'], item['tokens'])))
    tasks = [SimpleNamespace(task_id=str(i), kind='test', split='dev') for i in range(18)]
    student.evaluate(None, None, SimpleNamespace(name='alfworld', search=False), None, tasks, 0, 0)
    assert (batches, logged) == ([16, 2], [(str(i), i) for i in range(18)])
    assert student.TRAIN_BATCH_SIZE == {'alfworld': 2, 'scienceworld': 2, 'musique': 8}


@pytest.mark.parametrize('mismatch', ['Non-deterministic prefix', 'Non-deterministic reset', 'Blind prompt changed'])
def test_scienceworld_replay_mismatch_uses_exact_root_ledger(tmp_path, monkeypatch, mismatch):
    replay_games, fresh_games, logged, flushed = [], [], [], []

    class Game:
        def reset(self, task, seed, privilege):
            self.steps = 0
            return self.state('different' if getattr(self, 'bad_reset', False) else 'root'), ('evidence',) if privilege else ()

        def state(self, observation):
            return SimpleNamespace(observation=observation, legal=['look'], done=self.steps == 2, reward=0.)

        def step(self, command):
            self.steps += 1
            return self.state('different' if getattr(self, 'bad_prefix', False) else str(self.steps))

        def close(self):
            self.closed = True

    reset_lane = student.reset_lane

    def reset(game, task, seed, lane_seed, search, **kw):
        if kw.get('trunk') is not None:
            replay_games.append(game)
            game.bad_reset = lane_seed == leaf_two[task.task_id] and mismatch == 'Non-deterministic reset'
            game.bad_prefix = lane_seed == leaf_two[task.task_id] and mismatch == 'Non-deterministic prefix'
            game.bad_prompt = lane_seed == leaf_two[task.task_id] and mismatch == 'Blind prompt changed'
        else:
            if lane_seed in sibling_seeds:
                assert replay_games[-1].closed and replay_games[-2].closed
            fresh_games.append(game)
        return reset_lane(game, task, seed, None, search, **kw)

    def contexts(lane, facts):
        assert facts == ('evidence',)
        observation = 'different' if getattr(lane.game, 'bad_prompt', False) else lane.current.observation
        return [observation], [observation, *facts], 0, False

    def decode(prompts, lanes, budget, greedy):
        budget.remaining -= len(lanes)
        return [([1], [-1.], True) for _ in lanes]

    def optimize_step(policy, teacher, inputs, named, optimizer, previous):
        assert len(inputs) == 2
        assert len(flushed) == 1 + sum(row.get('batch', 0) > 0 for row in logged) // 2
        for unique, _ in inputs:
            assert [(leaf, turn.identifier, shared) for turn, leaf, shared in unique] == [
                (leaf, 50 * leaf + turn, False) for leaf in range(4) for turn in range(2)]
        return dict(updated=True, changed=True, g_R=0., g_D=1., weight=1.,
                    opd_rows=16, action_rows=16, forbidden_rows=0)

    tasks = [SimpleNamespace(task_id=str(i)) for i in range(16)]
    leaf_two = {task.task_id: student.base.keyed_seed(student.SEED, i, 2) for i, task in enumerate(tasks)}
    sibling_seeds = {student.base.keyed_seed(student.SEED, i, leaf)
                     for i in range(len(tasks)) for leaf in range(1, 4)}
    policy = SimpleNamespace(name='scienceworld', contexts=contexts, decode=decode, tokenizer=None, eos=())
    bench = SimpleNamespace(name='scienceworld', search=False, game=Game, train=tasks, final=[])
    monkeypatch.setattr(student, 'BUDGET', 128)
    monkeypatch.setattr(student, 'reset_lane', reset)
    monkeypatch.setattr(student, 'parse_action', lambda *args, **kw: SimpleNamespace(command='look', rows=(0,), valid=True))
    monkeypatch.setattr(student, 'score_turn', lambda p, t, turn: dict(turn=turn.identifier, disagreement=turn.identifier))
    monkeypatch.setattr(student, 'optimize', optimize_step)
    monkeypatch.setattr(student, 'evaluate', lambda *args: None)
    monkeypatch.setattr(student.torch.cuda, 'empty_cache', lambda: flushed.append(True))
    monkeypatch.setattr(student.base, 'append_log', lambda path, row: logged.append(row))
    monkeypatch.setattr(student.base, 'save_checkpoint', lambda *args: None)

    student.train(tmp_path, policy, bench, tmp_path, [('weight', torch.nn.Parameter(torch.ones(1)))], object())
    assert len(logged) == 16 and len(fresh_games) == 64 and len(flushed) == 8
    assert all(game.closed for game in [*fresh_games, *replay_games])
    assert sum(row['forest_tokens'] for row in logged) == logged[-1]['tokens'] == 128
    assert all(row['fork'] == 0 and row['all_turns'] == row['forest_tokens'] == 8
               and row['replay_mismatch_root_fallback'] and row['mismatch_reason'].startswith(mismatch)
               for row in logged)


def test_eight_turn_backward_matches_serial(monkeypatch):
    widths = []
    model = torch.nn.Linear(1, 3, bias=False)
    with torch.no_grad():
        model.weight[:, 0] = torch.tensor([.1, .2, .3])

    def forward(input_ids, attention_mask, position_ids, use_cache):
        widths.append(len(input_ids))
        assert torch.equal(position_ids[attention_mask], (attention_mask.cumsum(-1) - 1)[attention_mask])
        return SimpleNamespace(last_hidden_state=(input_ids * attention_mask).cumsum(-1).float()[..., None])

    policy = SimpleNamespace(model=model, weight=model.weight, temperature=1., project=model, pad=99,
                             base=SimpleNamespace(model=forward))
    policy.hidden_batch = lambda turns: Student.hidden_batch(policy, turns)
    teacher = lambda turn, _: [(turn.rows, torch.tensor([[.4, .5, .6]]).log_softmax(-1))]
    values = [SimpleNamespace(blind=[1] * i, raw=[1], old=[-1.], rows=(0,)) for i in range(1, 9)]
    forests = [([(turn, 0, False)], [1., 0., 0., 0.]) for turn in values]
    original = model.weight.detach().clone()
    micro_batch = optimization.TURN_MICRO_BATCH

    def run(size):
        with torch.no_grad():
            model.weight.copy_(original)
        monkeypatch.setattr(optimization, 'TURN_MICRO_BATCH', size)
        step = optimize(policy, teacher, forests, list(model.named_parameters()),
                        torch.optim.SGD(model.parameters(), lr=.01), None)
        return torch.tensor([step['g_R'], step['g_D'], step['ratio']]), model.weight.detach().clone()

    serial, batched = run(1), run(micro_batch)
    assert widths == [1] * 8 + [8]
    for expected, actual in zip(serial, batched):
        torch.testing.assert_close(actual, expected)


def test_stage2_immediate_exec_with_same_fds(tmp_path, monkeypatch):
    stage = tmp_path / 'v2'
    stage.mkdir()
    dump(stage / 'config.json', {})
    cfg = dict(stage2_run=str(stage), stage2_release=str(tmp_path / 'release'))
    seen = []
    rows = [dict(pids=[1], verified_holders=[1], util=2, used_mib=4308, free_mib=76_000)]
    monkeypatch.setattr(os, 'set_inheritable', lambda fd, yes: seen.append((fd, yes)))
    monkeypatch.setattr(chain, 'time', object())
    chain.stage2(tmp_path, cfg, [10, 11, 12, 13], inspect=lambda _: (seen.append('inspect') or rows),
                 execute=lambda exe, argv, env: seen.append((Path(exe).name, env['ADOPD_INHERITED_LOCKS'])))
    assert seen == ['inspect', (10, True), (11, True), (12, True), (13, True), ('adopd-v6-chain', '10,11,12,13')]


def test_gpu_admission_waits_for_residual_utilization(tmp_path, monkeypatch):
    seen = []
    row = dict(pids=[1], verified_holders=[1], util=12, used_mib=4308, free_mib=76_000)
    samples = iter(([row], [dict(row, util=0)]))
    monkeypatch.setattr(chain, 'time', SimpleNamespace(monotonic=lambda: 0., sleep=seen.append))
    monkeypatch.setattr(chain, 'snapshot', lambda cfg, *, deadline: next(samples))
    chain.wait_gpu_idle(tmp_path, {})
    assert seen == [.5]

    def unverified(cfg, *, deadline):
        raise RuntimeError('Unverified compute app')

    monkeypatch.setattr(chain, 'snapshot', unverified)
    with pytest.raises(RuntimeError, match='Unverified compute app'):
        chain.wait_gpu_idle(tmp_path, {})
    assert seen == [.5]
