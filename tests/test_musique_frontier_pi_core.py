from copy import deepcopy
from dataclasses import asdict

import pytest
import torch

from w2s.musique_frontier_pi.bm25 import BM25
from w2s.musique_frontier_pi.config import SLOTS
from w2s.musique_frontier_pi.data import PANEL_SEED, DatasetContract, PublicQuestion, digest, dump, frontier, parse, read, score
from w2s.musique_frontier_pi.frontier_pi import (Node, backprop_tree, calibrate, candidate_loss, delivery,
                                                 pair_direction)
from w2s.musique_frontier_pi.policy import Decision, Query, State, generator, tensor_sha
from w2s.musique_frontier_pi.summary import RESAMPLES, paired_two_seed
from w2s.musique_frontier_pi.supervisor import start_barrier
from w2s.musique_frontier_pi.trainer import Spend, can_start, close_reason, grad_sq, stream


def official_row():
    return dict(id='3hop2__51_200_600', question='Who?', answerable=True, answer='The A.B.', answer_aliases=['One fish'],
                paragraphs=[dict(idx=i, paragraph_text=t, title=t, is_supporting=i != 5)
                            for i, t in [(2, 'root'), (5, 'distractor'), (6, 'middle'), (9, 'last')]],
                question_decomposition=[dict(id=51, question='a', paragraph_support_idx=2),
                                        dict(id=200, question='b #1', paragraph_support_idx=6),
                                        dict(id=600, question='c #2', paragraph_support_idx=9)])


def test_public_private_schema_and_transitive_frontier():
    corpus = {}
    question, private = parse(official_row(), corpus)
    assert question == PublicQuestion('3hop2__51_200_600', 'Who?')
    assert set(asdict(question)) == {'id', 'question'} and len(corpus) == 4
    root, middle, last = (row[0] for row in private['support'])
    assert frontier(private, set()) == (root,)
    assert frontier(private, {middle}) == (root,)
    assert frontier(private, {root}) == (middle,)
    assert frontier(private, {root, middle}) == (last,)
    assert score('a.b.', private) == (1, 1.) and score('fish', private)[1] == pytest.approx(2 / 3)
    literal = official_row()
    literal.update(id='2hop__444285_737459', question_decomposition=literal['question_decomposition'][:2])
    literal['question_decomposition'][0]['question'] = '#9 Dream >> performer'
    _, sealed = parse(literal, corpus)
    assert len(frontier(sealed, set())) == 1


def test_dataset_contract_rejects_dangling_cycle_self_loop_and_bad_index():
    original = official_row()
    for field, val, error in [('question', '#4', 'dangling'), ('question', '#2', 'cycle'),
                              ('question', '#1', 'self-loop'), ('paragraph_support_idx', 77, 'unmappable')]:
        row = deepcopy(original)
        row['question_decomposition'][0][field] = val
        with pytest.raises(DatasetContract, match=error):
            parse(row, {})


def test_bm25_includes_zero_ties_and_real_hit_overturns_teacher(tmp_path):
    rows = [['d', 'rare', 'rare'], ['c', 'other', 'blue'], ['a', 'other', 'red'], ['b', 'other', 'green']]
    index = BM25.build(rows)
    index.save(tmp_path)
    assert index.top3('RARＥ rare') == ('d', 'a', 'b')
    assert index.top3('unseen') == ('a', 'b', 'c')
    assert index.top3('blue') == ('c', 'a', 'b')
    hits, pair = pair_direction(('d',), index.top3('rare'), index.top3('other'), 1)
    assert hits == (True, False) and pair == (0, 1)  # even when the teacher preferred alternative 1
    assert pair_direction(('a',), index.top3('rare'), index.top3('other'), 1)[1] is None


def test_query_only_target_gradient_and_mask():
    class PolicySpy:
        def __init__(self):
            self.rows = torch.tensor([-.5, -.2, -.1, -.3, -.6, -.7, -.8], requires_grad=True)
            self.stats = dict(backward_calls=0)
            self.calls = []

        def response_logprobs(self, ids, target_pos):
            self.calls.append((ids, target_pos))
            return self.rows[torch.tensor([ids[i] for i in target_pos])]

    p = PolicySpy()
    # Non-queries 0,1,4,5,6 represent thought/open tag, closing tag, observation, assisted continuation.
    prefix = State((0, 1))
    q = (Query((2, 4), (2,), 'orig', True, False), Query((3, 4), (3,), 'alt', True, False))
    node = Node(Decision(prefix, q, ()), q, (.1, .9), (p.rows[2:3].detach(), p.rows[3:4].detach()), (), 0.)
    backprop_tree(p, (node,), None, 1, 0)
    assert p.calls == [((0, 1, 2), (2,)), ((0, 1, 3), (2,))]
    assert torch.count_nonzero(p.rows.grad[[0, 1, 4, 5, 6]]) == 0
    assert torch.count_nonzero(p.rows.grad[[2, 3]]) == 2


def test_all_wrong_fp32_lora_gradient_and_exact_norm_parity():
    a = torch.tensor([[.25, -.5]], dtype=torch.float32, requires_grad=True)
    b = torch.tensor([[0.], [0.]], dtype=torch.float32, requires_grad=True)
    start = torch.tensor([[1.], [0.]])
    logits = (start.T @ b @ a).flatten()
    k = sum([0, 0, 0])
    pi = candidate_loss(logits, torch.tensor([.1, .9]), None, 1, 0)
    grad = torch.autograd.grad(pi, (a, b))
    norm = grad_sq(grad) ** .5
    assert k == 0 and norm > 0 and grad[1].dtype == torch.float32
    assert calibrate(1., None, 1, False, 3., norm) == (1., None)
    scale, calibration = calibrate(1., None, 2, True, 3., norm)
    assert scale * norm == pytest.approx(3.) and calibration == 2
    assert calibrate(scale, calibration, 3, True, 2., norm) == (scale, calibration)


def test_cumulative_indivisible_ledger_accepts_low_call_utilization():
    totals = Spend()
    for block in range(1, 33):
        count = 0
        while can_start(block, totals):
            totals.add(Spend(2100, 388, 12, 9))
            count += 1
        assert count >= 1 and totals.calls < 75 * block
    assert totals.charged == totals.rollout_tokens + totals.candidate_tokens + totals.forced_query_tokens
    assert totals.charged <= 240_000 and totals.calls <= 2_400 and close_reason(32, totals) == 'token'
    assert can_start(32, Spend(234584, 0, 0, 2352))
    assert not can_start(32, Spend(234585, 0, 0, 2352))
    assert not can_start(32, Spend(234584, 0, 0, 2353))
    # A legal block-31 overage can leave no worst-case unit for block 32.
    assert not can_start(32, Spend(235428, 0, 0, 621))


def test_delivery_gate_counts_all_wrong_and_actual_updates():
    stats = dict(eligible=10, active=7, k_zero=4, k_zero_pi=2, pi_updates=7)
    assert delivery(stats, 8, 8)
    assert not delivery(stats, 8, None)
    assert not delivery(dict(stats, k_zero_pi=1), 8, 8)
    assert not delivery(dict(stats, pi_updates=6), 8, 8)
    assert delivery(dict(stats, pi_updates=28), 32, 8)
    assert not delivery(dict(stats, eligible=0, pi_updates=28), 32, 8)


def test_seed_pairing_and_start_barrier(tmp_path):
    from itertools import islice
    from types import SimpleNamespace

    assert [(s['slot_id'], s['arm'], s['train_seed']) for s in SLOTS] == [
        ('G1_s0', 'G1', 20261204), ('G3_s0', 'G3', 20261204),
        ('G1_s1', 'G1', 20261205), ('G3_s1', 'G3', 20261205)]
    assert PANEL_SEED == 20261204
    ids = [f'2hop__{i}' for i in range(12)]
    orders, streams, adapters, workers, rows = [], [], [], [], []
    for i, slot in enumerate(SLOTS):
        seed = slot['train_seed']
        orders.append(list(islice(stream(ids, seed), 2 * len(ids))))
        assert orders[-1] == [q for e in (0, 1) for q in sorted(ids, key=lambda q: (digest(seed, e, q), q))]
        domain = (seed, 'train', 1, ids[0], 0, 0)
        streams.append([generator('cpu', *domain, *suffix).initial_seed() for suffix in
                        [(0, 'anchor'), (0, 'blind'), (0, 0, 'proposal', 0), ('assisted', 'blind')]])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            adapters.append(tensor_sha([('lora_A', torch.nn.Linear(4, 2, bias=False).weight),
                                        ('lora_B', torch.zeros(4, 2))]))
        workers.append(SimpleNamespace(pid=i + 1, poll=lambda: None))
        identity = dict(base='b', head='h', tokenizer='t', chat_template='c', adapter=adapters[-1])
        rows.append(dict(**slot, pid=i + 1, identity=identity))
        dump(tmp_path / f'{slot["slot_id"]}_init.json', rows[-1])
    for values in (orders, streams, adapters):
        assert values[0] == values[1] and values[2] == values[3] and values[0] != values[2]
    assert set(streams[0]).isdisjoint(streams[2])
    start_barrier(tmp_path, workers)
    start = tmp_path / 'train_start.json'
    assert read(start)['initial_adapter_by_seed'] == {'s0': adapters[0], 's1': adapters[2]}
    start.unlink()
    for changed, match in [({3: {'tokenizer': 'different'}}, 'tokenizer'),
                           ({3: {'adapter': adapters[0]}}, 'differ within'),
                           ({2: {'adapter': adapters[0]}, 3: {'adapter': adapters[0]}}, 'match across')]:
        for i, row in enumerate(rows):
            dump(tmp_path / f'{row["slot_id"]}_init.json', dict(row, identity=row['identity'] | changed.get(i, {})))
        with pytest.raises(RuntimeError, match=match):
            start_barrier(tmp_path, workers)
        assert not start.exists()


def test_two_seed_pooled_question_pairing_and_hop_stratification():
    ids = [f'{hop}hop__{i}' for hop in (2, 3, 4) for i in (0, 1)]
    pred = {}
    for seed, delta in [('s0', [1, 1, -1, 1, 1, 1]), ('s1', [0, 0, 1, -1, 1, 1])]:
        for arm, sign in [('G3', 1), ('G1', -1)]:
            pred[f'{arm}_{seed}'] = {q: dict(em=int(d == sign), f1=.5 * (1 + int(d == sign)))
                                    for q, d in zip(ids, delta)}
    em = paired_two_seed(pred, ids, 'em')
    assert RESAMPLES == 10_000
    assert [em['Delta_s0'], em['Delta_s1'], em['Delta_bar']] == pytest.approx([400 / 6, 200 / 6, 50.])
    assert em['both_seeds_positive'] is True
    assert em['pooled']['ci95_pp'] == [50., 50.]
    s0, s1 = (em['by_seed'][s] for s in ('s0', 's1'))
    assert (s0['wins'], s0['losses'], s0['ties'], s0['exact_mcnemar_p']) == (5, 1, 0, .21875)
    assert (s1['wins'], s1['losses'], s1['ties'], s1['exact_mcnemar_p']) == (3, 1, 2, .625)
    assert s0['ci95_pp'] == pytest.approx([100 / 3, 100.])
    f1 = paired_two_seed(pred, ids[-4:], 'f1')
    assert f1['Delta_bar'] == 25. and f1['pooled']['ci95_pp'] == [25., 25.]
    assert 'exact_mcnemar_p' not in f1['by_seed']['s0']
    del pred['G3_s1']
    incomplete = paired_two_seed(pred, ids, 'em')
    assert incomplete['Delta_s0'] == em['Delta_s0'] and incomplete['pooled'] is None
    assert incomplete['both_seeds_positive'] is False
