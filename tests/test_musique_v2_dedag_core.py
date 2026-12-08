from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from w2s.musique_frontier_pi import policy as policy_module, preflight_50q, v2
from w2s.musique_frontier_pi.data import PublicQuestion, digest
from w2s.musique_frontier_pi.frontier_pi import Node, backprop_tree, body_logprobs, candidate_loss
from w2s.musique_frontier_pi.policy import Decision, Leaf, Query, State
from w2s.musique_frontier_pi.trainer import Spend, advantages
from w2s.musique_frontier_pi.v2_summary import block_contrasts, contrasts


def test_qwen3_student_and_teacher_template_has_thinking_disabled():
    calls = []

    def template(messages, **kwargs):
        calls.append((messages, kwargs))
        return (1, 2) if kwargs['tokenize'] else 'prompt'

    policy = policy_module.Policy.__new__(policy_module.Policy)
    policy.v2 = True
    policy.instruction = policy_module.V2_INSTRUCTION
    policy.tok = SimpleNamespace(apply_chat_template=template)
    policy.encode = {'prompt': (1, 2), 'promptYes': (1, 2, 9454), 'promptNo': (1, 2, 2753)}.__getitem__
    policy.decode = lambda _: '<|im_start|>public transcript<|im_end|>'
    prefix = policy.initial_text('Public question')
    assert policy.teacher_prompt(prefix, ['gold passage'], 'query', 'Answer Yes or No.', 'support') == (
        (1, 2), (9454, 2753))
    assert [options for _, options in calls] == [dict(tokenize=True, add_generation_prompt=True, enable_thinking=False),
                                               dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)]
    instruction = calls[0][0][0]['content']
    assert '<think>' not in instruction and '<search>' in instruction and '<answer>' in instruction
    assert 'gold passage' not in str(calls[0])
    assert '<|im_start|>' not in calls[1][0][0]['content'] and 'gold passage' in calls[1][0][0]['content']


def test_qwen3_rollout_hard_step_cap(monkeypatch):
    class Decode:
        def __init__(self, *_):
            pass

        def choose(self, _):
            return [42]

        def feed(self, _):
            pass

    monkeypatch.setattr(policy_module, 'Decode', Decode)
    policy = SimpleNamespace(v2=True, stats=Counter(), eos=set(), decode=lambda ids: 'a' * len(ids))
    leaf = policy_module.rollout(policy, None, State((1,)), ('test',), greedy=True)
    assert len(leaf.state.targets) == policy.stats['physical_decode'] == 256
    assert leaf.stop == 'step_cap'
    trunk = preflight_50q.Trunk('q', State((1,)))
    step = preflight_50q.Action(256)
    for i in range(256):
        assert preflight_50q.advance(policy, None, set(), trunk, step, (42, -.1)) == (i == 255)
    assert trunk.steps[0]['truncated'] and len(trunk.state.targets) == 256


def test_preflight_exact_paired_metrics_and_lengths():
    full, title = preflight_50q.MODES
    hit = dict(hits=(False, True, False), blind=(0., 0., 0.),
               teacher={full: [.2, .8, .3], title: [.5, .5, .5]}, teacher_ms={full: 4., title: 2.})
    miss = dict(hits=(False, False), blind=(0., 0.), teacher={full: [.5, .51], title: [.8, .1]},
                teacher_ms={full: 6., title: 3.})
    metrics = preflight_50q.pool_metrics([hit, miss])
    assert metrics['oracle_hit_at_4'] == .5
    assert metrics['random_alternative_expectation'] == .5
    assert metrics[full]['teacher_precision'] == metrics[title]['teacher_precision'] == 1
    assert metrics[full]['unconditional_hit_rate'] == .5
    assert metrics[full]['score_mean'] == pytest.approx(.462)
    assert metrics[full]['score_std'] == pytest.approx(((.2**2 + .8**2 + .3**2 + .5**2 + .51**2) / 5 - .462**2)**.5)
    assert metrics[full]['mean_spread'] == pytest.approx(.305)
    assert metrics[full]['mean_regret'] == pytest.approx((.8 - 1.3 / 3 + .005) / 2)
    assert metrics[full]['mean_delta'] == pytest.approx(.305)
    assert metrics[full]['original_best_rate'] == 0
    assert metrics[title]['original_best_rate'] == 1
    assert metrics[title]['flat_target_rate'] == .5
    assert metrics[full]['teacher_prefill_ms_per_node'] == 5
    assert metrics[title]['teacher_prefill_ms_per_node'] == 2.5
    assert preflight_50q.pool_metrics([miss])[full]['teacher_precision'] is None
    assert preflight_50q.pool_metrics([])['oracle_hit_at_4'] is None

    def step(length, truncated=False):
        return dict(tokens=length, truncated=truncated, generated_think=False, malformed_think=False, think_action=False)

    trunks = [preflight_50q.Trunk('a', State((1,), calls=2), raw_misses=1, steps=[step(4), step(20)]),
              preflight_50q.Trunk('b', State((1,)), steps=[step(256, True)])]
    lengths = preflight_50q.length_metrics(trunks, [0, 1])
    assert lengths['mean_step_tokens'] == pytest.approx(280 / 3)
    assert lengths['median_step_tokens'] == 20
    assert lengths['p90_step_tokens'] == pytest.approx(208.8)
    assert lengths['max_step_tokens'] == 256 and lengths['step_256_truncation_rate'] == pytest.approx(1 / 3)
    assert lengths['mean_trajectory_tokens'] == 140 and lengths['mean_search_calls'] == 1
    assert lengths['blind_trunk_em'] == .5 and lengths['any_raw_miss_given_wrong'] == 1


def query(text, token):
    return Query((token, 9), (token,), text, True, False)


def fixture(monkeypatch):
    root = State((10,))
    a = root.insert((20,), actor=True)
    b = a.insert((11,), actor=True).insert((40,), keys=('gold1',))
    c = b.insert((12,), actor=True).insert((40,), keys=('noise',))
    d = c.insert((13,), actor=True).insert((40,), keys=('noise',))
    hit, miss = query('hit', 11), query('miss', 12)
    decisions = (Decision(a, (hit,), ('gold1',)), Decision(b, (miss,), ('noise',)),
                 Decision(c, (miss,), ('noise',)))
    trunk = Leaf(d, None, 'eos', (a, b, c), decisions)
    observed = Counter()

    class Policy:
        close_ids = (9,)

        def initial(self, question):
            return root

        def encode(self, text):
            return tuple(text)

        def decode(self, tokens):
            return ''.join(tokens)

        def observation(self, hits, index):
            return (40,)

        def response_logprobs(self, ids, positions):
            return torch.zeros(len(positions))

        def verbalizer(self, prefix, evidence, text, *, instruction, evidence_label):
            observed['teacher'] += 1
            assert 'BM25' in instruction
            if evidence_label.endswith('titles'):
                assert evidence == ('Title 2',)
            else:
                assert evidence == ('Title 2\n' + 'x' * 128,)
            return (.4 if prefix == b else .98) if text == 'repair' else .2

    def fake_rollout(policy, index, start, domain, *, starts_query=False, forced_cost=0, **kwargs):
        if start == root:
            return trunk
        if forced_cost:
            observed['assisted'] += 1
            assert start.calls > 1
            return Leaf(start.insert((27,), actor=True), 'target', 'answer', (), ())
        observed['siblings'] += 1
        assert starts_query and start in (b, c)
        return Leaf(start.insert((22,), actor=True).insert((40,), keys=('gold1',)), None, 'eos', (start,), ())

    def extra(policy, prefix, domain, count):
        assert prefix in (b, c) and count == 3
        observed['proposal_batches'] += 1
        return (query('repair', 16), query('Repair', 16), miss)

    monkeypatch.setattr(v2, 'rollout', fake_rollout)
    monkeypatch.setattr(v2, 'proposals', extra)
    index = SimpleNamespace(documents={'gold1': ('Title 1', 'body'), 'gold2': ('Title 2', 'x' * 150)},
                            top3=lambda _: ('gold2', 'noise', 'another'))
    private = dict(support=[['gold2', [99]], ['gold1', [100]]], answers=['target'],
                   question_decomposition='unreadable')
    return Policy(), index, PublicQuestion('2hop__1', '?'), private, observed


def collect(monkeypatch, arm):
    policy, index, question, private, observed = fixture(monkeypatch)
    diag = Counter()
    tree, spend, note = v2.collect_tree(policy, index, question, private, arm, (10, 'tree'), lambda: None, diag)
    return tree, spend, note, diag, observed


def test_dedag_evidence_is_a_set_and_title_branch_never_encodes_body(monkeypatch):
    policy, index, *_ = fixture(monkeypatch)
    gold = {'gold2', 'gold0', 'gold1'}
    left = v2.remaining_support(gold, {'gold1', 'noise'})
    assert left == tuple(sorted(['gold0', 'gold2'], key=digest))
    assert v2.teacher_evidence(policy, index, ['gold2'], False) == ('Title 2\n' + 'x' * 128,)
    monkeypatch.setattr(policy, 'encode', lambda _: pytest.fail('title-only encoded a body'))
    assert v2.teacher_evidence(policy, index, ['gold2'], True) == ('Title 2',)


def test_pr_reward_and_zero_tax_baseline_uses_one_raw_miss_anchor(monkeypatch):
    assert v2.process_reward(1, ['a', 'a', 'c'], {'a', 'b'}) == 1.25
    tree, spend, note, diag, observed = collect(monkeypatch, 'G1_PR')
    assert note['turn'] in (1, 2) and note['turn'] == collect(monkeypatch, 'G1_PR')[2]['turn']
    assert len(tree.leaves) == 4 and tree.rewards == [.25] * 4 and tree.k == 0 and tree.pr_tied
    assert spend.candidate_tokens == spend.forced_query_tokens == 0
    assert observed == {'siblings': 3} and diag['trunk_hits'] == 1


@pytest.mark.parametrize(('arm', 'turn', 'nodes'), [('G3_A', 1, 1), ('G3_B', 2, 2), ('G3_C', 2, 2)])
def test_lazy_miss_trigger_limits_regret_and_assisted_exclusion(monkeypatch, arm, turn, nodes):
    tree, spend, note, diag, observed = collect(monkeypatch, arm)
    assert len(tree.nodes) == nodes and note['turn'] == turn and note['repair']
    assert diag['hit_01'] == 1 and diag['trunk_hits'] == 1 and tree.pair == (nodes - 1, (1, 0))
    assert len(tree.leaves) == 3 and tree.k == 0 and tree.rewards == [.25] * 3
    assert observed == dict(siblings=2, assisted=1, proposal_batches=nodes, teacher=2 * nodes)
    assert spend.candidate_tokens == 6 * nodes and spend.forced_query_tokens == 2


def test_query_only_pi_has_fp32_lora_gradient_on_k_zero_and_pr_tie():
    class Policy:
        def __init__(self):
            self.lora_a = torch.nn.Parameter(torch.tensor([[1., 2., 3., 4.]]))
            self.lora_b = torch.nn.Parameter(torch.zeros((1, 1)))
            self.params = [('lora_a', self.lora_a), ('lora_b', self.lora_b)]
            self.stats = Counter()
            self.targets = torch.zeros(64, requires_grad=True)

        def response_logprobs(self, ids, positions):
            labels = torch.tensor([ids[p] for p in positions])
            return (self.lora_b @ self.lora_a).flatten()[labels % 4] + self.targets[labels]

    policy = Policy()
    prefix = State((33, 35, 39), (1, 2))
    pool = query('miss', 12), query('hit', 13)
    decision = Decision(prefix, pool[:1], ('noise',))
    old = tuple(body_logprobs(policy, prefix, q).detach() for q in pool)
    node = Node(decision, pool, (.2, .9), old, ('gold',), .35)
    tree = v2.V2Tree(PublicQuestion('2hop__x', '?'), {}, [], [.25] * 3, (node,), (0, (1, 0)), [0] * 3)
    assert not advantages(tree.rewards, tree.rewards, True)[0].any() and tree.k == 0 and tree.pr_tied
    diag = Counter()
    assert backprop_tree(policy, tree.nodes, tree.pair, 1, 1, diagnostics=diag)[0] == 0
    assert diag == {'active': 1, 'supervised_body_tokens': 2}
    assert policy.lora_b.grad.dtype == torch.float32 and policy.lora_b.grad.abs().sum() > 0
    assert policy.targets.grad.nonzero().flatten().tolist() == [12, 13]
    logits = torch.zeros(2, requires_grad=True)
    candidate_loss(logits, torch.zeros(2), (1, 0), 1, 1).backward()
    assert logits.grad.tolist() == [.5, -.5]


def test_fixed_schedule_cost_and_five_paired_contrasts():
    ids = [f'2hop__{i}' for i in range(300)]
    blocks = v2.question_blocks(reversed(ids))
    assert len(blocks) == 32 and all(len(block) == 8 for block in blocks)
    assert [q for block in blocks for q in block] == sorted(ids, key=lambda q: digest(20261204, 0, q))[:256]
    spend = v2.cost(Spend(100, 20, 5, 10), Counter(assisted_calls=2),
                    dict(physical_decode=120, teacher_tokens=50, teacher_forwards=5), 36)
    assert spend['total_charged_tokens'] == 125 and spend['(C+F)/(R+C+F)'] == .2
    assert spend['blind_bm25_calls'] == 8 and spend['gpu_hours'] == .01
    base = dict(spend, total_charged_tokens=100)
    assert block_contrasts({'G1_PR': base, 'G3_B': spend})['G3_B']['delta_tokens_vs_G1_PR_pct'] == 25
    qids = ['2hop__1', '3hop__2', '4hop__3']
    predictions = {arm: {q: dict(em=em, f1=em) for q in qids}
                   for arm, em in [('G1_PR', 0), ('G3_A', 0), ('G3_B', 1), ('G3_C', 1)]}
    result = contrasts(predictions, qids)
    assert list(result) == ['G3_B - G1_PR', 'G3_A - G1_PR', 'G3_C - G1_PR', 'G3_B - G3_A', 'G3_C - G3_B']
    assert result['G3_B - G1_PR']['em'] == dict(n=3, delta_pp=100., ci95_pp=[100., 100.],
                                               wins=3, losses=0, ties=0, exact_mcnemar_p=.25)
