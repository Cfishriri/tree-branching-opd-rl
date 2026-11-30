import random
from types import SimpleNamespace

import pytest
import torch

from w2s.backend import Backend, Completion
from w2s.core import Ledger
from w2s.teachability_labels import branch_labels, collect_question, mixed_probability, strong_features
from w2s.train import tiny_model, update
from peft import LoraConfig, get_peft_model
from w2s.node_scorer import NodeScorer, objective, training_target
from w2s.core import probability_audit
from w2s.rollout import Collector


def test_four_sibling_event_excludes_main_and_differs_from_plugin_variance():
    assert branch_labels([0, 0, 0, 0], [2] * 4)['mixed_group'] == 0
    assert branch_labels([1, 1, 1, 1], [2] * 4)['mixed_group'] == 0
    assert branch_labels([1, 0, 0, 0], [1, 2, 3, 4]) == dict(
        mixed_group=1, successes=1, trials=4, branch_success_rate=.25, branch_generated_tokens=10)
    assert mixed_probability(.5) == .875
    assert mixed_probability(0) == mixed_probability(1) == 0
    with pytest.raises(ValueError):
        branch_labels([0, 1], [2, 3])


def test_strong_features_do_not_access_future():
    main = Completion([1, 2, 3], [-1] * 3, [1, 2, 1000], False, [.1, .2, 1.])
    expected = strong_features(main, 2, 2, 16, 32)
    main.entropies[2], main.max_probs[2] = -999, 999
    assert strong_features(main, 2, 2, 16, 32) == expected


def test_real_tiny_label_collection_has_four_siblings_and_exact_ledger():
    torch.set_num_threads(2)
    torch.manual_seed(1)
    model = tiny_model().requires_grad_(False).eval()
    backend = Backend(model, Ledger(1000), [], 3)
    args = SimpleNamespace(max_new_tokens=16, node_stride=4, max_candidates=4, min_suffix=4,
                           score_window=4, nodes=2)
    item = dict(id='train/example', prompt=[1, 5, 3], answer='secret-answer')
    q, nodes = collect_question(backend, item, 'train', args, random.Random(1), lambda tokens, answer: 1.)
    assert len(nodes) == 2
    assert q['generated_tokens'] == backend.ledger.rollout_tokens
    assert backend.ledger.weak_forward_tokens == backend.ledger.eval_tokens == 0
    for n in nodes:
        assert n['labels']['mixed_group'] == 0
        assert len(n['evidence']['branch_rewards']) == 4
        assert n['features']['prefix_tokens'] == q['main_tokens'][:n['features']['node']]
        assert 'secret-answer' not in str(n['features'])
        assert n['labels']['branch_generated_tokens'] == sum(map(len, n['evidence']['suffix_tokens']))


def test_scorer_updates_lora_and_head_keeps_base_frozen_and_reloads(tmp_path):
    torch.manual_seed(9)
    base = tiny_model()
    base.save_pretrained(tmp_path / 'base')
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'],
                                          task_type='CAUSAL_LM', lora_dropout=0.))
    scorer = NodeScorer(model)
    f = dict(prompt_tokens=[1, 5, 3], prefix_tokens=[4, 7], node=2, remaining_limit=14,
             strong_features=[.3, .2, .125])
    before = {n: p.detach().clone() for n, p in scorer.named_parameters()}
    optimizer = torch.optim.AdamW([p for p in scorer.parameters() if p.requires_grad], lr=.01)
    loss = objective(scorer(f), [1., .5])
    loss.backward()
    optimizer.step()
    assert any(not torch.equal(before[n], p) for n, p in scorer.named_parameters() if 'lora_' in n)
    assert any(not torch.equal(before[n], p) for n, p in scorer.named_parameters() if n.startswith('head.'))
    assert all(torch.equal(before[n], p) for n, p in scorer.named_parameters() if not p.requires_grad)
    prediction = scorer.predict(f, main_tokens=16)
    assert 0 < prediction['mixed_probability'] < 1
    assert prediction['score'] == prediction['mixed_probability'] / (16 + prediction['expected_branch_tokens'])
    scorer.save(tmp_path / 'scorer', dict(base_model=str(tmp_path / 'base')))
    restored = NodeScorer.load(tmp_path / 'scorer', device='cpu')
    assert restored.predict(f, 16) == pytest.approx(prediction, rel=1e-5)
    record = dict(features=f, labels=dict(mixed_group=1, branch_generated_tokens=28))
    assert training_target(record) == [1., .5]


@pytest.mark.parametrize('method', ['random', 'entropy', 'learned'])
def test_sibling_collector_keeps_main_out_of_group_and_counts_it(method):
    torch.manual_seed(6)
    model = tiny_model().eval()
    weak = NodeScorer(get_peft_model(tiny_model(), LoraConfig(
        r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM')))
    args = SimpleNamespace(method=method, seed=1, group_size=4, max_new_tokens=16, node_stride=4,
                           max_candidates=3, min_suffix=4, score_window=4, top_k=1, sibling_groups=True)
    ledger = Ledger(101)
    backend = Backend(model, ledger, [], seed=3)
    collector = Collector(backend, weak, args)
    branched = False
    while ledger.remaining:
        before = ledger.rollout_tokens
        samples, info = collector.collect([1, 3])
        assert ledger.rollout_tokens - before == sum(s.loss_tokens for s in samples) + info['untrained_main_tokens']
        if info.get('selected'):
            branched = True
            assert all(s.train_start == info['selected'][0] for s in samples)
        assert len(samples) <= 4
    assert branched and ledger.rollout_tokens == 101
    assert (ledger.weak_forward_tokens > 0) == (method == 'learned')


def test_audit_distinguishes_ratio_outside_from_active_clip():
    stats = probability_audit(torch.tensor([1.5, .5, 1.5, .5, 1.]).log(),
                              torch.tensor([1., 1., -1., -1., 0.]), .2)
    assert stats['ratio_outside_fraction'] == pytest.approx(.8)
    assert stats['active_clip_fraction'] == pytest.approx(.4)


def test_empty_budget_tail_skips_without_computing_empty_statistics():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = update(None, None, [], [], Ledger(0), .2)
    assert result['updated'] is False and result['loss'] == 0
