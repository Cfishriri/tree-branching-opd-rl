from types import SimpleNamespace
import json

import pytest
import torch
from peft import LoraConfig, get_peft_model

from w2s.backend import Backend
from w2s.core import Ledger, selected_logps
from w2s.rollout import Collector, Sample
from w2s.train import sequence_logps, tiny_model, update


@pytest.fixture
def model():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    return tiny_model().eval()


def test_cached_batch_matches_full_forward_and_accounting(model):
    ledger = Ledger(23)
    backend = Backend(model, ledger, [], seed=3)
    draws = backend.sample([1, 5, 3], 3, 8)
    assert len(draws) == 3
    assert ledger.rollout_tokens == 21
    assert ledger.strong_forward_tokens == 3 + 3 * 6
    for result in draws:
        sample = Sample([1, 5, 3], result.tokens, 0, result.logps, False)
        with torch.no_grad():
            expected = sequence_logps(model, sample)
        torch.testing.assert_close(expected, torch.tensor(result.logps), atol=1e-6, rtol=1e-6)
    tail = backend.sample([1, 5, 3], 5, 8)
    assert sum(len(x.tokens) for x in tail) == 2
    assert ledger.rollout_tokens == 23
    assert backend.sample([1, 5, 3], 1, 8) == []


def test_eos_is_charged_and_stops_generation(model):
    ledger = Ledger(100)
    backend = Backend(model, ledger, range(32), seed=3)
    results = backend.sample([1, 5, 3], 4, 10)
    assert ledger.rollout_tokens == 4
    assert all(x.ended and len(x.tokens) == 1 for x in results)


def test_greedy_batch_left_padding_matches_single_evaluation(model):
    prefixes = [[1, 3], [1, 4, 5, 6], [1, 2, 7]]
    serial = Backend(model, Ledger(0), [], 7)
    expected = [serial.sample(p, 1, 7, evaluation=True, greedy=True)[0] for p in prefixes]
    batched = Backend(model, Ledger(0), [], 7)
    actual = batched.greedy_batch(prefixes, 7)
    assert [x.tokens for x in actual] == [x.tokens for x in expected]
    for left, right in zip(actual, expected):
        torch.testing.assert_close(torch.tensor(left.logps), torch.tensor(right.logps), atol=1e-6, rtol=1e-6)
    assert batched.ledger.eval_tokens == 21 and batched.ledger.rollout_tokens == 0
    stopped = Backend(model, Ledger(0), range(32), 7)
    assert all(x.ended and len(x.tokens) == 1 for x in stopped.greedy_batch(prefixes, 7))
    assert stopped.ledger.eval_tokens == 3


def test_weak_alignment_matches_teacher_forcing(model):
    ledger = Ledger(100)
    backend = Backend(model, ledger, [], seed=3)
    prompt, continuation = [1, 5, 3], [7, 8, 9]
    actual = backend.weak_logps(model, prompt, continuation)
    with torch.no_grad():
        logits = model(torch.tensor([prompt + continuation]), use_cache=False).logits
        expected = selected_logps(logits[0, len(prompt)-1:-1], torch.tensor(continuation))
    torch.testing.assert_close(torch.tensor(actual), expected)
    assert ledger.weak_forward_tokens == 6


def test_branch_loss_uses_suffix_only(model):
    prompt, completion = [1, 5, 3], [6, 7, 8, 9]
    sample = Sample(prompt, completion, 2, [], False)
    with torch.no_grad():
        actual = sequence_logps(model, sample)
        logits = model(torch.tensor([prompt + completion]), use_cache=False).logits
        expected = selected_logps(logits[0, 4:6], torch.tensor([8, 9]))
    assert len(actual) == sample.loss_tokens == 2
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('method', ['grpo', 'random', 'entropy', 'weak'])
def test_collector_exact_cap_and_branch_masks(model, method):
    args = SimpleNamespace(method=method, seed=1, group_size=5, max_new_tokens=16,
                           node_stride=4, max_candidates=3, min_suffix=4, score_window=4, top_k=1)
    ledger = Ledger(101)
    backend = Backend(model, ledger, [], seed=3)
    collector = Collector(backend, model, args)
    saw_branch = False
    while ledger.remaining:
        samples, info = collector.collect([1, 3])
        for s in samples:
            assert s.loss_tokens == len(s.old_logps)
            if s.train_start:
                saw_branch = True
                assert s.completion[:s.train_start] == samples[0].completion[:s.train_start]
    assert ledger.rollout_tokens == 101
    assert saw_branch == (method != 'grpo')
    assert (ledger.weak_forward_tokens > 0) == (method == 'weak')


def test_actual_lora_update_and_frozen_base(model):
    model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    ledger = Ledger(64)
    backend = Backend(model, ledger, [], seed=4)
    draws = backend.sample([1, 5, 3], 2, 8)
    samples = [Sample([1, 5, 3], x.tokens, 0, x.logps, x.ended) for x in draws]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    stats = update(model, optimizer, samples, [0, 1], ledger, 0.2)
    assert stats['updated'] and stats['grad_norm'] > 0
    assert stats['ratio_error'] < 1e-5
    assert any(not torch.equal(before[n], p) for n, p in model.named_parameters() if p.requires_grad)
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters() if not p.requires_grad)
    assert ledger.train_loss_tokens == 16
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    assert not update(model, optimizer, samples, [1, 1], ledger, 0.2)['updated']
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters())


def test_saved_adapter_keeps_resolved_base_revision(model, monkeypatch, tmp_path):
    import w2s.train as train
    commit = 'a' * 40
    model.config._commit_hash = commit
    monkeypatch.setattr(train, 'tiny_model', lambda: model)
    args = SimpleNamespace(smoke=True, method='grpo', seed=42, lora_rank=2)
    wrapped, _, _, _ = train.load_models(args)
    wrapped.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / 'adapter_config.json').read_text())
    assert saved['revision'] == commit
