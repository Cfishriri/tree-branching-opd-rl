import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model

from w2s.node_scorer import NodeScorer, backward_batch, evaluate, objective, training_target
from w2s.train import tiny_model


def fixture():
    torch.set_num_threads(2)
    torch.manual_seed(314)
    model = get_peft_model(tiny_model(), LoraConfig(
        r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM', lora_dropout=0.))
    scorer = NodeScorer(model)
    records = [dict(example_id=str(i // 2),
                    features=dict(prompt_tokens=[1, 5], prefix_tokens=[3, 4, 7, 8, 9][:length],
                                  strong_features=[.3, .2, .125], remaining_limit=16),
                    labels=dict(mixed_group=i % 2, branch_generated_tokens=10 + i))
               for i, length in enumerate([1, 5, 2, 4, 3])]
    return scorer, records


def test_right_padding_uses_last_real_token_and_counts_only_real_tokens():
    scorer, records = fixture()
    scorer.eval()
    features = [r['features'] for r in records]
    serial = torch.stack([scorer(f) for f in features])
    before = scorer.forward_tokens
    batched = scorer(features)
    torch.testing.assert_close(batched, serial, atol=2e-6, rtol=2e-5)
    assert scorer.forward_tokens - before == sum(2 + len(f['prefix_tokens']) for f in features)
    assert scorer.forward_slots - before == len(features) * 7
    # A different pad embedding must not change any scored token.
    scorer.config.pad_token_id = 11
    torch.testing.assert_close(scorer(features), batched, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('microbatch', [1, 2, 4, 8])
def test_unequal_tail_gradient_matches_serial_sample_mean(microbatch):
    serial, records = fixture()
    batched = copy.deepcopy(serial)
    losses = [objective(serial(r['features']), training_target(r)) for r in records]
    expected = torch.stack(losses).mean()
    expected.backward()
    actual = backward_batch(batched, records, microbatch) / len(records)
    assert actual == pytest.approx(float(expected.detach()), rel=1e-6)
    for (name, left), (_, right) in zip(serial.named_parameters(), batched.named_parameters()):
        if left.requires_grad:
            assert left.grad is not None, name
            torch.testing.assert_close(left.grad, right.grad, atol=3e-6, rtol=3e-5, msg=name)


def test_batched_evaluation_matches_serial_and_checkpointing_backpropagates():
    scorer, records = fixture()
    lengths = {r['example_id']: 20 for r in records}
    assert evaluate(scorer, records, lengths, 4) == pytest.approx(evaluate(scorer, records, lengths, 1), rel=2e-6)
    scorer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    scorer.model.enable_input_require_grads()
    scorer.train()
    backward_batch(scorer, records, 4)
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for name, p in scorer.named_parameters() if 'lora_' in name)
