from fractions import Fraction

import pytest
import torch

from w2s.core import Ledger, candidate_nodes, exact_reward, extract_answer, grpo_loss, relative_advantages, teachability


def test_budget_charges_eos_truncation_and_evaluation_separately():
    ledger = Ledger(7)
    ledger.charge(6)
    ledger.charge(11, evaluation=True)
    with pytest.raises(ValueError):
        ledger.charge(2)
    ledger.charge(1)
    assert ledger.remaining == 0
    assert ledger.total_generated_tokens == 18


@pytest.mark.parametrize('text,expected', [
    ('some 2 then #### 1,250', Fraction(1250)),
    ('#### -1/2', Fraction(-1, 2)),
    (r'work \boxed{0.5}', Fraction(1, 2)),
    ('#### 42.\n', Fraction(42)),
    ('intermediate 42', None),
    ('#### 1/0', None),
    ('#### 42 or 43', None),
])
def test_answer_parser(text, expected):
    assert extract_answer(text) == expected


def test_reward_requires_both_valid_and_exact():
    assert exact_reward('missing', 'missing') == 0
    assert exact_reward('#### .5', '#### 1/2') == 1
    assert exact_reward('#### 1.000001', '#### 1') == 0


def test_score_causal_and_clipped():
    score = teachability([-1, -1, -100], [-3, -2, -1], [2], window=2)
    assert score == [1.5]
    assert teachability([-1, -1, 100], [-3, -2, -999], [2], 2) == score
    assert teachability([-1], [-100], [1]) == [10]


def test_nodes_reserve_suffix_and_limit_count():
    assert candidate_nodes(20, 4, 8, 4) == [4, 8, 12, 16]
    assert candidate_nodes(7, 4, 8, 4) == []
    assert candidate_nodes(100, 4, 3, 4) == [4, 48, 96]


def test_advantages_zero_variance_and_clipping_gradients():
    assert torch.equal(relative_advantages([1, 1]), torch.zeros(2))
    advantages = relative_advantages([0, 1])
    assert advantages[0] < 0 < advantages[1]
    new = torch.tensor([0.5], requires_grad=True)
    loss = grpo_loss(new, torch.tensor([0.0]), torch.tensor(1.0))
    loss.backward()
    assert new.grad.item() == 0  # Positive advantage above clip ceiling.


