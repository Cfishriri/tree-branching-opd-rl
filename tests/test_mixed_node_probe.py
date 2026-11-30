import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model

from w2s.backend import Backend
from w2s.core import Ledger
from w2s.mixed_node_probe import audit_group, checked_update, has_mixed_rewards
from w2s.rollout import Sample
from w2s.train import tiny_model


def fixture():
    torch.manual_seed(7)
    torch.set_num_threads(2)
    model = get_peft_model(tiny_model(), LoraConfig(r=2, lora_alpha=4, lora_dropout=0.,
                          target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    ledger = Ledger(100)
    backend = Backend(model, ledger, [], 4)
    prompt, prefix = [1, 5], [3, 4]
    draws = backend.sample(prompt + prefix, 4, 8)
    samples = [Sample(prompt, prefix + d.tokens, len(prefix), d.logps, d.ended) for d in draws]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
    return model, ledger, samples, optimizer


def test_actual_tiny_sampling_audit_and_mixed_update():
    model, ledger, samples, optimizer = fixture()
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    audit = audit_group(model, samples, [1., 0., 1., 1.])
    assert audit['max_abs_logp_error'] < 1e-5
    assert audit['audited_forward_tokens'] == 48
    assert ledger.train_forward_tokens == 0
    result = checked_update(model, optimizer, samples, [1., 0., 1., 1.], ledger)
    assert result['updated'] and result['changed_tensors'] > 0
    assert result['grad_norm'] > 0 and result['maximum_parameter_change'] > 0
    assert ledger.train_forward_tokens == 48 and ledger.train_loss_tokens == 32
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)


@pytest.mark.parametrize('rewards', [[1.] * 4, [0.] * 4, [0., 1., 1.]])
def test_uniform_or_incomplete_groups_cannot_pass_diagnostic(rewards):
    model, ledger, samples, optimizer = fixture()
    before = copy.deepcopy(model.state_dict())
    assert not has_mixed_rewards(rewards)
    with pytest.raises(ValueError, match='genuinely mixed'):
        checked_update(model, optimizer, samples, rewards, ledger)
    assert all(torch.equal(p, before[n]) for n, p in model.state_dict().items())
