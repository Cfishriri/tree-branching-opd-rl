"""Fast CPU-only checks for the rented ScienceWorld runner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import scienceworld_rented_a800_2arm as runner


class Tokenizer:
    all_special_ids = [99]
    pieces = {0: 'Thought: ', 1: 'Use the beaker.', 2: '\nAction:', 3: ' open', 4: ' door',
              5: '.\n', 6: 'Observation: ', 7: 'Kitchen', 99: '', 8: ': open', 9: '\nAction'}

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(self.pieces[i] for i in ids)


def test_action_payload():
    tokenizer = Tokenizer()
    raw = [0, 1, 2, 3, 4, 5, 6, 7, 99]
    text, masks, _ = runner.response_masks(tokenizer, raw, [99], runner.action_span)
    crossed, other, _ = runner.response_masks(tokenizer, [0, 1, 9, 8, 4, 99], [99], runner.action_span)
    assert (masks['Action'], masks['Thought'], other['Action'],
            runner.audit_action_rows(tokenizer, raw, [99], text, masks),
            crossed.endswith(' door')) == ([3, 4], [1], [4], 0, True)


def test_gradient_weight():
    scale = runner.grad_weight(6.0, 2.0, 1.0)
    assert (scale * 2.0 / 6.0, runner.grad_weight(0.0, 2.0, scale),
            runner.grad_weight(0.0, 2.0, 1.0)) == (1.0, 3.0, 1.0)


def test_generation_ledger():
    leaves = [[3, 2], [3, 5], [3, 7], [3, 4]]
    unique = list(runner.unique_turns(leaves, 1))
    budget = runner.Budget(total=24)
    budget.debit(sum(tokens for tokens, _ in unique))
    budget.debit(3)
    assert (unique, budget.used, budget.remaining) == ([(3, None), (2, 0), (5, 1), (7, 2), (4, 3)], 24, 0)


def test_update_gate():
    ok = dict(changed=True, opd_grad_norm=.1, parseable=3, turns=3, forbidden_rows=0, grad_ratio=1.)
    assert (runner.gate_failure([ok] * 8, 40_000), runner.gate_failure([ok] * 7, 40_000),
            runner.gate_failure([ok] * 8, 40_001), runner.gate_failure([dict(ok, forbidden_rows=1)], 2),
            runner.gate_failure([dict(ok, grad_ratio=None)], 2)) == (
                None, 'eight_updates_missing_at_40k', 'eight_updates_missing_at_40k', 'invalid_update', None)


def test_arms():
    assert runner.ARMS == ('sw_disagreement_opd_grpo', 'sw_root_grpo')


def test_legal_command_options():
    import re

    commands = {'look around', 'move red cup to desk', 'move red cup to shelf',
                'move blue cup to desk', 'move blue cup to shelf', 'move green cup to shelf'}
    expanded = set(runner.legal_text(commands).splitlines())
    while row := next((s for s in expanded if '[' in s), None):
        expanded.remove(row)
        options = re.search(r'\[([^\]]+)\]', row)
        expanded.update(row[:options.start()] + a + row[options.end():] for a in options[1].split(' | '))
    assert expanded == commands


def test_inference_disables_autograd():
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch

    class CpuPolicy(runner.Policy):
        def __init__(self, value):
            self.lora = torch.nn.Parameter(torch.tensor(value))
            self.base = SimpleNamespace(device=self.lora.device, model=self.forward)
            self.tokenizer = SimpleNamespace(pad_token_id=0)
            self.eos = {2}
            self.has_grad = []

        def forward(self, input_ids, past_key_values, **kwargs):
            hidden = self.lora * input_ids.float().unsqueeze(-1)
            key = hidden if past_key_values is None else torch.cat((past_key_values, hidden), dim=1)
            self.has_grad.extend((hidden.requires_grad, key.requires_grad))
            return SimpleNamespace(last_hidden_state=hidden, past_key_values=key)

        def hidden(self, prompt, raw, rows):
            return self.forward(torch.tensor([[prompt[0]]]), None).last_hidden_state[0]

        def project(self, hidden):
            logits = torch.cat((-2 * hidden, torch.zeros_like(hidden), torch.ones_like(hidden)), dim=-1)
            self.has_grad.append(logits.requires_grad)
            return logits

    student, teacher = CpuPolicy(-1.0), CpuPolicy(1.0)
    with torch.enable_grad(), patch.object(runner, 'torch', torch, create=True):
        decoded = list(student.decode([[1]], [None], None, greedy=True))
        metrics = runner.score_turn(student, teacher, SimpleNamespace(action=[0], blind=[1], privileged=[2], raw=[2]))
        assert (decoded[0][0] == [0, 2] and metrics['D_t'] > 0 and student.has_grad and teacher.has_grad and
                not any(student.has_grad + teacher.has_grad) and torch.is_grad_enabled())


if __name__ == '__main__':
    if '--autograd' in sys.argv:
        test_inference_disables_autograd()
        print('CPU inference autograd regression passed')
    else:
        for test in (test_action_payload, test_gradient_weight, test_generation_ledger, test_update_gate,
                     test_arms, test_legal_command_options):
            test()
        print('6 focused CPU checks passed')
