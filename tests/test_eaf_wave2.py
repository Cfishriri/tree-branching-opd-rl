from types import SimpleNamespace

import torch

from w2s.adopd_v6 import eaf_wave2


class ToyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


def test_constrained_actions_are_legal_and_deviate():
    tokenizer = ToyTokenizer()
    trie, candidates = eaf_wave2.candidate_trie(tokenizer, ['look', 'open door'], 'LOOK', 0)
    assert candidates == ['open door']
    command, ids = eaf_wave2.constrained_greedy(lambda _: [0] * 128, trie)
    assert command in candidates and command.casefold() != 'look'
    assert ids[-1] == 0
    trie, candidates = eaf_wave2.candidate_trie(tokenizer, ['look'], 'look', 0)
    assert trie == {} and candidates is None


def test_intervention_rl_mask_and_assertion():
    turn = SimpleNamespace(is_teacher_intervention=True)
    assert eaf_wave2.intervention_rl_mask(turn) == 0
    try:
        eaf_wave2.assert_rl_eligible(turn)
    except AssertionError:
        pass
    else:
        raise AssertionError('teacher intervention entered RL loss')


def test_branch_baselines_forward_kl_and_conversion():
    blind, intervention, delta = eaf_wave2.branch_advantages([0, 0, 1, 1])
    assert blind == [0, 0, 0, 0]
    assert intervention == [0, 0, 0, 0]
    assert delta == 1
    blind, intervention, delta = eaf_wave2.branch_advantages([0, 1, 0, 1])
    assert blind[1] == .5 and intervention[3] == .5 and delta == 0
    q = torch.log_softmax(torch.tensor([[0.0, 1.0]]), -1)
    logp = torch.log_softmax(torch.tensor([[1.0, 0.0]]), -1)
    loss, weight = eaf_wave2.intervention_objective(logp, q, delta=1.5)
    assert loss.shape == (1,) and weight == 1.5
    assert eaf_wave2.conversion_counts([0, 0, 1, 0]) == (1, 1)
    assert eaf_wave2.conversion_rate(2, 1) == .5


def test_wave2_gpu_allowlist_and_chain():
    eaf_wave2.validate_gpu_plan({0, 2})
    assert eaf_wave2.WAVE2_CHAIN == ('A_s0', 'F_s0', 'A_s1', 'F_s1')
    try:
        eaf_wave2.validate_gpu_plan({0, 1, 2})
    except ValueError:
        pass
    else:
        raise AssertionError('GPU 1 was allowed')
