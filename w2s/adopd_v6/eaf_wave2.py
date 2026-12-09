"""CPU-testable policy helpers for the E/A/F validation wave."""
def action_line(command):
    return f'Action: {command}'


def candidate_trie(tokenizer, legal_commands, excluded_command, eos_token_id=None):
    candidates = [command for command in legal_commands
                  if command.casefold() != excluded_command.casefold()]
    if not candidates:
        return {}, None
    trie = {}
    for command in candidates:
        ids = tokenizer.encode(action_line(command), add_special_tokens=False)
        if eos_token_id is not None:
            ids = [*ids, eos_token_id]
        node = trie
        for token in ids:
            node = node.setdefault(token, {})
        node[None] = command
    return trie, candidates


def constrained_greedy(step_logits, trie):
    """Greedy decode through a token trie; step_logits receives generated IDs."""
    generated, node = [], trie
    while node and None not in node:
        logits = step_logits(generated)
        token = max((token for token in node if token is not None), key=lambda item: logits[item])
        generated.append(token)
        node = node[token]
    if None not in node:
        raise ValueError('Constrained decoding did not reach a complete command')
    return node[None], generated


def branch_advantages(rewards):
    if len(rewards) != 4:
        raise ValueError('Arm F requires four leaf rewards')
    blind_mean = (rewards[0] + rewards[1]) / 2
    intervention_mean = (rewards[2] + rewards[3]) / 2
    return ([0.0, rewards[1] - blind_mean, 0.0, 0.0],
            [0.0, 0.0, rewards[2] - intervention_mean, rewards[3] - intervention_mean],
            intervention_mean - blind_mean)


def intervention_rl_mask(turn):
    if getattr(turn, 'is_teacher_intervention', False):
        return 0
    return 1


def assert_rl_eligible(turn):
    assert not getattr(turn, 'is_teacher_intervention', False), \
        'Teacher intervention tokens cannot enter the RL loss'


def conversion_counts(rewards):
    qualifying = rewards[0] == 0 and rewards[1] == 0
    rescued = qualifying and rewards[2] + rewards[3] >= 1
    return int(qualifying), int(rescued)


def conversion_rate(qualifying, rescued):
    return rescued / qualifying if qualifying else 0.0


def intervention_objective(logp, q, *, delta, lambda_f=1.0):
    """Return rowwise forward KL and contrast-amplified intervention weight."""
    forward_kl = (q.exp() * (q - logp)).sum(-1)
    return forward_kl, max(0.0, delta) * lambda_f


WAVE2_GPU_ALLOWLIST = frozenset((0, 2))
WAVE2_CHAIN = ('A_s0', 'F_s0', 'A_s1', 'F_s1')


def validate_gpu_plan(gpus):
    if frozenset(gpus) != WAVE2_GPU_ALLOWLIST:
        raise ValueError('Wave 2 permits GPUs 0 and 2 only')
