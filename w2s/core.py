"""Budget, scoring and reward definitions shared by all experiment arms."""
from dataclasses import dataclass

import torch
from .answers import parse_answer, verify_rational


@dataclass
class Ledger:
    limit: int
    rollout_tokens: int = 0
    eval_tokens: int = 0
    strong_forward_tokens: int = 0
    weak_forward_tokens: int = 0
    train_forward_tokens: int = 0
    train_loss_tokens: int = 0

    @property
    def remaining(self):
        return self.limit - self.rollout_tokens

    @property
    def total_generated_tokens(self):
        return self.rollout_tokens + self.eval_tokens

    def charge(self, count, evaluation=False):
        if count < 0 or (not evaluation and count > self.remaining):
            raise ValueError('Token budget exceeded')
        if evaluation:
            self.eval_tokens += count
        else:
            self.rollout_tokens += count


def candidate_nodes(length, stride, max_candidates, min_suffix):
    nodes = list(range(stride, length - min_suffix + 1, stride))
    if len(nodes) > max_candidates:
        indices = torch.linspace(0, len(nodes) - 1, max_candidates).long().tolist()
        nodes = [nodes[i] for i in indices]
    return nodes


def teachability(strong_logp, weak_logp, nodes, window=32):
    """Causal positive action log-likelihood gap; NOT exact KL or a value model."""
    gap = (torch.as_tensor(strong_logp, dtype=torch.float32) - torch.as_tensor(weak_logp, dtype=torch.float32)).clamp(0, 10)
    return [float(gap[max(0, n - window):n].mean()) for n in nodes]


def relative_advantages(rewards):
    r = torch.tensor(rewards, dtype=torch.float32)
    return (r - r.mean()) / (r.std(unbiased=False) + 1e-4)


def grpo_loss(new_logp, old_logp, advantage, clip=0.2):
    ratio = (new_logp - old_logp).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()


def probability_audit(deltas, advantages, clip):
    deltas, advantages = deltas.detach().float(), advantages.detach().float()
    ratios = deltas.exp()
    outside = (ratios > 1 + clip) | (ratios < 1 - clip)
    active = ((advantages > 0) & (ratios > 1 + clip)) | ((advantages < 0) & (ratios < 1 - clip))
    return dict(ratio_tokens=deltas.numel(), ratio_outside_fraction=float(outside.float().mean()),
                active_clip_fraction=float(active.float().mean()), abs_logp_p99=float(deltas.abs().quantile(.99)),
                ratio_min=float(ratios.min()), ratio_max=float(ratios.max()))


def selected_logps(logits, targets, chunk=64):
    # Bound FP32 normalization memory without another [sequence, vocab] FP32 tensor.
    return torch.cat([
        torch.log_softmax(x.float(), dim=-1).gather(-1, y[:, None]).squeeze(-1)
        for x, y in zip(logits.split(chunk), targets.split(chunk))
    ])


def extract_answer(text):
    try:
        return parse_answer(text)
    except ValueError:
        return None


def exact_reward(prediction, answer):
    p, a = extract_answer(prediction), extract_answer(answer)
    return float(p is not None and a is not None and p == a)
