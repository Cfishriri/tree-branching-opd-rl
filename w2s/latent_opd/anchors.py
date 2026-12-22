"""Prediction-time scores and post-token relation coordinates (zero based)."""
from dataclasses import dataclass
import math

import torch

from .spec import Protocol
from .tokens import common_boundaries


def _entropy(p):
    return -torch.special.xlogy(p, p).sum(-1)


def jsd(p, q):
    return (_entropy((p+q)/2) - (_entropy(p)+_entropy(q))/2).clamp_min(0)


@dataclass(frozen=True)
class Truncation:
    score: torch.Tensor
    tail: torch.Tensor
    tight: torch.Tensor
    bound: torch.Tensor


@torch.no_grad()
def truncated_jsd(indices, plus, base):
    """Inputs are aligned [T,K] legal ranks and *unconditional* probabilities."""
    if (indices.ndim != 2 or indices.dtype != torch.long or not indices.size(1)
            or indices.shape != plus.shape or plus.shape != base.shape
            or (indices < 0).any() or (indices.sort().values.diff() == 0).any()):
        raise ValueError('invalid top-k support')

    def merge(x):
        x = x.double()
        tail = 1-x.sum(-1, keepdim=True)
        if not torch.isfinite(x).all() or (x < 0).any() or (tail < -1e-4).any():
            raise ValueError('invalid raw probabilities')
        # Repair only a roundoff overshoot, never rescale a partial support.
        merged = torch.cat((x, tail.clamp_min(0)), -1)
        total = merged.sum(-1, keepdim=True)
        if ((total-1).abs() > 1e-4).any():
            raise ValueError('probability mass mismatch')
        return (merged / total).float()

    p, q = merge(plus), merge(base)
    tails = torch.stack((p[:, -1], q[:, -1]), -1)
    mass = tails.sum(-1)
    ratio = tails / torch.where(mass > 0, mass, 1)[:, None]
    return Truncation(jsd(p, q), mass/2, mass/2*_entropy(ratio), mass/2*math.log(2))


def select_positions(scores, *, mode='jsd', stride=Protocol.stride):
    """Return sorted indices into body-only scores."""
    if scores.ndim != 1 or stride < 1 or not torch.isfinite(scores).all():
        raise ValueError('invalid body scores or stride')
    n = len(scores)
    if mode == 'fixed':
        return tuple(min(i+stride, n)-1 for i in range(0, n, stride))
    if mode != 'jsd':
        raise ValueError('unknown selection mode')
    order = scores.argsort(descending=True, stable=True)
    return tuple(sorted(order[:math.ceil(n/stride)].tolist()))


@dataclass(frozen=True)
class Anchors:
    question: str
    response: tuple
    boundaries: tuple
    body: tuple  # response offsets, excluding controls, EOS and padding
    selected: tuple  # indices into body
    student: torch.Tensor  # gather into post-token block outputs: prompt then answer
    teacher: torch.Tensor
    teacher_start: int
    prompt_mask: torch.Tensor
    answer_mask: torch.Tensor

    @property
    def mask(self):
        return self.prompt_mask | self.answer_mask


def build_anchors(space, student, teacher, ids, scores, *, valid_length=None,
                  mode='jsd', protocol=Protocol()):
    """scores[t] comes from student position len(student.ids)+t-1, not +t."""
    body = space.text_positions(ids, valid_length=valid_length)
    response = tuple(ids[:valid_length])
    if scores.shape != (len(response),):
        raise ValueError('expected one prediction per valid response action')
    selected = select_positions(scores[list(body)], mode=mode, stride=protocol.stride)
    shared = common_boundaries(student, teacher, protocol.prompt_anchors)
    p, m = len(shared), len(selected)

    def gather(prompt, column):
        positions = [item[column] for item in shared] + [len(prompt.ids)+body[i] for i in selected]
        return torch.tensor(positions, device=scores.device, dtype=torch.long)

    col = torch.arange(p+m, device=scores.device)[None, :]
    row = torch.arange(m, device=scores.device)[:, None]+p
    return Anchors(student.question, response, tuple(item[0] for item in shared), body, selected,
                   gather(student, 1), gather(teacher, 2), len(teacher.ids),
                   (col < p).expand(m, -1), (col >= p) & (col < row))
