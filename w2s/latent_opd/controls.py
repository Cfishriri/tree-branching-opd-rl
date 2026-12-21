"""Paired random keys and detached Stage 1b targets for one logical microbatch."""
from dataclasses import dataclass

import torch
from torch.nn.functional import normalize

from .spec import fingerprint


def stream_seed(pair_seed, stage, step, qid, rep, stream):
    key = fingerprint('latent-opd-v1', [pair_seed, stage, step, qid, rep, stream])
    return int(key[:16], 16)


def generator(pair_seed, stage, step, qid, rep, stream):
    return torch.Generator().manual_seed(stream_seed(pair_seed, stage, step, qid, rep, stream))


def relations(layers, gather, prompts):
    """[sampled pairs, sequence, width] -> [pairs, answer rows, all anchors]."""
    if layers.ndim != 3 or not len(layers):
        raise ValueError('expected sampled layer outputs')
    x = layers.index_select(1, gather)
    u = normalize(x if x.dtype == torch.float64 else x.float(), dim=-1)
    return u[:, prompts:] @ u.mT


@dataclass(frozen=True)
class Target:
    values: torch.Tensor
    mode: str
    mapped_fraction: float
    zero_rows: int  # layer-rows with valid history but no raw target energy
    repeats: int = 0


def _scaled(raw, true, mask, mapped, mode, repeats=0):
    # Match each sampled layer separately across the entire recipient causal domain.
    raw = raw.masked_fill(~mapped, 0)
    norm = raw.norm(dim=(-1, -2), keepdim=True)
    desired = true.masked_fill(~mask, 0).norm(dim=(-1, -2), keepdim=True)
    scaled = raw*(desired/torch.where(norm > 0, norm, 1))
    zeros = ((raw == 0).all(-1) & mask.any(-1)).sum().item()
    return Target(scaled, mode, mapped.sum().item()/max(1, mask.sum().item()), zeros, repeats)


@torch.no_grad()
def make_target(layout, plus, base, *, mode='delta', rng=None):
    """Teacher layers in the order of the sampled pairs, including repeats."""
    if plus.shape != base.shape:
        raise ValueError('incompatible teacher layers')
    mask = layout.mask
    p = len(layout.boundaries)
    final = relations(plus, layout.teacher, p)
    true = final-relations(base, layout.teacher, p)
    if mode == 'noise':
        if rng is None:
            raise ValueError('noise requires a paired generator')
        noise = torch.randn(len(true), int(mask.sum()), generator=rng, dtype=true.dtype)
        raw = torch.zeros_like(true)
        raw[:, mask] = noise.to(true.device)
        return _scaled(raw, true, mask, mask, mode)
    if mode not in ('delta', 'zero', 'absolute'):
        raise ValueError('unknown relation target')
    values = {'delta': true, 'zero': torch.zeros_like(true), 'absolute': final}[mode]
    values = values.masked_fill(~mask, 0)
    zeros = ((values == 0).all(-1) & mask.any(-1)).sum().item()
    return Target(values, mode, float(mask.any()), zeros)


@torch.no_grad()
def mismatch(layouts, plus, base):
    """Map recipient body quantiles to the next route's *full* body, not its JSD picks.

    Shared sampled layers must be in the same order on all four routes. Collisions
    are zero-filled, never read as diagonal or future pairs. Keep the local mask.
    """
    if len(layouts) != 4 or len(plus) != 4 or len(base) != 4 or len({a.question for a in layouts}) != 1:
        raise ValueError('mismatch needs four routes of one question')
    repeats = 4-len({a.response for a in layouts})
    result = []
    for r, dest in enumerate(layouts):
        j = (r+1) % 4
        src = layouts[j]
        if dest.boundaries != src.boundaries:
            raise ValueError('unaligned question anchors')
        true = make_target(dest, plus[r], base[r]).values
        mask = dest.mask
        raw = torch.zeros_like(true)
        mapped = torch.zeros_like(mask)
        if src.body and dest.selected:
            p = len(dest.boundaries)
            # Equal-width bins, evaluated at the centers of destination tokens.
            ranks = [(2*i+1)*len(src.body)//(2*len(dest.body)) for i in dest.selected]
            pos = src.teacher.new_tensor([src.teacher_start+src.body[i] for i in ranks])
            idx = torch.cat((src.teacher[:p], pos))
            mapped = mask & (idx[None, :] < pos[:, None])
            raw = relations(plus[j], idx, p)-relations(base[j], idx, p)
            if raw.shape != true.shape:
                raise ValueError('incompatible paired layers')
        result.append(_scaled(raw, true, mask, mapped, 'mismatch', repeats))
    return tuple(result)
