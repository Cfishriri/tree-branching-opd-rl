"""Detached overlap bounds on the student's legal top-K and its sparse causal edges."""
import math

import torch


@torch.no_grad()
def bounds(student_logp, plus_logp):
    # Never normalize on the shortlist. The optional sampled-action column may duplicate it.
    k = student_logp.size(1)
    if plus_logp.shape not in (student_logp.shape, (len(student_logp), k+1)):
        raise ValueError('incompatible overlap support')
    p, q = student_logp.double().exp(), plus_logp[:, :k].double().exp()
    lo = torch.minimum(p, q).sum(1).clamp_max(1.)
    tail = (1.-torch.maximum(p.sum(1), q.sum(1))).clamp_min(0.)
    return torch.stack((lo, (lo+tail).clamp_max(1.)), 1)


@torch.no_grad()
def observe(student_logp, plus_logp, layouts):
    """Keep just the anchor and the mean of its *preceding* <=32 body actions."""
    values = bounds(student_logp, plus_logp)
    result = []
    for layout, route in zip(layouts, values.split([len(x.response) for x in layouts]), strict=True):
        body = route[list(layout.body)]
        i = torch.as_tensor(layout.selected, dtype=torch.long, device=route.device)
        start = (i-32).clamp_min(0)
        prefix = torch.cat((route.new_zeros((1, 2)), body.cumsum(0)))
        window = (prefix[i]-prefix[start])/(i-start).clamp_min(1)[:, None]
        # No predecessor is not evidence for zero overlap.
        window = torch.where((i > 0)[:, None], window.clamp(0., 1.), -1.)
        result.append(torch.cat((body[i], window), 1))
    return tuple(result)


def _stats(x):
    if not x.numel():
        return dict(count=0)
    p10, p50 = torch.quantile(x, x.new_tensor([.1, .5])).tolist()
    return dict(count=x.numel(), mean=x.mean().item(), p10=p10, p50=p50,
                below_025=(x < .25).double().mean().item(), below_050=(x < .5).double().mean().item())


def _bounds_stats(pairs):
    lo, hi = pairs.unbind(1)
    return dict(O_lo=_stats(lo), O_hi=_stats(hi), width=_stats(hi-lo))


@torch.no_grad()
def summarize(scored, protocol, world, rank, reduce_sum):
    # Gather compact rows in disjoint slots. Percentiles are global, never means of rank percentiles.
    routes = [(layout, obs) for batch in scored
              for layout, obs in zip(batch.layouts, batch.overlap, strict=True)]
    width = math.ceil(protocol.response_cap/protocol.stride)
    packed = routes[0][1].new_zeros((world, len(routes), width, 5))
    for i, (layout, obs) in enumerate(routes):
        packed[rank, i, :len(obs), :4] = obs
        packed[rank, i, :len(obs), 4] = 1+len(layout.boundaries)  # zero means padding
    rows = (reduce_sum(packed) if world > 1 else packed).cpu().flatten(0, 1)
    valid = rows[:, :, 4] > 0
    points = rows[valid]
    # Prompt edges have only one stochastic endpoint. Answer columns are strictly past.
    lo = rows[:, :, 0]
    i, j = torch.tril_indices(width, width, offset=-1)
    history = torch.minimum(lo[:, i], lo[:, j])[valid[:, i]]
    prompt = torch.repeat_interleave(points[:, 0], points[:, 4].long()-1)
    return dict(anchors=_bounds_stats(points[:, :2]),
                preceding_32=_bounds_stats(points[points[:, 2] >= 0, 2:4]),
                causal_edge_lo=_stats(torch.cat((prompt, history))))
