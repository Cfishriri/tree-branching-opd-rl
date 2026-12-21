"""Frozen base-model layer calibration and teacher-major sampling. Indices start at 0."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn.functional import normalize

from .spec import Protocol


class StreamingCKA:
    """One aligned trajectory per add; persistent state is only layer-pair sized."""
    def __init__(self, teachers, students):
        self.total = torch.zeros(teachers, students, dtype=torch.float64)
        self.count = torch.zeros_like(self.total, dtype=torch.long)
        self.trajectories = 0

    @property
    def degenerate(self):
        return self.trajectories-self.count

    @torch.no_grad()
    def add(self, teacher, student, *, block=128):
        """[layers, aligned text positions, hidden]; HUU' H = (HU)(HU)'."""
        n = teacher.size(1)
        if (teacher.ndim != 3 or student.ndim != 3 or student.size(1) != n or block < 1
                or (len(teacher), len(student)) != self.count.shape):
            raise ValueError('unaligned trajectory')
        self.trajectories += 1
        if n < 2:
            return

        def center(x):
            u = normalize(x if x.dtype == torch.float64 else x.float(), dim=-1)
            # Subtract a common origin first so identical rows center to exact zero.
            u = u-u[:, :1]
            return u-u.mean(1, keepdim=True)

        w, s = center(teacher), center(student)
        cross = torch.zeros_like(self.total, device=w.device)
        ww, ss = cross[:, 0].clone(), cross[0].clone()
        for start in range(0, n, block):
            a, b = [(x[:, start:start+block] @ x.mT).flatten(1).double() for x in (w, s)]
            cross += a @ b.T
            ww += a.square().sum(1)
            ss += b.square().sum(1)
        denom = ww.sqrt()[:, None]*ss.sqrt()
        if not torch.isfinite(denom).all() or not torch.isfinite(cross).all():
            raise ValueError('nonfinite CKA')
        valid = denom > 0
        self.total += torch.where(valid, cross/denom, 0).cpu()
        self.count += valid.cpu()

    def mean(self):
        if not self.count.all():
            raise ValueError('no valid CKA for one or more layer pairs')
        return self.total/self.count


def layer_cost(cka, *, gamma=Protocol.gamma, beta=Protocol.depth_bias):
    n, m = cka.shape
    w = torch.arange(1, n+1, dtype=torch.float64, device=cka.device)/n
    s = torch.arange(1, m+1, dtype=torch.float64, device=cka.device)/m
    return gamma*(1-cka.double()) + beta*(w[:, None]-s).square()


@dataclass(frozen=True)
class Plan:
    probability: torch.Tensor
    cost: torch.Tensor
    residual: float
    mass: float
    counts: torch.Tensor | None


def sinkhorn(cost, *, epsilon=Protocol.epsilon, counts=None, tol=1e-10, max_iter=10000):
    """Uniform marginals; log(ab') adds only separable potentials."""
    c = cost.detach().cpu().double()
    n, m = c.shape
    if not c.numel() or not torch.isfinite(c).all() or not epsilon > 0:
        raise ValueError('invalid cost or regularization')
    if counts is not None and (counts.shape != c.shape or (counts <= 0).any()):
        raise ValueError('missing effective counts')
    kernel = -c/epsilon
    v = c.new_zeros(m)
    for _ in range(max_iter):
        u = -math.log(n)-torch.logsumexp(kernel+v, dim=1)
        v = -math.log(m)-torch.logsumexp(kernel+u[:, None], dim=0)
        p = (kernel+u[:, None]+v).exp()
        residual = max((p.sum(1)-1/n).abs().max().item(), (p.sum(0)-1/m).abs().max().item())
        mass = p.sum().item()
        if residual <= tol and abs(mass-1) <= tol:
            return Plan(p, c, residual, mass, counts)
    raise ValueError('unconverged OT marginals')


def fixed_pairs(n, m):
    if min(n, m) < 1:
        raise ValueError('missing layers')
    return tuple((math.ceil(n*f)-1, math.ceil(m*f)-1) for f in (0.5, 0.75, 1))


def layer_plan(stats, *, gamma=Protocol.gamma, beta=Protocol.depth_bias, epsilon=Protocol.epsilon):
    if gamma == epsilon == 0:
        p = torch.zeros_like(stats.total)
        for i, j in fixed_pairs(*p.shape):
            p[i, j] += 1/3
        return Plan(p, layer_cost(p, gamma=0, beta=beta), 0., p.sum().item(), stats.count.clone())
    return sinkhorn(layer_cost(stats.mean(), gamma=gamma, beta=beta), epsilon=epsilon,
                    counts=stats.count.clone())


def _cdf(plan):
    p = plan.detach().cpu().double()
    if (p.ndim != 2 or not torch.isfinite(p).all() or (p < 0).any()
            or abs(p.sum().item()-1) > 1e-7):
        raise ValueError('invalid sampling plan')
    cdf = p.flatten().cumsum(0)
    return cdf/cdf[-1]


def stratum_overlap(plan, k=Protocol.layer_samples):
    end = _cdf(plan)
    start = torch.cat((end.new_zeros(1), end[:-1]))
    edges = torch.arange(k+1, dtype=end.dtype)[:, None]/k
    lengths = (torch.minimum(end, edges[1:])-torch.maximum(start, edges[:-1])).clamp_min(0)
    return lengths.reshape(k, *plan.shape)


def sample_layers(plan, generator, k=Protocol.layer_samples):
    """One independent draw per stratum; never deduplicate repeated layer pairs."""
    u = (torch.arange(k)+torch.rand(k, generator=generator, dtype=torch.float64))/k
    indices = torch.searchsorted(_cdf(plan), u, right=True).clamp_max(plan.numel() - 1)
    return tuple(divmod(i, plan.size(1)) for i in indices.tolist())


def exact_plan(cost):
    """Unregularized transportation LP using the same uniform marginals as Sinkhorn."""
    from scipy.optimize import linprog
    from scipy.sparse import eye, kron, vstack

    cost = cost.detach().cpu().double()
    n, m = cost.shape
    constraints = vstack((kron(eye(n), np.ones((1, m))), kron(np.ones((1, n)), eye(m))))
    result = linprog(cost.flatten().numpy(), A_eq=constraints,
                     b_eq=np.r_[np.full(n, 1/n), np.full(m, 1/m)], method='highs',
                     options={'dual_feasibility_tolerance': 1e-10})
    if not result.success:
        raise ValueError(result.message)
    return torch.from_numpy(result.x.reshape(n, m))


def diagnose_ot(cka, *, gamma=Protocol.gamma, beta=Protocol.depth_bias, epsilon=Protocol.epsilon):
    """Exact unregularized transportation LP and same-epsilon no-depth ablation."""
    cost = layer_cost(cka.detach().cpu(), gamma=gamma, beta=beta)
    p = sinkhorn(cost, epsilon=epsilon).probability
    pure = sinkhorn(layer_cost(cka.cpu(), gamma=gamma, beta=0), epsilon=epsilon).probability
    exact = exact_plan(cost)
    l1 = (p-pure).abs().sum().item()
    return dict(plan=p, exact=exact, pure=pure, cost_gap=((p-exact)*cost).sum().item(),
                bound=epsilon*math.log(min(cost.shape)), tv=l1/2, l1=l1)
