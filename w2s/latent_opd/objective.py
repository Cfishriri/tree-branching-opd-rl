"""CPU reference kernels for dense output and sparse causal relation objectives."""
from dataclasses import dataclass
import math

import torch

from .anchors import jsd, select_positions, truncated_jsd
from .controls import relations
from .spec import Protocol
from .transport import stratum_overlap


def response_rows(space, prompt, ids, *, valid_length=None):
    """Dense predictor positions and sampled legal ranks; never drop real EOS-as-PAD."""
    space.text_positions(ids, valid_length=valid_length)  # checks the entire rollout contract
    ranks = torch.tensor([space.rank[i] for i in ids[:valid_length]], dtype=torch.long)
    return torch.arange(len(ranks))+len(prompt.ids)-1, ranks


def _project(hidden, weight, actions, ranks, k, chunk, *, entropy):
    h = hidden if hidden.dtype == torch.float64 else hidden.float()
    z = h.new_full((len(h), 1), -math.inf, dtype=torch.float64)
    expected = torch.zeros_like(z) if entropy else None
    best = h.new_empty((len(h), 0))
    ids = actions.new_empty(best.shape)
    if ranks is not None:
        best = h.new_zeros(ranks.shape)
        ids = ranks
    for start in range(0, len(actions), chunk):
        rows = actions[start:start+chunk]
        logits = h @ weight.index_select(0, rows).to(h.dtype).T
        if entropy:
            # Same legal tile, single GEMM. Reuse one FP64 scratch tile first for
            # exp(logit-m), then for the unnormalized first moment E.
            m = logits.amax(1, keepdim=True).double()
            mass = logits.to(torch.float64, copy=True).sub_(m).exp_()
            total = mass.sum(1, keepdim=True)
            local_z = m+total.log()
            local_mean = mass.mul_(logits).sum(1, keepdim=True)/total
            del mass
            merged = torch.logaddexp(z, local_z)
            expected = expected*(z-merged).exp()+local_mean*(local_z-merged).exp()
            z = merged
        else:
            z = torch.logaddexp(z, logits.double().logsumexp(1, keepdim=True))
        if ranks is None:
            values, local = logits.topk(min(k, len(rows)), dim=1)
            candidates = torch.cat((best, values), 1)
            indices = torch.cat((ids, local+start), 1)
            best, order = candidates.topk(min(k, candidates.size(1)), dim=1)
            ids = indices.gather(1, order)
        else:
            local = ranks-start
            hit = (local >= 0) & (local < len(rows))
            best = torch.where(hit, logits.gather(1, local.clamp(0, len(rows)-1)), best)
    return best, ids, z, expected


class _ChunkedLogP(torch.autograd.Function):
    """Keep only selected logits and log Z. Recompute each vocabulary tile once in backward."""
    @staticmethod
    def forward(ctx, hidden, weight, actions, ranks, k, chunk):
        best, ids, z, _ = _project(hidden, weight, actions, ranks, k, chunk, entropy=False)
        z_out = z.to(best.dtype)
        ctx.save_for_backward(hidden, weight, actions, ids, z_out)
        ctx.chunk = chunk
        ctx.mark_non_differentiable(ids)
        return (best.double()-z).to(best.dtype), ids

    @staticmethod
    def backward(ctx, grad, _):
        hidden, weight, actions, ids, z = ctx.saved_tensors
        h = hidden.to(z.dtype)
        dh = torch.zeros_like(h)
        dw = torch.zeros_like(weight)
        total = grad.sum(1, keepdim=True)
        for start in range(0, len(actions), ctx.chunk):
            rows = actions[start:start+ctx.chunk]
            w = weight.index_select(0, rows).to(h.dtype)
            dl = -(h @ w.T-z).exp()*total
            local = ids-start
            hit = (local >= 0) & (local < len(rows))
            dl.scatter_add_(1, local.clamp(0, len(rows)-1), grad*hit)
            dh += dl @ w
            dw.index_copy_(0, rows, (dl.T @ h).to(weight.dtype))
        return dh.to(hidden.dtype), dw, None, None, None, None


def _legal_rows(hidden, weight, actions, ranks, k, chunk):
    rows = torch.as_tensor(actions, device=hidden.device)
    if (hidden.ndim != 2 or weight.ndim != 2 or weight.size(1) != hidden.size(1)
            or rows.dtype != torch.long or rows.ndim != 1 or not len(rows) or chunk < 1
            or rows.unique().numel() != len(rows)
            or (rows < 0).any() or (rows >= len(weight)).any()):
        raise ValueError('invalid legal head rows or dimensions')
    if ranks is None:
        if not 1 <= k <= len(rows):
            raise ValueError('invalid top-k')
    elif (ranks.ndim != 2 or ranks.dtype != torch.long or len(ranks) != len(hidden)
          or (ranks < 0).any() or (ranks >= len(rows)).any()):
        raise ValueError('forbidden action rank')
    return rows


@torch.no_grad()
def chunked_log_probs_with_entropy(hidden, weight, actions, *, ranks=None, k=Protocol.top_k, chunk=4096):
    """Selected logp, legal ranks, and exact Shannon entropy of the full legal distribution."""
    rows = _legal_rows(hidden, weight, actions, ranks, k, chunk)
    best, ids, z, expected = _project(hidden, weight, rows, ranks, k, chunk, entropy=True)
    return (best.double()-z).to(best.dtype), ids, (z-expected).squeeze(1)


def chunked_log_probs(hidden, weight, actions, *, ranks=None, k=Protocol.top_k, chunk=4096):
    """[valid actions,H], [native vocab,H], local head rows in ActionSpace.actions order.

    Return (logp, common ranks). Supply ranks [T,K] for teacher/reference or replay;
    otherwise merge exact student top-k across blocks. Never pass native IDs as ranks.
    """
    rows = _legal_rows(hidden, weight, actions, ranks, k, chunk)
    return _ChunkedLogP.apply(hidden, weight, rows, ranks, k, chunk)


@dataclass(frozen=True)
class DirectTargets:
    ranks: torch.Tensor
    coefficients: torch.Tensor
    sampled: torch.Tensor
    reference: torch.Tensor


@torch.no_grad()
def freeze_direct(ranks, student_logp, plus_logp, base_logp, sampled, reference):
    """Aligned top-k log probabilities and one sampled rank/reference logp per action."""
    if (ranks.ndim != 2 or not ranks.size(1) or ranks.dtype != torch.long or sampled.dtype != torch.long
            or not ranks.shape == student_logp.shape == plus_logp.shape == base_logp.shape
            or not sampled.shape == reference.shape == (len(ranks),)
            or (ranks.sort().values.diff() == 0).any()):
        raise ValueError('incompatible dense scoring pass')
    c = student_logp.softmax(1)*(plus_logp-base_logp)
    return DirectTargets(ranks, c, sampled, reference.detach())


@dataclass
class KLController:
    alpha: float = 2.5

    def before_step(self, coefficients, *, reduce_sum=None, broadcast=None):
        """Call once before replay. Collectives take and return [sum,count] and scalar, resp."""
        local = torch.stack([torch.stack((c.detach().sum(dtype=torch.float64),
                                          c.new_tensor(c.numel(), dtype=torch.float64)))
                             for c in coefficients]).sum(0)
        total, count = local if reduce_sum is None else reduce_sum(local)
        if count <= 0 or not torch.isfinite(total):
            raise ValueError('invalid global coefficient statistics')
        mean = total/count
        alpha = (self.alpha*(1+0.01*mean.sign())).clamp(0.5, 2.5)
        self.alpha = (alpha if broadcast is None else broadcast(alpha)).item()
        return self.alpha


def low_var_kl(logp, reference):
    d = (reference.detach()-logp).clamp(-20, 20)
    return (torch.expm1(d)-d).clamp(-10, 10)


def direct_loss(hidden, weight, actions, target, *, alpha, global_tokens, world_size=1, chunk=4096):
    """Sum a physical microbatch. Use world_size=1 for SUM rather than AVG reducers."""
    if global_tokens < max(1, len(hidden)) or world_size < 1:
        raise ValueError('invalid global token denominator')
    ranks = torch.cat((target.ranks, target.sampled[:, None]), dim=1)
    logp, _ = chunked_log_probs(hidden, weight, actions, ranks=ranks, chunk=chunk)
    kl = low_var_kl(logp[:, -1], target.reference)
    terms = -(target.coefficients.detach()*logp[:, :-1]).sum(1)+alpha*kl
    return terms.sum()*(world_size/global_tokens)


def _row_loss(error, mask):
    count = mask.sum(1)
    rows = error.masked_fill(~mask, 0).square().sum(-1)/count.clamp_min(1)
    return rows.sum()/(len(error)*(count > 0).sum().clamp_min(1))


def relation_loss(student, initial, layout, target, *, world_size=1,
                  global_responses=Protocol.prompts*Protocol.repeats):
    """One response, student layers already in sampled-pair order. Sum across responses."""
    p = len(layout.boundaries)
    pred = relations(student, layout.student, p)
    if target.mode != 'absolute':
        if initial.shape != student.shape:
            raise ValueError('incompatible student layers')
        pred = pred-relations(initial.detach(), layout.student, p)
    if pred.shape != target.values.shape or global_responses < 1 or world_size < 1:
        raise ValueError('invalid relation dimensions or denominator')
    error = pred-target.values.detach()
    metric = {}
    for key, mask in [('P->A', layout.prompt_mask), ('A->A', layout.answer_mask)]:
        signal = target.values.detach()[:, mask]
        residual = error.detach()[:, mask]
        n = max(1, signal.numel())
        metric[key] = dict(pairs=mask.sum().item(), signal_rms=(signal.square().sum()/n).sqrt().item(),
                           mse=(residual.square().sum()/n).item())
    return _row_loss(error, layout.mask)*(world_size/global_responses), metric



def _ratio(x, y):
    return x/y if y else None


def _cosine(a, b):
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('nonfinite gradient')
    value = _ratio((a*b).sum().item(), a.norm().item()*b.norm().item())
    return None if value is None else min(1., max(-1., value))


@torch.no_grad()
def diagnose_pareto_alignment(direct, relation):
    """Use full gradients (or concatenated shards), never rank-averaged cosines."""
    d, r = direct.double().flatten(), relation.double().flatten()
    if d.shape != r.shape:
        raise ValueError('incompatible gradients')
    c = _cosine(d, r)
    ratio = d.norm().item()/r.norm().item() if c is not None else None
    return dict(lambda_1to1=ratio, cosine=c, alignment=None if c is None else math.sqrt((1+c)/2))


@torch.no_grad()
def diagnose_layer_fidelity(plan, gradients, *, rng, repeats=100, k=Protocol.layer_samples):
    """Offline pair gradients [microbatch, teacher, student, coordinates], before clipping.

    Also accepts an iterator of coordinate shards of this shape. Reuse the same draws
    across shards. Report empirical variance around the exact mean and its analytic value.
    """
    if repeats < 1 or k < 1:
        raise ValueError('missing layer draws')
    p = plan.detach().cpu().double()
    overlap = stratum_overlap(p, k).flatten(1)
    p = p/p.sum()
    cdf = p.flatten().cumsum(0)
    cdf = cdf/cdf[-1]
    trials = None
    if torch.is_tensor(gradients):
        gradients = (gradients,)
    for shard in gradients:
        if shard.ndim != 4 or shard.shape[1:3] != p.shape or not len(shard):
            raise ValueError('expected full layer-pair gradients')
        g = shard.detach().cpu().double().flatten(1, 2)
        if trials is None:
            batch = len(g)
            trials = {}
            for name in ('stratified', 'iid'):
                u = torch.rand(repeats, batch, k, generator=rng, dtype=torch.float64)
                if name == 'stratified':
                    u = (torch.arange(k)+u)/k
                trials[name] = dict(ids=torch.searchsorted(cdf, u, right=True).clamp_max(plan.numel() - 1), variance=0.,
                                    analytic=0., bias2=0., norm2=torch.zeros(repeats, dtype=g.dtype),
                                    dot=torch.zeros(repeats, dtype=g.dtype),
                                    error2=torch.zeros(repeats, dtype=g.dtype))
            exact2 = expectation2 = 0.
        if len(g) != batch:
            raise ValueError('different microbatches across shards')
        exact = p.flatten() @ g
        step = exact.mean(0)
        exact2 += step.square().sum().item()
        means = (k*overlap) @ g
        expectation2 += (means.mean(1)-exact).square().sum().item()
        iid_var = ((g-exact[:, None]).square().sum(-1) @ p.flatten()).mean()/k
        gain = (means-exact[:, None]).square().sum((1, 2)).mean()/k**2
        for name, trial in trials.items():
            samples = g[torch.arange(batch)[:, None], trial['ids']].mean(2)
            trial['analytic'] += (iid_var-gain if name == 'stratified' else iid_var).item()
            trial['variance'] += (samples-exact).square().sum(-1).mean().item()
            estimates = samples.mean(1)
            trial['bias2'] += (estimates.mean(0)-step).square().sum().item()
            trial['norm2'] += estimates.square().sum(1)
            trial['dot'] += estimates @ step
            trial['error2'] += (estimates-step).square().sum(1)
    if trials is None:
        raise ValueError('missing gradients')
    result = dict(expectation_error=math.sqrt(expectation2), exact_norm=math.sqrt(exact2))
    for name, t in trials.items():
        denom = (t['norm2']*exact2).sqrt()
        valid = denom > 0
        cos = (t['dot'][valid]/denom[valid]).clamp(-1, 1)
        result[name] = dict(bias_norm=math.sqrt(t['bias2']), variance=t['variance'],
                            analytic_variance=max(0., t['analytic']),
                            step_cosine=cos.mean().item() if cos.numel() else None,
                            relative_l2=_ratio(t['error2'].sqrt().mean().item(), math.sqrt(exact2)))
    for key in ('variance', 'analytic_variance'):
        ratio = _ratio(result['stratified'][key], result['iid'][key])
        result[key+'_reduction_pct'] = None if ratio is None else 100*(1-ratio)
    return result


@torch.no_grad()
def diagnose_jsd_truncation(indices, plus, base=None, *, stride=Protocol.stride):
    """Body-only ranks; supply full probabilities or iterable of aligned vocab tiles."""
    from scipy.stats import spearmanr

    if not len(indices):
        raise ValueError('no body tokens for rank diagnostics')
    tiles = plus if base is None else [(plus, base)]
    kept = torch.zeros((2, *indices.shape), device=indices.device, dtype=torch.float64)
    totals = kept.new_zeros(2, len(indices))
    full = kept.new_zeros(len(indices))
    start = 0
    for a, b in tiles:
        if a.shape != b.shape or a.ndim != 2 or len(a) != len(indices) or not a.size(1):
            raise ValueError('unaligned probability tiles')
        pair = torch.stack((a.double(), b.double()))
        if not torch.isfinite(pair).all() or (pair < 0).any():
            raise ValueError('invalid probabilities')
        totals += pair.sum(-1)
        full += jsd(*pair)
        local = indices-start
        valid = (local >= 0) & (local < a.size(1))
        kept += pair.gather(2, local.clamp(0, a.size(1)-1).expand_as(kept))*valid
        start += a.size(1)
    if (indices >= start).any() or ((totals-1).abs() > 2e-6).any():
        raise ValueError('incomplete vocabulary')
    approx = truncated_jsd(indices, *kept)
    err = (full-approx.score).abs()
    first, second = [set(select_positions(x, stride=stride)) for x in (full, approx.score)]
    rho = None
    if full.unique().numel() > 1 and approx.score.unique().numel() > 1:
        rho = float(spearmanr(full.cpu().numpy(), approx.score.cpu().numpy()).statistic)
    return dict(tail=approx.tail.mean().item(), tight_bound=approx.tight.mean().item(),
                bound=approx.bound.mean().item(), mae=err.mean().item(), max_error=err.max().item(),
                overlap=len(first & second)/len(first), spearman=rho)


def diagnose_token_compression(scores, student_delta, teacher_delta, *, rng, parameters=None,
                               stride=Protocol.stride):
    """Full body rows [pairs,T,prompt+T]. Supply trainable parameters for true model gradients.

    Without parameters, compare gradients w.r.t. student_delta. Energy is the fraction
    of causal teacher squared signal retained by the actual row AND column selection.
    """
    n = len(scores)
    if (not n or teacher_delta.ndim != 3 or teacher_delta.shape[1] != n
            or teacher_delta.shape[2] < n or student_delta.shape != teacher_delta.shape):
        raise ValueError('unaligned full relation matrices')
    p = teacher_delta.size(2)-n
    row = torch.arange(n, device=scores.device)
    col = torch.arange(p+n, device=scores.device)
    full = col[None, :] < row[:, None]+p
    top = select_positions(scores, stride=stride)
    fixed = select_positions(scores, mode='fixed', stride=stride)
    random = torch.randperm(n, generator=rng)[:len(top)].tolist()
    energy = teacher_delta.detach().double().square().sum(0)
    total_energy = energy[full].sum().item()
    mass = scores.detach().double()
    result = {}
    for name, indices in [('top', top), ('fixed', fixed), ('random', random)]:
        keep = torch.zeros_like(row, dtype=torch.bool)
        keep[list(indices)] = True
        rows = full & keep[:, None]
        both = rows & torch.cat((col[:p] < p, keep))
        result[name] = dict(eta_m=_ratio(mass[keep].sum().item(), mass.sum().item()),
                            rho_rel=_ratio(energy[both].sum().item(), total_energy))
        if name == 'top':
            masks = dict(full=full, rows=rows, both=both)
        else:
            result[name+'_enrichment'] = {key: _ratio(value, result[name][key])
                                          for key, value in result['top'].items()}
    if n <= 512:
        inputs = (student_delta,) if parameters is None else tuple(parameters)
        error = student_delta-teacher_delta.detach()
        grads = {}
        for name, mask in masks.items():
            grad = torch.autograd.grad(_row_loss(error, mask), inputs, retain_graph=True)
            grads[name] = torch.cat([x.detach().flatten().double() for x in grad])
        result['cosine'] = {a+'_'+b: _cosine(grads[a], grads[b]) for a, b in
                            [('full', 'rows'), ('rows', 'both'), ('full', 'both')]}
    return result
