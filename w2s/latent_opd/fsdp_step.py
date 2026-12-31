"""One on-policy update. All ranks use identical physical microstep boundaries."""
from dataclasses import dataclass, replace
import math
import re
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from . import gate, overlap
from .anchors import build_anchors, truncated_jsd
from .controls import make_target, mismatch
from .objective import (DirectTargets, chunked_log_probs, chunked_log_probs_with_entropy, direct_loss,
                        freeze_direct, low_var_kl, relation_loss, response_rows)
from .spec import Protocol, check_pure_weights
from .student import ControlledModel
from .tokens import Prompt


def wrap_model(hf, *, mesh=None, frozen_body_only=False, checkpointing=False):
    """Bind first, shard blocks then root, only then construct the optimizer."""
    if frozen_body_only and (hf.config.tie_word_embeddings or any(p.requires_grad for p in hf.parameters())):
        raise ValueError('replicated head is only for an untied frozen reference')
    if checkpointing:
        hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    root = ControlledModel(hf)
    if mesh is not None:
        from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for block in root.model.layers:
            fully_shard(block, mesh=mesh, mp_policy=mp)
        fully_shard(root.model if frozen_body_only else root, mesh=mesh, mp_policy=mp)
        if root.config.tie_word_embeddings and root.lm_head.weight is not root.model.embed_tokens.weight:
            raise ValueError('sharding broke the tied parameter')
    return root


@torch.no_grad()
def load_sharded_actor(path, mesh, group, *, device='cuda:0'):
    """Shard the empty FP32 Qwen2 first. Only rank 0 maps a source tensor, never a full CPU model."""
    from pathlib import Path
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    from .checkpoint import _span, read_json
    path = Path(path)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if cfg.model_type != 'qwen2' or cfg.tie_word_embeddings:
        raise ValueError('expected untied Qwen2')
    with torch.device('meta'):
        hf = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32, attn_implementation='sdpa')
    actor = wrap_model(hf.train(), mesh=mesh, checkpointing=True)
    actor.to_empty(device=device)
    # RoPE is a non-persistent buffer (not in safetensors). Rebuild it and its cached alias.
    if set(dict(actor.named_buffers())) != {'model.rotary_emb.inv_freq'}:
        raise ValueError('unexpected Qwen2 buffers')
    actor.model.rotary_emb = type(actor.model.rotary_emb)(config=cfg).to(device)
    index = path/'model.safetensors.index.json'
    files = read_json(index)['weight_map'] if not group.rank and index.exists() else None
    for name, param in actor.named_parameters():
        local = param.to_local() if hasattr(param, 'to_local') else param
        lo, hi = _span(param.shape[0], group.rank, group.world)
        if local.shape != (hi-lo, *param.shape[1:]) or local.dtype != torch.float32:
            raise ValueError('invalid FP32 FSDP2 partition')
        full = torch.empty(tuple(param.shape), device=device, dtype=torch.float32)
        if group.rank == 0:
            filename = files[name] if files is not None else 'model.safetensors'
            with safe_open(path/filename, framework='pt', device='cpu') as f:
                source = f.get_tensor(name)
                if source.shape != full.shape or not source.is_floating_point():
                    raise ValueError('invalid actor tensor '+name)
                full.copy_(source)
                del source
        group.broadcast(full)
        local.copy_(full[lo:hi])
        del full
    return actor


def optimizer_for(actor, *, lr=Protocol.lr):
    params = list(actor.parameters())
    if not all(p.requires_grad for p in params) or len({id(p) for p in params}) != len(params):
        raise ValueError('expected unique full-FT parameters')
    return torch.optim.AdamW(params, lr=lr, betas=(.9, .999), eps=1e-8, weight_decay=.01)


@dataclass(frozen=True)
class Route:
    student: Prompt
    teacher: Prompt
    ids: tuple  # unpadded student actions including controls and any real EOS


@dataclass(frozen=True)
class Microbatch:
    routes: tuple
    pairs: tuple  # (teacher, student), including repeated samples
    qid: str | None = None


@dataclass(frozen=True)
class Scored:
    ids: torch.Tensor
    mask: torch.Tensor
    rows: tuple
    actions: tuple
    layers: tuple
    direct: DirectTargets
    layouts: tuple
    initial: tuple  # gathered S0 residuals only
    targets: tuple
    chunk: int
    gate_rows: tuple = ()  # detached (qid, C, R, g_qr or Hs)
    gate_weights: tuple = ()  # one g_q per route, filled after scoring all microbatches
    overlap: tuple = ()  # read-only compact anchor observations; never used by replay


def _pack(space, prompts, responses, device):
    seq, rows, sampled = [], [], []
    for i, (prompt, ids) in enumerate(zip(prompts, responses, strict=True)):
        pos, ranks = response_rows(space, prompt, ids)
        if not len(pos):
            raise ValueError('missing sampled actions')
        seq.append(torch.tensor((*prompt.ids, *ids), device=device))
        rows.append(torch.stack((torch.full_like(pos, i), pos)))
        sampled.append(ranks)
    tokens = pad_sequence(seq, batch_first=True, padding_value=space.model.pad)
    lengths = torch.tensor([len(s) for s in seq], device=device)
    mask = torch.arange(tokens.size(1), device=device) < lengths[:, None]
    return tokens, mask, tuple(torch.cat(rows, 1).to(device)), torch.cat(sampled).to(device)


@torch.no_grad()
def score_batch(actor, reference, plus, base, student_space, teacher_space, batch, *,
                protocol=Protocol(), chunk=4096, selection='jsd', target_mode='delta', rng=None,
                gate_cdfs=None, inbatch_zpd=False, overlap_telemetry=False, direct_only=False):
    """No graph or full-vocabulary cache. Route ordering and layer pairs are frozen for replay."""
    if any(m.training or any(p.requires_grad for p in m.parameters()) for m in (reference, plus, base)):
        raise ValueError('reference and teachers must be independent frozen eval models')
    for model, space in ((actor, student_space), (reference, student_space),
                         (plus, teacher_space), (base, teacher_space)):
        if (model.config.vocab_size, model.config.tie_word_embeddings) != (space.model.vocab_size, space.model.tied):
            raise ValueError('model/action contract mismatch')
    if not direct_only and len(batch.pairs) != protocol.layer_samples:
        raise ValueError('wrong layer sample count')
    teacher_layers, student_layers = ((), ()) if direct_only else zip(*batch.pairs)
    device = next(actor.parameters()).device
    routes = batch.routes
    student = [r.ids for r in routes]
    ids, mask, rows, sampled = _pack(student_space, [r.student for r in routes], student, device)
    teacher = [tuple(teacher_space.actions[student_space.rank[i]] for i in response) for response in student]
    tid, tmask, trows, _ = _pack(teacher_space, [r.teacher for r in routes], teacher, device)
    actions = student_space.actions
    project = chunked_log_probs_with_entropy if inbatch_zpd else chunked_log_probs
    logp, ranks, *student_h = actor(ids, mask, (), lambda h, _, w: project(
        h[rows], w, actions, k=protocol.top_k, chunk=chunk))
    gated = inbatch_zpd or gate_cdfs is not None
    requested = torch.cat((ranks, sampled[:, None]), dim=1) if gated else ranks

    def teacher_read(h, blocks, w, read=chunked_log_probs):
        lp, _, *entropy = read(h[trows], w, teacher_space.actions, ranks=requested, chunk=chunk)
        return lp, blocks, *entropy

    lp, wplus, *teacher_h = plus(tid, tmask, teacher_layers, lambda h, b, w: teacher_read(h, b, w, project))
    lm, wbase = base(tid, tmask, teacher_layers, teacher_read)
    if gated:
        wp_sample, w0_sample = lp[:, -1], lm[:, -1]
        # The extra rank may duplicate a top-K action. Never pass it to JSD or Direct.
        lp, lm = lp[:, :-1].contiguous(), lm[:, :-1].contiguous()
    if direct_only:
        ref = reference(ids, mask, (), lambda h, _, w: chunked_log_probs(
            h[rows], w, actions, ranks=sampled[:, None], chunk=chunk)[0][:, 0])
        direct = freeze_direct(ranks, logp, lp, lm, sampled, ref)
        return Scored(ids, mask, rows, actions, (), direct, (), (), (), chunk)
    scores = truncated_jsd(ranks, lp.exp(), lm.exp()).score.split([len(r.ids) for r in routes])
    layouts = tuple(build_anchors(student_space, r.student, r.teacher, r.ids, score,
                                  mode=selection, protocol=protocol) for r, score in zip(routes, scores))
    if target_mode == 'mismatch':
        targets = mismatch(layouts, wplus, wbase)
    else:
        targets = tuple(make_target(x, wp, wm, mode=target_mode, rng=rng)
                        for x, wp, wm in zip(layouts, wplus, wbase))

    def reference_read(h, blocks, w):
        ref, _ = chunked_log_probs(h[rows], w, actions, ranks=sampled[:, None], chunk=chunk)
        return ref[:, 0], tuple(b.index_select(1, x.student) for b, x in zip(blocks, layouts))

    ref, initial = reference(ids, mask, student_layers, reference_read)
    direct = freeze_direct(ranks, logp, lp, lm, sampled, ref)
    signals = () if not gated else gate.route_scores(
        layouts, batch.qid, wp_sample, w0_sample, direct.reference, gate_cdfs,
        entropies=(student_h[0], teacher_h[0]) if inbatch_zpd else None)
    observations = overlap.observe(logp, lp, layouts) if overlap_telemetry else ()
    return Scored(ids, mask, rows, actions, student_layers, direct, layouts, initial, targets, chunk,
                  signals, overlap=observations)


def split_scored(batch, size):
    """Split AFTER four-route target construction; never recompute the cyclic map."""
    if size < 1:
        raise ValueError('invalid replay size')
    start = 0
    for i in range(0, len(batch.layouts), size):
        part = slice(i, i+size)
        stop = start+sum(len(x.response) for x in batch.layouts[part])
        span = slice(start, stop)
        d = batch.direct
        targets = DirectTargets(d.ranks[span], d.coefficients[span], d.sampled[span], d.reference[span])
        yield replace(batch, ids=batch.ids[part], mask=batch.mask[part], direct=targets,
                      rows=(batch.rows[0][span]-i, batch.rows[1][span]), layouts=batch.layouts[part],
                      initial=batch.initial[part], targets=batch.targets[part],
                      gate_rows=batch.gate_rows[part], gate_weights=batch.gate_weights[part],
                      overlap=batch.overlap[part])
        start = stop


def replay(actor, batch, *, alpha, global_tokens, global_responses, world_size=1, term='both',
           pure_latent_lambda=None, loss_totals=None):
    """Return only differentiable losses from inside the wrapped root."""
    def project(hidden, blocks, weight):
        if term == 'pure_latent_kl':
            sampled, _ = chunked_log_probs(hidden[batch.rows], weight, batch.actions,
                                            ranks=batch.direct.sampled[:, None], chunk=batch.chunk)
            kl = low_var_kl(sampled[:, 0], batch.direct.reference).sum()*(world_size/global_tokens)
        elif term != 'relation':
            dense = direct_loss(hidden[batch.rows], weight, batch.actions, batch.direct, alpha=alpha,
                                global_tokens=global_tokens, world_size=world_size, chunk=batch.chunk)
            if term == 'direct':
                return dense
        losses = []
        routes = zip(blocks, batch.layouts, batch.initial, batch.targets, strict=True)
        for i, (layer, x, init, goal) in enumerate(routes):
            selected = layer.index_select(1, x.student)
            compact = replace(x, student=torch.arange(len(x.student), device=layer.device))
            loss, _ = relation_loss(selected, init, compact, goal, world_size=world_size,
                                    global_responses=global_responses)
            # Weight the entire MSE (including its self-anchor), never the target or denominator.
            losses.append(loss if not batch.gate_weights else loss*batch.gate_weights[i])
        relation = torch.stack(losses).sum()
        if term == 'pure_latent_kl':
            if loss_totals is not None:
                loss_totals.add_(torch.stack((kl.detach(), relation.detach())))
            return pure_latent_lambda*relation + alpha*kl
        if term == 'relation':
            # All ranks must traverse the same FSDP blocks even for different sampled depths.
            return relation + 0 * hidden.reshape(-1)[0].float() if world_size > 1 else relation
        return dense, relation
    return actor(batch.ids, batch.mask, () if term == 'direct' else batch.layers, project)


def _local(tensor):
    return tensor.to_local() if hasattr(tensor, 'to_local') else tensor


def _global_counts(batches, world_size, reduce_sum, device):
    if world_size < 1 or (world_size > 1 and reduce_sum is None):
        raise ValueError('invalid global batch or missing collective')
    sizes = [([len(r.ids) for r in b.routes] if isinstance(b, Microbatch)
              else [len(x.response) for x in b.layouts]) for b in batches]
    totals = torch.tensor([sum(map(sum, sizes)), sum(map(len, sizes)), len(batches), len(batches)**2],
                          device=device)
    tokens, responses, steps, squares = (reduce_sum(totals) if reduce_sum else totals).tolist()
    if not steps or world_size*squares != steps**2 or steps != len(batches)*world_size:
        raise ValueError('inconsistent rank microstep counts')
    return dict(global_tokens=tokens, global_responses=responses, world_size=world_size)


def _backward(loss):
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite loss')
    loss.backward()


def calibrate_lambda(actor, batches, *, alpha, world_size=1, reduce_sum=None):
    """Two independent passes; offload the first gradient to CPU, reduce only A,B,C."""
    device = next(actor.parameters()).device
    counts = _global_counts(batches, world_size, reduce_sum, device)
    abc = torch.zeros(3, dtype=torch.float64, device=device)
    first = {}
    params = None
    try:
        for term in ('direct', 'relation'):
            actor.zero_grad(set_to_none=True)
            for b in batches:
                _backward(replay(actor, b, alpha=alpha, term=term, **counts))
            if params is None:
                # Bind persistent sharded DTensors after FSDP2 post_backward reshards root.
                params = list(actor.parameters())
            for i, p in enumerate(params):
                if p.grad is None:
                    continue
                g = _local(p.grad).detach().flatten()
                if term == 'direct':
                    abc[0] += g.norm(dtype=torch.float64).square()
                    first[i] = g.to('cpu', copy=True)
                else:
                    abc[1] += g.norm(dtype=torch.float64).square()
                    if i in first:
                        abc[2] += torch.dot(first.pop(i).double(), g.cpu().double()).to(abc.device)
                p.grad = None
    finally:
        actor.zero_grad(set_to_none=True)
    a, b, cross = (reduce_sum(abc) if reduce_sum else abc).tolist()
    if not all(map(math.isfinite, (a, b, cross))):
        raise FloatingPointError('nonfinite calibration gradient')
    if not a or not b:
        return dict(lambda_1to1=None, c=None, alignment=None)
    c = min(1., max(-1., cross/math.sqrt(a*b)))
    return dict(lambda_1to1=math.sqrt(a/b), c=c, alignment=math.sqrt((1+c)/2))


def _swap_grads(params, saved=None):
    # Keep the actual DTensor wrappers. No cloned full gradient or unsharded storage.
    old = [p.grad for p in params]
    for i, p in enumerate(params):
        p.grad = None if saved is None else saved[i]
    return old


_BANDS = ('shallow', 'middle', 'deep', 'root')


def _parameter_bands(actor, params):
    # named_parameters deduplicates the tied embedding/head. Bind only after root reshard.
    depth_count = len(actor.model.layers)
    # Preserve legacy toy tied-model telemetry (< one layer per interior boundary).
    if depth_count <= 3 and getattr(getattr(actor, 'config', None), 'tie_word_embeddings', False):
        depth_count = 36
    bands = []
    for (name, p), persistent in zip(actor.named_parameters(), params, strict=True):
        if p is not persistent:
            raise RuntimeError('named parameter diverges from persistent optimizer parameter')
        match = re.match(r'model\.layers\.(\d+)\.', name)
        # Same one-based boundaries as dynamic_ot._bands; all non-block slots are root.
        bands.append((3*(int(match[1])+1)-1)//depth_count if match else 3)
    return bands


@torch.no_grad()
def _gradient_abc(params, direct, reduce_sum, *, bands=None):
    """Both branches have already been averaged by FSDP. Sum disjoint local shards."""
    totals = torch.zeros(3 if bands is None else (len(_BANDS), 3), device=params[0].device, dtype=torch.float64)
    for i, (p, saved) in enumerate(zip(params, direct, strict=True)):
        abc = totals if bands is None else totals[bands[i]]
        d = None if saved is None else _local(saved).flatten()
        r = None if p.grad is None else _local(p.grad).flatten()
        if d is None and r is None:
            continue
        size = d.numel() if d is not None else r.numel()
        for start in range(0, size, 1 << 20):
            tile = slice(start, start+(1 << 20))
            if d is not None:
                x = d[tile].double()
                abc[0] += torch.dot(x, x)
            if r is not None:
                y = r[tile].double()
                abc[1] += torch.dot(y, y)
            if d is not None and r is not None:
                abc[2] += torch.dot(x, y)
    result = (reduce_sum(totals) if reduce_sum else totals).tolist()
    rows = (result,) if bands is None else result
    if not all(math.isfinite(x) for row in rows for x in row):
        raise FloatingPointError('nonfinite alignment gradient')
    return result


def _band_metrics(abc, gamma, lam):
    a, b, cross = abc
    d, r = math.sqrt(a), math.sqrt(b)
    return dict(A=a, B=b, C=cross, cos=max(-1., min(1., cross/d/r)) if a and b else None,
                R=lam*r/d if a else None, K=gamma+lam*cross/a if a else None)


def _cosine_m2(step, steps, schedule_horizon=None):
    horizon = steps if schedule_horizon is None else schedule_horizon
    if (type(step) is not int or type(steps) is not int or type(horizon) is not int
            or horizon < 2 or not 1 <= step <= steps <= horizon):
        raise ValueError('cosine_m2 requires 1 <= step <= steps <= schedule_horizon and horizon >= 2')
    x = (step-1)/(horizon-1)
    return 0. if step == horizon else .5*(1.+math.cos(math.pi*x))


def dose_cosine(s, m, budget):
    """Average the original staircase over [s, s+m); at most one integer crossing."""
    horizon = int(budget)
    if not (0 <= s < math.inf and 0 <= m <= 1 and horizon >= 2):
        raise ValueError('invalid dose state')
    if not m or s >= horizon:
        return 0.
    i = math.floor(s)
    z = _cosine_m2(i+1, horizon)
    left = i+1-s
    if m <= left:
        return z
    nxt = _cosine_m2(i+2, horizon) if i+1 < horizon else 0.
    return (left*z+(m-left)*nxt)/m


def _alignment(abc, scale, rho):
    a, b, cross = abc
    if not all(map(math.isfinite, (*abc, scale, rho))):
        raise FloatingPointError('nonfinite gradient alignment')
    if min(a, b, scale, rho) < 0:
        raise ValueError('negative gradient norm or alignment scale')
    d, r = math.sqrt(a), math.sqrt(b)
    lam, gamma, cos, ratio, projected = 0., 1., None, 0., 1.
    if a and b:
        cos = max(-1., min(1., cross/d/r))
        lam = min(scale, rho*d/r)
        gamma += lam*max(0., -cross/a)
        # Ratio is the added component after removing only its negative projection.
        ratio = lam*r/d * (math.sqrt(max(0., 1-cos*cos)) if cos < 0 else 1.)
        parallel = max(0., cos)*lam*r/d
        projected = (1+parallel)/math.sqrt(1+2*parallel+ratio*ratio)
    result = dict(grad_norm_opd=d, grad_norm_rel=r, grad_cos=cos, eff_lambda=lam, gamma=gamma,
                  raw_ratio=scale*r/d if d else None, proj_ratio=ratio if d else None,
                  proj_cos=projected if d else None)
    if not all(math.isfinite(v) for v in result.values() if v is not None):
        raise FloatingPointError('nonfinite alignment coefficients')
    return result


@torch.no_grad()
def _blend_grads(params, direct, gamma, lam):
    for p, saved in zip(params, direct, strict=True):
        if saved is None:
            if p.grad is not None:
                _local(p.grad).mul_(lam)
        else:
            d = _local(saved).mul_(gamma)
            if p.grad is not None:
                d.add_(_local(p.grad), alpha=lam)
            p.grad = saved


@torch.no_grad()
def _warm_blend(params, direct, bands, totals, z, band_rho):
    # Use globally reduced shard sums. Never borrow the output head's norm for a block.
    metrics = {}
    for i, (name, abc, rho) in enumerate(zip(_BANDS, totals, (*band_rho, 0.), strict=True)):
        a, b, cross = abc
        lam = z*rho*math.sqrt(a/b) if rho and a > 0 and b > 0 else 0.
        gamma = 1.+lam*max(0., -cross/a) if lam else 1.
        if not math.isfinite(lam) or not math.isfinite(gamma):
            raise FloatingPointError('nonfinite warm alignment')
        metrics[name] = dict(_band_metrics(abc, gamma, lam), gamma=gamma, eff_lambda=lam, rho=rho)
        idx = [j for j, band in enumerate(bands) if band == i]
        if lam:
            _blend_grads([params[j] for j in idx], [direct[j] for j in idx], gamma, lam)
        else:
            for j in idx:
                params[j].grad = direct[j]  # preserve None (including AdamW's skip semantics)
    return metrics


def _aligned_replay(actor, scored, alpha, counts, reduce_sum, scale, rho, probe_q, anchor, protocol,
                    *, params=None, schedule=None, step=1, steps=None, band_telemetry=False, m3_shadow_z=1.,
                    gate_info=None, schedule_horizon=None, warm_z=None, band_rho=None):
    if schedule not in (None, 'cosine_m2'):
        raise ValueError('invalid dynamic alignment schedule')
    if gate_info is not None and gate_info.get('gate_mode') == gate.ZPD:
        probe_q, schedule = protocol.prompts, 'cosine_m2'
        z = _cosine_m2(step, steps, schedule_horizon)
        if not gate_info['gate_active_q']:
            rho = 0.
    elif gate_info is not None:
        # Global gated gradient, never extrapolate a probe gradient or anneal twice.
        probe_q, schedule = protocol.prompts, None
        z = gate_info['z_bar']
        rho *= gate_info['gate_mean_m']
    else:
        z = _cosine_m2(step, steps, schedule_horizon) if schedule else 1.
    world = counts['world_size']
    # _batches shards order0 by whole questions, two responses per physical microbatch.
    if (type(probe_q) is not int or not 0 < probe_q <= protocol.prompts or probe_q % world
            or protocol.prompts % world or counts['global_responses'] != protocol.prompts*protocol.repeats):
        raise ValueError('invalid alignment probe question count')
    per_q = (protocol.repeats+1)//2
    if (len(scored) != protocol.prompts//world*per_q or any(
            len(batch.layouts) != min(2, protocol.repeats-2*(i % per_q)) for i, batch in enumerate(scored))):
        raise ValueError('expected complete question groups for alignment')
    end = probe_q//world*per_q
    probe, rest = scored[:end], scored[end:]

    def branch(part, term):
        for batch in part:
            _backward(replay(actor, batch, alpha=alpha, term=term, **counts))

    branch(probe, 'direct')
    # Under FSDP2 (root reshard_after_forward=False), score_batch leaves temporary unsharded
    # root parameters registered until the first post_backward reshards back to persistent DTensors.
    live = list(actor.parameters())
    if params is not None:
        if [id(p) for p in live] != [id(p) for p in params]:
            raise RuntimeError('actor parameters diverge from persistent optimizer parameters')
    else:
        params = live
    bands = _parameter_bands(actor, params) if band_telemetry else None
    direct = _swap_grads(params)
    if warm_z is not None:
        relation_start = time.monotonic()
    branch(probe, 'relation')
    if warm_z is not None:
        totals = _gradient_abc(params, direct, reduce_sum, bands=bands)
        metrics = _warm_blend(params, direct, bands, totals, warm_z, band_rho)
        return dict(grad_scope='per_band_body', n_probe_q=probe_q, band_telemetry=metrics,
                    relation_s=time.monotonic()-relation_start)
    if anchor and rest:
        probe_abc = _gradient_abc(params, direct, reduce_sum)
        # Continue each prefix in its own accumulator. No third copy and no repeated prefix.
        relation = _swap_grads(params, direct)
        del direct
        branch(rest, 'direct')
        direct = _swap_grads(params, relation)
        del relation
        branch(rest, 'relation')
    totals = _gradient_abc(params, direct, reduce_sum, bands=bands)
    abc = [sum(col) for col in zip(*totals)] if band_telemetry else totals
    # Shrink both caps, never the raw relation gradient used to measure B and C.
    info = _alignment(abc, scale*z, rho*z)
    gamma, lam = info['gamma'], info['eff_lambda']
    if z == 0. or (gate_info is not None and not lam):
        # Keep even a missing direct gradient as None (AdamW must skip it, not decay it).
        _swap_grads(params, direct)
    else:
        _blend_grads(params, direct, gamma, lam)
    del direct
    if not anchor:
        for batch in rest:
            dense, relation = replay(actor, batch, alpha=alpha, **counts)
            _backward(dense if z == 0. else gamma*dense+lam*relation)
    if anchor:
        info['probe_abc'] = probe_abc if rest else abc
    if anchor or not rest:
        info['full_abc'] = abc
    if band_telemetry:
        info['band_telemetry'] = {k: _band_metrics(v, gamma, lam) for k, v in zip(_BANDS, totals, strict=True)}
    if schedule or not rest:
        info.update(schedule_mode=schedule, schedule_z=z, schedule_rho=rho*z, m3_shadow_z=None)
    if gate_info is not None:
        info.update(gate_info, schedule_mode=schedule or 'dose_cosine', eff_rho=rho*z, eff_scale=scale*z)
    if schedule:
        # Passive counterfactual only: z above always comes from the absolute step.
        info['m3_shadow_z'] = m3_shadow_z if z else 0.
        pressure = max(0., -(info['grad_cos'] or 0.))
        horizon = steps if schedule_horizon is None else schedule_horizon
        if schedule_horizon is not None:
            info['schedule_horizon'] = horizon
        info['m3_shadow_z_next'] = m3_shadow_z*(_cosine_m2(step+1, horizon)/z)**(1+pressure) if z else 0.
    return dict(info, grad_scope='full' if anchor or not rest else 'probe', n_probe_q=probe_q)


def train_step(actor, reference, plus, base, student_space, teacher_space, batches, optimizer,
               controller, *, scale, world_size=1, reduce_sum=None, broadcast=None,
               dynamic_align_rho=None, dynamic_align_probe_q=8, dynamic_align_anchor_steps=(1, 50, 100),
               step=1, steps=None, dynamic_align_schedule=None, dynamic_align_band_telemetry=False,
               m3_shadow_z=1., gate_cdfs=None, dose_consumed=0., gate_dose_budget=100., gate_rank=0,
               schedule_horizon=None, relation_stop_step=None, band_rho=(1., 1.2, 1.2),
               pure_latent_lambda: float | None = None, pure_latent_kl_alpha: float | None = None, **scoring):
    """Collectives return their tensor. Gradients are averaged by FSDP, not by microstep."""
    if world_size > 1 and (reduce_sum is None or broadcast is None):
        raise ValueError('missing distributed collectives')
    if dynamic_align_rho is None and (dynamic_align_schedule is not None or dynamic_align_band_telemetry):
        raise ValueError('schedule and band telemetry require dynamic alignment')
    zpd = scoring.get('inbatch_zpd', False)
    if gate_cdfs is not None or zpd:
        if dynamic_align_rho is None:
            raise ValueError('competence gate requires dynamic alignment')
        if zpd and gate_cdfs is not None:
            raise ValueError('in-batch gate cannot use frozen quantiles')
        scoring['gate_cdfs'] = gate_cdfs
    warm = relation_stop_step is not None
    pure = pure_latent_lambda is not None or pure_latent_kl_alpha is not None
    if pure:
        check_pure_weights(pure_latent_lambda, pure_latent_kl_alpha)
        if (warm or dynamic_align_rho is not None or scoring.get('target_mode', 'delta') != 'delta'
                or scoring.get('direct_only') or scoring.get('selection', 'fixed') != 'fixed'):
            raise ValueError('incompatible pure_latent_kl scoring')
        scoring['selection'] = 'fixed'
    if warm:
        if (dynamic_align_rho is not None or zpd or gate_cdfs is not None
                or scoring.get('target_mode', 'delta') != 'delta' or step < 1 or relation_stop_step < 1):
            raise ValueError('incompatible warm alignment')
        active = step <= relation_stop_step
        z = .5*(1.+math.cos(math.pi*(step-1)/relation_stop_step)) if active else 0.
        if not active:
            scoring.update(direct_only=True, overlap_telemetry=False)
    batches = tuple(batches)
    # Check collective participation before the first potentially sharded forward.
    counts = _global_counts(batches, world_size, reduce_sum, next(actor.parameters()).device)
    student_space.mapping_to(teacher_space)  # validate all lexical bytes, not just sampled actions
    scored = [score_batch(actor, reference, plus, base, student_space, teacher_space, batch,
                          **scoring) for batch in batches]
    if scoring.get('target_mode') == 'mismatch':
        scored = [part for b in scored for part in split_scored(b, 2)]
    gate_info = None
    if zpd:
        scored, gate_info = gate.zpd_group(scored, scoring.get('protocol', Protocol()), world_size, gate_rank, reduce_sum)
    elif gate_cdfs is not None:
        scored, gate_info = gate.group(scored, scoring.get('protocol', Protocol()), world_size, gate_rank, reduce_sum)
        mass = gate_info['gate_mean_m']
        gate_info.update(dose_before=dose_consumed, dose_after=dose_consumed+mass,
                         dose_consumed=dose_consumed+mass, z_bar=dose_cosine(dose_consumed, mass, gate_dose_budget))
    if pure:
        controller.alpha = alpha = pure_latent_kl_alpha
    else:
        alpha = controller.before_step([b.direct.coefficients for b in scored],
                                       reduce_sum=reduce_sum, broadcast=broadcast)
    optimizer.zero_grad(set_to_none=True)
    info = {}
    if pure or warm or dynamic_align_rho is not None:
        start = time.monotonic()
        opt_params = [p for group in optimizer.param_groups for p in group['params']]
    if pure:
        totals = torch.zeros(2, device=scored[0].ids.device, dtype=torch.float64)
        for batch in scored:
            _backward(replay(actor, batch, alpha=alpha, term='pure_latent_kl',
                             pure_latent_lambda=pure_latent_lambda, loss_totals=totals, **counts))
        # Each loss already includes the FSDP averaging correction.
        kl, relation = ((reduce_sum(totals) if reduce_sum else totals)/world_size).tolist()
        info.update(mode='pure_latent_kl', direct_loss_active=False, pure_latent_lambda=pure_latent_lambda,
                    pure_latent_kl_alpha=alpha, kl_raw=kl, relation_loss=relation)
    elif warm:
        if active:
            protocol = scoring.get('protocol', Protocol())
            info = _aligned_replay(actor, scored, alpha, counts, reduce_sum, scale, None,
                                   protocol.prompts, False, protocol, params=opt_params,
                                   band_telemetry=True, warm_z=z, band_rho=band_rho)
        else:
            for batch in scored:
                _backward(replay(actor, batch, alpha=alpha, term='direct', **counts))
            info.update(relation_s=0.)
        info.update(relation_active=active, relation_stop_step=relation_stop_step,
                    schedule_mode='warm_l0_only', schedule_z=z)
    elif dynamic_align_rho is None:
        for batch in scored:
            dense, relation = replay(actor, batch, alpha=alpha, **counts)
            _backward(dense+scale*relation)
    else:
        info = _aligned_replay(actor, scored, alpha, counts, reduce_sum, scale, dynamic_align_rho,
                               dynamic_align_probe_q, step in dynamic_align_anchor_steps,
                               scoring.get('protocol', Protocol()), params=opt_params,
                               step=step, steps=steps, schedule=dynamic_align_schedule,
                               band_telemetry=dynamic_align_band_telemetry, m3_shadow_z=m3_shadow_z,
                               gate_info=gate_info, schedule_horizon=schedule_horizon)
    # Clip the persistent shards, including the root head used by sampled KL.
    params = opt_params if pure or warm or gate_info is not None else actor.parameters()
    grads = [_local(p.grad) for p in params if p.grad is not None]
    norm2 = torch.stack([g.norm(dtype=torch.float64).square() for g in grads]).sum()
    norm = (reduce_sum(norm2) if reduce_sum else norm2).sqrt().item()
    if not math.isfinite(norm):
        raise FloatingPointError('nonfinite global gradient norm')
    clip = min(1., 1/(norm+1e-6))
    if warm or pure or dynamic_align_rho is not None:
        info.update(clip_factor=clip, replay_s=time.monotonic()-start)
    for g in grads:
        g.mul_(clip)
    optimizer.step()
    if scoring.get('overlap_telemetry'):
        info['overlap_telemetry'] = overlap.summarize(scored, scoring.get('protocol', Protocol()),
                                                      world_size, gate_rank, reduce_sum)
    return dict(**counts, alpha=alpha, grad_norm=norm, **info)
