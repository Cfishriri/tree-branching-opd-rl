"""One on-policy update. All ranks use identical physical microstep boundaries."""
from dataclasses import dataclass, replace
import math

import torch
from torch.nn.utils.rnn import pad_sequence

from .anchors import build_anchors, truncated_jsd
from .controls import make_target, mismatch
from .objective import DirectTargets, chunked_log_probs, direct_loss, freeze_direct, relation_loss, response_rows
from .spec import Protocol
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
                protocol=Protocol(), chunk=4096, selection='jsd', target_mode='delta', rng=None):
    """No graph or full-vocabulary cache. Route ordering and layer pairs are frozen for replay."""
    if any(m.training or any(p.requires_grad for p in m.parameters()) for m in (reference, plus, base)):
        raise ValueError('reference and teachers must be independent frozen eval models')
    for model, space in ((actor, student_space), (reference, student_space),
                         (plus, teacher_space), (base, teacher_space)):
        if (model.config.vocab_size, model.config.tie_word_embeddings) != (space.model.vocab_size, space.model.tied):
            raise ValueError('model/action contract mismatch')
    if len(batch.pairs) != protocol.layer_samples:
        raise ValueError('wrong layer sample count')
    teacher_layers, student_layers = zip(*batch.pairs)
    device = next(actor.parameters()).device
    routes = batch.routes
    student = [r.ids for r in routes]
    ids, mask, rows, sampled = _pack(student_space, [r.student for r in routes], student, device)
    teacher = [tuple(teacher_space.actions[student_space.rank[i]] for i in response) for response in student]
    tid, tmask, trows, _ = _pack(teacher_space, [r.teacher for r in routes], teacher, device)
    actions = student_space.actions
    logp, ranks = actor(ids, mask, (), lambda h, _, w: chunked_log_probs(
        h[rows], w, actions, k=protocol.top_k, chunk=chunk))

    def teacher_read(h, blocks, w):
        lp, _ = chunked_log_probs(h[trows], w, teacher_space.actions, ranks=ranks, chunk=chunk)
        return lp, blocks

    lp, wplus = plus(tid, tmask, teacher_layers, teacher_read)
    lm, wbase = base(tid, tmask, teacher_layers, teacher_read)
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
    return Scored(ids, mask, rows, actions, student_layers, direct, layouts, initial, targets, chunk)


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
                      initial=batch.initial[part], targets=batch.targets[part])
        start = stop


def replay(actor, batch, *, alpha, global_tokens, global_responses, world_size=1, term='both'):
    """Return only differentiable losses from inside the wrapped root."""
    def project(hidden, blocks, weight):
        if term != 'relation':
            dense = direct_loss(hidden[batch.rows], weight, batch.actions, batch.direct, alpha=alpha,
                                global_tokens=global_tokens, world_size=world_size, chunk=batch.chunk)
            if term == 'direct':
                return dense
        losses = []
        for layer, x, init, goal in zip(blocks, batch.layouts, batch.initial, batch.targets, strict=True):
            selected = layer.index_select(1, x.student)
            compact = replace(x, student=torch.arange(len(x.student), device=layer.device))
            loss, _ = relation_loss(selected, init, compact, goal, world_size=world_size,
                                    global_responses=global_responses)
            losses.append(loss)
        relation = torch.stack(losses).sum()
        return relation if term == 'relation' else (dense, relation)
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
    params = list(actor.parameters())
    counts = _global_counts(batches, world_size, reduce_sum, params[0].device)
    abc = torch.zeros(3, dtype=torch.float64, device=params[0].device)
    first = {}
    try:
        for term in ('direct', 'relation'):
            actor.zero_grad(set_to_none=True)
            for b in batches:
                _backward(replay(actor, b, alpha=alpha, term=term, **counts))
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


def train_step(actor, reference, plus, base, student_space, teacher_space, batches, optimizer,
               controller, *, scale, world_size=1, reduce_sum=None, broadcast=None, **scoring):
    """Collectives return their tensor. Gradients are averaged by FSDP, not by microstep."""
    if world_size > 1 and (reduce_sum is None or broadcast is None):
        raise ValueError('missing distributed collectives')
    batches = tuple(batches)
    # Check collective participation before the first potentially sharded forward.
    counts = _global_counts(batches, world_size, reduce_sum, next(actor.parameters()).device)
    student_space.mapping_to(teacher_space)  # validate all lexical bytes, not just sampled actions
    scored = [score_batch(actor, reference, plus, base, student_space, teacher_space, batch,
                          **scoring) for batch in batches]
    if scoring.get('target_mode') == 'mismatch':
        scored = [part for b in scored for part in split_scored(b, 2)]
    alpha = controller.before_step([b.direct.coefficients for b in scored],
                                   reduce_sum=reduce_sum, broadcast=broadcast)
    optimizer.zero_grad(set_to_none=True)
    for batch in scored:
        dense, relation = replay(actor, batch, alpha=alpha, **counts)
        _backward(dense+scale*relation)
    grads = [_local(p.grad) for p in actor.parameters() if p.grad is not None]
    norm2 = torch.stack([g.norm(dtype=torch.float64).square() for g in grads]).sum()
    norm = (reduce_sum(norm2) if reduce_sum else norm2).sqrt().item()
    if not math.isfinite(norm):
        raise FloatingPointError('nonfinite global gradient norm')
    for g in grads:
        g.mul_(min(1., 1/(norm+1e-6)))
    optimizer.step()
    return dict(**counts, alpha=alpha, grad_norm=norm)
