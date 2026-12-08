"""Private teacher ranking and additive credit on blind query-body targets only."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .data import frontier
from .policy import apply_query, distinct, rollout


@dataclass(frozen=True)
class Node:
    decision: object
    candidates: tuple
    teacher: tuple
    old: tuple
    reachable: tuple
    regret: float


def body_logprobs(policy, prefix, query):
    first = len(prefix.ids)
    return policy.response_logprobs(prefix.ids + query.body, tuple(range(first, first + len(query.body))))


def pair_direction(frontier_keys, original_keys, alternative_keys, alternative):
    a, b = bool(set(frontier_keys).intersection(original_keys)), bool(set(frontier_keys).intersection(alternative_keys))
    return (a, b), ((alternative, 0) if b else (0, alternative)) if a != b else None


def candidate_loss(logits, teacher, pair, kl_denominator, pair_denominator):
    t = (teacher.detach() / .25).softmax(dim=0)
    value = (t * (t.log() - logits.log_softmax(dim=0))).sum() / kl_denominator
    if pair is not None:
        win, lose = pair
        value = value + F.softplus(-(logits[win] - logits[lose])) / pair_denominator
    return value


def exact_parity(old, new):
    error = float((old - new.detach()).abs().max()) if old.numel() else 0.0
    if not math.isfinite(error) or error > 1e-4:
        raise RuntimeError(f'numerical_stop: cache-free max_abs_diff={error}')
    return error


def calibrate(current, calibrated, block, mixed, rl, pi):
    if calibrated is None and mixed and all(math.isfinite(x) and x > 0 for x in (rl, pi)):
        return rl / pi, block
    return current, calibrated


def delivery(stats, block, calibrated):
    return (stats['eligible'] > 0 and stats['active'] / stats['eligible'] >= .7
            and stats['k_zero'] > 0 and stats['k_zero_pi'] / stats['k_zero'] >= .5
            and stats['pi_updates'] >= (7 if block == 8 else 28)
            and calibrated is not None and calibrated <= 8)


@torch.no_grad()
def rank_nodes(policy, index, private, decisions, diag):
    nodes, seen = [], set()
    for d in decisions:
        original = d.proposals[0]
        candidates = distinct(d.proposals)
        diag['candidate_body_tokens'] += sum(len(q.body) for q in d.proposals[1:])
        diag['invalid_draws'] += sum(not q.valid for q in d.proposals)
        diag['duplicate_draws'] += sum(q.valid for q in d.proposals) - len(candidates)
        key = d.prefix, original.sampled
        if key in seen:
            continue
        seen.add(key)
        diag['decisions'] += 1
        known, reachable = d.prefix.seen, frontier(private, d.prefix.seen)
        supports = {s[0] for s in private['support']}
        diag['first_frontier_hits'] += len(set(reachable).intersection(d.hits))
        diag['repeat_support_hits'] += len(supports.intersection(known, d.hits))
        if not original.valid or len(candidates) < 2 or not reachable:
            continue
        passages = tuple(policy.display(k, index) for k in reachable)
        teacher = tuple(policy.verbalizer(d.prefix, passages, q.text) for q in candidates)
        old = tuple(body_logprobs(policy, d.prefix, q) for q in candidates)
        logits = torch.stack([p.mean() for p in old])
        v = logits.new_tensor(teacher)
        p, t = logits.softmax(0), (v / .25).softmax(0)
        diag['eligible'] += 1
        diag['flat_teacher_targets'] += int(max(teacher) == min(teacher))
        active = bool(torch.linalg.vector_norm((p - t).float()) > 0)
        diag['active'] += active
        if active:
            diag['supervised_body_tokens'] += sum(len(q.body) for q in candidates)
        nodes.append(Node(d, candidates, teacher, old, reachable, float(v.max() - (p * v).sum())))
    return tuple(nodes)


def fork(policy, index, nodes, domain, diag, stop_check):
    if not nodes:
        return None, None, 0, None
    node_i = max(range(len(nodes)), key=lambda i: nodes[i].regret)
    node = nodes[node_i]
    j = max(range(1, len(node.candidates)), key=lambda j: node.teacher[j])
    q = node.candidates[j]
    root, hits = apply_query(policy, node.decision.prefix, q, index, assisted=True)
    hit, pair = pair_direction(node.reachable, node.decision.hits, hits, j)
    diag[f'hit_{int(hit[0])}{int(hit[1])}'] += 1
    diag['assisted_slots'] += 1
    diag['pairs'] += pair is not None
    signed = node.teacher[j] - node.teacher[0]
    diag['teacher_delta_sum'] += signed
    if pair is not None:
        probabilities = torch.stack([p.mean() for p in node.old]).softmax(0)
        teacher_target = (probabilities.new_tensor(node.teacher) / .25).softmax(0)
        if not bool(torch.linalg.vector_norm((probabilities - teacher_target).float()) > 0):
            diag['supervised_body_tokens'] += sum(len(node.candidates[k].body) for k in pair)
    leaf = rollout(policy, index, root, (*domain, 'assisted'), forced_cost=len(q.body), stop_check=stop_check)
    return leaf, (node_i, pair) if pair is not None else None, len(q.body), dict(
        decision=node_i, candidate=j, teacher_delta=signed, hits=list(hit), regret=node.regret, pair=pair)


def backprop_tree(policy, nodes, selected, kl_denominator, pair_denominator, *, diagnostics=None):
    """Exact chain rule, streaming one candidate graph instead of retaining all prefixes."""
    parity, loss = 0., 0.
    for i, node in enumerate(nodes):
        pair = selected[1] if selected is not None and i == selected[0] else None
        l = torch.stack([p.mean() for p in node.old]).detach().requires_grad_(True)
        teacher = l.new_tensor(node.teacher)
        if diagnostics is None:
            objective = candidate_loss(l, teacher, pair, kl_denominator, pair_denominator)
            coeff, = torch.autograd.grad(objective, l)
        else:
            objective = candidate_loss(l, teacher, None, kl_denominator, pair_denominator)
            coeff, = torch.autograd.grad(objective, l)
            if torch.any(coeff != 0):
                diagnostics['active'] += 1
            if pair is not None:
                win, lose = pair
                pair_loss = F.softplus(-(l[win] - l[lose])) / pair_denominator
                pair_coeff, = torch.autograd.grad(pair_loss, l)
                coeff = coeff + pair_coeff
                objective = objective.detach() + pair_loss.detach()
            diagnostics['supervised_body_tokens'] += sum(len(q.body) for q, active in zip(node.candidates, coeff.tolist())
                                                         if active != 0)
        loss += float(objective.detach())
        for j, query in enumerate(node.candidates):
            current = body_logprobs(policy, node.decision.prefix, query)
            parity = max(parity, exact_parity(node.old[j], current))
            if coeff[j].item() != 0:
                (coeff[j] * current.mean()).backward()
                policy.stats['backward_calls'] += 1
    return parity, loss
