"""Paired-tree collection, block updates and resident blind evaluation."""
from collections import Counter
from dataclasses import dataclass
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from .bm25 import BM25
from .data import PublicQuestion, append, digest, dump, read, score
from .frontier_pi import backprop_tree, calibrate, delivery, exact_parity, fork, rank_nodes
from .policy import CONTEXT_CAP, Policy, generator, rollout, tensor_sha

ARMS = ('G0', 'G1', 'G2', 'G3')
TOKEN_LIMIT, CALL_LIMIT = 240_000, 2_400
WORST_TOKENS, WORST_CALLS = 5416, 48
DIAG = ('decisions', 'eligible', 'active', 'supervised_body_tokens', 'candidate_body_tokens', 'no_search',
        'flat_teacher_targets', 'invalid_draws', 'duplicate_draws', 'first_frontier_hits', 'repeat_support_hits',
        'pairs', 'assisted_slots', 'hit_00', 'hit_01', 'hit_10', 'hit_11', 'teacher_delta_sum',
        'k_zero', 'k_zero_pi', 'pi_updates')


@dataclass
class Spend:
    rollout_tokens: int = 0
    candidate_tokens: int = 0
    forced_query_tokens: int = 0
    calls: int = 0

    @property
    def charged(self):
        return self.rollout_tokens + self.candidate_tokens + self.forced_query_tokens

    def add(self, other):
        for k, v in vars(other).items():
            setattr(self, k, getattr(self, k) + v)

    def log(self):
        return dict(vars(self), charged=self.charged, tokens_per_call=self.charged / self.calls if self.calls else None)


def can_start(block, spend):
    if not 1 <= block <= 32:
        raise ValueError('block out of range')
    if block == 32:
        return spend.charged + WORST_TOKENS <= TOKEN_LIMIT and spend.calls + WORST_CALLS <= CALL_LIMIT
    return spend.charged < 7500 * block and spend.calls < 75 * block


def close_reason(block, spend):
    call = spend.calls > CALL_LIMIT - WORST_CALLS if block == 32 else spend.calls >= 75 * block
    token = spend.charged > TOKEN_LIMIT - WORST_TOKENS if block == 32 else spend.charged >= 7500 * block
    return 'both' if call and token else 'call' if call else 'token'


def stop_if(run):
    if (run / 'STOP').exists():
        raise InterruptedError('STOP present')


def stream(ids, train_seed):
    for epoch in range(1 << 32):
        yield from sorted(ids, key=lambda q: (digest(train_seed, epoch, q), q))


@dataclass
class Tree:
    question: PublicQuestion
    private: dict
    leaves: list
    rewards: list
    nodes: tuple
    pair: object

    @property
    def k(self):
        return sum(self.rewards)


def collect_tree(policy, index, question, private, arm, domain, stop_check, diag):
    blind_n = 3 if arm == 'G3' else 4
    tree_mode = arm in ('G1', 'G3')
    p_count = 4 if arm == 'G3' else 1
    root = policy.initial(question)
    leaves, decisions, spend = [], [], Spend()
    for slot in range(blind_n):
        slot_domain = (*domain, slot)
        starts_query = bool(slot and tree_mode and leaves[0].anchors)
        if starts_query:
            anchors = leaves[0].anchors
            anchor_rng = generator('cpu', *slot_domain, 'anchor')
            start = anchors[int(torch.randint(len(anchors), (), generator=anchor_rng))]
        else:
            start = root
        leaf = rollout(policy, index, start, slot_domain, starts_query=starts_query,
                       proposal_count=p_count, stop_check=stop_check)
        spend.rollout_tokens += len(leaf.state.targets) - len(start.targets)
        spend.calls += leaf.state.calls - start.calls
        spend.candidate_tokens += sum(len(q.sampled) for d in leaf.decisions for q in d.proposals[1:])
        decisions.extend(leaf.decisions)
        leaves.append(leaf)
    rewards = [score(leaf.answer, private)[0] for leaf in leaves]
    nodes, pair, fork_note = (), None, None
    if arm == 'G3':
        diag['no_search'] += not decisions
        nodes = rank_nodes(policy, index, private, decisions, diag)
        assisted, pair, forced, fork_note = fork(policy, index, nodes, domain, diag, stop_check)
        if assisted is not None:
            prefix = nodes[fork_note['decision']].decision.prefix
            spend.rollout_tokens += len(assisted.state.targets) - len(prefix.targets)
            spend.forced_query_tokens += forced
            spend.calls += assisted.state.calls - prefix.calls
        diag['k_zero'] += not any(rewards)
    return Tree(question, private, leaves, rewards, nodes, pair), spend, fork_note


def zscore(rewards):
    r = np.asarray(rewards, dtype=np.float64)
    return (r - r.mean()) / r.std() if np.any(r != r[0]) else np.zeros_like(r)


def advantages(a, b, across):
    inter = zscore(a + b) if across else np.zeros(len(a) + len(b))
    return zscore(a) + inter[:len(a)], zscore(b) + inter[len(a):]


def backward_rl(policy, units, arm):
    denom = sum(len(t.leaves) for p in units for t in p)
    parity, loss = 0., 0.
    for a, b in units:
        adv = advantages(a.rewards, b.rewards, arm != 'G0')
        for t, aa in zip((a, b), adv):
            for leaf, weight in zip(t.leaves, aa):
                ids, pos = leaf.state.ids, leaf.state.targets
                with torch.no_grad():
                    old = policy.response_logprobs(ids, pos)
                new = policy.response_logprobs(ids, pos)
                parity = max(parity, exact_parity(old, new))
                if new.numel() and weight != 0:
                    ratio = (new - old).exp()
                    objective = -torch.minimum(ratio * weight, ratio.clamp(.8, 1.2) * weight).mean() / denom
                    objective.backward()
                    policy.stats['backward_calls'] += 1
                    loss += float(objective.detach())
    return parity, loss


def backward_opsd(policy, index, units):
    denom = sum(len(l.state.targets) for pair in units for t in pair for l in t.leaves)
    parity, loss = 0., 0.
    for pair in units:
        for tree in pair:
            supporting = [policy.display(k, index) for k in sorted({s[0] for s in tree.private['support']})]
            base = policy.initial(tree.question)
            priv = policy.initial_text(tree.question.question + '\n\nSupporting passages:\n' + '\n'.join(supporting))
            for leaf in tree.leaves:
                ids, pos = leaf.state.ids, leaf.state.targets
                with torch.no_grad():
                    old = policy.response_logprobs(ids, pos)
                # Same cache-free score under grad/no-grad; the objective below is full-vocabulary KL.
                new = policy.response_logprobs(ids, pos)
                parity = max(parity, exact_parity(old, new))
                del new
                if pos:
                    teacher_ids = priv.ids + ids[len(base.ids):]
                    if len(teacher_ids) > CONTEXT_CAP:
                        raise RuntimeError('OPSD aligned private context exceeds common cap')
                    objective = policy.opsd(ids, pos, teacher_ids) / denom
                    objective.backward()
                    policy.stats['backward_calls'] += 1
                    loss += float(objective.detach())
    return parity, loss


def grad_sq(gradients):
    sq = [g.float().square().sum() for g in gradients if g is not None]
    return float(torch.stack(sq).sum()) if sq else 0.


def update(policy, index, optimizer, units, arm, block, scale, calibrated, diag, run, slot_id):
    params = [p for _, p in policy.params]
    uses_pi = arm in ('G3', 'G3_A', 'G3_B', 'G3_C')
    optimizer.zero_grad(set_to_none=True)
    if arm == 'G2':
        parity, loss = backward_opsd(policy, index, units)
    else:
        parity, loss = backward_rl(policy, units, arm)
    rl_grads = [p.grad for p in params]
    rl_norm = math.sqrt(grad_sq(rl_grads))
    pi_norm, pi_loss, cosine = 0., 0., None
    if uses_pi:
        trees = [t for pair in units for t in pair]
        pi_grads = [None] * len(params)
        for tree_i, tree in enumerate(trees):
            optimizer.zero_grad(set_to_none=True)
            pp, value = backprop_tree(policy, tree.nodes, tree.pair, diag['eligible'], diag['pairs'],
                                      diagnostics=diag if arm != 'G3' else None)
            parity, pi_loss = max(pp, parity), pi_loss + value
            if tree.k == 0 or getattr(tree, 'pr_tied', False):
                norm = math.sqrt(grad_sq(p.grad for p in params))
                if not math.isfinite(norm):
                    raise RuntimeError('nonfinite per-tree PI parameter gradient')
                if tree.k == 0:
                    diag['k_zero_pi'] += norm > 0
                    append(run / f'{slot_id}_k_zero_grad.jsonl', dict(block=block, tree=tree_i, question=tree.question.id,
                                                                    eligible=len(tree.nodes), fp32_lora_pi_norm=norm))
                if getattr(tree, 'pr_tied', False):
                    diag['pr_deadlock_pi'] += norm > 0
            for i, p in enumerate(params):
                if p.grad is not None:
                    if pi_grads[i] is None:
                        pi_grads[i] = p.grad
                    else:
                        pi_grads[i].add_(p.grad)
        pi_norm = math.sqrt(grad_sq(pi_grads))
        mixed = (any(0 < t.k < len(t.leaves) for t in trees) if arm == 'G3' else
                 any(len(set(a.rewards + b.rewards)) > 1 for a, b in units))
        scale, calibrated = calibrate(scale, calibrated, block, mixed, rl_norm, pi_norm)
        if rl_norm and pi_norm:
            dots = [(a * b).sum() for a, b in zip(rl_grads, pi_grads) if a is not None and b is not None]
            cosine = (float(torch.stack(dots).sum()) if dots else 0.) / (rl_norm * pi_norm)
        for p, a, b in zip(params, rl_grads, pi_grads):
            p.grad = a
            if b is not None:
                p.grad = b.mul_(scale) if a is None else a.add_(b, alpha=scale)
    if not all(math.isfinite(x) for x in (rl_norm, pi_norm, scale, loss, pi_loss)):
        raise RuntimeError('nonfinite loss or gradient')
    preclip = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
    before = tensor_sha(policy.params) if uses_pi else None
    optimizer.step()
    changed = None if before is None else tensor_sha(policy.params) != before
    diag['pi_updates'] += bool(pi_norm > 0 and scale > 0 and changed)
    return dict(rl_norm=rl_norm if arm != 'G2' else None, opsd_norm=rl_norm if arm == 'G2' else None,
                pi_norm=pi_norm, lambda_pi=scale if uses_pi else None, calibrated=calibrated, cosine=cosine,
                ratio=scale * pi_norm / rl_norm if rl_norm and uses_pi else None, params_changed=changed,
                combined_preclip_norm=preclip, objective=loss, pi_loss=pi_loss, max_abs_diff=parity)


def observe(policy, index, public, qid, domain, greedy, stop_check):
    leaf = rollout(policy, index, policy.initial(PublicQuestion(qid, public[qid])), domain,
                   greedy=greedy, stop_check=stop_check)
    return dict(id=qid, answer=leaf.answer, calls=leaf.state.calls, truncated=leaf.stop.endswith('_cap'),
                stop=leaf.stop, transcript_hash=digest(*leaf.state.ids), tokens=len(leaf.state.targets))


def train(run, cfg, arm, *, slot_id, train_seed):
    resident_start = time.monotonic()
    root = Path(cfg['index'])
    index = BM25.load(root)
    public, private = read(root / 'train_public.json'), read(root / 'train_sealed.json')
    questions = stream(public, train_seed)
    policy = Policy(cfg['model'], adapters=True, seed=train_seed)
    check = lambda: stop_if(run)
    identity = dict(policy.identity, base=cfg['model_manifest_sha256'])
    slot = dict(slot_id=slot_id, arm=arm, train_seed=train_seed)
    dump(run / f'{slot_id}_init.json', dict(**slot, pid=os.getpid(), uuid=os.environ['CUDA_VISIBLE_DEVICES'], identity=identity))
    while not (run / 'train_start.json').exists():
        check()
        time.sleep(.1)
    optimizer = torch.optim.AdamW([p for _, p in policy.params], lr=1e-5, betas=(.9, .999), eps=1e-8, weight_decay=0)
    cumulative, total = Spend(), Counter({k: 0 for k in DIAG})
    root_counts = Counter()
    scale, calibrated = 1., None
    ts = time.monotonic()
    for block in range(1, 33):
        started, stat0 = time.monotonic(), dict(policy.stats)
        units, spend = [], Spend()
        diag = Counter({k: 0 for k in DIAG})
        while can_start(block, cumulative):
            check()
            qid = next(questions)
            question = PublicQuestion(qid, public[qid])
            item, unit_spend, records = [], Spend(), []
            for t in range(2):
                tree, cost, note = collect_tree(policy, index, question, private[qid], arm,
                    (train_seed, 'train', block, qid, len(units), t), check, diag)
                item.append(tree)
                unit_spend.add(cost)
                records.append(dict(k=tree.k, blind=len(tree.leaves), cost=cost.log(), fork=note))
            if unit_spend.charged > WORST_TOKENS or unit_spend.calls > WORST_CALLS:
                raise RuntimeError(f'unit broke worst-case ledger: {unit_spend}')
            units.append(item)
            spend.add(unit_spend)
            cumulative.add(unit_spend)
            root_counts[qid] += 1
            append(run / f'{slot_id}_units.jsonl', dict(block=block, id=qid, unit=len(units), trees=records,
                                                   cumulative=cumulative.log()))
        if not units:
            raise RuntimeError(f'budget_infeasible: no complete units in block {block}')
        opt = update(policy, index, optimizer, units, arm, block, scale, calibrated, diag, run, slot_id)
        if arm == 'G3':
            scale, calibrated = opt['lambda_pi'], opt['calibrated']
        total.update(diag)
        peak = policy.memory()
        block_log = dict(block=block, spend=spend.log(), cumulative=cumulative.log(), units=len(units),
                         trees=2 * len(units), distinct_questions=len(root_counts), binding=close_reason(block, cumulative),
                         unused_tokens=max(0, 7500 * block - cumulative.charged),
                         unused_calls=max(0, 75 * block - cumulative.calls), diagnostics=dict(diag), optimization=opt,
                         model_stats={k: v - stat0[k] for k, v in policy.stats.items()}, peak_reserved_bytes=peak,
                         pi_share_charged=diag['supervised_body_tokens'] / spend.charged if spend.charged else None,
                         pi_share_candidate_body=diag['supervised_body_tokens'] / diag['candidate_body_tokens']
                         if diag['candidate_body_tokens'] else None, seconds=time.monotonic() - started)
        append(run / f'{slot_id}_blocks.jsonl', block_log)
        checkpoint = run / f'{slot_id}_latest.pt'
        temp = checkpoint.with_suffix('.pt.part')
        torch.save(dict(**slot, block=block, adapter={n: p.detach() for n, p in policy.params},
                        optimizer=optimizer.state_dict(), cumulative=cumulative.log(), calibrated=calibrated,
                        lambda_pi=scale), temp)
        temp.replace(checkpoint)
        print(slot_id, block, spend.log(), 'seconds', block_log['seconds'], flush=True)
        if arm == 'G3' and block in (8, 32):
            passed = delivery(total, block, calibrated)
            dump(run / f'{slot_id}_delivery_{block}.json', dict(passed=passed, block=block, calibrated=calibrated,
                                                           cumulative_diagnostics=dict(total)))
            if not passed:
                policy.model.save_pretrained(run / f'{slot_id}_adapter_delivery_{block}')
                raise RuntimeError(f'delivery_not_established at update {block}')
    if cumulative.charged > TOKEN_LIMIT or cumulative.calls > CALL_LIMIT:
        raise RuntimeError('hard quota exceeded')
    policy.model.save_pretrained(run / f'{slot_id}_adapter')
    dump(run / f'{slot_id}_train.json', dict(**slot, pid=os.getpid(), completed_blocks=32, spend=cumulative.log(),
        binding=close_reason(32, cumulative), root_counts=dict(root_counts), diagnostics=dict(total),
        model_stats=policy.stats, peak_reserved_bytes=policy.memory(), wall_seconds=time.monotonic() - ts,
        final_adapter_sha256=tensor_sha(policy.params)))
    # Delete training annotations before loading public evaluation prompts. Scoring happens after generation.
    del private, units, tree, item, optimizer
    eval_run(run, cfg, slot_id, policy, index, resident_start)


def eval_run(run, cfg, slot_id, policy, index, resident_start):
    root = Path(cfg['index'])
    public = read(root / 'dev_public.json')
    main, hard = read(root / 'main_panel.json'), read(run / 'hard_panel.json')['ids']
    started, stat0 = time.monotonic(), dict(policy.stats)
    check = lambda: stop_if(run)
    out = []
    for panel, ids in (('main', main), ('hard', hard)):
        for qid in ids:
            check()
            result = observe(policy, index, public, qid, (cfg['panel_seed'], 'eval', panel, qid), True, check)
            result['panel'] = panel
            out.append(result)
            append(run / f'{slot_id}_blind_predictions.jsonl', result)
    sealed = read(root / 'dev_sealed.json')
    for rec in out:
        rec['em'], rec['f1'] = score(rec['answer'], sealed[rec['id']])
        append(run / f'{slot_id}_predictions.jsonl', rec)
    dump(run / f'{slot_id}_eval.json', dict(pid=os.getpid(), main=len(main), hard=len(hard), stages=['train', 'eval'],
                                      model_stats={k: v - stat0[k] for k, v in policy.stats.items()},
                                      wall_seconds=time.monotonic() - started,
                                      resident_gpu_hours=(time.monotonic() - resident_start) / 3600,
                                      peak_reserved_bytes=policy.memory()))
