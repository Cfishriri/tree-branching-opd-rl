"""De-DAG lazy-miss paired trees and fixed-question resident training."""
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import torch

from .bm25 import BM25
from .data import PublicQuestion, append, digest, dump, normalize, read, score
from .frontier_pi import Node, body_logprobs, delivery
from .policy import CONTEXT_CAP, Policy, apply_query, distinct, generator, proposals, rollout, tensor_sha
from .trainer import DIAG, Spend, Tree, eval_run, stop_if, update
from .v2_config import BLOCKS, QUESTIONS_PER_BLOCK, SEED

TEACHER_QUESTION = ('Would the query retrieve at least one of these remaining support documents among the top three '
                    'lexical BM25 search results? Answer Yes or No.')


@dataclass
class V2Tree(Tree):
    em: list

    @property
    def k(self):
        return sum(self.em)

    @property
    def pr_tied(self):
        return len(set(self.rewards)) == 1


def remaining_support(gold, seen):
    return tuple(sorted(gold.difference(seen), key=lambda key: (digest(key), key)))


def teacher_evidence(policy, index, keys, title_only):
    evidence = []
    for key in keys:
        title, body = index.documents[key]
        if title_only:
            evidence.append(title)
        else:
            evidence.append(title + '\n' + policy.decode(policy.encode(body)[:128]))
    return tuple(evidence)


def process_reward(em, retrieved, gold):
    return em + .5 * len(gold.intersection(retrieved)) / len(gold)


def question_blocks(ids):
    count = BLOCKS * QUESTIONS_PER_BLOCK
    ordered = sorted(ids, key=lambda q: (digest(SEED, 0, q), q))[:count]
    if len(set(ordered)) != count:
        raise ValueError('256 distinct training questions required')
    return [ordered[i:i + QUESTIONS_PER_BLOCK] for i in range(0, count, QUESTIONS_PER_BLOCK)]


def account_rollout(spend, diag, leaf, start, prior=()):
    spend.rollout_tokens += len(leaf.state.targets) - len(start.targets)
    spend.calls += leaf.state.calls - start.calls
    diag['decisions'] += len(leaf.decisions)
    seen = set(prior)
    for decision in leaf.decisions:
        if decision.hits:
            key = normalize(decision.proposals[0].text)
            diag['repeat_calls'] += key in seen
            seen.add(key)


@torch.no_grad()
def collect_tree(policy, index, question, private, arm, domain, stop_check, diag):
    gold = {support[0] for support in private['support']}
    start = policy.initial(question)
    trunk = rollout(policy, index, start, (*domain, 'trunk'), stop_check=stop_check)
    spend, leaves, misses, nodes = Spend(), [trunk], [], []
    account_rollout(spend, diag, trunk, start)
    diag['no_search'] += not trunk.decisions
    for turn, decision in enumerate(trunk.decisions):
        if not decision.proposals[0].valid:
            continue
        keys = remaining_support(gold, decision.prefix.seen)
        if set(keys).intersection(decision.hits):
            diag['trunk_hits'] += 1
        elif keys:
            misses.append((turn, decision, keys))
    diag['raw_misses'] += len(misses)
    misses = misses[:1 if arm == 'G3_A' else 2]
    diag['triggered_misses'] += len(misses)
    anchor, pair, note = None, None, None
    if arm == 'G1_PR' and misses:
        rng = generator('cpu', *domain, 'anchor')
        anchor = misses[int(torch.randint(len(misses), (), generator=rng))][:2]
    elif arm != 'G1_PR':
        for turn, decision, keys in misses:
            stop_check()
            draws = proposals(policy, decision.prefix, (*domain, 'extra', turn), 3)
            spend.candidate_tokens += sum(len(query.sampled) for query in draws)
            diag['candidate_body_tokens'] += sum(len(query.body) for query in draws)
            pool = distinct(decision.proposals[:1] + draws)
            diag['invalid_draws'] += sum(not q.valid for q in draws)
            diag['duplicate_draws'] += 1 + sum(q.valid for q in draws) - len(pool)
            if len(pool) < 2:
                continue
            title_only = arm == 'G3_C'
            evidence = teacher_evidence(policy, index, keys, title_only)
            teacher = tuple(policy.verbalizer(decision.prefix, evidence, q.text, instruction=TEACHER_QUESTION,
                            evidence_label='remaining support titles' if title_only else 'remaining support passages')
                            for q in pool)
            old = tuple(body_logprobs(policy, decision.prefix, q).float() for q in pool)
            logits = torch.stack([lp.mean() for lp in old])
            v = logits.new_tensor(teacher)
            p = logits.softmax(0)
            diag['eligible'] += 1
            diag['flat_teacher_targets'] += max(teacher) == min(teacher)
            nodes.append((turn, Node(decision, pool, teacher, old, keys, float(v.max() - (p * v).sum()))))
        if nodes:
            selected = max(range(len(nodes)), key=lambda n: nodes[n][1].regret)
            turn, node = nodes[selected]
            anchor = (turn, node.decision)

    if anchor is not None:
        turn, decision = anchor
        prefix = decision.prefix
        prior = [normalize(d.proposals[0].text) for d in trunk.decisions[:turn] if d.hits]
        note = dict(turn=turn, raw_miss=True, eligible_turns=[t for t, _ in nodes])
        for sibling in range(3 if arm == 'G1_PR' else 2):
            leaf = rollout(policy, index, prefix, (*domain, 'sibling', sibling), starts_query=True,
                           stop_check=stop_check)
            leaves.append(leaf)
            account_rollout(spend, diag, leaf, prefix, prior)
        if nodes:
            j = max(range(1, len(node.candidates)), key=lambda k: node.teacher[k])
            query = node.candidates[j]
            forced, hits = apply_query(policy, prefix, query, index, assisted=True)
            repair = bool(set(node.reachable).intersection(hits))
            delta = node.teacher[j] - node.teacher[0]
            if forced.calls != prefix.calls + 1:
                raise RuntimeError('forced alternative must execute exactly one logical BM25 call')
            if repair:
                pair = (selected, (j, 0))
                diag['pairs'] += 1
            diag[f'hit_0{int(repair)}'] += 1
            diag['teacher_delta_sum'] += delta
            diag['teacher_bm25_sign_disagreements'] += ((delta > 0) - (delta < 0)) != int(repair)
            key = normalize(query.text)
            diag['repeat_calls'] += key in prior
            diag['assisted_slots'] += 1
            spend.forced_query_tokens += min(len(query.body) + len(policy.close_ids), CONTEXT_CAP - len(prefix.ids))
            spend.calls += 1
            assisted = rollout(policy, index, forced, (*domain, 'assisted'), forced_cost=len(query.body),
                               stop_check=stop_check)
            diag['assisted_calls'] += assisted.state.calls - prefix.calls
            account_rollout(spend, diag, assisted, forced, (*prior, key))
            note.update(candidate=j, regret=node.regret, teacher_delta=delta, repair=repair)

    em = [int(score(leaf.answer, private)[0]) for leaf in leaves]
    rewards = [process_reward(outcome, leaf.state.seen, gold) for outcome, leaf in zip(em, leaves)]
    tree = V2Tree(question, private, leaves, rewards, tuple(n for _, n in nodes), pair, em)
    diag['k_zero'] += tree.k == 0
    diag['pr_deadlock'] += tree.pr_tied
    return tree, spend, note


def cost(spend, diagnostics, stats, seconds):
    r, c, f = spend.rollout_tokens, spend.candidate_tokens, spend.forced_query_tokens
    assisted = diagnostics['assisted_calls']
    return {'R': r, 'C': c, 'F': f, 'total_charged_tokens': spend.charged,
            'C/R': c / r if r else None, '(C+F)/R': (c + f) / r if r else None,
            '(C+F)/(R+C+F)': (c + f) / spend.charged if spend.charged else None,
            'physical_decode_tokens': stats['physical_decode'], 'teacher_prefill_tokens': stats['teacher_tokens'],
            'teacher_forward_calls': stats['teacher_forwards'], 'total_bm25_calls': spend.calls,
            'blind_bm25_calls': spend.calls - assisted, 'assisted_bm25_calls': assisted,
            'wall_seconds': seconds, 'gpu_hours': seconds / 3600}


def rate(n, d):
    return n / d if d else None


def readouts(diag, calls):
    return dict(hit_00=diag['hit_00'], hit_01=diag['hit_01'],
                repair_01_rate=rate(diag['hit_01'], diag['assisted_slots']),
                teacher_bm25_sign_disagreement_rate=rate(diag['teacher_bm25_sign_disagreements'], diag['assisted_slots']),
                repeat_call_rate=rate(diag['repeat_calls'], calls), k_zero=diag['k_zero'],
                k_zero_pi=diag['k_zero_pi'], pr_deadlock=diag['pr_deadlock'], pr_deadlock_pi=diag['pr_deadlock_pi'],
                paired_pr_deadlock=diag['paired_pr_deadlock'], active_kl_rate=rate(diag['active'], diag['eligible']),
                k_zero_pi_rate=rate(diag['k_zero_pi'], diag['k_zero']), pi_updates=diag['pi_updates'])


def restore_training(run, source, checkpoint, slot, schedule, policy, optimizer):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    block = ckpt['block']
    if any(ckpt[key] != value for key, value in slot.items()) or not 0 < block < len(schedule):
        raise ValueError('Checkpoint identity or block does not match this training slot')
    adapter = ckpt['adapter']
    if set(adapter) != {name for name, _ in policy.params} or any(
            adapter[name].shape != param.shape or adapter[name].dtype != param.dtype for name, param in policy.params):
        raise ValueError('Checkpoint adapter does not match policy parameters')
    slot_id = slot['slot_id']
    paths = [run / f'{slot_id}_{suffix}.jsonl' for suffix in ('blocks', 'units')]
    history = []
    for path in paths:
        with (source / path.name).open(encoding='utf-8') as stream:
            rows = []
            for line in stream:
                if not line.endswith('\n'):
                    break
                row = json.loads(line)
                if row['block'] > block:
                    break
                rows.append(row)
            history.append(rows)
    blocks, units = history
    if ([(r['block'], r['ids']) for r in blocks] != list(enumerate(schedule[:block], 1)) or
            [(r['block'], r['id']) for r in units] != [(i, q) for i, ids in enumerate(schedule[:block], 1) for q in ids]):
        raise ValueError('Checkpoint is missing the matching ordered training ledger prefix')
    prior = ckpt['cost_benefit']
    spend = Spend(prior['R'], prior['C'], prior['F'], prior['total_bm25_calls'])
    for key in ('R', 'C', 'F', 'total_bm25_calls', 'physical_decode_tokens', 'teacher_prefill_tokens',
                'teacher_forward_calls'):
        if sum(row['cost_benefit'][key] for row in blocks) != prior[key]:
            raise ValueError(f'Checkpoint cost disagrees with training ledger: {key}')
    total = Counter({k: 0 for k in DIAG})
    for row in blocks:
        total.update(row['diagnostics'])
    if total['assisted_calls'] != prior['assisted_bm25_calls']:
        raise ValueError('Checkpoint assisted calls disagree with training ledger')
    with torch.no_grad():
        for name, param in policy.params:
            param.copy_(adapter[name])
    optimizer.load_state_dict(ckpt['optimizer'])
    policy.stats.update(physical_decode=prior['physical_decode_tokens'], teacher_tokens=prior['teacher_prefill_tokens'],
                        teacher_forwards=prior['teacher_forward_calls'])
    for path, rows in zip(paths, history):
        with path.open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    return block, spend, total, ckpt['lambda_pi'], ckpt['calibrated'], prior


def train(run, cfg, arm, *, slot_id, train_seed, resume_checkpoint=None, resume_history=None):
    resident_start = time.monotonic()
    root = Path(cfg['index'])
    index = BM25.load(root)
    public, private = read(root / 'train_public.json'), read(root / 'train_sealed.json')
    schedule = question_blocks(public)
    policy = Policy(cfg['model'], adapters=True, seed=train_seed)
    check = lambda: stop_if(run)
    slot = dict(slot_id=slot_id, arm=arm, train_seed=train_seed)
    ready = dict(**slot, pid=os.getpid(), uuid=os.environ['CUDA_VISIBLE_DEVICES'],
         identity=dict(policy.identity, base=cfg['model_manifest_sha256'], teacher_prompt=digest(TEACHER_QUESTION)),
         schedule_sha256=digest(*schedule))
    dump(run / f'{slot_id}_init.json', ready)
    while not (run / 'train_start.json').exists():
        check()
        time.sleep(.1)
    check()
    frozen = read(run / 'train_start.json')
    identity = dict(ready['identity'])
    if (identity.pop('adapter') != frozen['initial_adapter_sha256'] or identity != frozen['identity'] or
            ready['schedule_sha256'] != frozen['schedule_sha256']):
        raise ValueError('Initialization differs from the frozen V2 training gate')
    optimizer = torch.optim.AdamW([p for _, p in policy.params], lr=1e-5, betas=(.9, .999), eps=1e-8, weight_decay=0)
    cumulative, total = Spend(), Counter({k: 0 for k in DIAG})
    scale, calibrated = 1., None
    first_block, prior_seconds, resume = 0, 0., {}
    if resume_checkpoint is not None:
        source = Path(resume_history) if resume_history is not None else Path(resume_checkpoint).parent
        first_block, cumulative, total, scale, calibrated, prior = restore_training(
            run, source, resume_checkpoint, slot, schedule, policy, optimizer)
        prior_seconds = prior['wall_seconds']
        resume = dict(resumed_from_block=first_block, prior_cost_benefit=prior)
    started = time.monotonic()
    for block, ids in enumerate(schedule[first_block:], first_block + 1):
        block_start, stats0 = time.monotonic(), dict(policy.stats)
        units, spend, diag = [], Spend(), Counter({k: 0 for k in DIAG})
        for qid in ids:
            check()
            question = PublicQuestion(qid, public[qid])
            trees, records = [], []
            for i in range(2):
                tree, tree_spend, note = collect_tree(policy, index, question, private[qid], arm,
                    (train_seed, 'train', block, qid, i), check, diag)
                trees.append(tree)
                spend.add(tree_spend)
                records.append(dict(k=tree.k, blind=len(tree.leaves), rewards=tree.rewards,
                                    pr_tied=tree.pr_tied, spend=tree_spend.log(), fork=note))
            diag['paired_pr_deadlock'] += len(set(trees[0].rewards + trees[1].rewards)) == 1
            units.append(trees)
            append(run / f'{slot_id}_units.jsonl', dict(block=block, id=qid, trees=records))
        opt = update(policy, index, optimizer, units, arm, block, scale, calibrated, diag, run, slot_id)
        if arm != 'G1_PR':
            scale, calibrated = opt['lambda_pi'], opt['calibrated']
        total.update(diag)
        cumulative.add(spend)
        peak = policy.memory()
        block_seconds = time.monotonic() - block_start
        block_cost = cost(spend, diag, {k: v - stats0[k] for k, v in policy.stats.items()}, block_seconds)
        append(run / f'{slot_id}_blocks.jsonl', dict(block=block, ids=ids, trees=2 * len(ids),
               seconds=block_seconds, cost_benefit=block_cost, diagnostics=dict(diag), optimization=opt,
               readouts=readouts(diag, spend.calls), peak_reserved_bytes=peak))
        checkpoint = run / f'{slot_id}_latest.pt'
        temp = checkpoint.with_suffix('.pt.part')
        torch.save(dict(**slot, block=block, adapter={n: p.detach() for n, p in policy.params},
                        optimizer=optimizer.state_dict(), cost_benefit=cost(cumulative, total, policy.stats,
                        prior_seconds + time.monotonic() - started), lambda_pi=scale, calibrated=calibrated), temp)
        temp.replace(checkpoint)
        print(slot_id, block, block_cost, flush=True)
        if arm != 'G1_PR' and block in (8, 32):
            passed = delivery(total, block, calibrated)
            dump(run / f'{slot_id}_delivery_{block}.json', dict(passed=passed, block=block, calibrated=calibrated,
                 cumulative_diagnostics=dict(total), **readouts(total, cumulative.calls)))
            if not passed:
                dump(run / f'{slot_id}_delivery_gate_failed.json', dict(block=block, retry=False, pid=os.getpid()))
                break
    failed = (run / f'{slot_id}_delivery_gate_failed.json').exists()
    policy.model.save_pretrained(run / f'{slot_id}_adapter')
    dump(run / f'{slot_id}_train.json', dict(**slot, pid=os.getpid(), completed_blocks=block,
         status='delivery_gate_failed' if failed else 'completed', schedule_sha256=digest(*schedule),
         cost_benefit=cost(cumulative, total, policy.stats, prior_seconds + time.monotonic() - started),
         diagnostics=dict(total), readouts=readouts(total, cumulative.calls),
         peak_reserved_bytes=policy.memory(), final_adapter_sha256=tensor_sha(policy.params), **resume))
    # Update 32 has completed its budget and can still supply the frozen blind evaluation.
    if failed and block == 8:
        return
    del private, units, trees, tree, optimizer
    eval_run(run, cfg, slot_id, policy, index, resident_start)
