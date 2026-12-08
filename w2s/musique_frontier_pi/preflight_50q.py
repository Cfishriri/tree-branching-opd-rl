"""Paired MuSiQue V2 diagnostics on 50 training questions, without updates."""
from dataclasses import dataclass, field
from math import exp, fsum, isfinite
import re
from statistics import mean, median, pstdev
import time

import torch

from .bm25 import BM25
from .data import digest, read, score
from .policy import (ACTOR_CAP, CALL_CAP, CLOSE, CONTEXT_CAP, LOGIT_ROWS, QUERY_CAP, STEP_CAP,
                     Policy, State, apply_query, distinct, generator, parse_query)
from .v2 import TEACHER_QUESTION, remaining_support, teacher_evidence
from .v2_config import MODEL, SEED, V2_PROTOCOL_SHA

STRATEGIES = ('strategy_a_first_miss', 'strategy_b_first_two_misses')
MODES = ('U(c)', 'U_title(c)')
TRUNK_BATCH, TEACHER_BATCH = 16, 16
ANSWER = re.compile(r'<answer>([^<>]*)</answer>', re.S)
THINK_ACTION = re.compile(r'^\s*<think>(?:(?!</?think>).)*</think>\s*<(?:search|answer)>', re.S)


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def train_ids(public):
    ids = sorted(public, key=lambda q: (digest(SEED, 0, q), q))[:50]
    if len(ids) != 50:
        raise ValueError('50 distinct training questions required')
    return ids


def padded(policy, sequences):
    width = max(map(len, sequences))
    if width > CONTEXT_CAP:
        raise ValueError(f'input exceeds the {CONTEXT_CAP}-token context cap')
    mask = policy.input_tensor([[0] * (width - len(s)) + [1] * len(s) for s in sequences])
    ids = policy.input_tensor([[policy.tok.pad_token_id] * (width - len(s)) + list(s) for s in sequences])
    return ids, mask, (mask.cumsum(1) - 1).clamp_min(0)


class BatchDecode:
    def __init__(self, policy, sequences, domain):
        self.policy = policy
        self.rng = generator(policy.device, SEED, 'preflight', *domain)
        ids, self.mask, positions = padded(policy, sequences)
        self.position = self.mask.sum(1, keepdim=True)
        self.forward(ids, positions, None)

    def forward(self, ids, positions, cache):
        result = self.policy.decoder(input_ids=ids, attention_mask=self.mask, position_ids=positions,
                                     past_key_values=cache, use_cache=True)
        self.cache, self.next = result.past_key_values, result.last_hidden_state[:, -1].contiguous()

    def sample(self):
        ids, logps = [], []
        for states in self.next.split(LOGIT_ROWS):
            logits = self.policy.logits(states)
            # Exponential race draws one categorical sample per row at T=1.
            noise = torch.empty_like(logits).exponential_(generator=self.rng).log_()
            choice = (logits - noise).argmax(1, keepdim=True)
            ids.append(choice[:, 0])
            logps.append(logits.gather(1, choice)[:, 0] - logits.logsumexp(1))
        return torch.stack((torch.cat(ids), torch.cat(logps)), dim=1).tolist()

    def feed(self, draws):
        ids = self.policy.input_tensor([[int(token)] for token, _ in draws])
        self.mask = torch.cat((self.mask, torch.ones_like(ids)), dim=1)
        self.forward(ids, self.position, self.cache)
        self.position += 1


@dataclass
class Trunk:
    qid: str
    state: State
    answer: str | None = None
    stop: str | None = None
    raw_misses: int = 0
    misses: list = field(default_factory=list)
    steps: list = field(default_factory=list)


@dataclass
class Action:
    cap: int
    tokens: list = field(default_factory=list)
    body_logps: list = field(default_factory=list)
    query_start: int | None = None


def advance(policy, index, gold, trunk, step, draw):
    token, logp = int(draw[0]), draw[1]
    step.tokens.append(token)
    text = None
    n = len(step.tokens)
    if step.query_start is not None:
        body_ids = step.tokens[step.query_start:]
        step.body_logps.append(logp)
        if n < step.cap and len(body_ids) < QUERY_CAP and token not in policy.eos and not policy.decode(body_ids).endswith(CLOSE):
            return False
        query = parse_query(policy, body_ids)
        prefix = trunk.state.insert(step.tokens[:step.query_start], actor=True)
        trunk.state, hits = apply_query(policy, prefix, query, index)
        if not query.valid:
            trunk.stop = 'invalid_query'
        else:
            keys = remaining_support(gold, prefix.seen)
            if keys and not set(keys).intersection(hits):
                trunk.raw_misses += 1
                if trunk.raw_misses <= 2:
                    trunk.misses.append((prefix, keys, query, mean(step.body_logps[:len(query.body)]),
                                         step.cap - step.query_start))
    else:
        text = policy.decode(step.tokens)
        if token in policy.eos:
            trunk.stop = 'eos'
        elif '</answer>' in text:
            match = ANSWER.search(text)
            trunk.answer = match[1].strip() or None if match else None
            trunk.stop = 'answer' if trunk.answer else 'invalid_answer'
        elif text.endswith('<search>') and trunk.state.calls >= CALL_CAP:
            trunk.stop = 'call_cap'
        elif n == step.cap:
            trunk.stop = 'step_cap' if step.cap == STEP_CAP else 'trajectory_or_context_cap'
        else:
            if text.endswith('<search>'):
                step.query_start = n
            return False
        trunk.state = trunk.state.insert(step.tokens, actor=True)
    if text is None:
        text = policy.decode(step.tokens)
    tags = text.count('<think>') + text.count('</think>')
    clean = tags == 2 and bool(THINK_ACTION.match(text))
    trunk.steps.append(dict(tokens=n, truncated=n == STEP_CAP and (trunk.stop in ('step_cap', 'invalid_query')
                            or (step.query_start is not None and not query.closed)),
                            generated_think=bool(tags), malformed_think=bool(tags) and not clean, think_action=clean))
    return True


def rollouts(policy, index, public, private, ids, check):
    gold = {qid: {key for key, _ in private[qid]['support']} for qid in ids}
    trunks = [Trunk(qid, policy.initial_text(public[qid])) for qid in ids]
    for chunk in batches(trunks, TRUNK_BATCH):
        active = chunk
        turn = 0
        while active:
            check()
            steps = [Action(min(STEP_CAP, ACTOR_CAP - len(t.state.targets), CONTEXT_CAP - len(t.state.ids)))
                     for t in active]
            pairs = [(t, step) for t, step in zip(active, steps) if step.cap > 0]
            if not pairs:
                break
            active, steps = zip(*pairs)
            live = BatchDecode(policy, [t.state.ids for t in active], (chunk[0].qid, turn, 'trunk'))
            done = [False] * len(active)
            for token_step in range(max(s.cap for s in steps)):
                if token_step % 32 == 0:
                    check()
                draws = live.sample()
                for i, (trunk, step, draw) in enumerate(zip(active, steps, draws)):
                    if not done[i]:
                        done[i] = advance(policy, index, gold[trunk.qid], trunk, step, draw)
                if all(done):
                    break
                live.feed(draws)
            del live
            active = [t for t in active if t.stop is None]
            turn += 1
    return trunks


def candidate_pools(policy, index, trunks, check):
    ranked = [(t.qid, rank, miss) for t in trunks for rank, miss in enumerate(t.misses, 1)]
    nodes = []
    for chunk in batches(ranked, TRUNK_BATCH // 3):
        check()
        prefixes = [prefix.ids for _, _, (prefix, *_) in chunk for _ in range(3)]
        caps = [min(QUERY_CAP, cap) for _, _, (*_, cap) in chunk for _ in range(3)]
        live = BatchDecode(policy, prefixes, (chunk[0][0], chunk[0][1], 'candidates'))
        draws, logps, done = ([[] for _ in prefixes], [[] for _ in prefixes], [False] * len(prefixes))
        for step in range(max(caps)):
            tokens = live.sample()
            for i, (token, logp) in enumerate(tokens):
                if not done[i]:
                    draws[i].append(int(token))
                    logps[i].append(logp)
                    done[i] = (step + 1 == caps[i] or int(token) in policy.eos
                               or policy.decode(draws[i]).endswith(CLOSE))
            if all(done):
                break
            live.feed(tokens)
        del live
        for j, (qid, rank, (prefix, keys, original, original_lp, _)) in enumerate(chunk):
            proposals = [parse_query(policy, sampled) for sampled in draws[3 * j:3 * j + 3]]
            pool = distinct((original, *proposals))
            if len(pool) < 2:
                continue
            values = [original_lp, *(mean(logps[3 * j + proposals.index(q)][:len(q.body)]) for q in pool[1:])]
            hits = tuple(bool(set(keys).intersection(index.top3(q.text))) for q in pool)
            if hits[0] or not all(isfinite(v) for v in values):
                raise RuntimeError('invalid candidate pool or blind log probabilities')
            nodes.append(dict(qid=qid, rank=rank, prefix=prefix, keys=keys, pool=pool, hits=hits, blind=values))
    return nodes


def score_pools(policy, index, nodes, check):
    _, verbalizers = policy.teacher_prompt(State(policy.encode('public prefix')), (), 'query',
                                           TEACHER_QUESTION, 'remaining support passages')
    columns = policy.head[policy.input_tensor(verbalizers)]
    for node in nodes:
        node['teacher'] = {}
        node['teacher_ms'] = {}
    for mode in MODES:
        titles = mode == MODES[1]
        label = 'remaining support titles' if titles else 'remaining support passages'
        for chunk in batches(nodes, TEACHER_BATCH // 4):
            check()
            prompts = []
            for node in chunk:
                evidence = teacher_evidence(policy, index, node['keys'], titles)
                for query in node['pool']:
                    ids, ids_yes_no = policy.teacher_prompt(node['prefix'], evidence, query.text, TEACHER_QUESTION, label)
                    if ids_yes_no != verbalizers:
                        raise RuntimeError('teacher verbalizer changed across prompt boundaries')
                    prompts.append(ids)
            ids, mask, positions = padded(policy, prompts)
            start = time.perf_counter()
            hidden = policy.decoder(input_ids=ids, attention_mask=mask, position_ids=positions,
                                    use_cache=False).last_hidden_state[:, -1].float()
            probabilities = (hidden @ columns.T).softmax(1)[:, 0].tolist()
            elapsed_ms = (time.perf_counter() - start) * 1000 / len(chunk)
            offset = 0
            for node in chunk:
                n = len(node['pool'])
                node['teacher'][mode] = probabilities[offset:offset + n]
                node['teacher_ms'][mode] = elapsed_ms
                offset += n
    return dict(zip(('Yes', 'No'), verbalizers))


def average(values):
    values = list(values)
    return mean(values) if values else None


def pool_metrics(nodes):
    oracle = [n for n in nodes if any(n['hits'])]
    metrics = dict(eligible_misses=len(nodes), oracle_hitting_pools=len(oracle),
                   oracle_hit_at_4=average(any(n['hits']) for n in nodes),
                   random_alternative_expectation=average(sum(n['hits'][1:]) / len(n['hits'][1:]) for n in oracle))
    for mode in MODES:
        rows = []
        for n in nodes:
            v = n['teacher'][mode]
            alt = max(range(1, len(v)), key=v.__getitem__)
            weights = [exp(x - max(n['blind'])) for x in n['blind']]
            maximum = max(v)
            rows.append(dict(hit=n['hits'][alt], oracle=any(n['hits']), spread=maximum - min(v),
                             regret=maximum - fsum(w * s for w, s in zip(weights, v)) / fsum(weights),
                             delta=v[alt] - v[0], original_best=v[0] == maximum))
        values = [v for n in nodes for v in n['teacher'][mode]]
        metrics[mode] = dict(teacher_precision=average(r['hit'] for r in rows if r['oracle']),
                            unconditional_hit_rate=average(r['hit'] for r in rows), score_mean=average(values),
                            score_std=pstdev(values) if values else None, mean_spread=average(r['spread'] for r in rows),
                            mean_regret=average(r['regret'] for r in rows), mean_delta=average(r['delta'] for r in rows),
                            original_best_rate=average(r['original_best'] for r in rows),
                            flat_target_rate=average(r['spread'] < .05 for r in rows),
                            teacher_prefill_ms_per_node=average(n['teacher_ms'][mode] for n in nodes))
    return metrics


def length_metrics(trunks, em):
    steps = [s for t in trunks for s in t.steps]
    tokens = sorted(s['tokens'] for s in steps)
    rank = .9 * (len(tokens) - 1)
    lo, hi = int(rank), min(int(rank) + 1, len(tokens) - 1)
    return dict(steps=len(steps), mean_step_tokens=mean(tokens), median_step_tokens=median(tokens),
                p90_step_tokens=tokens[lo] + (rank - lo) * (tokens[hi] - tokens[lo]), max_step_tokens=max(tokens),
                step_256_truncation_rate=average(s['truncated'] for s in steps),
                steps_at_256=sum(n == STEP_CAP for n in tokens),
                mean_trajectory_tokens=average(sum(s['tokens'] for s in t.steps) for t in trunks),
                mean_search_calls=average(t.state.calls for t in trunks), blind_trunk_em=average(em),
                any_raw_miss_given_wrong=average(t.raw_misses > 0 for t, hit in zip(trunks, em) if not hit),
                generated_think_rate=average(s['generated_think'] for s in steps),
                think_leakage_rate=average(s['malformed_think'] for s in steps),
                think_action_format_rate=average(s['think_action'] for s in steps), teacher_generated_think_tokens=0)


def print_summary(report):
    def render(value):
        return 'n/a' if value is None else f'{value:.5g}'

    print('\nMetric                                  A full     A titles     B full     B titles')
    a, b = (report[key] for key in STRATEGIES)
    for key in ('eligible_misses', 'oracle_hitting_pools', 'oracle_hit_at_4', 'random_alternative_expectation'):
        print(f'{key:38} {render(a[key]):>10} {render(a[key]):>11} {render(b[key]):>10} {render(b[key]):>11}')
    for key in a[MODES[0]]:
        values = ' '.join(f'{render(m[mode][key]):>10}' for m in (a, b) for mode in MODES)
        print(f'{key:38} {values}')
    print('\nTrunk diagnostic                           Value')
    for key, value in report['length_and_format'].items():
        print(f'{key:38} {render(value):>10}')
    print(f'{"wall_seconds":38} {render(report["wall_seconds"]):>10}', flush=True)


@torch.inference_mode()
def run(index_path, check, started):
    if torch.cuda.device_count() != 1 or 'A800' not in torch.cuda.get_device_name(0):
        raise RuntimeError('exactly one visible A800 is required')
    public, private = (read(index_path / f'train_{part}.json') for part in ('public', 'sealed'))
    ids = train_ids(public)
    index = BM25.load(index_path)
    check()
    policy = Policy(MODEL, adapters=False, seed=SEED, capture_identity=False)
    if policy.params or policy.head.requires_grad or policy.head.dtype != torch.float32:
        raise RuntimeError('preflight requires frozen weights and the frozen FP32 head')
    print('Frozen Qwen3-8B loaded. Running 50 train trunks.', flush=True)
    trunks = rollouts(policy, index, public, private, ids, check)
    nodes = candidate_pools(policy, index, trunks, check)
    print(f'Trunks finished. Scoring {len(nodes)} eligible counterfactual pools.', flush=True)
    verbalizers = score_pools(policy, index, nodes, check)
    em = [score(t.answer, private[t.qid])[0] for t in trunks]
    return dict(model=MODEL, protocol_sha256=V2_PROTOCOL_SHA, seed=SEED, split='train', ids=ids,
                enable_thinking=False, temperature=1.0, step_cap=STEP_CAP, search_call_cap=CALL_CAP,
                context_cap=CONTEXT_CAP, query_body_cap=QUERY_CAP, trajectory_cap=ACTOR_CAP, weight_updates=0,
                teacher_verbalizer_ids=verbalizers, peak_reserved_bytes=policy.memory(),
                strategy_a_first_miss=dict(raw_triggered_misses=sum(t.raw_misses > 0 for t in trunks),
                                          **pool_metrics([n for n in nodes if n['rank'] == 1])),
                strategy_b_first_two_misses=dict(raw_triggered_misses=sum(min(2, t.raw_misses) for t in trunks),
                                                **pool_metrics(nodes)),
                length_and_format=length_metrics(trunks, em), wall_seconds=time.monotonic() - started)
