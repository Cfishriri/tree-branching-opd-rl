"""Public service catalogues. The hidden row index is never part of model input."""
from dataclasses import dataclass
from hashlib import sha256
import random
import re

import numpy as np


NAMES = ('amber birch coral dawn elm fern glen haze iris jade kite lime maple navy '
         'opal pine quartz rose sage teal umber violet willow zinc arch bay cedar drift '
         'east frost gold hill ivory juniper lake moss north oak pearl reed sky tide').split()
PARTITIONS = ((0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0))
KINDS = ('useful', 'useful', 'useful', 'useful', 'expensive', 'expensive', 'known', 'irrelevant')
SPLITS = ('train', 'dev', 'curve', 'test')


@dataclass(frozen=True)
class Case:
    cluster: str
    view: int
    tier: str
    kind: str
    names: tuple
    outputs: tuple  # [query][world], two balanced binary observations
    answers: tuple  # correct terminal command in each possible world
    costs: tuple
    tokens: tuple
    order: tuple  # displayed letter -> canonical command (execute 0/1, query 0/1)
    rows: tuple
    aliases: tuple
    relays: tuple
    directory: tuple

    def command(self, canonical):
        return 'ABCD'[self.order.index(canonical)]

    def public(self):
        ops = [f'send to {self.aliases[a]}' for a in range(2)]
        ops += [f'read {self.aliases[q+2]} for {self.costs[q]:.2f}' for q in range(2)]
        options = '; '.join(f'{letter}: {ops[i]}' for letter, i in zip('ABCD', self.order))
        info = []
        for w in self.rows:
            x, y = (self.tokens[q][self.outputs[q][w]] for q in range(2))
            dest = self.aliases[self.answers[w]]
            if self.tier == 'T1':
                info.append(f'{self.names[w]} | {x} | {y} | {dest}')
            elif self.tier == 'T2':
                info.append(f'{self.names[w]}: {x} and {y}, via {self.relays[w]}.')
            else:
                info.append(f'{self.names[w]} uses {self.relays[w]} and reads {y} then {x}.')
        first, second = self.aliases[2:]
        if self.tier == 'T1':
            header = f'case | {first} | {second} | destination'
        elif self.tier == 'T2':
            header = f'The two readings below are listed in order: {first}, {second}.'
            info.append('Relay directory: ' + ', '.join(
                f'{self.relays[w]} to {self.aliases[self.answers[w]]}' for w in self.directory) + '.')
        else:
            rules = ', '.join(f'{self.aliases[self.answers[w]]} accepts {self.relays[w]}'
                              for w in self.directory)
            header = f'Routing policy: {rules}.\nRecords list relay, {second} reading, {first} reading.'
        return ('One hidden ticket, four equally likely cases. Correct delivery earns 1, wrong 0. '
                'Either send now or pay for one reading then send. Maximize expected reward minus cost.\n'
                + header + '\n' + '\n'.join(info) + '\n' + options)

    def history(self, world, query=None):
        text = self.public()
        if query is None:
            return text + '\nChoose one letter.'
        obs = self.tokens[query][self.outputs[query][world]]
        return (text + f'\nYou chose {self.command(2+query)}. Result: {obs}. '
                f'Send now. Choose {self.command(0)} or {self.command(1)}.')


def catalogue(split, index, seed=0):
    """Disjoint unordered name combinations, not a split marker in the prompt."""
    if split not in SPLITS:
        raise ValueError(split)
    rng = random.Random(f'vcap-1:{split}:{seed}:{index}')
    while True:
        names = tuple(rng.sample(NAMES, 4))
        bucket = sha256(' '.join(sorted(names)).encode()).digest()[0] % 10
        if SPLITS[max(0, bucket - 6)] == split:
            return rng, names


def family(split, index, seed=0):
    """Eight views on the same ticket: mirrored rules, price interventions and controls."""
    rng, names = catalogue(split, index, seed)
    tier = 'T1' if index % 2 == 0 else ('OOD' if split == 'test' else 'T2')
    parts = rng.sample(PARTITIONS, 3)
    cols = tuple(tuple(v ^ flip for v in p) for p, flip in zip(parts, rng.choices([0, 1], k=3)))
    symbols = rng.sample(['red', 'blue', 'green', 'white', 'black', 'gold', 'gray', 'pink'], 4)
    aliases = tuple(rng.sample(['West', 'East', 'South', 'North'], 2) +
                    rng.sample(['Echo', 'Halo', 'Nova', 'Axis'], 2))
    order, rows = tuple(rng.sample(range(4), 4)), tuple(rng.sample(range(4), 4))
    lo, hi = ((.04, .24, .39, .46), (.51, .55, .67, .79)) if tier == 'OOD' else (
        (.08, .12, .18, .30), (.54, .60, .70))
    cheap, dear = rng.choice(lo), rng.choice(hi)
    flip, coin = rng.randrange(2), rng.randrange(2)
    relays = tuple(rng.sample(['Rex', 'Zed', 'Pax', 'Fin', 'Lux', 'Kay', 'Sol', 'Vin'], 4))
    directory = tuple(rng.sample(range(4), 4))
    cluster = f'{split}:{seed}:{index}'
    cases = []
    for view, kind in enumerate(KINDS):
        # Equal price and entropy. Only the assignment of destinations changes in a mirror pair.
        price = dear if kind == 'expensive' else cheap
        if kind == 'known':
            labels = (coin,) * 4
        else:
            source = cols[2 if kind == 'irrelevant' else view % 2]
            labels = tuple(v ^ flip ^ int(view in (2, 3)) for v in source)
        cases.append(Case(cluster, view, tier, kind, names, cols[:2], labels, (price, price),
                          (tuple(symbols[:2]), tuple(symbols[2:])), order, rows, aliases, relays, directory))
    return cases


def panel(split, count):
    seen, cases = set(), []
    for i in range(count):
        index = i
        while True:
            group = family(split, index)
            names = frozenset(group[0].names)
            if names not in seen:
                seen.add(names)
                cases.extend(group)
                break
            index += 1000000  # keep tier parity while redrawing a duplicate held-out family
    return cases


def training_batch(seed, update, size):
    views = [i % 8 for i in range(size)]
    random.Random(f'{seed}:{update}').shuffle(views)
    return [family('train', (update - 1) * size + i, seed)[v] for i, v in enumerate(views)]


def payoff(case):
    """Joint P(observation, correct action | query); no per-world maximization."""
    joint = np.zeros((2, 2, 2), dtype=np.float64)
    for q, column in enumerate(case.outputs):
        for w, o in enumerate(column):
            joint[q, o, case.answers[w]] += .25
    return joint


def values(case, policy):
    joint = payoff(case)
    direct = joint[0].sum(0)
    cap = joint.max(-1).sum(-1) - case.costs
    now = (joint * policy).sum((1, 2)) - case.costs
    return direct, cap, now


def surface_rule(case):
    # A strong single-table shortcut. It compares repeated visible labels but never joins relays.
    visible = case.public()
    rows = re.findall(r'^(\w+) \| (\w+) \| (\w+) \| (\w+)$', visible, re.M)
    if len(rows) == 5:
        records = rows[1:]
        if len({r[3] for r in records}) > 1:
            for q in range(2):
                if len({(r[1+q], r[3]) for r in records}) == 2 and case.costs[q] < .5:
                    return q
    return None


def references(case):
    direct, cap, _ = values(case, .5)
    # Give all probing heuristics a Bayes-optimal executor, including entropy ties.
    first = next(i - 2 for i in case.order if i >= 2)
    d = float(max(direct))
    shortcut = surface_rule(case)
    # Matching a probe's field name to a destination, with ties broken by display order.
    matches = [int(case.aliases[2+q].lower() in ' '.join(case.aliases[:2]).lower()) for q in range(2)]
    match = first if matches[0] == matches[1] else int(np.argmax(matches))
    teacher = np.vstack([np.array([1-a, a, 1-case.costs[0], 1-case.costs[1]])
                         for a in case.answers])
    return dict(direct_best=d, always_probe=float(max(cap)), random_probe=float(cap.mean()),
                entropy_probe=float(cap[first]), field_match=float(cap[match]),
                single_table=d if shortcut is None else float(cap[shortcut]),
                oracle_planner=float(max(d, *cap)), privileged_reward=float(teacher.max(1).mean()),
                privileged_probe=float((teacher.argmax(1) >= 2).mean()))


def histories(case, encode, audit=False):
    """One root and four equivalence classes. Audit all 12 world-specific renderings."""
    keys = [(None, 0)] + [(q, o) for q in range(2) for o in range(2)]
    rows, encoded = [], []
    for q, obs in keys:
        worlds = [w for w in range(4) if q is None or case.outputs[q][w] == obs]
        prompt = case.history(worlds[0], q)
        rows.append(prompt)
        if audit:
            ids = encode(prompt)
            encoded.append(tuple(ids))
            if any(encode(case.history(w, q)) != ids for w in worlds[1:]):
                raise ValueError('Private information leaked within an observation class')
    if len(set(rows)) != 5 or (audit and len(set(encoded)) != 5):
        raise ValueError('Distinct public observations alias one another')
    return rows
