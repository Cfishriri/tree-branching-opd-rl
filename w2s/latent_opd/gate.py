"""Label-free V5 gates. Only route scoring/grouping needs torch."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
import math
from pathlib import Path

from .eval_runner import read_json
from .spec import fingerprint


ZPD = 'inbatch_zpd_u06'


def load(root, protocol, *, mode, path, budget, rho, calibration_id=None, spaces=None):
    if (mode not in ('dual_quantile_cr', ZPD) or protocol.repeats != 4 or protocol.top_k != 16
            or type(rho) not in (int, float) or not math.isfinite(rho) or rho < 0):
        raise ValueError('invalid competence gate, dose budget or alignment configuration')
    if mode == ZPD:
        return None, None  # no frozen quantiles or dose clock
    if type(budget) not in (int, float) or not math.isfinite(budget) or budget < 2:
        raise ValueError('invalid dose budget')
    # Path joining preserves an absolute probe location as well as a run-relative copy.
    doc = read_json(Path(root)/path)
    meta, cdfs = doc['meta'], doc['cdfs']
    source = meta['calibration_id']
    digest = fingerprint('v5-cdfs', [source, meta['max_resp_tokens'], cdfs])
    if (doc['verified'] is not True or digest != doc['fingerprint'] or not meta['plan4_matched']
            or (calibration_id is not None and source != calibration_id)
            or meta['max_resp_tokens'] != protocol.response_cap
            or any(meta['protocol'][k] != getattr(protocol, k) for k in ('thinking', 'answer'))
            or (spaces and meta['actions_id'] != fingerprint('legal-actions', [s.actions for s in spaces]))):
        raise ValueError('unverified or foreign gate calibration')
    for key in ('C', 'R'):
        v = cdfs[key]
        if (len(v) != 256 or not all(type(x) in (float, int) and math.isfinite(x) for x in v)
                or sorted(v) != v or v[0] == v[-1]):
            raise ValueError('invalid gate calibration array: '+key)
    return (tuple(cdfs['C']), tuple(cdfs['R'])), digest


def _rank_numerator(v, x):
    if not math.isfinite(x):
        raise FloatingPointError('nonfinite teacher support or RL gain')
    return bisect_left(v, x)+bisect_right(v, x)


def midrank(v, x):
    return _rank_numerator(v, x)/(2*len(v))


def route_scores(layouts, qid, wp, w0, ref, cdfs, *, entropies=None):
    """Use exactly the unpadded body offsets from ActionSpace.text_positions, not anchors."""
    import torch
    if entropies is None:
        signals = (wp, w0, ref)
    else:
        hs, hp = entropies
        signals = (-hp, wp.double()-w0.double(), hs)
    raw = torch.stack(signals, 1).double().split([len(x.response) for x in layouts])
    means = [v[list(x.body)].mean(0) if x.body else v.new_zeros(3) for x, v in zip(layouts, raw, strict=True)]
    results = []
    for x, (p, b, s) in zip(layouts, torch.stack(means).tolist(), strict=True):
        key = x.question if qid is None else qid
        if entropies is not None:
            results.append((key, p, b, s) if x.body else (key, None, None, None))
        elif not x.body:
            results.append((key, None, None, 0.))
        else:
            c, r = p-s, p-b
            results.append((key, c, r, midrank(cdfs[0], c)*midrank(cdfs[1], r)))
    return tuple(results)


def group(scored, protocol, world, rank, reduce_sum):
    """A question stays on one rank. Reduce its scalar once, not once per token."""
    import torch
    by_id = defaultdict(list)
    c_sum = r_sum = valid = 0.
    for batch in scored:
        for qid, c, r, g in batch.gate_rows:
            by_id[qid].append(g)
            if c is not None:
                c_sum += c
                r_sum += r
                valid += 1
    if (len(by_id)*world != protocol.prompts or protocol.repeats != 4
            or any(len(v) != 4 for v in by_id.values())):
        raise ValueError('expected four routes per question on the same rank')
    gates = {k: sum(v)/4 for k, v in by_id.items()}
    weighted = [replace(b, gate_weights=tuple(gates[row[0]] for row in b.gate_rows)) for b in scored]
    # Disjoint slots follow workers._batches' strided sharding; a single SUM also gives exact global extrema.
    slots = [0.]*protocol.prompts
    slots[rank::world] = gates.values()
    packed = torch.tensor([sum(gates.values()), len(gates), c_sum, r_sum, valid, *slots],
                          dtype=torch.float64, device=scored[0].ids.device)
    mass, n, c, r, valid, *values = (reduce_sum(packed) if reduce_sum else packed).tolist()
    return weighted, dict(gate_mean_m=mass/n, gate_min=min(values), gate_max=max(values),
                          gate_eff_q=mass**2/sum(x*x for x in values) if mass else 0.,
                          gate_mean_C=c/valid if valid else None, gate_mean_R=r/valid if valid else None)


def _rank_numerators(values):
    ordered = sorted(values)
    return [_rank_numerator(ordered, x) for x in values]


def zpd_group(scored, protocol, world, rank, reduce_sum):
    """Rank question means after a single disjoint-slot SUM, in global order on every rank."""
    import torch
    by_id = defaultdict(list)
    for batch in scored:
        for qid, c, r, hs in batch.gate_rows:
            by_id[qid].append((c, r, hs))
    n = protocol.prompts
    if len(by_id)*world != n or protocol.repeats != 4 or any(len(v) != 4 for v in by_id.values()):
        raise ValueError('expected four routes per question on the same rank')
    slots = [[0., 0., 0., 0.]]*n
    for i, routes in enumerate(by_id.values()):
        valid = [row for row in routes if row[0] is not None]
        if valid:
            slots[rank+i*world] = [sum(col)/len(valid) for col in zip(*valid)]+[1.]
    packed = torch.tensor(slots, dtype=torch.float64, device=scored[0].ids.device)
    rows = (reduce_sum(packed) if reduce_sum else packed).tolist()
    valid_ids = [i for i, row in enumerate(rows) if row[3]]
    c, r, hs = [[rows[i][j] for i in valid_ids] for j in range(3)]
    # All ranks share denominator 2*N. Keep products integral so exact ties
    # survive even when N is not a power of two (some questions are invalid).
    cr = _rank_numerators([a*b for a, b in zip(_rank_numerators(c), _rank_numerators(r))])
    denom = 2*len(valid_ids)
    raw = [0.]*n
    for i, product_rank, entropy_rank in zip(valid_ids, cr, _rank_numerators(hs), strict=True):
        support, h = product_rank/denom, entropy_rank/denom
        raw[i] = max(0., support-1/3)*max(0., 4*h*(1-h)-.6)
    mean = sum(raw)/n  # invalid questions stay in the loss denominator
    weights = [x/mean for x in raw] if mean else raw
    local = dict(zip(by_id, weights[rank::world], strict=True))
    weighted = [replace(b, gate_weights=tuple(local[row[0]] for row in b.gate_rows)) for b in scored]
    return weighted, dict(gate_mode=ZPD, gate_active_q=sum(w > 0 for w in weights),
                          gate_eff_q=sum(weights)**2/sum(w*w for w in weights) if mean else 0.,
                          gate_mean_raw=mean, gate_min_w=min(weights), gate_max_w=max(weights),
                          gate_mean_C=sum(c)/len(c) if c else None, gate_mean_R=sum(r)/len(r) if r else None,
                          gate_mean_Hs=sum(hs)/len(hs) if hs else None)
