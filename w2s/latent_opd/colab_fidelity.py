"""All layer pairs, at S0. Compute exact relation-coordinate gradient inner products in blocks."""
from dataclasses import replace
from statistics import mean

import torch

from . import fsdp_step as fs, transport
from .eval_runner import publish_file
from .spec import Protocol, PAIR_SEEDS


@torch.no_grad()
def layer_fidelity(models, rows, plan, protocol, repeats=100):
    # Each example/student layer has its own relation coordinates. At initialization
    # dMSE/dDeltaS is -2*DeltaW divided by row width and valid row count. The sparse
    # Gram has one identical teacher x teacher block per student layer, no cross-block terms.
    t, s = plan.shape
    pairs = tuple((i, i % s) for i in range(t))
    full = replace(protocol, layer_samples=t)
    grams = []
    for row in rows:
        batch = fs.Microbatch((models.route(row, protocol),), pairs)
        scored = fs.score_batch(*models.args, batch, protocol=full)
        mask = scored.layouts[0].mask
        widths = mask.sum(1, keepdim=True)
        g = -2*scored.targets[0].values.double().masked_fill(~mask, 0)
        g = (g/widths.clamp_min(1)/(widths > 0).sum().clamp_min(1)).flatten(1)
        grams.append((g @ g.T).cpu())
    gram = torch.stack(grams)
    batch, k = len(rows), protocol.layer_samples
    p = plan.double().cpu()/plan.sum()
    cdf = p.flatten().cumsum(0)
    rng = torch.Generator().manual_seed(PAIR_SEEDS[0])
    overlap = transport.stratum_overlap(p, k)
    exact = gram @ p
    norm = (exact*p).sum()
    result = dict(gradient_space='per-trajectory student relation matrices (not parameter gradients)',
                  trajectories=batch, repeats=repeats, pairs=t*s,
                  expectation_error=(overlap.sum(0)-p).abs().max().item())
    for mode in ('stratified', 'iid'):
        u = torch.rand(repeats, batch, k, generator=rng, dtype=torch.float64)
        if mode == 'stratified':
            u = (torch.arange(k)+u)/k
        ids = torch.searchsorted(cdf, u, right=True).clamp_max(t*s-1)
        teacher, student = ids//s, ids%s
        idx = torch.arange(batch)[None, :, None]
        cross = exact[idx, teacher, student].mean(-1).sum(-1)
        blocks = gram[idx[..., None], teacher[..., None], teacher[..., None, :]]
        est = (blocks*(student[..., None] == student[..., None, :])).mean((-1, -2)).sum(-1)
        err = (norm+est-2*cross).clamp_min(0)
        valid = norm*est > 0
        result[mode] = dict(variance=(err.mean()/batch).item(),
                            step_cosine=(cross[valid]/(est[valid]*norm).sqrt()).mean().item() if valid.any() else None,
                            relative_l2=(err/norm).sqrt().mean().item() if norm else None)
    baseline = result['iid']['variance']
    result['variance_reduction_pct'] = 100*(1-result['stratified']['variance']/baseline) if baseline else None
    return result


def fidelity(stage, models, rows, plan, doc, scale, protocol=Protocol()):
    layer = layer_fidelity(models, rows, plan, protocol)
    details = [x for x in doc['diagnostics'] if x['body']]
    def average(*keys):
        values = []
        for item in details:
            for k in keys:
                item = item[k]
            if item is not None:
                values.append(item)
        return mean(values) if values else None
    metrics = {k: average('jsd', k) for k in ('tail', 'tight_bound', 'bound', 'mae', 'overlap', 'spearman')}
    metrics['max_error'] = max((x['jsd']['max_error'] for x in details), default=None)
    compression = {k: {v: average('compression', k, v) for v in ('eta_m', 'rho_rel')}
                   for k in ('top', 'fixed', 'random', 'fixed_enrichment', 'random_enrichment')}
    table = dict(layer=layer, ot={k: v for k, v in doc['ot'].items() if not isinstance(v, list)},
                 jsd=metrics, compression=compression, pareto=scale, valid=len(details),
                 short_cosines=[x['compression']['cosine'] for x in details if 'cosine' in x['compression']])
    publish_file(stage/'fidelity.json', table)
    lines = ['# Calibration fidelity', '', 'Layer and compression gradients: relation space; Pareto: full parameters.',
             '', '| Diagnostic | Value |', '|---|---|']
    for key, value in table.items():
        if key != 'short_cosines':
            lines.append(f'| {key} | {value} |')
    publish_file(stage/'fidelity.md', '\n'.join(lines)+'\n')
