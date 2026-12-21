"""Stage 1a observational audit. Recomputed plans never feed back into training."""
from pathlib import Path
from time import perf_counter

import torch

from .eval_runner import publish_file
from .spec import Protocol, fingerprint
from .transport import Plan, StreamingCKA, exact_plan, layer_plan


_SOURCES = ('fixed_cal', 'on_policy')
_BANDS = ('shallow', 'middle', 'deep')


def _frozen_probability(plan):
    if isinstance(plan, Plan):
        plan = plan.probability
    p = torch.as_tensor(plan, dtype=torch.float64, device='cpu').detach()
    if (p.ndim != 2 or not p.size(0) or p.size(1) < 3 or not torch.isfinite(p).all()
            or (p < 0).any() or abs(p.sum().item()-1) > 1e-10
            or any((p.sum(d)-1/p.size(1-d)).abs().max() > 1e-10 for d in (0, 1))):
        raise ValueError('expected a uniform-marginal plan with at least three student layers')
    return p


def _bands(cka, p):
    # 1-based student depths s/m in (0,1/3], (1/3,2/3], (2/3,1].
    m = p.size(1)
    result = {}
    for i, name in enumerate(_BANDS):
        lo, hi = i*m//3, (i+1)*m//3
        weights = p[:, lo:hi]
        value = (weights*cka[:, lo:hi]).sum()/weights.sum()
        result[name] = dict(first_layer=lo+1, last_layer=hi, mean=value.item())
    return result


def _kl(p):
    return torch.xlogy(p, p*p.numel()).sum().item()


def _gap(value, tolerance):
    # Only round off negative residue within the solver's marginal tolerance.
    if value < -tolerance:
        raise ValueError('negative optimality gap beyond solver tolerance')
    return max(value, 0.)


@torch.no_grad()
def audit_dynamic_ot(trajectories, *, initial_plan_w0, step, arm, trajectory_source,
                     protocol=Protocol(), block=128):
    """Consume one aligned triple at a time; degenerate counts are pair-trajectory counts."""
    start = perf_counter()
    if trajectory_source not in _SOURCES or arm not in ('D0', 'L0'):
        raise ValueError('invalid Stage 1a arm or trajectory_source')
    if type(step) is not int or step not in protocol.dynamic_ot_steps or not protocol.epsilon > 0:
        raise ValueError('invalid audit step or regularization')
    frozen = _frozen_probability(initial_plan_w0)
    base, plus = StreamingCKA(*frozen.shape), StreamingCKA(*frozen.shape)
    for w0, wplus, student in trajectories:
        if w0.ndim != 3 or w0.shape != wplus.shape or student.ndim != 3:
            raise ValueError('unaligned teacher or student trajectory')
        base.add(w0, student, block=block)
        plus.add(wplus, student, block=block)
        del w0, wplus, student  # Release before asking the producer for another triple.

    options = dict(gamma=protocol.gamma, beta=protocol.depth_bias, epsilon=protocol.epsilon)
    current = layer_plan(base, **options)
    target = layer_plan(plus, **options)
    p, q, cost = current.probability, target.probability, current.cost
    cka, cka_plus = base.mean(), plus.mean()
    bands, bands_plus = _bands(cka, p), _bands(cka_plus, q)
    difference = {k: dict(bands[k], mean=bands_plus[k]['mean']-bands[k]['mean']) for k in _BANDS}
    drift = (p-frozen).abs().sum().item()
    excess = ((frozen-p)*cost).sum().item()  # Signed: Sinkhorn optimizes more than linear cost.
    gap = excess + protocol.epsilon*(_kl(frozen)-_kl(p))
    lp_excess = ((frozen-exact_plan(cost))*cost).sum().item()
    tolerance = 1e-10*sum(p.shape)*max(1., cost.abs().max().item())
    expected = protocol.calibration_size if trajectory_source == 'fixed_cal' else protocol.prompts*protocol.repeats
    return dict(step=step, arm=arm, trajectory_source=trajectory_source,
                trajectories=base.trajectories, expected_trajectories=expected,
                degenerate_w0=base.degenerate.sum().item(), degenerate_wplus=plus.degenerate.sum().item(),
                initial_plan_id=fingerprint('frozen-w0-v1', frozen.tolist()), ot_parameters=options,
                wall_seconds=perf_counter()-start,
                drift_l1_w0=drift, drift_tv_w0=drift/2,
                ot_cost_w0=(p*cost).sum().item(), frozen_plan_cost_w0=(frozen*cost).sum().item(),
                frozen_plan_excess_cost=excess, frozen_plan_obj_gap=_gap(gap, tolerance),
                exact_lp_excess_cost=_gap(lp_excess, tolerance),
                ot_cost_wplus=(q*target.cost).sum().item(), tv_wplus_vs_w0=(q-p).abs().sum().item()/2,
                cka_w0_bands=bands, cka_wplus_bands=bands_plus, cka_wplus_minus_w0_bands=difference,
                cka_w0=cka.tolist(), cka_wplus=cka_plus.tolist(), plan_w0=p.tolist(), plan_wplus=q.tolist())


def _index(records, arm, source):
    by_step = {}
    for record in records:
        step = record['step']
        if (record['arm'] != arm or record['trajectory_source'] != source or type(step) is not int
                or step < 0 or step in by_step):
            raise ValueError('wrong arm, trajectory_source or duplicate/invalid step')
        by_step[step] = record
    if 0 not in by_step:
        raise ValueError('missing step 0')
    return by_step


def compare_dynamic_ot(direct_records, latent_records, *, trajectory_source='fixed_cal'):
    """Return raw contrasts and differences of changes from each arm's own step 0."""
    if trajectory_source not in _SOURCES:
        raise ValueError('invalid trajectory_source')
    direct = _index(direct_records, 'D0', trajectory_source)
    latent = _index(latent_records, 'L0', trajectory_source)
    if direct.keys() != latent.keys():
        raise ValueError('unaligned steps')
    steps = sorted(direct)
    arms = {'D0': direct, 'L0': latent}
    d0, l0 = direct[0], latent[0]
    series = []
    for t in steps:
        d, latent_t = direct[t], latent[t]
        for record in (d, latent_t):
            if (record['ot_parameters'] != d0['ot_parameters'] or record['initial_plan_id'] != d0['initial_plan_id']):
                raise ValueError('incompatible OT settings or initial plan')
        row = dict(step=t)
        for teacher in ('w0', 'wplus'):
            key = f'cka_{teacher}_bands'
            row[f'delta_cka_{teacher}_l_minus_d'] = {
                b: (latent_t[key][b]['mean']-l0[key][b]['mean']) - (d[key][b]['mean']-d0[key][b]['mean'])
                for b in _BANDS}
            key = f'ot_cost_{teacher}'
            row[key+'_l_minus_d'] = latent_t[key]-d[key]
            row['delta_'+key+'_l_minus_d'] = (latent_t[key]-l0[key])-(d[key]-d0[key])
        series.append(row)
    peaks = {arm: {f'max_{k}': max(r[k] for r in data.values())
                   for k in ('drift_tv_w0', 'exact_lp_excess_cost', 'frozen_plan_obj_gap')}
             for arm, data in arms.items()}
    # No statistical threshold was specified. Flag only for review, never schedule or halt.
    review = trajectory_source == 'fixed_cal' and any(
        r['step'] and r['drift_tv_w0'] > 1e-10 and r['frozen_plan_obj_gap'] > 1e-10
        for data in arms.values() for r in data.values())
    return dict(trajectory_source=trajectory_source, series=series, peaks=peaks,
                records={arm: [data[t] for t in steps] for arm, data in arms.items()},
                dynamic_re_ot=dict(review_recommended=review, automatic_trigger=False,
                                   criterion='fixed_cal after step 0: TV and objective gap > 1e-10; numerical only',
                                   stage='1b', refresh_interval=50))


def publish_dynamic_ot(directory, summary):
    """Publish paired curves and the underlying heatmap snapshots, atomically per file."""
    directory = Path(directory)
    bands = summary['records']['D0'][0]['cka_wplus_bands']
    ranges = ', '.join(f"{b} {bands[b]['first_layer']}-{bands[b]['last_layer']}" for b in _BANDS)
    lines = [f"# Dynamic OT: {summary['trajectory_source']}", '',
             f'Student layers (1-based, inclusive): {ranges}.', '',
             'Changes are relative to each arm at step 0. Positive CKA and negative cost contrasts indicate',
             'greater alignment of L0 with W+, not task accuracy.', '',
             '| Step | L-D change in W+ CKA: shallow | middle | deep | W+ cost L-D | W+ cost change L-D |',
             '|---:|---:|---:|---:|---:|---:|']
    for row in summary['series']:
        diff = row['delta_cka_wplus_l_minus_d']
        values = [*(diff[b] for b in _BANDS), row['ot_cost_wplus_l_minus_d'], row['delta_ot_cost_wplus_l_minus_d']]
        lines.append(f"| {row['step']} | "+' | '.join(f'{v:+.6g}' for v in values)+' |')
    for arm, records in summary['records'].items():
        lines.extend(['', f'## {arm}', '',
                      '| Step | n/expected | TV | Signed excess | Objective gap | LP excess | W0 cost | W+ cost |',
                      '|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for r in records:
            cells = [r[k] for k in ('drift_tv_w0', 'frozen_plan_excess_cost', 'frozen_plan_obj_gap',
                                    'exact_lp_excess_cost', 'ot_cost_w0', 'ot_cost_wplus')]
            lines.append(f"| {r['step']} | {r['trajectories']}/{r['expected_trajectories']} | "
                         +' | '.join(f'{v:.6g}' for v in cells)+' |')
    note = summary['dynamic_re_ot']
    lines.extend(['', f"Stage 1b Dynamic Re-OT review recommended: {note['review_recommended']}.",
                  f"{note['criterion']}. No significance claim or automatic training action.", ''])
    publish_file(directory/'dynamic_ot.json', summary)
    publish_file(directory/'dynamic_ot.md', '\n'.join(lines))
