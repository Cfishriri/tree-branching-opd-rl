"""CPU references for the opt-in V5 path; no downloads or accelerators."""
from copy import deepcopy
from dataclasses import replace
import shutil
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from test_latent_opd_cpu3 import BATCH, models
from test_latent_opd_runtime import document, tiny_alignment, v3_run
from w2s.latent_opd import checkpoint as cp, fsdp_step as fs, gate, launch, runtime_data as rd, workers
from w2s.latent_opd.eval_runner import publish_file, read_json
from w2s.latent_opd.objective import KLController
from w2s.latent_opd.spec import Protocol, fingerprint


@pytest.fixture(scope='module', autouse=True)
def cpu():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(710)
        yield
    torch.set_num_threads(n)


def calibration(protocol, cal_id, spaces=None):
    data = {k: [-100.]*128+[100.]*128 for k in ('C', 'R', 'dH', 'negH')}
    meta = dict(calibration_id=cal_id, max_resp_tokens=protocol.response_cap,
                protocol=vars(protocol), plan4_matched=True)
    if spaces:
        meta['actions_id'] = fingerprint('legal-actions', [s.actions for s in spaces])
    return dict(verified=True, cdfs=data, meta=meta,
                fingerprint=fingerprint('v5-cdfs', [cal_id, protocol.response_cap, data]))


def test_read_only_probe_contract(tmp_path):
    root, doc = document(tmp_path)
    cfg = doc['runtime']
    cfg.update(competence_gate='dual_quantile_cr', dynamic_align_rho=.7, checkpoint_every=20)
    path = root/'gate_cal.json'
    data = calibration(Protocol(), 'cal')
    publish_file(path, data)
    publish_file(root/'plan4.json', dict(calibration_id='cal'))
    publish_file(root/'frozen.json', doc)
    argv = ['--protocol', str(root/'frozen.json'), '--tier', 'A', '--gpus', 'GPU-a,GPU-b', '--dry-run']
    status = launch.control(argv)
    assert status['gate_calibration_fingerprint'] == data['fingerprint']
    assert not status['cuda_initialized'] and not status['nvml_queried']
    assert gate.midrank([0., 1., 1., 4.], 1.) == .5
    assert gate.midrank([0., 1., 1., 4.], 0.) == .125
    for bad in (dict(verified=False), dict(fingerprint='wrong'), dict(cdfs={'C': [], 'R': []})):
        publish_file(path, data | bad)
        with pytest.raises(ValueError):
            launch.control(argv)
    publish_file(path, data)
    publish_file(root/'plan4.json', dict(calibration_id='different'))
    with pytest.raises(ValueError, match='calibration'):
        launch.control(argv)


def test_runtime_keys_are_l0_only(monkeypatch, tmp_path):
    from transformers import AutoModelForCausalLM
    from w2s.latent_opd import worker_entry as entry
    monkeypatch.setattr(torch.cuda, 'set_device', lambda _: None)
    monkeypatch.setattr(AutoModelForCausalLM, 'from_pretrained', MagicMock())
    monkeypatch.setattr(entry, '_loaded', lambda job: None)
    monkeypatch.setattr(entry, '_spaces', lambda cfg: (None, None))
    monkeypatch.setattr(fs, 'wrap_model', lambda model, **kw: model)
    train = MagicMock()
    monkeypatch.setattr(workers, 'train', train)
    job = dict(task='L0', rank=0, world=1, scratch=tmp_path)
    cfg = dict(models=dict(qwen4='', justrl='', r1_15=''), code_sha='fixture', model_revisions={})
    entry._training(job, tmp_path, cfg, Protocol())
    assert train.call_args.kwargs['competence_gate'] == 'none'
    assert train.call_args.kwargs['save_every'] == 10
    options = dict(competence_gate='dual_quantile_cr', gate_cal_path='gate.json', gate_dose_budget=75.)
    cfg.update(options, checkpoint_every=20, save_every=10, dynamic_align_rho=.7, save_checkpoints=True)
    entry._training(job, tmp_path, cfg, Protocol())
    assert options.items() <= train.call_args.kwargs.items()
    assert train.call_args.kwargs['save_every'] == 20 and train.call_args.kwargs['save_checkpoints']
    entry._training(dict(job, task='D0'), tmp_path, cfg, Protocol())
    assert not options.keys() & train.call_args.kwargs.keys()


def test_17th_rank_direct_and_body_invariance(monkeypatch):
    args = models('qwen3')
    actor, reference, plus, base, student, teacher = args
    old = fs.score_batch(*args, BATCH, chunk=7)
    calls = []
    original = fs.chunked_log_probs

    def record(*args, **kw):
        lp, rk = original(*args, **kw)
        calls.append((lp, rk))
        return lp, rk

    monkeypatch.setattr(fs, 'chunked_log_probs', record)
    cdfs = ([-10., 0., 10.], [-10., -.05, 10.])
    new = fs.score_batch(*args, BATCH, chunk=7, gate_cdfs=cdfs)
    assert len(calls) == 4
    assert new.layouts[0].body == (1, 2, 4) and new.layouts[1].body == ()
    for lp, ranks in calls[1:3]:
        assert ranks.shape == (7, 17) and torch.equal(ranks[:, :16], old.direct.ranks)
        assert torch.equal(ranks[:, -1], old.direct.sampled)
    assert student.actions != teacher.actions and teacher.actions[student.rank[20]] != 20
    assert all(torch.equal(value, getattr(new.direct, name)) for name, value in vars(old.direct).items())
    assert old.gate_rows == old.gate_weights == ()
    assert all(a.selected == b.selected for a, b in zip(old.layouts, new.layouts))
    body = [1, 2, 4]
    wp, w0, s0 = (lp[body, -1].double().mean().item() for lp, _ in calls[1:])
    c, r = wp-s0, wp-w0
    assert new.gate_rows[0][1:] == pytest.approx((c, r, gate.midrank(cdfs[0], c)*gate.midrank(cdfs[1], r)))
    assert new.gate_rows[1][1:] == (None, None, 0.)
    gradients = []
    for b in (old, new):
        alpha = KLController().before_step([b.direct.coefficients])
        loss = fs.replay(actor, b, alpha=alpha, global_tokens=7, global_responses=2, term='direct')
        gradients.append(torch.autograd.grad(loss, tuple(actor.parameters())))
    assert all(torch.equal(a, b) for a, b in zip(*gradients))


def test_group_four_before_replay_global_mass(tiny_alignment):
    args, batches, protocol = tiny_alignment
    scored = [fs.score_batch(*args, b, protocol=protocol) for b in batches]
    raw = [(0., .25), (1., .75), (0., 0.), (0., 1.)]
    scored = [replace(b, gate_rows=tuple((str(i//2), .5, -.25, g) for g in raw[i]))
              for i, b in enumerate(scored)]
    weighted, info = gate.group(scored, protocol, 1, 0, None)
    assert [b.gate_weights for b in weighted] == [(.5, .5)]*2+[(.25, .25)]*2
    assert info == pytest.approx(dict(gate_mean_m=.375, gate_min=.25, gate_max=.5, gate_eff_q=1.8,
                                      gate_mean_C=.5, gate_mean_R=-.25))
    # Each rank owns one question; use the other rank's actual FP64 contribution.
    shards = []
    for rank in (0, 1):
        def capture(x):
            assert x.dtype == torch.float64
            shards.append(x.clone())
            return x*2
        gate.group(scored[2*rank:2*rank+2], protocol, 2, rank, capture)
    for rank in (0, 1):
        _, actual = gate.group(scored[2*rank:2*rank+2], protocol, 2, rank, lambda x: x+shards[1-rank])
        assert actual == info
    with pytest.raises(ValueError, match='four'):
        gate.group(scored[:-1], protocol, 1, 0, None)


@pytest.mark.parametrize('target', ['delta', 'zero'])
def test_gate_outside_mse_zero_kills_self_anchor(tiny_alignment, target):
    args, batches, protocol = tiny_alignment
    with torch.no_grad():
        next(args[0].parameters()).add_(torch.randn_like(next(args[0].parameters()))*.1)
    b = fs.score_batch(*args, batches[0], protocol=protocol, target_mode=target)
    def loss_and_grad(w):
        args[0].zero_grad(set_to_none=True)
        loss = fs.replay(args[0], replace(b, gate_weights=w), alpha=2., global_tokens=48,
                         global_responses=8, term='relation')
        loss.backward()
        return loss.item(), torch.cat([p.grad.flatten() for p in args[0].parameters() if p.grad is not None])
    full, grad = loss_and_grad(())
    assert full > 0 and grad.norm() > 0
    for c in (0., .25, 1.):
        actual, gradient = loss_and_grad((c, c))
        assert actual == c*full and torch.equal(gradient, c*grad)


def test_dose_integral_and_m2():
    assert [fs.dose_cosine(i, 1., 100.) for i in range(100)] == [fs._cosine_m2(t, 100) for t in range(1, 101)]
    assert fs.dose_cosine(.875, .5, 3) == pytest.approx(.625)
    assert fs.dose_cosine(1.75, .5, 3) == pytest.approx(.25)
    assert fs.dose_cosine(101., .25, 100) == fs.dose_cosine(3., 0., 100) == 0.
    assert sum(.7*.25*fs.dose_cosine(i/4, .25, 100) for i in range(500)) == pytest.approx(35.)


@pytest.mark.parametrize('scale', [1e-6, 1e5])
def test_mass_aware_cap_root_and_direct_fallback(tiny_alignment, monkeypatch, scale):
    args, batches, protocol = tiny_alignment
    actor = args[0]
    params = list(actor.parameters())
    opt = torch.optim.SGD(params, lr=0.)
    real, temp = actor.lm_head.weight, torch.nn.Parameter(actor.lm_head.weight.detach().clone())
    original, replay = actor.parameters, fs.replay
    def fake_params():
        return (temp if before[0] and p is real else p for p in original())
    def reshard(*a, **kw):
        result = replay(*a, **kw)
        before[0] = False
        return result
    monkeypatch.setattr(actor, 'parameters', fake_params)
    monkeypatch.setattr(fs, 'replay', reshard)
    before = [True]
    def step(cdfs, dose=0.):
        before[0] = True
        info = fs.train_step(*args, batches, opt, KLController(), protocol=protocol, scale=scale,
                             dynamic_align_rho=.7, gate_cdfs=cdfs, dose_consumed=dose,
                             dynamic_align_probe_q=1, dynamic_align_band_telemetry=True)
        assert info['grad_scope'] == 'full' and info['band_telemetry']['root']['A'] > 0
        assert real.grad is not None and temp.grad is None
        return info, torch.cat([p.grad.flatten() for p in params])/info['clip_factor']
    full, g1 = step(([-100.], [-100.]))
    part, gc = step(([-100., 100.], [-100., 100.]))
    zero, gd = step(([100.], [100.]))
    exhausted, ge = step(([-100.], [-100.]), 100.)
    assert full['gate_mean_m'] == 1 and part['gate_mean_m'] == .25
    assert part['eff_rho'] == .175 and part['eff_lambda'] == pytest.approx(full['eff_lambda'])
    assert part['grad_norm_rel'] == pytest.approx(full['grad_norm_rel']*.25)
    assert zero['dose_after'] == zero['z_bar'] == zero['eff_lambda'] == 0.
    assert exhausted['dose_after'] == 101. and exhausted['z_bar'] == 0.
    assert torch.equal(ge, gd)
    torch.testing.assert_close(gc-gd, .25*(g1-gd), atol=1e-10, rtol=1e-7)


def test_full_gate_exact_m2_and_zero_relation_none_semantics(tiny_alignment, monkeypatch):
    args, batches, protocol = tiny_alignment
    actor = args[0]
    options = dict(protocol=protocol, selection='fixed', scale=86.91, step=42, steps=100,
                   dynamic_align_rho=.7, dynamic_align_schedule='cosine_m2', dynamic_align_probe_q=2)
    oracle = deepcopy(actor)
    legacy = fs.train_step(oracle, *args[1:], batches, fs.optimizer_for(oracle), KLController(), **options)
    actual = fs.train_step(*args, batches, fs.optimizer_for(actor), KLController(), **options,
                           gate_cdfs=([-100.], [-100.]), dose_consumed=41.)
    assert actual['z_bar'] == legacy['schedule_z']
    assert all(legacy[k] == actual[k] for k in ('alpha', 'grad_norm', 'gamma', 'eff_lambda', 'full_abc'))
    for p, q in zip(actor.parameters(), oracle.parameters(), strict=True):
        assert torch.equal(p, q) and torch.equal(p.grad, q.grad)

    # A missing Direct gradient must not become an AdamW-decayed zero tensor.
    layer = torch.nn.Linear(1, 1)
    def replay(actor, batch, *, term, **kwargs):
        return actor.weight.sum() if term == 'direct' else actor.bias.sum()*0
    monkeypatch.setattr(fs, 'replay', replay)
    protocol = replace(protocol, prompts=1, repeats=1)
    info = fs._aligned_replay(layer, [SimpleNamespace(layouts=(None,))], 0.,
                              dict(world_size=1, global_responses=1), None, 2., .7, 1, False, protocol,
                              gate_info=dict(gate_mean_m=.5, z_bar=1.))
    assert layer.bias.grad is None and info['grad_norm_rel'] == info['eff_lambda'] == 0.


def test_worker_clock_resume_extension_and_retention(v3_run):
    root, models, kw = v3_run
    protocol = replace(kw['protocol'], repeats=4, calibration_size=256)
    kw.update(protocol=protocol, competence_gate='dual_quantile_cr', gate_dose_budget=3.,
              export_steps=(1, 2), keep_checkpoint_steps=(1,), steps=2)
    cal = calibration(protocol, fingerprint('calibration', []), models.args[-2:])
    publish_file(root/'gate_cal.json', cal)
    initial = deepcopy(models.actor.state_dict())
    uninterrupted = root.parent/'uninterrupted'
    shutil.copytree(root, uninterrupted)
    assert workers.train(root, 'L0', models, **kw)
    path = root/'L0/checkpoints'
    run = read_json(path/'latest.json')['run']
    state = cp.read_rank(path, run)
    second = read_json(root/'L0/steps/2.json')
    assert second['dose_consumed'] == second['dose_after'] == state['shared']['progress']['dose_consumed'] == .5
    assert second['alpha'] == state['shared']['alpha']
    assert {'gate_mean_m', 'gate_min', 'gate_max', 'gate_eff_q', 'gate_mean_C', 'gate_mean_R', 'dose_before',
            'dose_after', 'z_bar', 'eff_rho', 'eff_lambda', 'gamma', 'grad_cos', 'grad_norm_opd',
            'grad_norm_rel'} <= second.keys()
    assert any(not torch.equal(p, initial[k]) for k, p in models.actor.state_dict().items())
    with pytest.raises(ValueError, match='foreign run'):
        workers.train(root, 'L0', models, **(kw | dict(gate_dose_budget=99.)))
    # Lose in-memory parameters and require an actual restore before further updates.
    models.actor.load_state_dict(initial)
    kw.update(steps=5, gate_cal_path=str(root/'gate_cal.json'), export_steps=(1, 2, 5))
    assert workers.train(root, 'L0', models, **kw)
    metrics = read_json(root/'L0/steps/5.json')
    assert read_json(root/'L0/steps/3.json')['dose_before'] == .5
    assert metrics['dose_before'] == 1. and metrics['z_bar'] == .5
    assert metrics['eff_rho'] == .7*.25*.5
    assert read_json(path/'latest.json')['generation'] == 5
    assert {p.name for p in path.glob('gen-*')} == {'gen-1', 'gen-5'}
    assert all(rd.verified(root, f'L0@{i}') for i in (1, 2, 5))
    state = cp.read_rank(path, run)
    assert all(v['step'].item() == 5 for v in state['params'].values())
    assert state['shared']['progress']['dose_consumed'] == 1.25
    models.actor.load_state_dict(initial)
    assert workers.train(uninterrupted, 'L0', models, **(kw | dict(scratch=uninterrupted/'scratch')))
    baseline = cp.read_rank(uninterrupted/'L0/checkpoints', run)
    assert baseline['shared']['alpha'] == state['shared']['alpha']
    for key, param in baseline['params'].items():
        for field in ('weight', 'step', 'exp_avg', 'exp_avg_sq'):
            assert torch.equal(param[field], state['params'][key][field])
