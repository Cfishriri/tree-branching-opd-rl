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


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('gather', [False, True])
def test_zpd_entropy_single_projection_dense(dtype, gather):
    from w2s.latent_opd import objective
    from torch.utils._python_dispatch import TorchDispatchMode

    class CountMM(TorchDispatchMode):
        calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.mm.default:
                self.calls += 1
            return func(*args, **(kwargs or {}))

    # Dyadic operands isolate reduction error from tile-vs-dense FP32 GEMM rounding.
    h = (torch.randint(-32, 32, (6, 8)).to(dtype)/16).requires_grad_()
    w = (torch.randint(-32, 32, (139, 8)).to(dtype)/16).requires_grad_()
    actions = torch.randperm(139)[:123]
    ranks = torch.randint(123, (6, 17)) if gather else None
    for scale in (1., 120.):
        before, old = objective.chunked_log_probs(h*scale, w, actions, ranks=ranks, chunk=23)
        with CountMM() as counter:
            lp, ids, entropy = objective.chunked_log_probs_with_entropy(h*scale, w, actions, ranks=ranks, chunk=23)
        assert counter.calls == 6 and not lp.requires_grad and not entropy.requires_grad
        dense = ((h*scale) @ w[actions].T).double()
        oracle = torch.distributions.Categorical(logits=dense).entropy()
        assert entropy.dtype == torch.float64 and (entropy-oracle).abs().max() < 1e-6
        assert torch.equal(ids, old)
        torch.testing.assert_close(lp, before, rtol=0., atol=1e-10)
        torch.testing.assert_close(lp, dense.log_softmax(-1).gather(1, ids).to(dtype), atol=1e-6, rtol=1e-6)


def test_zpd_live_entropy_body_mask_and_direct():
    args = models('qwen3')
    old = fs.score_batch(*args, BATCH, chunk=7)
    new = fs.score_batch(*args, BATCH, chunk=7, inbatch_zpd=True)
    assert all(torch.equal(value, getattr(new.direct, name)) for name, value in vars(old.direct).items())
    route = BATCH.routes[0]
    body = args[4].text_positions(route.ids)
    assert body == (1, 2, 4)
    h, lp = [], []
    for model, space, prompt in ((args[0], args[4], route.student), (args[2], args[5], route.teacher),
                                  (args[3], args[5], route.teacher)):
        ranks = [args[4].rank[i] for i in route.ids]
        ids = torch.tensor([prompt.ids+tuple(space.actions[r] for r in ranks)])
        hidden = model.model(ids).last_hidden_state[0, [len(prompt.ids)+t-1 for t in body]]
        logits = model.lm_head(hidden)[:, list(space.actions)]
        h.append(torch.distributions.Categorical(logits=logits).entropy().mean().item())
        lp.append(logits.log_softmax(-1)[range(len(body)), [ranks[t] for t in body]].mean().item())
    assert new.gate_rows[0][1:] == pytest.approx((-h[1], lp[1]-lp[2], h[0]))
    assert new.gate_rows[1][1:] == (None, None, None)


def test_zpd_midrank_shifts_invalid_and_strided_worlds(tiny_alignment):
    args, batches, protocol = tiny_alignment
    template = fs.score_batch(*args, batches[0], protocol=protocol)
    protocol = replace(protocol, prompts=64)
    def scores(shift, empty=False):
        result = []
        for q in range(64):
            rows = []
            for r in range(4):
                signals = (q//3+shift[0]+r, (7*q)%17+shift[1]-r, q%13+shift[2])
                if empty or q == 20 or (q == 3 and r > 0):
                    signals = (None, None, None)
                rows.append((str(q), *signals))
            result.extend(replace(template, gate_rows=tuple(rows[j:j+2])) for j in (0, 2))
        return result
    def weight_map(batches):
        return {row[0]: w for b in batches for row, w in zip(b.gate_rows, b.gate_weights, strict=True)}
    data = scores((0, 0, 0))
    one, stats = gate.zpd_group(data, protocol, 1, 0, None)
    weights = weight_map(one)
    assert weights['20'] == 0 and sum(weights.values()) == pytest.approx(64.)
    assert all(weights[row[0]] == w for b in one for row, w in zip(b.gate_rows, b.gate_weights))
    assert weight_map(gate.zpd_group(scores((128, -300, 42)), protocol, 1, 0, None)[0]) == weights
    # Independent O(Q^2) oracle, including ties and the one partially empty question.
    from fractions import Fraction
    valid = [q for q in range(64) if q != 20]
    def rank(xs):
        return [Fraction(2*sum(y < x for y in xs)+sum(y == x for y in xs), 2*len(xs)) for x in xs]
    rc = rank([q//3+(0 if q == 3 else 1.5) for q in valid])
    rr = rank([(7*q)%17-(0 if q == 3 else 1.5) for q in valid])
    rh = rank([q%13 for q in valid])
    raw = [max(0., cr-1/3)*max(0., 4*h*(1-h)-.6) for cr, h in zip(rank([a*b for a, b in zip(rc, rr)]), rh)]
    assert stats['gate_mean_raw'] == pytest.approx(sum(raw)/64)
    assert [weights[str(q)] for q in valid] == pytest.approx([g*64/sum(raw) for g in raw])
    for world in (2, 4):
        parts = [[b for i, b in enumerate(data) if (i//2)%world == rank] for rank in range(world)]
        packed = []
        def capture(x):
            assert x.dtype == torch.float64
            packed.append(x.clone())
            return x
        for i, shard in enumerate(parts):
            gate.zpd_group(shard, protocol, world, i, capture)
        for i, shard in enumerate(parts):
            local, actual = gate.zpd_group(shard, protocol, world, i, lambda x: sum(packed))
            assert actual == stats and all(weights[k] == v for k, v in weight_map(local).items())
    empty, info = gate.zpd_group(scores((0, 0, 0), True), protocol, 1, 0, None)
    assert not any(weight_map(empty).values()) and info['gate_active_q'] == info['gate_eff_q'] == 0
    assert info['gate_mean_Hs'] is None


def test_zpd_exact_product_ties_with_invalid_question(tiny_alignment):
    args, batches, protocol = tiny_alignment
    template = fs.score_batch(*args, batches[0], protocol=protocol)
    # 3/22 * 21/22 == 7/22 * 9/22, but their FP64 products differ by one ulp.
    gains = [0, 10, 1, 4, 2, 3, 5, 6, 7, 8, 9]
    rows = [(q, q, r, 1.) for q, r in enumerate(gains)]+[(11, None, None, None)]
    scored = [replace(template, gate_rows=(row, row)) for row in rows for _ in range(2)]
    weighted, _ = gate.zpd_group(scored, replace(protocol, prompts=12), 1, 0, None)
    assert weighted[2].gate_weights[0] == weighted[6].gate_weights[0] > 0.


def test_zpd_calibration_free_dry_run_four_ranks(tmp_path):
    root, doc = document(tmp_path)
    cfg = doc['runtime']
    cfg.update(train_gpus=4, train_steps=40, dynamic_align_schedule='cosine_m2', dynamic_align_rho=.7,
               competence_gate='inbatch_zpd_u06', dynamic_align_band_telemetry=True)
    for extra in ({}, {'gate_cal_path': None}):
        cfg.update(extra)
        publish_file(root/'frozen.json', doc)
        status = launch.control(['--protocol', str(root/'frozen.json'), '--tier', 'A', '--gpus',
                                 ','.join(doc['authorized_gpus']), '--dry-run'])
        assert status['status'] == 'DRY_RUN' and status['gate_mode'] == 'inbatch_zpd_u06'
        assert not status['cuda_initialized'] and not status['nvml_queried']
        assert 'gate_calibration_fingerprint' not in status


def test_zpd_m2_final_step_exact_direct_adamw(tiny_alignment):
    args, batches, protocol = tiny_alignment
    actor = args[0]
    oracle = deepcopy(actor)
    direct_opt, opt = fs.optimizer_for(oracle), fs.optimizer_for(actor)
    scored = [fs.score_batch(*args, b, protocol=protocol, selection='fixed') for b in batches]
    alpha = KLController().before_step([b.direct.coefficients for b in scored])
    for b in scored:
        fs.replay(oracle, b, alpha=alpha, global_tokens=48, global_responses=8, term='direct').backward()
    norm = torch.stack([p.grad.norm(dtype=torch.float64).square() for p in oracle.parameters()]).sum().sqrt().item()
    for p in oracle.parameters():
        p.grad.mul_(min(1., 1/(norm+1e-6)))
    direct_opt.step()
    info = fs.train_step(*args, batches, opt, KLController(), protocol=protocol, scale=86.91, selection='fixed',
                         step=40, steps=40, dynamic_align_schedule='cosine_m2', dynamic_align_rho=.7,
                         inbatch_zpd=True, dynamic_align_probe_q=1, dynamic_align_band_telemetry=True)
    assert info['gate_mode'] == 'inbatch_zpd_u06' and info['schedule_mode'] == 'cosine_m2'
    assert info['schedule_z'] == info['eff_rho'] == info['eff_lambda'] == 0.
    assert info['grad_norm'] == norm and info['alpha'] == alpha and info['grad_scope'] == 'full'
    assert 'dose_after' not in info and 'band_telemetry' in info
    for a, b in zip(actor.parameters(), oracle.parameters(), strict=True):
        assert torch.equal(a, b) and torch.equal(a.grad, b.grad)
        assert all(torch.equal(v, direct_opt.state[b][k]) for k, v in opt.state[a].items())


def test_zpd_arm_identity_and_schedule(v3_run):
    root, models, kw = v3_run
    kw.update(competence_gate='inbatch_zpd_u06', gate_cal_path=None,
              protocol=replace(kw['protocol'], repeats=4), dynamic_align_probe_q=1)
    assert workers.train(root, 'L0', models, **kw)
    row = read_json(root/'L0/steps/2.json')
    assert {'gate_active_q', 'gate_eff_q', 'gate_mean_raw', 'gate_min_w', 'gate_max_w', 'gate_mean_C',
            'gate_mean_R', 'gate_mean_Hs', 'schedule_mode', 'schedule_z', 'eff_rho'} <= row.keys()
    assert row['schedule_z'] == .5 and row['eff_rho'] == (.35 if row['gate_active_q'] else 0.)
    assert 'dose_after' not in row and row['n_probe_q'] == 2
    for change in (dict(steps=40), dict(competence_gate='none', dynamic_align_probe_q=2)):
        with pytest.raises(ValueError, match='foreign run'):
            workers.train(root, 'L0', models, **(kw | change))


@pytest.mark.parametrize('active', [True, False])
def test_zpd_normalized_cap_or_all_closed(tiny_alignment, active):
    args, batches, protocol = tiny_alignment
    # Tied, valid Hs values rank at 0.5. Two distinct Hs rank at .25/.75,
    # so use all-empty routes for the separate no-valid-questions case.
    if not active:
        batches = [replace(b, routes=tuple(replace(r, ids=(20, 21, 22)) for r in b.routes)) for b in batches]
    info = fs.train_step(*args, batches, fs.optimizer_for(args[0]), KLController(), protocol=protocol,
                         scale=86.91, step=2, steps=3, dynamic_align_schedule='cosine_m2',
                         dynamic_align_rho=.7, inbatch_zpd=True, dynamic_align_probe_q=1)
    assert info['schedule_z'] == .5
    assert info['eff_rho'] == (.35 if active else 0.)
    assert bool(info['gate_active_q']) == active
    if not active:
        assert info['eff_lambda'] == info['grad_norm_rel'] == 0. and info['gamma'] == 1.
