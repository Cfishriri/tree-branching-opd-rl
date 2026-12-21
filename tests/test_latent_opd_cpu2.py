"""CPU-2: deterministic tiny-oracle checks, no launcher, model downloads or device probes."""
from dataclasses import replace
import math

import pytest
import torch
from torch.nn.functional import normalize

from w2s.latent_opd import anchors as a, controls as c, objective as o, transport as tr
from w2s.latent_opd.spec import Model, Protocol
from w2s.latent_opd.tokens import ActionSpace, Prompt


D = torch.float64
MODEL = Model('tiny', 'r1', 25, False, 22, 22, (20, 21), 20)
ACTIONS = (*range(19, -1, -1), *MODEL.controls)
SPACE = ActionSpace(MODEL, None, {i: bytes([i]) for i in range(20)}, ACTIONS,
                    {x: i for i, x in enumerate(ACTIONS)})
SP = Prompt('xyz', (1, 2, 3, 4), 'xy', {1: 1, 2: 2})
TP = Prompt('xyz', (2, 3, 4, 5, 6), 'xy', {1: 2, 2: 3})


def rng(stream='test'):
    return c.generator(17, '1b', 8, 'q', 0, stream)


@pytest.fixture
def rand():
    g = rng()
    return lambda *shape: torch.randn(*shape, generator=g, dtype=D)


def layout(ids, stride=1):
    return a.build_anchors(SPACE, SP, TP, ids, torch.arange(len(ids)), protocol=Protocol(stride=stride))


def close(x, y):
    torch.testing.assert_close(x, y, rtol=2e-11, atol=2e-12)


@pytest.mark.parametrize('chunk', [3, 17])
def test_streamed_dense_replay_full_gradients_and_legal_actions(rand, chunk):
    ids = [20, 6, 21, 8, 22, 22, 22]
    body = SPACE.text_positions(ids, valid_length=5)
    rows, y = o.response_rows(SPACE, SP, ids, valid_length=5)
    assert rows.tolist() == [3, 4, 5, 6, 7] and y.tolist() == [20, 13, 21, 11, 22]
    h, w = rand(5, 7).requires_grad_(), rand(25, 7).requires_grad_()
    full = (h @ w[list(ACTIONS)].T).log_softmax(1)
    scores, ranks = o.chunked_log_probs(h, w, ACTIONS, chunk=chunk)
    expected, expected_ids = full.topk(16, 1)
    close(scores, expected)
    assert torch.equal(ranks, expected_ids)
    for actual, ref in zip(torch.autograd.grad(scores.sum(), (h, w)),
                           torch.autograd.grad(expected.sum(), (h, w), retain_graph=True)):
        close(actual, ref)
    # Native rows differ across teachers and student; legal ranks are shared.
    teacher_rows = tuple(range(23))
    wh, wp, wm = rand(5, 4), rand(24, 4), rand(24, 4)
    plus, base = [o.chunked_log_probs(wh, x, teacher_rows, ranks=ranks, chunk=chunk)[0]
                  for x in (wp, wm)]
    coef = (expected.softmax(1)*((wh @ wp[:23].T).log_softmax(1)
                                -(wh @ wm[:23].T).log_softmax(1)).gather(1, ranks)).detach()
    reference = (full.detach()[torch.arange(5), y]+rand(5)*0.1).requires_grad_()
    target = o.freeze_direct(ranks, scores, plus, base, y, reference)
    assert not target.coefficients.requires_grad and not target.reference.requires_grad
    close(target.coefficients, coef)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.shape) or t, lambda t: t):
        loss = o.direct_loss(h, w, ACTIONS, target, alpha=2.475, global_tokens=5, chunk=chunk)
    assert (5, len(ACTIONS)) not in saved
    d = (reference.detach()-full[torch.arange(5), y]).clamp(-20, 20)
    naive = (-(coef*expected).sum(1)+2.475*(d.exp()-d-1).clamp(-10, 10)).mean()
    close(loss, naive)
    gh, gw = torch.autograd.grad(loss, (h, w))
    dh, dw = torch.autograd.grad(naive, (h, w))
    close(gh, dh)
    close(gw, dw)
    assert gh[[0, 2, 4]].norm(dim=1).min() > 0 and not gw[23:].any()
    assert body == (1, 3)


def test_forbidden_rank_and_controlled_kl(rand):
    with pytest.raises(ValueError):
        o.response_rows(SPACE, SP, [1, 23, 22])
    with pytest.raises(ValueError):
        o.chunked_log_probs(rand(1, 2), rand(25, 2), ACTIONS, ranks=torch.tensor([[23]]))
    with pytest.raises(ValueError):
        o.chunked_log_probs(rand(1, 2), rand(25, 2), [2, 2], k=1)
    x = torch.tensor([40., -40., 0., -0.5], dtype=D, requires_grad=True)
    kl = o.low_var_kl(x, torch.zeros_like(x))
    close(kl, x.new_tensor([10, 10, 0, math.exp(.5)-1.5]))
    close(torch.autograd.grad(kl.sum(), x)[0], x.new_tensor([0, 0, 0, 1-math.exp(.5)]))
    ctl = o.KLController()
    calls = []

    def reduce(local):
        calls.append('reduce')
        close(local, local.new_tensor([3, 3]))
        return local+local.new_tensor([-4, 8])

    alpha = ctl.before_step([torch.ones(1), torch.ones(2)], reduce_sum=reduce,
                            broadcast=lambda v: calls.append('broadcast') or v)
    assert calls == ['reduce', 'broadcast'] and alpha == ctl.alpha == 2.475
    assert ctl.before_step([torch.zeros(3)]) == alpha
    assert o.KLController().before_step([torch.ones(1)]) == 2.5
    assert o.KLController(.5).before_step([-torch.ones(1)]) == .5


def test_tied_head_accumulates_embedding_path(rand):
    w = rand(25, 4).requires_grad_()
    h = w[[2, 1, 2, 20]]
    y = torch.tensor([[2, 2], [3, 5], [21, 22], [15, 20]])
    actual, _ = o.chunked_log_probs(h, w, ACTIONS, ranks=y, chunk=6)
    expected = (h @ w[list(ACTIONS)].T).log_softmax(1).gather(1, y)
    close(torch.autograd.grad(actual.sum(), w, retain_graph=True)[0],
          torch.autograd.grad(expected.sum(), w)[0])


def test_tight_tail_disjoint_support_and_roundoff():
    ids = torch.arange(16)[None, :]
    p, q = torch.zeros(2, 18, dtype=D)
    p[0], p[16], q[0], q[17] = .7, .3, .4, .6
    out = a.truncated_jsd(ids, p[None, :16], q[None, :16])
    assert out.score.dtype == torch.float32 and out.score.item() > 0
    assert out.tail.item() == pytest.approx(.45)
    assert out.tight.item() == pytest.approx((a.jsd(p, q)-out.score).item(), abs=2e-7)
    assert out.tight.item() < out.bound.item() == pytest.approx(.45*math.log(2))
    p[0] = 1+1e-7
    zero = a.truncated_jsd(ids, p[None, :16], p[None, :16])
    assert zero.tight.item() == zero.score.item() == zero.tail.item() == 0
    with pytest.raises(ValueError):
        a.truncated_jsd(ids, torch.ones(1, 16), torch.ones(1, 16))
    with pytest.raises(ValueError):
        a.truncated_jsd(ids*0, q[None, :16], q[None, :16])


def test_post_token_gather_ties_and_causality():
    ids = [20]+[1]*33+[21]+[2]*32+[22, 22]
    scores = torch.zeros(len(ids)-1)
    scores[[0, 34, -1]] = 900
    scores[[2, 3, 4, 65]] = torch.tensor([2., 2., 2., 3.])
    x = a.build_anchors(SPACE, SP, TP, ids, scores, valid_length=len(scores))
    assert x.selected == (1, 2, 63)
    assert x.student.tolist() == [1, 2, 6, 7, 69]
    assert x.teacher.tolist() == [2, 3, 7, 8, 70]
    assert x.prompt_mask.sum() == 6 and x.answer_mask.sum() == 3
    assert torch.equal(x.mask, torch.arange(5)[None, :] < torch.arange(2, 5)[:, None])
    assert a.select_positions(torch.zeros(65), mode='fixed') == (31, 63, 64)
    assert a.select_positions(torch.zeros(64), mode='fixed') == (31, 63)
    assert a.select_positions(torch.zeros(2048)) == tuple(range(64))


@pytest.mark.parametrize('ids', [[20, 21], [22], []])
def test_empty_body_differentiable_zero(rand, ids):
    x = layout(ids)
    h = rand(3, 7, 4).requires_grad_()
    target = c.make_target(x, rand(3, 8, 2), rand(3, 8, 2))
    loss, stats = o.relation_loss(h, h.detach(), x, target)
    assert x.mask.shape == (0, 2) and loss.item() == 0
    assert not torch.autograd.grad(loss, h)[0].any()
    assert stats['P->A']['pairs'] == stats['A->A']['pairs'] == 0


def test_streaming_cka_blocked_equal_weight_and_degenerate(rand):
    stats = tr.StreamingCKA(2, 3)
    expected = []
    for n in (3, 11):
        w, s = rand(2, n, 4), rand(3, n, 6)
        stats.add(w, s, block=2)
        h = torch.eye(n, dtype=D)-1/n

        def gram(x):
            u = normalize(x, dim=-1)
            return normalize((h @ u @ u.mT @ h).flatten(1), dim=-1)

        expected.append(gram(w) @ gram(s).T)
    stats.add(torch.ones_like(w), s)
    close(stats.mean(), torch.stack(expected).mean(0))
    assert (stats.count == 2).all() and (stats.degenerate == 1).all()
    plan = tr.layer_plan(stats)
    assert torch.equal(plan.counts, stats.count)
    assert plan.residual < 1e-10 and plan.mass == pytest.approx(1)
    assert torch.allclose(plan.probability.sum(0), torch.full((3,), 1/3, dtype=D))
    assert torch.allclose(plan.probability.sum(1), torch.full((2,), .5, dtype=D))
    empty = tr.StreamingCKA(1, 1)
    empty.add(rand(1, 1, 4), rand(1, 1, 3))
    with pytest.raises(ValueError, match='no valid'):
        tr.layer_plan(empty)


def test_fixed_degeneracy_and_repeated_sampling():
    pairs = ((2, 3), (3, 5), (4, 6))
    p = tr.layer_plan(tr.StreamingCKA(5, 7), gamma=0, epsilon=0).probability
    assert tr.fixed_pairs(5, 7) == tr.sample_layers(p, rng()) == pairs
    concentrated = torch.tensor([[0., 1.], [0., 0.]], dtype=D)
    assert tr.sample_layers(concentrated, rng()) == ((0, 1),)*3
    skew = torch.tensor([[.03, .12, .65], [.08, .02, .10]], dtype=D)
    overlap = tr.stratum_overlap(skew)
    close(overlap.sum(0), skew)
    close(overlap.sum((1, 2)), torch.full((3,), 1/3, dtype=D))
    assert (overlap[:, 0, 2] > 0).all()
    assert tr.sample_layers(skew, rng()) == tr.sample_layers(skew, rng())


def test_regularization_exact_lp_and_depth_tv():
    cka = torch.full((2, 3), .8, dtype=D)
    cost = tr.layer_cost(cka)
    assert cost[0, 2].item() == pytest.approx(.2+.25*.5**2)
    result = tr.diagnose_ot(cka)
    close(result['pure'], torch.full_like(cka, 1/6))
    close(result['exact'], torch.tensor([[1/3, 1/6, 0], [0, 1/6, 1/3]], dtype=D))
    assert 0 < result['cost_gap'] < result['bound'] == pytest.approx(.05*math.log(2))
    assert result['tv'] == pytest.approx(result['l1']/2) and result['tv'] > 0
    assert tr.diagnose_ot(cka, beta=0)['tv'] == 0



def test_isolated_random_keys():
    key = (17, '1b', 8, 'q', 0, 'test')
    assert rng().initial_seed() == c.stream_seed(*key)
    assert len({c.stream_seed(*(key[:i]+('other',)+key[i+1:])) for i in range(6)}) == 6
    close(torch.rand(5, generator=rng()), torch.rand(5, generator=rng()))
    with pytest.raises(TypeError):
        c.generator(*key, arm='noise')


def test_mismatch_cycles_full_body_collisions_and_empty_source(rand):
    layouts = [layout(ids) for ids in ([1, 2, 3, 4], [6, 21, 7], [22], [1, 2, 3, 4])]
    plus = [rand(3, 10, 4) for _ in layouts]
    base = [rand(3, 10, 4) for _ in layouts]
    targets = c.mismatch(layouts, plus, base)
    assert all(t.repeats == 1 for t in targets)
    for i in (0, 3):
        true = c.make_target(layouts[i], plus[i], base[i])
        close(targets[i].values.norm(dim=(1, 2)), true.values.norm(dim=(1, 2)))
        assert not targets[i].values[:, ~layouts[i].mask].any()
    # Body positions [0,1,2,3] map to [0,0,1,1] on route 1. Two local pairs collide.
    assert targets[0].mapped_fraction == pytest.approx(12/14)
    assert not targets[0].values[:, [1, 3], [2, 4]].any()
    source = c.make_target(layouts[1], plus[1], base[1]).values
    raw = source[:, [0, 0, 1, 1]][:, :, [0, 1, 2, 2, 3, 3]]
    close(normalize(targets[0].values.flatten(1)), normalize(raw.flatten(1)))
    assert targets[1].mapped_fraction == 0 and targets[1].zero_rows == 6
    assert not targets[1].values.any() and targets[2].values.numel() == 0
    close(normalize(targets[3].values.flatten(1)),
          normalize(c.make_target(layouts[0], plus[0], base[0]).values.flatten(1)))
    with pytest.raises(ValueError):
        c.mismatch([replace(layouts[0], question='other'), *layouts[1:]], plus, base)


def test_noise_zero_absolute_and_causal_row_mean(rand):
    x = layout([20, 1, 2, 21, 3, 22])
    plus, base = rand(3, 11, 6), rand(3, 11, 6)
    h = rand(3, 10, 4).requires_grad_()
    initial = rand(3, 10, 4).requires_grad_()
    real = c.make_target(x, plus, base)
    with pytest.raises(ValueError):
        c.make_target(x, plus, base[:1])
    with pytest.raises(ValueError):
        o.relation_loss(h, initial[:1], x, real)
    noise = c.make_target(x, plus, base, mode='noise', rng=rng('noise'))
    close(noise.values.norm(dim=(1, 2)), real.values.norm(dim=(1, 2)))
    assert not noise.values[:, ~x.mask].any() and not torch.equal(noise.values, real.values)
    z = c.make_target(x, plus, base, mode='zero')
    loss, _ = o.relation_loss(h, h.detach().clone(), x, z)
    assert loss.item() == 0 and not torch.autograd.grad(loss, h)[0].any()

    def oracle(layers, indices):
        u = normalize(layers[:, indices], dim=-1)
        return (u @ u.mT)[:, 2:]

    for mode in ('delta', 'absolute'):
        target = c.make_target(x, plus, base, mode=mode)
        pred, truth = oracle(h, x.student), oracle(plus, x.teacher)
        if mode == 'delta':
            pred = pred-oracle(initial.detach(), x.student)
            truth = truth-oracle(base, x.teacher)
        error = pred-truth
        expected = torch.stack([error[:, i, :2+i].square().mean() for i in range(3)]).mean()
        loss, stats = o.relation_loss(h, initial, x, target)
        close(loss, expected/256)
        assert stats['P->A']['pairs'] == 6 and stats['A->A']['pairs'] == 3
        assert stats['A->A']['signal_rms'] == pytest.approx(truth[:, x.answer_mask].square().mean().sqrt())
        assert stats['P->A']['mse'] == pytest.approx(error.detach()[:, :, :2].square().mean())
        dh, dh0 = torch.autograd.grad(loss, (h, initial), allow_unused=True)
        assert dh0 is None and not dh[:, [0, 3, 4, 7, 9]].any()
        close(dh, torch.autograd.grad(expected/256, h)[0])


def test_global_denominators_uneven_microbatches_and_rank_averaging(rand):
    # Uneven valid lengths; all other responses in the step have zero relation gradient.
    lengths = [2, 5, 1, 3]
    n = sum(lengths)
    h, w = rand(n, 4).requires_grad_(), rand(25, 4).requires_grad_()
    lp, ranks = o.chunked_log_probs(h.detach(), w.detach(), ACTIONS)
    logits = rand(n, 16)
    y = torch.arange(n)
    ref = rand(n)-4

    def dense(sl, world):
        frozen = o.freeze_direct(ranks[sl], lp[sl], logits[sl], -logits[sl], y[sl], ref[sl])
        return o.direct_loss(h[sl], w, ACTIONS, frozen, alpha=2.1, global_tokens=n, world_size=world)

    layouts = [layout([1]*v) for v in lengths]
    targets = [c.make_target(x, rand(3, 10, 3), rand(3, 10, 3)) for x in layouts]
    hidden = rand(4, 3, 10, 3).requires_grad_()
    init = rand(4, 3, 10, 3)

    def rel(i, world):
        return o.relation_loss(hidden[i], init[i], layouts[i], targets[i], world_size=world)[0]

    reference = dense(slice(None), 1)+sum(rel(i, 1) for i in range(4))
    micro = [dense(slice(sum(lengths[:i]), sum(lengths[:i+1])), 2)+rel(i, 2) for i in range(4)]
    averaged = (sum(micro[:2])+sum(micro[2:]))/2
    close(averaged, reference)
    params = (h, w, hidden)
    for actual, expected in zip(torch.autograd.grad(averaged, params), torch.autograd.grad(reference, params)):
        close(actual, expected)


def test_layer_fidelity_exact_strict_gain_and_shards():
    p = torch.full((3, 2), 1/6, dtype=D)
    g = torch.arange(1, 4, dtype=D)[None, :, None, None].expand(4, 3, 2, 2).clone()
    g[:, :, :, 1] *= torch.arange(1, 5, dtype=D)[:, None, None]
    metrics = o.diagnose_layer_fidelity(p, g, rng=rng())
    strat, iid = metrics['stratified'], metrics['iid']
    assert metrics['expectation_error'] < 1e-12 and strat['bias_norm'] < 1e-12
    assert strat['relative_l2'] < 1e-12 and strat['step_cosine'] == pytest.approx(1)
    assert metrics['variance_reduction_pct'] == pytest.approx(100)
    assert metrics['analytic_variance_reduction_pct'] == pytest.approx(100)
    assert iid['variance'] > 0 and iid['analytic_variance'] == pytest.approx((1+7.5)*2/9)
    split = o.diagnose_layer_fidelity(p, g.split(1, dim=-1), rng=rng())
    for method in ('stratified', 'iid'):
        assert split[method] == pytest.approx(metrics[method])


def test_jsd_fidelity_full_and_blocked(rand):
    p, q = rand(64, 23).softmax(1), rand(64, 23).softmax(1)
    ids = rand(64, 23).topk(16).indices
    report = o.diagnose_jsd_truncation(ids, zip(p.split(5, dim=1), q.split(5, dim=1)))
    assert report == pytest.approx(o.diagnose_jsd_truncation(ids, p, q))
    full = ((p*(2*p/(p+q)).log()+q*(2*q/(p+q)).log())/2).sum(1)
    trunc = a.truncated_jsd(ids, p.gather(1, ids), q.gather(1, ids))
    assert ((full-trunc.score) <= trunc.tight+2e-6).all()
    assert report['mae'] == pytest.approx((full-trunc.score).abs().mean().item())
    assert report['max_error'] == pytest.approx((full-trunc.score).abs().max().item())
    assert 0 < report['mae'] <= report['tight_bound'] <= report['bound']
    assert -1 <= report['spearman'] <= 1 and report['overlap'] in (0, .5, 1)
    all_ranks = torch.arange(23).expand(64, -1)
    control = o.diagnose_jsd_truncation(all_ranks, p, q)
    assert control['spearman'] == pytest.approx(1) and control['overlap'] == 1
    assert control['mae'] < 1e-6


def test_token_compression_three_exact_gradients(rand):
    scores = torch.arange(1, 65, dtype=D)
    x = rand(1, 64, 7).requires_grad_()
    u = normalize(x, dim=-1)
    pred = u @ u.mT
    truth = torch.ones_like(pred)
    result = o.diagnose_token_compression(scores, pred, truth, rng=rng(), parameters=(x,))
    assert result['top']['eta_m'] == pytest.approx(127/scores.sum().item())
    assert result['top']['rho_rel'] == pytest.approx(1/(64*63/2))
    assert result['fixed_enrichment']['eta_m'] == pytest.approx(127/96)
    assert result['random_enrichment']['rho_rel'] == 1
    # Independent explicit slices, first answer has no history in the dual-screen oracle.
    oracle = []
    for rows, cols in [(range(1, 64), None), ([62, 63], None), ([63], [62])]:
        loss = torch.stack([(pred[0, i, :i] if cols is None else pred[0, i, cols]).sub(1).square().mean()
                            for i in rows]).mean()
        oracle.append(torch.autograd.grad(loss, x, retain_graph=True)[0].flatten())
    for key, i, j in [('full_rows', 0, 1), ('rows_both', 1, 2), ('full_both', 0, 2)]:
        ref = torch.cosine_similarity(oracle[i], oracle[j], dim=0).item()
        assert result['cosine'][key] == pytest.approx(ref, abs=1e-12)


def test_pareto_alignment_and_degeneracy():
    d, r = torch.tensor([3., 4.], dtype=D), torch.tensor([0., -2.], dtype=D)
    report = o.diagnose_pareto_alignment(d, r)
    assert report == pytest.approx(dict(lambda_1to1=2.5, cosine=-.8, alignment=math.sqrt(.1)))
    total = d+report['lambda_1to1']*r
    for v in (d, r):
        assert torch.cosine_similarity(v, total, dim=0).item() == pytest.approx(report['alignment'])
    assert o.diagnose_pareto_alignment(d, -d)['alignment'] == pytest.approx(0)
    assert all(v is None for v in o.diagnose_pareto_alignment(d, r*0).values())
