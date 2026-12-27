"""CPU-only, native Qwen2/Qwen3 tests for the cache-only V4 audit."""
import copy
import json
import math
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from scripts import plan_c_v4_shootout as v
from w2s.latent_opd import controls, transport, workers
from w2s.latent_opd.fsdp_step import Route
from w2s.latent_opd.spec import Model, Protocol
from w2s.latent_opd.tokens import ActionSpace, Prompt


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def space(student):
    if student:
        m = Model('S', 'qwen3', 32, True, 27, 24, (25, 26), 24)
        ordinary = tuple(range(24))
    else:
        m = Model('W', 'r1', 32, False, 24, 24, (29, 30), 24)
        ordinary = tuple(range(23, -1, -1))
    actions = ordinary+m.controls
    return ActionSpace(m, None, {token: bytes([i]) for i, token in enumerate(ordinary)}, actions,
                       {token: i for i, token in enumerate(actions)})


def tiny(student):
    cfg, cls = (Qwen3Config, Qwen3ForCausalLM) if student else (Qwen2Config, Qwen2ForCausalLM)
    config = cfg(hidden_size=16 if student else 12, intermediate_size=24,
                 num_hidden_layers=36 if student else 28, num_attention_heads=2, num_key_value_heads=1,
                 head_dim=8 if student else 6, vocab_size=32, tie_word_embeddings=student,
                 attention_dropout=0., max_position_embeddings=128, attn_implementation='sdpa')
    return cls(config).eval()


def models():
    torch.manual_seed(23)
    actor, base = tiny(True), tiny(False)
    ref, plus = copy.deepcopy(actor), copy.deepcopy(base)
    with torch.no_grad():
        for i in range(19, 26):
            plus.model.layers[i].mlp.down_proj.weight.add_(torch.randn_like(plus.model.layers[i].mlp.down_proj.weight)*.02)
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    s, t = space(True), space(False)
    assert s.mapping_to(t)[s.model.eos] == t.model.eos
    return workers.Models(actor, ref.requires_grad_(False), plus.requires_grad_(False), base.requires_grad_(False), s, t)


def routes(qid):
    sp = Prompt('s', (1, 2, 3, 4), qid, {1: 1, 2: 2})
    tp = Prompt('t', (5, 6, 7, 8, 9), qid, {1: 2, 2: 3})
    return [Route(sp, tp, (25, i, 3+i, 26, 6, 7, 8, 9, 27)) for i in range(4)]


def plan():
    cost = (torch.linspace(0, 1, 28)[:, None]-torch.linspace(0, 1, 36)).square()
    return transport.sinkhorn(cost).probability


@pytest.mark.parametrize('student,lo,hi', [(False, 19, 25), (True, 24, 34)])
def test_native_path_identity_and_segment_gradients(student, lo, hi):
    model = tiny(student).requires_grad_(False)
    donor = copy.deepcopy(model).requires_grad_(True)
    ids = torch.arange(12)
    h, _, start = v.native(model, ids, entry=lo)
    raw = v.segment(start, donor, model, lo, hi)
    hybrid = model.model.norm(raw)
    assert torch.equal(hybrid, h)
    assert (model.lm_head(hybrid)-model.lm_head(h)).abs().max().item() == 0.
    hybrid[-1].sum().backward()
    assert all(p.grad is None for p in model.parameters())
    for i, layer in enumerate(donor.model.layers):
        assert all((p.grad is not None) == (lo <= i <= hi) for p in layer.parameters())
    # The unmodified downstream transformer is causal, not a rowwise decoder.
    with torch.no_grad():
        donor.model.layers[lo].self_attn.o_proj.weight.zero_()
        changed = model.model.norm(v.segment(start, donor, model, lo, hi))
        assert not torch.equal(changed, h)
        _, _, start2 = v.native(model, ids.flip(0).where(ids >= 8, ids), entry=lo)
        assert torch.equal(v.segment(start, donor, model, lo, hi)[:8], v.segment(start2, donor, model, lo, hi)[:8])


def test_pairwise_odds_cancel_partition_scatter_and_gradient():
    torch.manual_seed(9)
    z1, z0 = torch.randn(2, 3, 37, dtype=torch.float64)
    q = torch.randn(3, 16, dtype=torch.float64).softmax(1)
    x = torch.randn_like(q).requires_grad_()
    y = (z1-z0)[:, :16]
    y_lp = (z1.log_softmax(1)-z0.log_softmax(1))[:, :16]
    loss, stats = v.odds_loss(x, y, q)
    naive = 0.
    mass = 0.
    edges = 0
    for a in range(16):
        for b in range(a+1, 16):
            edges += 1
            dy, dx = y[:, a]-y[:, b], x[:, a]-x[:, b]
            torch.testing.assert_close(dy, y_lp[:, a]-y_lp[:, b])
            m = dy.abs()
            e = m-torch.minimum(m, (dy.sign()*dx.detach()).clamp_min(0))
            c = 2*q[:, a]*q[:, b]*dy.sign()*torch.tanh(e/2)
            naive = naive-(c*dx).mean()
            mass += c.abs().sum()
    assert edges == 120
    torch.testing.assert_close(loss, naive)
    torch.testing.assert_close(mass, stats[0])
    actual = torch.autograd.grad(loss, x)[0]
    torch.testing.assert_close(actual, torch.autograd.grad(naive, x)[0])
    torch.testing.assert_close(actual.sum(1), torch.zeros(3, dtype=x.dtype), atol=1e-15, rtol=0)


@pytest.mark.parametrize('scale', [1., 2., 0.])
def test_one_sided_saturation_or_zero(scale):
    y = torch.randn(3, 16)
    x = (scale*y).requires_grad_()
    loss, stats = v.odds_loss(x, y if scale else y*0, torch.full_like(x, 1/16))
    loss.backward()
    assert not x.grad.count_nonzero() and not stats[0]


@pytest.mark.parametrize('linear', [True, False])
def test_exact_28x36_collapse_and_gradient(linear):
    p = plan()
    mask = torch.ones(4, 6, dtype=torch.bool).tril(diagonal=1)
    y = torch.randn(28, 4, 6, dtype=torch.float64)
    x = torch.randn(36, 4, 6, dtype=torch.float64).requires_grad_()
    if linear:
        y = v.rc_target(y, mask, torch.full((28,), .4))
        torch.testing.assert_close(y.sum(2), torch.zeros(28, 4, dtype=y.dtype))
        assert v.row_center(y, mask)[1].max() < .400001
    loss = v.bary_loss(x, y, p, mask, linear=linear)
    pair = -2*x[None]*y[:, None] if linear else (x[None]-y[:, None]).square()
    expected = (((pair*mask).sum(-1)/mask.sum(-1)).mean(-1)*p).sum()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.autograd.grad(expected, x)[0])
    w = v.velocity_weights(p)
    assert len(w) == 27 and abs(w.sum()) < 1e-14
    torch.testing.assert_close(w, p[:27, 34]/p[:27, 34].sum()-p[:27, 23]/p[:27, 23].sum())


def test_recipient_ranks_mapped_source_pred_not_post_or_source_topk():
    src = SimpleNamespace(teacher=torch.arange(10), teacher_start=4, body=(0, 1, 3, 6))
    dest = SimpleNamespace(body=(0, 2, 3, 4, 5), selected=(1, 4))
    rows = v.mapped_indices(dest, src)-1
    assert rows.tolist() == [4, 9]
    actions = torch.tensor(space(False).actions)
    head = torch.arange(32.)[:, None]
    hidden = torch.arange(12.)[:, None]
    recipient = torch.stack((torch.arange(16), torch.arange(26, 10, -1)))
    got = v.selected(hidden[rows], head, actions, recipient)
    torch.testing.assert_close(got, hidden[rows]*actions[recipient])
    assert not torch.equal(got, v.selected(hidden[rows], head, actions, recipient.flip(1)))
    q = torch.rand_like(got).softmax(1)
    true = torch.randn_like(got)
    neg, _ = v.energy_match(got, true, q)
    var = lambda x: (q*(x-(x*q).sum(1, keepdim=True)).square()).sum()
    torch.testing.assert_close(var(neg), var(true))
    assert not v.energy_match(got*0, true, q)[0].any()


def test_real_direct_step_projection_cap_and_restore_on_exception():
    x = torch.nn.Parameter(torch.randn(17))
    key = 'model.layers.24.x'
    params = {key: x}
    s, k = torch.randn(2, 17)
    state = v.direct_state(params, {key: s}, {key: k}, 1., 1e-6)
    expected = torch.nn.Parameter(x.detach().clone())
    expected.grad = s+k
    torch.optim.AdamW([expected], lr=1e-6, weight_decay=.01).step()
    torch.testing.assert_close(state[key], expected, atol=2e-7, rtol=0.)
    origin = v.checksum(params)
    sig = v.checksum(state)
    g = torch.randn_like(k)
    coef = v.projection(float(g.double() @ k.double()), float(k.double() @ k.double()))
    w = g-k*coef
    assert abs(float(w @ k)) < 1e-6
    factor = v.bounded_scale(g.norm(), w.norm(), 12., .007, .01, 1.)
    assert float((factor*w).norm()) == pytest.approx(.007)
    trial, stats = v.make_trial({key: g.clone()}, {key: k}, state, coef, float(factor), {key: .007**2})
    assert stats['changed_weights'] > 0
    with v.installed(params, state):
        with pytest.raises(ArithmeticError):
            with v.installed(params, trial):
                assert torch.equal(x, trial[key])
                raise ArithmeticError
        assert torch.equal(x, state[key]) and sig == v.checksum(state)
    assert v.checksum(params) == origin
    assert v.projection(0, 0) == 0 and v.bounded_scale(1, 1, 1, 1, 0, 1) == 0


@pytest.mark.parametrize('chunk', [5, 100])
def test_legal_vocab_tiled_kl_and_logits_vs_fp64(chunk):
    legal = torch.tensor(space(True).actions)
    h = torch.randn(3, 9, 7, dtype=torch.float64)
    weights = torch.randn(3, 32, 7, dtype=torch.float64)
    weights[:, 24] = 10000  # forbidden PAD
    got, counts = v.tiled_kl(h, weights, legal, chunk=chunk, positions=4)
    a, d, b = torch.bmm(h, weights[:, legal].transpose(1, 2)).log_softmax(-1)
    kl = lambda p, q: (p.exp()*(p-q)).sum(-1)
    expected = torch.stack((kl(a, b), kl(d, b), kl(a, d)), 1)
    torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)
    assert counts[0] == len(legal)*len(a)
    same, counts = v.tiled_kl((h[0],)*3, (weights[0],)*3, legal, chunk=chunk)
    assert not counts.any() and not same.any()
    assert v.uniform_rows(2048, 64)[-1] == 2047 and len(v.uniform_rows(2048, None)) == 2048


def test_split_cache_contract_seed_and_termination():
    questions = [dict(id=str(n), text=f'Q{n}') for n in range(128)]
    triage, confirm = [v.split_blocks(questions, mode) for mode in ('triage', 'confirm')]
    assert len(triage) == 4 and len(confirm) == 12
    assert len({q for block in triage+confirm for side in block.values() for q in side}) == 104
    assert all(int(q) < 64 for block in triage+confirm for q in block['B'])
    rows = [dict(**q, rep=i, seed=controls.stream_seed(v.SEED, 99, 40, q['id'], i, 'plan_c_rollout') % 2**32,
                 finish_reason='stop', token_ids=[1, 27]) for q in questions for i in range(4)]
    data = dict(snapshot='L0@40', rows=rows, n_diag=64, n_holdout=64, order_offset=6400)
    validate = lambda: v.cache_rows(data, 'L0@40', questions, space(True), Protocol())
    assert len(validate()) == 128
    for key, wrong in [('seed', -1), ('id', 'foreign'), ('finish_reason', 'length'), ('token_ids', [24, 27])]:
        old = rows[0][key]
        rows[0][key] = wrong
        with pytest.raises(ValueError):
            validate()
        rows[0][key] = old


def test_cpu_one_block_17_trials_finite_json_and_exact_restore(tmp_path):
    m = models()
    batch = {side: {side: routes(side)} for side in ('B', 'H')}
    orig = {k: p.detach().clone() for k, p in m.actor.named_parameters()}
    calibration = {}
    result = v.shoot_block(m, batch, Protocol(stride=2), plan(), 'S0', 2.5, calibration)
    assert len(result['trials']) == 17 and set(result['trials']) == set(v.proposals()) | {'origin', 'D'}
    assert calibration['tau_source'] == 'B' and len(calibration['s_ref']) == 5
    assert all(torch.equal(orig[k], p) and p.grad is None for k, p in m.actor.named_parameters())
    assert m.actor.model.embed_tokens.weight is m.actor.lm_head.weight
    assert result['trials']['origin']['H']['K'] == pytest.approx(0, abs=1e-12)
    for name in v.proposals():
        row = result['trials'][name]
        assert row['restored'] and row['H']['tokens'] == 36 and row['G']['kl_rows'] == 9
        assert row['H']['K_move'] >= -1e-12
        assert abs(row['geometry']['natural']['k']['dot']) < 1e-6
        assert row['geometry']['natural']['norm'] <= row['geometry']['local_d']+1e-8
        assert row['accepted'] == (not row['rejected_by'])
        if name.endswith(('.mismatch', '.noise')):
            assert row['truth_dot'] is not None
        if name.startswith(('PATH.', 'VEL.', 'OUT-')):
            assert row['gap']['a'] == pytest.approx(1., abs=1e-5)
    stats = v.statistics_by_snapshot([result], None)
    assert stats['PATH.true-minus-OUT-P/natural/h']['n'] == 1
    path = tmp_path/'report.json'
    v.publish(path, dict(blocks=[result], statistics=stats))
    assert not list(tmp_path.glob('*.part')) and len(json.loads(path.read_text())['blocks']) == 1
    assert len(v.proposals('PATH')) == 6 and '36M.true' in v.proposals('RC')


def test_confirm_real_perturbed_path_without_holdout_gate_leakage():
    m = models()
    with torch.no_grad():
        m.actor.model.layers[25].mlp.down_proj.weight.add_(.01)
    batch = {side: {side: routes(side)} for side in ('B', 'H')}
    calibration = dict(tau=[.05]*28, tau_source='s0', s_ref={'PATH': .001, '3M': .01})
    saved = copy.deepcopy(calibration)
    result = v.shoot_block(m, batch, Protocol(stride=2), plan(), 'L0@40', 1.8483, calibration, 'PATH')
    assert saved == calibration
    assert len(result['trials']) == 8 and 'reverse' in result['B'][0]
    row = result['trials']['PATH.true']
    assert row['H']['K'] > 0 and row['geometry']['raw']['norm'] > 0
    assert row['geometry']['s_ref'] == .001 and row['geometry']['local_d'] > 0
    assert result['trials']['PATH.ungated']['gap']['a'] == pytest.approx(1.)
    blocked = v.gate_result(row['geometry'], dict(G=row['G'], H=None), result['trials']['D'],
                            result['tolerance']['G'], row['changed_weights'])
    assert blocked == row['rejected_by']
    assert abs(row['geometry']['natural']['k']['dot']) < 1e-8
    assert v.statistics_by_snapshot([result], 'PATH')['PATH.true-minus-OUT-P/accepted/h']['n'] == 1


def test_cli_contract_dry_run_and_time_cap_do_not_load_weights(tmp_path, monkeypatch):
    base = ['--release', '.', '--r10-dir', '.', '--out-dir', str(tmp_path), '--cache-dir', '.', '--gpu-uuid', 'GPU-test']
    assert v.parse_args(base).snapshots == ['S0', 'L0@40']
    assert v.parse_args(base+['--mode', 'confirm', '--winner', 'PATH']).snapshots[-1] == 'L0@100'
    for invalid in (['--snapshots', 'L0@40'], ['--mode', 'confirm'], ['--max-minutes', 'nan']):
        with pytest.raises(SystemExit):
            v.parse_args(base+invalid)
    monkeypatch.setattr(v, 'validate', lambda a: ({}, {}, Protocol(), (), None, {}))
    monkeypatch.setattr(v, 'load_models', lambda *args: pytest.fail('must not load weights'))
    v.run(v.parse_args(base+['--dry-run']))
    assert v.read(tmp_path/'dry_run.json')['status'] == 'validated'
    ticks = iter([0., 61., 62.])
    monkeypatch.setattr(v, 'time', SimpleNamespace(monotonic=lambda: next(ticks)))
    v.run(v.parse_args(base+['--max-minutes', '1']))
    assert v.read(tmp_path/'plan_c_v4_shootout_report.json')['status'] == 'time_capped'


def test_dry_manifest_verifies_real_qwen_export_without_deserializing(tmp_path, monkeypatch):
    root = tmp_path
    model = tiny(True)
    # Same native Qwen export schema, with fewer blocks to reduce fixture disk IO.
    model.model.layers = model.model.layers[:1]
    model.config.num_hidden_layers = 1
    tag = 'L0@40'
    folder = root/'exports'/tag
    (root/'L0/steps').mkdir(parents=True)
    (root/'receipts').mkdir()
    v.publish(root/'run.json', {'run_id': 'example'})
    v.publish(root/'L0/steps/40.json', dict(alpha=1.84, step=40, arm='L0'))
    v.pe.publish(folder, model, v.pe.Version('L0', v.SEED, 40, 'v4-test'))
    v.rd.receipt(root, tag, [folder/'manifest.json', folder/'COMMITTED'])
    monkeypatch.setattr(torch, 'load', lambda *a, **k: pytest.fail('deserialization in dry-run'))
    assert v.validate_snapshot(root, tag, model.config)['alpha'] == 1.84
    (folder/'0.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='damaged export'):
        v.validate_snapshot(root, tag, model.config)


def test_projected_geometry_via_independent_flat_vectors():
    torch.manual_seed(12)
    basis = torch.randn(6, 40, dtype=torch.float64)
    s, k, hs, hk, ud, g = basis
    g[20:] = 0
    full = basis @ basis.T
    local = basis[:, :20] @ basis[:, :20].T
    metrics = v.metrics(full, local, .1, .7)
    h = hs-hk*(hs@hk)/(hk@hk)
    w = g[:20]-k[:20]*(g@k)/k[:20].square().sum()
    step = w*(.2*.7*ud.norm()/g.norm())
    assert metrics['natural']['h']['J'] == pytest.approx(float((step@h[:20])/(hs.norm()*ud.norm())))
    assert metrics['projected']['k']['dot'] == pytest.approx(0, abs=1e-12)
    assert metrics['unique']['s']['dot'] == pytest.approx(0, abs=1e-12)
    assert math.isfinite(metrics['natural']['Hf']['dot'])


def test_bf16_native_teacher_with_real_control_targets():
    m = models()
    m.plus.bfloat16()
    m.base.bfloat16()
    rs = routes('q')
    rows = v.score_question(m, rs, 'q', Protocol(stride=2), plan(), 1, {}, diagnostic=True)
    layout = [r.layout for r in rows]
    features = []
    for model in (m.plus, m.base):
        all_taps = []
        for r in rs:
            ids = torch.tensor(r.teacher.ids+tuple(m.teacher.actions[m.student.rank[t]] for t in r.ids))
            h, taps, _ = v.native(model, ids, range(28), torch.arange(len(ids)))
            all_taps.append(torch.stack([taps[l] for l, _ in rows[0].pairs]))
        features.append(all_taps)
    control = controls.mismatch(layout, *features)
    rng = controls.generator(v.SEED, 99, 1, 'q', 0, 'plan_c_noise')
    for i, row in enumerate(rows):
        y = row.aux['3M']
        torch.testing.assert_close(y['mismatch'], control[i].values)
        for mode, name in [('delta', 'true'), ('noise', 'noise')]:
            expected = controls.make_target(layout[i], features[0][i], features[1][i], mode=mode, rng=rng)
            torch.testing.assert_close(y[name], expected.values)
        assert row.aux['VEL']['true'].dtype == torch.float32 and row.aux['PATH']['true'].shape[1] == 16
