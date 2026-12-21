"""CPU-3: actual random HF decoder objects, no downloads, GPU calls or launchers."""
from copy import deepcopy
from dataclasses import replace
import math
from unittest.mock import patch

import pytest
import torch
from torch.nn.functional import normalize
# Import at collection, before CPU-1's tokenizer-only test temporarily disables HF torch discovery.
from transformers import Qwen2ForCausalLM, Qwen3ForCausalLM

from w2s.latent_opd import checkpoint as cp, fsdp_step as f, objective as obj
from w2s.latent_opd import policy_export as pe, student as s, transport
from w2s.latent_opd.spec import Model, Protocol
from w2s.latent_opd.tokens import ActionSpace, Prompt


@pytest.fixture(scope='module', autouse=True)
def small_cpu():
    n = torch.get_num_threads()
    state = torch.get_rng_state()
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(931)
    yield
    torch.set_num_threads(n)
    torch.set_rng_state(state)


def test_rounded_cdf_endpoint(monkeypatch):
    def endpoint(*shape, **kwargs):
        return torch.full(shape, math.nextafter(1., 0.), dtype=torch.float64)

    monkeypatch.setattr(torch, 'rand', endpoint)
    plan = torch.full((1, 3), 1/3, dtype=torch.float64)
    assert (2+endpoint(1)).item()/3 == 1
    assert transport.sample_layers(plan, torch.Generator())[-1] == (0, 2)
    report = obj.diagnose_layer_fidelity(plan, torch.ones(1, 1, 3, 2), rng=torch.Generator())
    assert report['stratified']['step_cosine'] == pytest.approx(1)


def _space(teacher=False):
    controls = (24, 25, 26) if teacher else (20, 21, 22)
    model = Model('micro', 'r1' if teacher else 'qwen3', 32, not teacher,
                  controls[-1], controls[-1], controls[:2], ordinary=20)
    ordinary = range(19, -1, -1) if teacher else range(20)
    actions = (*ordinary, *controls)
    return ActionSpace(model, None, {t: bytes([i]) for i, t in enumerate(ordinary)}, actions,
                       {x: i for i, x in enumerate(actions)})


SP = Prompt('xyz', (2, 1, 3, 4), 'xy', {1: 1, 2: 2})
TP = Prompt('xyz', (1, 2, 3, 4, 5), 'xy', {1: 2, 2: 3})
PAIRS = ((0, 0), (1, 2), (1, 2))
BATCH = f.Microbatch((f.Route(SP, TP, (20, 7, 1, 21, 5, 22)), f.Route(SP, TP, (22,))), PAIRS)
OTHER = f.Microbatch((f.Route(SP, TP, (3, 4, 5, 22)),), PAIRS)
OPTIONS = dict(protocol=Protocol(stride=1), chunk=6)


def models(family, *, checkpointing=False):
    raw = s.tiny_qwen(family).double()
    assert isinstance(raw, Qwen3ForCausalLM if family == 'qwen3' else Qwen2ForCausalLM)
    ref = s.clone_frozen_reference(raw)
    actor = f.wrap_model(raw, checkpointing=checkpointing)
    teachers = [f.wrap_model(s.tiny_qwen('qwen2').double().eval().requires_grad_(False)) for _ in range(2)]
    student = _space()
    if family == 'qwen2':
        student = replace(student, model=replace(student.model, family='r1', tied=False))
    return (actor, f.wrap_model(ref, frozen_body_only=family == 'qwen2'), *teachers, student, _space(True))


def naive(model, batch, alpha, tokens, responses):
    # HF hidden_states ends after final norm. Capture its INPUT as an independent oracle.
    before = []
    hook = model.model.norm.register_forward_pre_hook(lambda module, args: before.append(args[0]))
    out = model.model(input_ids=batch.ids, attention_mask=batch.mask, use_cache=False,
                      output_hidden_states=True, return_dict=True)
    hook.remove()
    layers = (*out.hidden_states[1:-1], before[0])
    logits = model.lm_head(out.last_hidden_state)[batch.rows][:, list(batch.actions)]
    logp = logits.log_softmax(1)
    t = batch.direct
    d = (t.reference-logp[torch.arange(len(logp)), t.sampled]).clamp(-20, 20)
    direct = (-(t.coefficients*logp.gather(1, t.ranks)).sum(1)+alpha*(d.exp()-d-1).clamp(-10, 10)).sum()/tokens
    rel = []
    for i, (x, target, init) in enumerate(zip(batch.layouts, batch.targets, batch.initial)):
        u = normalize(torch.stack([layers[j][i, x.student] for j in batch.layers]), dim=-1)
        v = normalize(init, dim=-1)
        delta = (u @ u.mT-v @ v.mT)[:, len(x.boundaries):]
        err = delta-target.values
        rows = [err[:, j, mask].square().mean() for j, mask in enumerate(x.mask) if mask.any()]
        rel.append(torch.stack(rows).mean() if rows else delta.sum()*0)
    return direct, sum(rel)/responses


def compare_gradients(model, other):
    reference = dict(other.named_parameters())
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        torch.testing.assert_close(p.grad, reference[name].grad, rtol=3e-6, atol=3e-9, msg=name)


@pytest.mark.parametrize('family', ['qwen3', 'qwen2'])
def test_actual_hf_full_ft_gradients_recompute_and_adamw(family):
    args = models(family)
    actor, reference = args[:2]
    oracle = deepcopy(actor)
    ckpt = deepcopy(actor)
    ckpt.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    assert ckpt.model.gradient_checkpointing
    assert s.verify_model_contract(actor, family == 'qwen3') == sum(p.numel() for p in actor.parameters())
    assert not reference.training and not any(p.requires_grad for p in reference.parameters())
    assert not ({p.data_ptr() for p in reference.parameters()} & {p.data_ptr() for p in actor.parameters()})
    old = [p.clone() for p in reference.parameters()]
    scored = f.score_batch(*args, BATCH, **OPTIONS)
    assert scored.layouts[1].mask.numel() == 0 and scored.direct.sampled.numel() == 7
    assert not any(t.requires_grad for t in (scored.direct.coefficients, *scored.initial))
    alpha = obj.KLController().before_step([scored.direct.coefficients])
    counts = dict(global_tokens=7, global_responses=2, alpha=alpha)
    expected = naive(oracle, scored, alpha, 7, 2)
    (expected[0]+.13*expected[1]).backward()
    for model in (actor, ckpt):
        actual = f.replay(model, scored, **counts)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
        (actual[0]+.13*actual[1]).backward()
        assert not any(layer._forward_hooks for layer in model.model.layers)
        compare_gradients(model, oracle)
    optim = f.optimizer_for(actor)
    params = optim.param_groups[0]['params']
    assert len(params) == len({id(p) for p in params}) == len(list(actor.parameters()))
    optim.step()
    f.optimizer_for(oracle).step()
    for p, q in zip(actor.parameters(), oracle.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=1e-8, atol=2e-10)
    assert all(torch.equal(p, q) for p, q in zip(reference.parameters(), old))


@pytest.mark.parametrize('family', ['qwen3', 'qwen2'])
def test_step_and_two_pass_calibration(family):
    args = models(family, checkpointing=True)
    actor = args[0]
    scored = [f.score_batch(*args, b, **OPTIONS) for b in (BATCH, OTHER)]
    a = obj.KLController().before_step([b.direct.coefficients for b in scored])
    oracle = deepcopy(actor)
    oracle.model.gradient_checkpointing_disable()
    losses = [naive(oracle, batch, a, 11, 3) for batch in scored]
    dense, rel = map(sum, zip(*losses))
    params = list(oracle.parameters())
    gd, gr = [torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for p, x in
                         zip(params, torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True))])
              for loss in (dense, rel)]
    expected = obj.diagnose_pareto_alignment(gd, gr)
    result = f.calibrate_lambda(actor, scored, alpha=a)
    assert result['lambda_1to1'] == pytest.approx(expected['lambda_1to1'], rel=1e-7)
    assert result['c'] == pytest.approx(expected['cosine'], abs=1e-7)
    assert result['alignment'] == pytest.approx(expected['alignment'], abs=1e-7)
    assert all(p.grad is None for p in actor.parameters())
    empty = f.score_batch(*args, f.Microbatch((BATCH.routes[1],), PAIRS), **OPTIONS)
    assert f.calibrate_lambda(actor, [empty], alpha=a)['lambda_1to1'] is None
    (dense+.14*rel).backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.)
    f.optimizer_for(oracle).step()
    ctl = obj.KLController()
    receipt = f.train_step(*args, [BATCH, OTHER], f.optimizer_for(actor), ctl, scale=.14, **OPTIONS)
    assert receipt['global_tokens'] == 11 and receipt['global_responses'] == 3
    assert ctl.alpha == receipt['alpha'] == a and receipt['grad_norm'] == pytest.approx(norm.item())
    compare_gradients(actor, oracle)
    for p, q in zip(actor.parameters(), oracle.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=1e-7, atol=1e-9)


def test_wrapping_order_and_contract_rejections():
    model = s.tiny_qwen('qwen3')
    with patch('torch.distributed.fsdp.fully_shard') as shard:
        actor = f.wrap_model(model, mesh=object(), checkpointing=True)
        assert [x.args[0] for x in shard.call_args_list] == [*actor.model.layers, actor]
        assert actor.model.gradient_checkpointing
    with pytest.raises(ValueError):
        f.wrap_model(model, frozen_body_only=True)
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.clone())
    with pytest.raises(ValueError):
        s.verify_model_contract(model, True)
    ref = s.clone_frozen_reference(s.tiny_qwen('qwen2'))
    with patch('torch.distributed.fsdp.fully_shard') as shard:
        wrapped = f.wrap_model(ref, mesh=object(), frozen_body_only=True)
        assert [x.args[0] for x in shard.call_args_list] == [*wrapped.model.layers, wrapped.model]


@pytest.mark.parametrize('family', ['qwen2', 'qwen3'])
def test_all_fqns_streamed_fused_and_reloaded(tmp_path, family):
    source = s.tiny_qwen(family).eval()
    dest = s.tiny_qwen(family).eval()
    cfg = source.config
    identity = pe.Version('L', 11, 3, 'v3')
    path = tmp_path/'policy'
    pe.publish(path, source, identity, dtype=torch.float32)
    records = cp.read_json(path/'manifest.json')
    assert {t['key'] for t in records['tensors']} == set(dict(source.named_parameters()))
    assert len(records['aliases']) == int(cfg.tie_word_embeddings)
    weights = pe.load_fused(cfg, pe.read_snapshot(path, cfg, identity))
    assert ('lm_head.weight' in weights) == (family == 'qwen2')
    for i, block in enumerate(source.model.layers):
        attn = f'model.layers.{i}.self_attn.'
        assert (attn+'q_norm.weight' in weights) == (family == 'qwen3')
        for suffix in ('weight', 'bias') if family == 'qwen2' else ('weight',):
            value = torch.cat([getattr(getattr(block.self_attn, p+'_proj'), suffix) for p in 'qkv'])
            assert torch.equal(weights[attn+'qkv_proj.'+suffix], value)
        gate = torch.cat((block.mlp.gate_proj.weight, block.mlp.up_proj.weight))
        assert torch.equal(weights[f'model.layers.{i}.mlp.gate_up_proj.weight'], gate)
    pe.refill_hf(dest, weights)
    ids = torch.tensor([[2, 5, 1, 4]])
    assert torch.equal(source(ids).logits, dest(ids).logits)
    items = list(pe.stream_model(source))
    assert all(t.dtype == torch.bfloat16 for _, t in items)
    pe.refill_hf(dest.bfloat16(), pe.load_fused(cfg, iter(items)))
    assert torch.equal(source.bfloat16()(ids).logits, dest(ids).logits)
    for broken in (items[:-1], [*items, items[0]], [*items, ('alien', items[0][1])]):
        with pytest.raises(ValueError):
            pe.load_fused(cfg, broken)
    with pytest.raises(ValueError):
        list(pe.read_snapshot(path, cfg, replace(identity, step=4)))
    path.rename(tmp_path/'policy.part')
    with pytest.raises(ValueError):
        list(pe.read_snapshot(tmp_path/'policy.part', cfg, identity))
    (tmp_path/'policy.part').rename(path)
    (path/'0.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        list(pe.read_snapshot(path, cfg, identity))



def progress():
    return cp.Progress(step=1, tokens=29, seconds=4.5, cursor=8, keys={'pair_seed': 12},
                       plan=torch.eye(3, dtype=torch.float64)/3, scale=.21, science_id='s', arm_id='L',
                       environment_id='cpu', code_sha='a'*40, parent_version='init', mesh=(1,),
                       data_id='data', model_id='model', marks={'scored': [1]})


def _update(model, optim):
    optim.zero_grad(set_to_none=True)
    for i, p in enumerate(model.parameters()):
        p.grad = p.detach().square()+.003*(1+i)
    optim.step()


def _start():
    model = s.tiny_qwen('qwen3', layers=1)
    optim = f.optimizer_for(model, lr=1e-3)
    _update(model, optim)
    return model, optim, obj.KLController(1.25), progress()


def _save(root, args, generation, world=1, **kwargs):
    for rank in range(world):
        cp.write_rank(root, 'run', generation, *args, rank=rank, world=world)
    return cp.commit(root, 'run', generation, world=world, **kwargs)


@pytest.mark.parametrize('before,after', [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_reshard_and_exact_next_adamw(tmp_path, before, after):
    args = _start()
    model, optim, _, meta = args
    _save(tmp_path, args, 1, before)
    next_random = torch.rand(3)
    states = [cp.read_rank(tmp_path, 'run', rank=r, world=after) for r in range(after)]
    assert len(states[0]['params']) == len(list(model.parameters()))
    for name, p in model.named_parameters():
        for key in ('weight', 'exp_avg', 'exp_avg_sq'):
            value = p if key == 'weight' else optim.state[p][key]
            assert torch.equal(torch.cat([st['params'][name][key] for st in states]), value)
    # Uninterrupted oracle, split independently of the checkpoint reader. CPU lerp
    # can differ by one ULP for a vectorized full row vs two short scalar tails.
    oracle = []
    for rank in range(after):
        part = deepcopy(model)
        for p in part.parameters():
            p.data = p.detach().chunk(after, 0)[rank].clone()
        opt = f.optimizer_for(part, lr=1e-3)
        for p, original in zip(part.parameters(), model.parameters(), strict=True):
            opt.state[p] = {key: (value.chunk(after, 0)[rank] if value.ndim else value).clone()
                            for key, value in optim.state[original].items()}
        _update(part, opt)
        oracle.append((part, opt))
    _update(model, optim)
    shards = []
    for rank, state in enumerate(states):
        local = s.tiny_qwen('qwen3', layers=1)
        # Simulated CPU sharded parameters: no collectives or forward on these sliced objects.
        if after == 2:
            for p in local.parameters():
                p.data = p.detach().chunk(after, 0)[rank].clone()
        local_optim = f.optimizer_for(local, lr=.9)
        ctl = obj.KLController()
        restored = cp.restore(state, local, local_optim, ctl, science_id='s', arm_id='L')
        assert ctl.alpha == 1.25 and local_optim.param_groups[0]['lr'] == 1e-3
        assert torch.equal(next_random, torch.rand(3))
        assert torch.equal(restored.plan, meta.plan) and restored.keys == meta.keys
        assert restored.tokens == 29 and restored.cursor == 8 and restored.marks == meta.marks
        _update(local, local_optim)
        baseline, baseline_opt = oracle[rank]
        for p, q in zip(local.parameters(), baseline.parameters(), strict=True):
            assert torch.equal(p, q)
            for key in ('exp_avg', 'exp_avg_sq', 'step'):
                assert torch.equal(local_optim.state[p][key], baseline_opt.state[q][key])
        shards.append((dict(local.named_parameters()), local_optim))
    for name, p in model.named_parameters():
        assert torch.equal(torch.cat([params[name] for params, _ in shards]), p)
        for key in ('exp_avg', 'exp_avg_sq'):
            merged = torch.cat([opt.state[params[name]][key] for params, opt in shards])
            torch.testing.assert_close(merged, optim.state[p][key], rtol=2*torch.finfo(torch.float32).eps, atol=0.)
        assert all(opt.state[params[name]]['step'].item() == optim.state[p]['step'].item() == 2
                   for params, opt in shards)


def test_incomplete_corrupt_and_wrong_identity_fail_closed(tmp_path):
    args = _start()
    _save(tmp_path, args, 1, rotatable=True)
    cp.write_rank(tmp_path, 'run', 2, *args, rank=0, world=2)
    with pytest.raises((ValueError, FileNotFoundError)):
        cp.read_rank(tmp_path, 'run', 2)
    with pytest.raises(ValueError):
        cp.commit(tmp_path, 'run', 2, world=2)
    assert cp.read_rank(tmp_path, 'run')['shared']['generation'] == 1
    cp.write_rank(tmp_path, 'run', 2, *args, rank=1, world=2)
    pending = tmp_path/'gen-2.part'/'dangling.part'
    pending.touch()
    with pytest.raises(ValueError):
        cp.commit(tmp_path, 'run', 2, world=2)
    pending.unlink()
    assert cp.commit(tmp_path, 'run', 2, world=2) == 1
    path = tmp_path/'gen-2'
    state = cp.read_rank(tmp_path, 'run')
    with pytest.raises(ValueError, match='identity'):
        cp.restore(state, *args[:3], science_id='other', arm_id='L')
    with pytest.raises(ValueError):
        cp.read_rank(tmp_path, 'other')
    partial = path/'unfinished.part'
    partial.touch()
    with pytest.raises(ValueError):
        cp.read_rank(tmp_path, 'run')
    partial.unlink()
    file = path/'rank-1.pt'
    original = file.read_bytes()
    file.unlink()
    with pytest.raises(FileNotFoundError):
        cp.read_rank(tmp_path, 'run')
    file.write_bytes(original[:-1]+bytes([original[-1]^1]))
    with pytest.raises(ValueError, match='hash'):
        cp.read_rank(tmp_path, 'run')
    with pytest.raises(ValueError):
        cp.retire(tmp_path, 'run', 1)
    assert (tmp_path/'gen-1'/'COMMITTED').is_file()
    file.write_bytes(original)
    info = cp.read_json(path/'manifest.json')
    info['shards'][0]['sha256'] = '0'*64
    cp.atomic(path/'manifest.json', info)
    with pytest.raises(ValueError, match='checksum'):
        cp.read_rank(tmp_path, 'run')


def test_rotation_requires_new_commit_no_reader_pin_or_stop(tmp_path):
    args = _start()
    _save(tmp_path, args, 1, rotatable=True)
    assert not cp.retire(tmp_path, 'run', 1)
    with cp.reader(tmp_path, 'run'):
        _save(tmp_path, args, 2, rotatable=True)
        assert not cp.retire(tmp_path, 'run', 1)
    pin = tmp_path/'gen-1'/'pin'
    pin.touch()
    assert not cp.retire(tmp_path, 'run', 1)
    pin.unlink()
    assert cp.retire(tmp_path, 'run', 1) and not (tmp_path/'gen-1').exists()
    stop = tmp_path/'gen-2'/'STOP'
    stop.touch()
    _save(tmp_path, args, 3, rotatable=False)
    assert not cp.retire(tmp_path, 'run', 2) and stop.is_file()
    _save(tmp_path, args, 4, rotatable=True)
    assert not cp.retire(tmp_path, 'run', 3)
    assert cp.read_rank(tmp_path, 'run')['shared']['generation'] == 4
