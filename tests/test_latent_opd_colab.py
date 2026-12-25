"""Colab-only regression tests. No downloads, CUDA probing, mounted Drive or vLLM needed."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import re

import pytest
import torch

from scripts import w2s_latent_opd_colab as cli
from w2s.latent_opd import checkpoint as cp, fsdp_step as fs, policy_export as pe, runtime_data as rd
from w2s.latent_opd import student, workers, colab_train as ct, colab_fidelity
from w2s.latent_opd.cpu_adamw import CPUAdamW, offload_to_cpu, reload_to_device
from w2s.latent_opd.objective import KLController
from w2s.latent_opd.eval_runner import read_json, publish_file
from test_latent_opd_cpu1 import tiny
from test_latent_opd_cpu3 import progress
from test_latent_opd_runtime import P, inputs, fake_answer


@pytest.fixture(autouse=True)
def threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _update(model, opt, n, deferred=False):
    opt.zero_grad(set_to_none=True)
    loss = model(torch.tensor([[1, 2, n+1]])).logits.square().mean()
    loss.backward()
    if deferred:
        opt.step(reload_to_gpu=False)
    else:
        opt.step()


def _compare(a, b, x, y):
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(p, q)
        for k in ('step', 'exp_avg', 'exp_avg_sq'):
            assert y.state[q][k].device.type == 'cpu'
            assert torch.equal(x.state[p][k], y.state[q][k])


def test_exact_cpu_adam_and_deferred_snapshot(tmp_path):
    a = student.tiny_qwen('qwen3')
    b = deepcopy(a)
    x, y = fs.optimizer_for(a), CPUAdamW(b.parameters())
    with pytest.raises(ValueError):
        CPUAdamW([b.lm_head.weight]*2)
    with pytest.raises(ValueError):
        CPUAdamW(deepcopy(b).half().parameters())
    for n in range(3):
        _update(a, x, n)
        _update(b, y, n, n == 1)
        assert all(p.grad is None for p in b.parameters())
        if n == 1:
            v = pe.Version('D0', 1, n, 'test')
            y.publish_snapshot(tmp_path/'policy', b, v)
            tensors = dict(pe.read_snapshot(tmp_path/'policy', b.config, v))
            assert all(torch.equal(tensors[k], p.bfloat16()) for k, p in a.named_parameters())
            offload_to_cpu(b)
            reload_to_device(b, device='cpu')
            y.reload()
        _compare(a, b, x, y)


@pytest.mark.parametrize('world', [1, 2])
def test_native_checkpoint_and_reshard(tmp_path, world):
    a = student.tiny_qwen('qwen3')
    x = CPUAdamW(a.parameters(), lr=3e-5)
    _update(a, x, 1)
    for rank in range(world):
        cp.write_rank(tmp_path, 'run', 1, a, x, KLController(1.3), progress(), rank=rank, world=world)
    cp.commit(tmp_path, 'run', 1, world=world)
    shards = [cp.read_rank(tmp_path, 'run', rank=r, world=2) for r in range(2)]
    for key, p in a.named_parameters():
        for k in ('weight', 'exp_avg', 'exp_avg_sq'):
            value = torch.cat([s['params'][key][k] for s in shards])
            assert torch.equal(value, p if k == 'weight' else x.state[p][k])
    b = student.tiny_qwen('qwen3')
    y, controller = CPUAdamW(b.parameters()), KLController()
    cp.restore(cp.read_rank(tmp_path, 'run'), b, y, controller, science_id='s', arm_id='L')
    assert controller.alpha == 1.3
    _compare(a, b, x, y)
    for actor, opt in [(a, x), (b, y)]:
        _update(actor, opt, 2)
    _compare(a, b, x, y)


def test_inactive_session_handoff(tmp_path):
    s = ct.Session(1., 0, start=0., clock=lambda: 4000., argv=['python', 'colab.py', 'train'])
    assert s.handoff(tmp_path, 'wall_budget', 3, 100) is False
    hand = read_json(tmp_path/'session_handoff.json')
    assert hand['resume_required'] and hand['completed_step'] == 3 and '--resume' in hand['next_cmd']


def test_shard_coverage_and_budget():
    blocks = cli.ev.split_blocks({k: [str(i) for i in range(n)] for k, n in cli.assets.PANEL_SIZES.items()})
    for n in range(1, 6):
        all_blocks = [b for i in range(n) for b in cli.select_shard_blocks(blocks, i, n)]
        assert set(all_blocks) == set(blocks) and len(all_blocks) == len(blocks)
    for i, n in [(-1, 1), (2, 2), (0, 0)]:
        with pytest.raises(ValueError):
            cli.select_shard_blocks(blocks, i, n)
    args = cli.parser().parse_args(['train', '--drive-dir', 'drive', '--arm', 'D0'])
    assert (args.max_wall_hours, args.wall_reserve_minutes, args.save_every, args.save_every_minutes) == (22.5, 30, 10, 90)
    s = ct.Session(1, 0, start=0, clock=lambda: 3500)
    assert not s.reason(20, 34) and s.reason(20, 35) == 'wall_budget'
    assert not s.reason(49, evaluation=True) and s.reason(50, evaluation=True) == 'wall_budget'
    s.signal = 'SIGTERM'
    assert s.reason(0) == 'SIGTERM'


def _bundle():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(517)
        a = student.tiny_qwen('qwen3', vocab_size=260)
        ref = fs.wrap_model(student.clone_frozen_reference(a))
        teachers = [fs.wrap_model(student.tiny_qwen('qwen2', vocab_size=260).eval().requires_grad_(False))
                    for _ in range(2)]
        a.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        return workers.Models(student.ControlledModel(a, bf16_autocast=True), ref, *teachers, tiny(), tiny(True))


@pytest.mark.parametrize('residue', [False, True])
def test_handoff_atomic_resume_and_killed_writer(tmp_path, residue):
    root, _ = inputs(tmp_path)
    work = tmp_path/'nvme'
    b = _bundle()
    fixed = fake_answer(workers.requests(read_json(root/'inputs/calibration.json'), 0, P, calibration=True))
    publish_file(root/'cal4.json', fixed)
    plan = workers.wave_plan(root, b, fixed, P)
    workers.calibrate(root, b, fixed, plan, P)
    colab_fidelity.fidelity(root, b, fixed, plan, read_json(root/'plan4.json'), read_json(root/'scale4.json'), P)
    assert read_json(root/'fidelity.json')['layer']['expectation_error'] < 1e-12
    tick = [0.]
    seen = []
    def rollout(snapshot, version, wanted):
        tick[0] += 3600
        seen.append(version.step)
        return fake_answer(wanted), 1
    opts = dict(steps=2, protocol=P, model_id={'qwen4': 'mock'}, code_sha='cpu')
    session = ct.Session(1., 0, clock=lambda: tick[0], argv=['python', 'colab.py', 'train'])
    assert not ct.train(root, work, 'L0', b, rollout, session, resume=False, **opts)
    hand = read_json(root/'L0/session_handoff.json')
    assert hand['completed_step'] == 1 and hand['resume_required'] and '--resume' in hand['next_cmd']
    assert not rd.verified(root, 'L0-complete-2')
    checkpoints = root/'L0/checkpoints'
    assert read_json(checkpoints/'latest.json')['generation'] == 1
    if residue:
        for base in (checkpoints, work/'L0/checkpoints'):
            (base/'gen-2.part').mkdir()
            (base/'gen-2.part/rank-0.pt').write_bytes(b'torn')
            (base/'latest.json.part').write_bytes(b'torn')
    assert ct.train(root, work, 'L0', _bundle(), rollout, ct.Session(), resume=True, **opts)
    assert seen == [0, 1] and rd.verified(root, 'L0-complete-2')
    assert not (checkpoints/'gen-1').exists() and (checkpoints/'gen-2/COMMITTED').is_file()
    for base in (checkpoints, work/'L0/checkpoints'):
        assert not list(base.glob('*.part'))
    assert len(list((root/'L0/audit').glob('*.json'))) == 4


def test_notebook():
    path = Path(__file__).parents[1]/'colab/W2S_Latent_OPD_Colab_Ultra_H100.ipynb'
    text = path.read_text(encoding='utf8')
    notebook = json.loads(text)
    assert notebook['nbformat'] == 4 and len(notebook['cells']) == 5
    for c in notebook['cells']:
        assert c['cell_type'] == 'code' and not c['outputs']
        compile(''.join(c['source']), str(path), 'exec')
    for item in ('VLLM_USE_FLASHINFER_SAMPLER=0', 'MAX_WALL_HOURS = 22.5', 'SAVE_EVERY = 10', 'GH_TOKEN', 'vllm==0.11.0'):
        assert item in text
    assert not re.search(r'(?:ghp_|github_pat_|hf_)[a-zA-Z0-9_]{20,}|https?://[^/\s]+@', text)


def test_colab_parser_and_train_accept_fixed_selection_and_dynamic_align(tmp_path, monkeypatch):
    from scripts import w2s_latent_opd_colab as colab_cli
    from w2s.latent_opd import colab_train as ct, runtime_data as rd, spec

    parsed = colab_cli.parser().parse_args([
        'train', '--drive-dir', str(tmp_path), '--arm', 'L0', '--steps', '100',
        '--selection', 'fixed', '--dynamic-align-rho', '0.7', '--dynamic-align-probe-q', '8',
        '--dynamic-align-anchor-steps', '1,50,100',
    ])
    assert parsed.selection == 'fixed'
    assert parsed.dynamic_align_rho == 0.7
    assert parsed.dynamic_align_probe_q == 8
    assert parsed.dynamic_align_anchor_steps == '1,50,100'

    default_parsed = colab_cli.parser().parse_args(['train', '--drive-dir', str(tmp_path), '--arm', 'L0'])
    assert default_parsed.selection == 'jsd'
    assert default_parsed.dynamic_align_rho is None

    with pytest.raises(ValueError, match='unknown selection mode'):
        ct.train(tmp_path, tmp_path/'w', 'L0', None, None, ct.Session(), steps=1, resume=False,
                 model_id={}, code_sha='x', selection='bogus')
    with pytest.raises(ValueError, match='invalid dynamic alignment'):
        root = tmp_path/'bad_rho'
        (root/'inputs').mkdir(parents=True)
        rd.publish_file(root/'run.json', {'run_id': 'bad_rho'})
        rd.publish_file(root/'inputs/order0.json', [{'id': f'q{i}', 'text': 'x'} for i in range(64)])
        rd.publish_file(root/'inputs/split.json', {'split_id': 's'})
        rd.publish_file(root/'cal4.json', [])
        rd.publish_file(root/'plan4.json', {'calibration_id': spec.fingerprint('calibration', []), 'plan': [[1.0]]})
        rd.publish_file(root/'scale4.json', {'lambda_1to1': 10.0})
        rd.receipt(root, 'plan4', [root/'plan4.json'])
        rd.receipt(root, 'scale4', [root/'scale4.json'])
        dummy_models = type('M', (), {'base': type('B', (), {'config': type('C', (), {'num_hidden_layers': 1})()})(),
                                      'actor': type('A', (), {'config': type('C', (), {'num_hidden_layers': 1})()})()})()
        ct.train(root, tmp_path/'w2', 'L0', dummy_models, None, ct.Session(), steps=1, resume=False,
                 model_id={'qwen4': 'r'}, code_sha='x', selection='fixed', dynamic_align_rho=-0.1)
