"""CPU-only isolation, frozen order, exact PCGrad, and post-warm Direct oracle."""
from copy import deepcopy
from dataclasses import replace
import json
import math
import subprocess
import sys

import pytest
import torch

from scripts import vast_r1_7b_runner as runner
from test_latent_opd_cpu3 import BATCH, OPTIONS, compare_gradients, models, naive
from test_latent_opd_runtime import CARDS, P, Observer, v3_run
from w2s.latent_opd import fsdp_step as fs, launch, objective, runtime_data as rd, scheduler, supervisor, workers
from w2s.latent_opd.eval_runner import publish_file, read_json
from w2s.latent_opd.spec import Protocol, calibration_id


@pytest.fixture(scope='module', autouse=True)
def small_cpu():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(712)
        yield
    torch.set_num_threads(n)


def test_exact_band_projection():
    params = [torch.nn.Parameter(torch.zeros(2, dtype=torch.double)) for _ in range(4)]
    direct = [torch.tensor([3., 0.], dtype=torch.double) for _ in params]
    for p in params:
        p.grad = torch.tensor([-4., 3.], dtype=torch.double)
    abc = fs._gradient_abc(params, direct, None, bands=range(4))
    metrics = fs._warm_blend(params, direct, range(4), abc, .5, (1., 1.2, 1.2))
    for name, p, rho in zip(fs._BANDS, params, (1., 1.2, 1.2, 0.), strict=True):
        assert metrics[name]['R'] == pytest.approx(.5*rho)
        assert metrics[name]['eff_lambda'] == pytest.approx(.5*rho*3/5)
        assert p.grad.tolist() == pytest.approx([3., .5*rho*3/5*3])
        assert 3*p.grad[0].item() == pytest.approx(9., abs=1e-14)
    direct = [torch.ones_like(params[0]), None, torch.ones_like(params[0]), None]
    params[0].grad = torch.ones_like(params[0])
    params[2].grad = None
    abc = fs._gradient_abc(params, direct, None, bands=range(4))
    fs._warm_blend(params, direct, range(4), abc, 1., (1., 1.2, 1.2))
    assert params[0].grad.tolist() == [2., 2.] and params[2].grad.tolist() == [1., 1.]
    assert params[1].grad is params[3].grad is None


def test_step11_matches_direct_without_hidden_or_reset(monkeypatch):
    args = models('qwen2', checkpointing=True)
    actor = args[0]
    opt, ctrl = fs.optimizer_for(actor), objective.KLController(alpha=1.6)
    common = dict(protocol=replace(P, prompts=1, repeats=2, stride=1), selection='fixed', scale=0.)
    for step in range(1, 11):
        info = fs.train_step(*args, [BATCH], opt, ctrl, **common, step=step, steps=40, relation_stop_step=10)
        assert info['relation_active'] and info['band_telemetry']['root']['eff_lambda'] == 0.
        assert info['schedule_z'] == pytest.approx(.5*(1+math.cos(math.pi*(step-1)/10)))
    assert info['schedule_z'] == pytest.approx(.02447174185)
    oracle = deepcopy(actor)
    refopt = fs.optimizer_for(oracle)
    refopt.load_state_dict(deepcopy(opt.state_dict()))
    expected = fs.train_step(oracle, *args[1:], [BATCH], refopt, deepcopy(ctrl), **common)
    calls = []
    backward = fs._backward
    monkeypatch.setattr(fs, '_backward', lambda loss: calls.append(1) or backward(loss))
    for key in ('truncated_jsd', 'build_anchors', 'make_target', 'relation_loss'):
        monkeypatch.setattr(fs, key, lambda *a, **kw: pytest.fail('unexpected relation computation'))
    def no_hidden(model, values):
        assert values[2] == ()
    for model in args[:4]:
        model.register_forward_pre_hook(no_hidden)
    info = fs.train_step(*args, [replace(BATCH, pairs=())], opt, ctrl, **common,
                         step=11, steps=40, relation_stop_step=10)
    assert calls == [1] and info['relation_active'] is False and info['relation_s'] == info['schedule_z'] == 0.
    assert ctrl.alpha == expected['alpha'] == info['alpha']
    for p, q in zip(actor.parameters(), oracle.parameters(), strict=True):
        assert torch.equal(p, q) and opt.state[p]['step'].item() == 11
        for key in ('exp_avg', 'exp_avg_sq'):
            assert torch.equal(opt.state[p][key], refopt.state[q][key])


def test_warm_worker_saves_final_only(v3_run, monkeypatch):
    root, bundle, kw = v3_run
    kw.update(relation_stop_step=1, dynamic_align_rho=None, dynamic_align_schedule=None,
              dynamic_align_band_telemetry=False, save_every=3, export_steps=(3,))
    (root/'scale4.json').unlink()
    sample_layers = workers.transport.sample_layers
    calls = []
    monkeypatch.setattr(workers.transport, 'sample_layers', lambda *args: calls.append(1) or sample_layers(*args))
    monkeypatch.setattr(workers, '_audit', lambda *args: pytest.fail('unexpected OT audit'))
    assert workers.train(root, 'L0', bundle, **kw)
    assert len(calls) == P.prompts and not (root/'D0').exists()
    assert (root/'L0/checkpoints/gen-3/COMMITTED').is_file() and rd.verified(root, 'L0@3')
    assert rd.verified(root, 'L0') and read_json(root/'L0/steps/2.json')['relation_s'] == 0.
    with pytest.raises(ValueError):
        workers.train(root, 'L0', bundle, **dict(kw, relation_stop_step=2))


@pytest.mark.parametrize('pure', [False, True])
def test_warm_dry_and_frozen_source(tmp_path, capsys, pure):
    argv = ['--mode', 'warm_l0_only', '--work-root', str(tmp_path), '--run-id', 'warm', '--warmup-steps', '10',
            '--total-steps', '40', '--export-steps', '40', '--skip-eval', '--dry-run']
    if pure:
        argv = ['--mode', 'pure_latent_kl', '--work-root', str(tmp_path), '--run-id', 'pure',
                '--total-steps', '30', '--export-steps', '30', '--skip-eval', '--dry-run']
        for bad in (['--pure-latent-lambda', '0'], ['--pure-latent-kl-alpha', 'nan']):
            with pytest.raises(SystemExit):
                runner.parse(argv+bad)
    out = subprocess.check_output([sys.executable, '-B', runner.__file__, *argv], text=True)
    assert json.loads(out)['tasks'] == ['L0'] and not list(tmp_path.iterdir())
    for bad in (['--auto-action', 'stop'], ['--warmup-steps', '41'], ['--band-rho', 'nan', '1', '1']):
        with pytest.raises(SystemExit):
            runner.parse(argv+bad)
    daily = runner.parse(['--mode', 'daily24', '--run-id', 'r1_day01', '--work-root', str(tmp_path)])
    src = daily.root
    paths = {k: str(tmp_path/k) for k in daily.revisions}
    for k in paths:
        publish_file(tmp_path/k/'config.json', {})
    doc = runner.manifest(daily, list(CARDS), 'a'*40, paths, {'skywork': 'pin'})
    publish_file(src/'frozen.json', doc)
    publish_file(src/'run.json', rd.run_identity(doc))
    publish_file(src/'inputs/order0.json', list(range(6400)))
    publish_file(src/'inputs/split.json', {'split_id': 'same'})
    rd.receipt(src, 'data', [src/'inputs/order0.json', src/'inputs/split.json'])
    for key, value in [('cal4', []), ('plan4', dict(student_key='r1_7', calibration_id=calibration_id([], 'r1_7')))]:
        publish_file(src/(key+'.json'), value)
        rd.receipt(src, key, [src/(key+'.json')])
    a = runner.parse(argv+['--source-run-id', 'r1_day01'])
    assert runner.warm_dry_run(a) == 0 and json.loads(capsys.readouterr().out)['source_checked']
    assert a.no_upload and a.auto_action == 'none' and not a.root.exists()
    if pure:
        checked = json.loads(subprocess.check_output([sys.executable, '-B', runner.__file__, *a.argv], text=True))
        assert checked['tasks'] == ['L0'] and checked['source_checked'] and not checked['cuda_initialized']
        assert (checked['pure_latent_lambda'], checked['pure_latent_kl_alpha']) == (30., 1.5)
        assert checked['export_steps'] == [30] and checked['train_steps'] == 30
    job = runner.warm_manifest(a, list(CARDS), 'b'*40)
    publish_file(a.launch, job)
    assert launch.control(runner.queue_args(a, CARDS)+['--dry-run'])['tasks'] == ['L0']
    publish_file(a.root/'run.json', rd.run_identity(job))
    publish_file(a.root/'frozen.json', job)
    assert runner.warm_dry_run(runner.parse(argv+['--resume'])) == 0
    rd.warm_inputs(job['runtime'], Protocol(), a.root)
    assert rd.sha(src/'inputs/order0.json') == rd.sha(a.root/'inputs/order0.json')
    assert rd.verified(a.root, 'plan4') and not (a.root/'scale4.json').exists()
    q = supervisor.Supervisor(job, CARDS, Observer(), None)
    assert q.keys == {'L0'} and not q.early_shards
    result = scheduler.schedule(CARDS, q.done, tasks=q.tasks, disk_gib=q.cfg['disk_gib'],
                                disk_charge_fn=q.disk_charge_fn, ram_gib=q.cfg['ram_gib'], ram_by_task=q.ram)
    assert set(result['assignments']) == {'L0'} and len(result['assignments']['L0']) == 4
    publish_file(src/'inputs/order0.json', [])
    with pytest.raises(ValueError, match='receipt'):
        runner.warm_manifest(a, list(CARDS), 'b'*40)


@pytest.mark.parametrize('shift', [False, True])
def test_pure_latent_kl_gradient_and_no_token_leak(shift, monkeypatch):
    args = models('qwen2', checkpointing=True)
    actor = args[0]
    if shift:
        with torch.no_grad():
            actor.lm_head.weight.add_(.04*torch.randn_like(actor.lm_head.weight))
    scored = fs.score_batch(*args, BATCH, selection='fixed', **OPTIONS)
    oracle = deepcopy(actor)
    zero = replace(scored.direct, coefficients=torch.zeros_like(scored.direct.coefficients))
    kl, rel = naive(oracle, replace(scored, direct=zero), 1., 7, 2)
    expected = 30.*rel+1.5*kl
    expected.backward()
    monkeypatch.setattr(fs, 'direct_loss', lambda *a, **k: pytest.fail('Direct loss evaluated'))
    previous = None
    for coef in (scored.direct.coefficients, torch.full_like(zero.coefficients, float('nan'))):
        actor.zero_grad(set_to_none=True)
        batch = replace(scored, direct=replace(scored.direct, coefficients=coef))
        totals = torch.zeros(2, dtype=torch.double)
        loss = fs.replay(actor, batch, term='pure_latent_kl', pure_latent_lambda=30., alpha=1.5,
                         global_tokens=7, global_responses=2, loss_totals=totals)
        torch.testing.assert_close(loss, expected, rtol=1e-8, atol=1e-11)
        loss.backward()
        compare_gradients(actor, oracle)
        assert rel.item() > 0 and actor.model.layers[0].mlp.down_proj.weight.grad.norm() > 0
        assert totals[0].item() > 0 if shift else totals[0].item() == 0.
        assert (actor.lm_head.weight.grad.norm().item() > 0) == shift
        if previous is not None:
            assert all(torch.equal(p.grad, g) for p, g in zip(actor.parameters(), previous, strict=True))
        previous = [p.grad.clone() for p in actor.parameters()]


def test_pure_worker_single_backward_and_fixed_alpha(v3_run, monkeypatch):
    root, bundle, kw = v3_run
    kw.update(pure_latent_lambda=23., pure_latent_kl_alpha=1.7, dynamic_align_rho=None,
              dynamic_align_schedule=None, dynamic_align_band_telemetry=False, export_steps=(3,))
    (root/'scale4.json').unlink()
    monkeypatch.setattr(objective.KLController, 'before_step', lambda *a, **k: pytest.fail('dynamic alpha'))
    monkeypatch.setattr(fs, 'direct_loss', lambda *a, **k: pytest.fail('Direct loss evaluated'))
    calls = []
    backward = fs._backward
    monkeypatch.setattr(fs, '_backward', lambda loss: calls.append(1) or backward(loss))
    assert workers.train(root, 'L0', bundle, **kw)
    assert len(calls) == 3*P.prompts*((P.repeats+1)//2) and not (root/'D0').exists()
    assert rd.verified(root, 'L0@3') and rd.verified(root, 'L0')
    assert [p.name for p in (root/'L0/checkpoints').glob('gen-*')] == ['gen-3']
    for i in (1, 2, 3):
        info = read_json(root/f'L0/steps/{i}.json')
        assert info['mode'] == 'pure_latent_kl' and not info['direct_loss_active']
        assert info['alpha'] == info['pure_latent_kl_alpha'] == 1.7 and info['pure_latent_lambda'] == 23.
        assert info['kl_raw'] >= 0 and info['relation_loss'] > 0 and info['grad_norm'] > 0 and info['wall_s'] > 0
    with pytest.raises(ValueError):
        workers.train(root, 'L0', bundle, **dict(kw, pure_latent_lambda=30.))
