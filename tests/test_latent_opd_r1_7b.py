"""R1-7B bounded D/L run and passive support overlap: offline CPU acceptance."""
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoConfig, Qwen2ForCausalLM

from test_latent_opd_cpu1 import tiny
from test_latent_opd_cpu3 import BATCH, models
from test_latent_opd_runtime import CARDS, P, Observer, document, inputs
from w2s.latent_opd import fsdp_step as fs, launch, leases, objective, overlap, policy_export as pe
from w2s.latent_opd import runtime_data as rd, student, supervisor, tokens, worker_entry, workers
from w2s.latent_opd.eval_runner import publish_file, read_json
from w2s.latent_opd.grade import grade
from w2s.latent_opd.spec import Protocol, calibration_id, fingerprint


@pytest.fixture(scope='module', autouse=True)
def cpu_only():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(711)
        yield
    torch.set_num_threads(threads)


def config():
    return dict(student_key='r1_7', train_steps=40, train_gpus=4, export_steps=[40],
                selection='fixed', dynamic_align_schedule='cosine_m2', schedule_horizon=100,
                dynamic_align_rho=.7, dynamic_align_probe_q=64, dynamic_align_band_telemetry=True,
                eval_panels=['aime24', 'aime25'], eval_repeats=4, eval_block_order='panel_round_robin',
                rollout_kv_gib=6.5, rollout_max_num_seqs=32, overlap_telemetry=True,
                model_revisions={'r1_7': 's', 'r1_15': 'w0', 'justrl': 'w+'})


def test_real_local_r1_bindings():
    cache = Path(os.environ.get('W2S_TOKENIZER_FIXTURES', 'tok_check'))
    paths = {k: cache/('deepseek-ai__DeepSeek-R1-Distill-Qwen-'+size) for k, size in
             [('r1_7', '7B'), ('r1_15', '1.5B')]}
    if not all((p/'tokenizer.json').is_file() for p in paths.values()):
        pytest.skip('set W2S_TOKENIZER_FIXTURES to the local tok_check directory')
    plus = Path('tmp/aime_colab/JustRL')
    paths['justrl'] = plus if (plus/'tokenizer.json').is_file() else paths['r1_15']
    s, w = worker_entry._spaces(dict(student_key='r1_7', models=paths))
    cfg = AutoConfig.from_pretrained(paths['r1_7'], local_files_only=True)
    schema = pe.schema(cfg)
    assert schema['lm_head.weight'].shape == schema['model.embed_tokens.weight'].shape == (152064, 3584)
    assert s.model.vocab_size == 152064 and w.model.vocab_size == 151936 and not pe.aliases(cfg)
    assert s.actions == w.actions and len(s.actions) == 151646
    assert s.model.controls == (151648, 151649, 151643) and s.model.eos == s.model.pad
    assert s.text_positions([151648, 7, 151649, 8, 151643, 151643], valid_length=5) == (1, 3)
    prompts = [tokens.render(x, 'Solve: 10 + 20.') for x in (s, w)]
    assert prompts[0].ids == prompts[1].ids and prompts[0].text.endswith('<think>\n')
    assert tokens.common_boundaries(*prompts)
    assert not grade(r'\boxed{3}', '3', contest='aime', student_key='r1_7',
                     protocol=Protocol(thinking='nonthinking')).strict_score


@pytest.mark.parametrize('layers,limits', [(28, (9, 18)), (36, (12, 24))])
def test_real_untied_bands_and_abc(layers, limits):
    hf = student.tiny_qwen('qwen2', layers=layers, vocab_size=40)
    assert isinstance(hf, Qwen2ForCausalLM) and student.verify_model_contract(hf, False) > 0
    assert hf.lm_head.weight is not hf.model.embed_tokens.weight
    assert hf.model.layers[0].self_attn.q_proj.bias is not None
    assert not hasattr(hf.model.layers[0].self_attn, 'q_norm')
    actor = fs.wrap_model(hf)
    params = list(actor.parameters())
    bands = fs._parameter_bands(actor, params)
    for (name, p), band in zip(actor.named_parameters(), bands, strict=True):
        if name.startswith('model.layers.'):
            depth = int(name.split('.')[2])
            assert band == sum(depth >= boundary for boundary in limits)
        else:
            assert band == 3
        p.grad = torch.full_like(p, band-1.)
    direct = [torch.ones_like(p) for p in params]
    grouped = fs._gradient_abc(params, direct, None, bands=bands)
    assert [sum(col) for col in zip(*grouped)] == fs._gradient_abc(params, direct, None)
    assert all(row[0] > 0 for row in grouped)


def test_control_fingerprints_limits_and_clock(tmp_path):
    root, doc = document(tmp_path)
    assert rd.run_identity(doc)['manifest_id'] == fingerprint('launch-v1', doc)
    assert calibration_id([]) == fingerprint('calibration', []) != calibration_id([], 'r1_7')
    assert rd.rollout_limits({}) == (14*2**30, 32)
    assert rd.rollout_limits({'rollout_kv_cache_gib': 24}) == (24*2**30, 32)
    assert rd.rollout_limits(config()) == (int(6.5*2**30), 32)
    assert [fs._cosine_m2(i, 40, 100) for i in range(1, 41)] == [fs._cosine_m2(i, 100) for i in range(1, 41)]
    assert fs._cosine_m2(40, 40) == 0 and fs._cosine_m2(40, 40, 100) == pytest.approx(.664, abs=.001)
    cfg = doc['runtime'] | config()
    argv = ['--protocol', str(root/'frozen.json'), '--tier', 'A', '--gpus', ','.join(CARDS), '--dry-run']
    def run(**changes):
        publish_file(root/'frozen.json', dict(doc, runtime=cfg | changes))
        return launch.control(argv)
    status = run()
    assert status['student_key'] == 'r1_7' and not status['nvml_queried'] and not status['cuda_initialized']
    assert status['manifest_id'] != run(schedule_horizon=101)['manifest_id']
    assert status['manifest_id'] != run(student_key='qwen4', model_revisions={
        'qwen4': 's', 'r1_15': 'w0', 'justrl': 'w+'})['manifest_id']
    for bad in [dict(student_key='qwen17'), dict(student_key='qwen4'), dict(schedule_horizon=39),
                dict(rollout_kv_gib=False), dict(rollout_kv_gib=-1), dict(rollout_max_num_seqs=3.5),
                dict(eval_panels=['aime24']*2), dict(eval_repeats=6), dict(overlap_telemetry=1),
                dict(export_steps=[41]), dict(early_eval_step=5), dict(single_gpu_4b=True),
                dict(models={'qwen4': 'old'}), dict(train_gpus=3), dict(dynamic_align_rho=None)]:
        with pytest.raises(ValueError):
            run(**bad)


@pytest.mark.parametrize('shards', [0, 2, 4])
def test_paired_bounded_graph_and_eval_extension(tmp_path, shards):
    root, doc = inputs(tmp_path)
    cfg = doc['runtime']
    cfg.update(config(), sharded_early_eval=shards)
    publish_file(root/'run.json', rd.run_identity(doc))
    publish_file(root/'frozen.json', doc)
    doc = read_json(root/'frozen.json')  # CLI reads the manifest from JSON
    cfg = doc['runtime']
    for arm in rd.ARMS:
        path = root/'exports'/(arm+'@40')/'manifest.json'
        publish_file(path, dict(identity=dict(arm=arm, step=40), tensors=[]))
        rd.receipt(root, arm+'@40', [path])
    evaluations = {arm: rd.early_shards(shards, arm) or (arm+'.early',) for arm in rd.ARMS}
    tasks = set(sum(evaluations.values(), ()))
    def recover():
        with leases.try_lock(root/'supervisor.lock') as lock:
            return supervisor.Supervisor(doc, CARDS, Observer(), lock, resume=True)
    queue = recover()
    assert queue.keys == {'cal4', 'plan4', 'scale4', *rd.ARMS, *tasks}
    assert {'D0@40', 'L0@40'} <= queue.done
    assert all(t.requires[0] == t.key[:2]+'@40' for t in queue.tasks if t.key in tasks)
    ids = {}
    for first in (0, 4):
        if first:
            cfg['eval_repeats'] = 8
            publish_file(tmp_path/'extend.json', doc)
            launch.control(['--protocol', str(tmp_path/'extend.json'), '--tier', 'A', '--gpus', ','.join(CARDS),
                            '--dry-run', '--resume'])
            assert read_json(root/'frozen.json')['runtime']['eval_repeats'] == 4
            rd.check_resume(root, doc)
            assert not any(rd.verified(root, k) for k in tasks)
            assert not recover().done.intersection(tasks)
        for arm, names in evaluations.items():
            seen = set()
            def generate(rows):
                for row in rows:
                    key = row['panel'], row['qid'], row['rep']
                    assert first <= row['rep'] < first+4 and key not in seen
                    seen.add(key)
                return [dict(panel=r['panel'], qid=r['qid'], rep=r['rep'], seed=r['seed'], token_ids=[42],
                             finish_reason='stop', seconds=.01) for r in rows]
            for task in names:
                m = rd.eval_manifest(root, task, P)
                assert m.weights == arm+'@40' and ids.setdefault(task, m.generation_id) == m.generation_id
                assert rd.evaluate(root, task, P, generate, lambda _: r'</think>\boxed{42}')
            assert len(seen) == 240 and {k[0] for k in seen} == {'aime24', 'aime25'}
            full = rd.eval_manifest(root, arm+'.early', P)
            assert [b.requests[0].panel for b in full.blocks] == ['aime24', 'aime25']*(6 if not first else 12)
            assert sum(len(b.requests) for b in full.blocks) == 60*(first+4)
        assert tasks <= recover().done and all(rd.verified(root, k) for k in tasks)
    for new in (dict(eval_repeats=4), dict(schedule_horizon=80), dict(student_key='qwen4')):
        with pytest.raises(ValueError, match='foreign resume'):
            rd.check_resume(root, dict(doc, runtime=cfg | new))


def test_bounds_windows_edges_and_rank_merge():
    p = torch.tensor([[.7, .2], [.05, .1], [.2, .1]], dtype=torch.double, requires_grad=True)
    q = torch.tensor([[.3, .4], [.8, .1], [.2, .1]], dtype=torch.double)
    lp, lq = p.log(), torch.cat((q, q[:, :1]), 1).log()
    bounds = overlap.bounds(lp, lq)
    assert not bounds.requires_grad and torch.equal(bounds, overlap.bounds(lp, lq[:, :2]))
    torch.testing.assert_close(bounds, torch.tensor([[.5, .6], [.15, .25], [.3, 1.]], dtype=torch.double))
    assert ((0 <= bounds[:, 0]) & (bounds[:, 0] <= bounds[:, 1]) & (bounds[:, 1] <= 1)).all()
    layout = SimpleNamespace(body=(0, 2), selected=(0, 1), response=(1, 77, 2), boundaries=(1, 2))
    obs = overlap.observe(lp, lq, [layout])
    assert torch.equal(obs[0][1, 2:], bounds[0])  # middle control action never enters the window
    batch = SimpleNamespace(layouts=(layout,), overlap=obs)
    protocol = replace(P, stride=1)
    local = overlap.summarize([batch], protocol, 1, 0, None)
    assert local['anchors']['O_lo']['mean'] == pytest.approx(.4)
    assert local['preceding_32']['width']['mean'] == pytest.approx(.1)
    assert local['causal_edge_lo']['count'] == 5
    assert local['causal_edge_lo']['mean'] == pytest.approx((.5*2+.3*3)/5)
    parts = []
    for rank in range(2):
        overlap.summarize([batch], protocol, 2, rank, lambda x: parts.append(x) or x)
    assert overlap.summarize([batch], protocol, 2, 1, lambda _: sum(parts)) == overlap.summarize(
        [batch, batch], protocol, 1, 0, None)


def test_overlap_uses_only_top16_and_strict_preceding_32():
    p = torch.full((35, 16), .04, dtype=torch.float64)
    q = torch.full_like(p, .02)
    q[:2] = .03
    q[-1] = .01
    # Anchor 34 excludes itself and positions 0,1. Column 17 duplicates a sampled top-K rank.
    layout = SimpleNamespace(body=tuple(range(35)), selected=(34,), response=(1,)*35)
    observed, = overlap.observe(p.log(), torch.cat((q, q[:, :1]), 1).log(), [layout])
    assert observed[0].tolist() == pytest.approx([.16, .52, .32, .68])
    args = models('qwen2')
    plain = fs.score_batch(*args, BATCH, overlap_telemetry=True)
    gated = fs.score_batch(*args, BATCH, gate_cdfs=([-100.], [-100.]), overlap_telemetry=True)
    assert all(torch.equal(x, y) for x, y in zip(plain.overlap, gated.overlap, strict=True))


@pytest.mark.parametrize('aligned', [False, True])
def test_overlap_bitwise_noop_on_real_qwen2(aligned):
    args = models('qwen2', checkpointing=True)
    proto = replace(P, prompts=1, repeats=2, stride=1)
    opt_args = dict(protocol=proto, selection='fixed', scale=5. if aligned else 0.)
    if aligned:
        opt_args.update(dynamic_align_schedule='cosine_m2', schedule_horizon=100, step=40, steps=40,
                        dynamic_align_rho=.7, dynamic_align_probe_q=1, dynamic_align_band_telemetry=True)
    def step(enabled):
        actor = deepcopy(args[0])
        opt = fs.optimizer_for(actor)
        info = fs.train_step(actor, *args[1:], [BATCH], opt, objective.KLController(),
                             overlap_telemetry=enabled, **opt_args)
        return actor, opt, info
    baseline, opt, plain = step(False)
    observed, actual, info = step(True)
    signals = info.pop('overlap_telemetry')
    assert signals['anchors']['O_lo']['count'] == 3 and signals['preceding_32']['O_lo']['count'] == 2
    assert {k: v for k, v in info.items() if k != 'replay_s'} == {k: v for k, v in plain.items() if k != 'replay_s'}
    for p, q in zip(baseline.parameters(), observed.parameters(), strict=True):
        assert torch.equal(p.grad, q.grad) and torch.equal(p, q)
        assert all(torch.equal(v, actual.state[q][k]) for k, v in opt.state[p].items())


def test_fixed_calibration_paired_exports_and_capacity_log(tmp_path):
    root, doc = inputs(tmp_path)
    protocol = replace(P, dynamic_ot_steps=(0, 50))
    hf = student.tiny_qwen('qwen2', vocab_size=260)
    teachers = [fs.wrap_model(student.tiny_qwen('qwen2', vocab_size=260).eval().requires_grad_(False))
                for _ in range(2)]

    def bundle():
        return workers.Models(fs.wrap_model(deepcopy(hf)), fs.wrap_model(student.clone_frozen_reference(hf)),
                              *teachers, tiny(True), tiny(True))

    def answer(rows):
        return [dict(**r, token_ids=[257, 65, 77, 80+r['rep'], 70, 258, 256], finish_reason='stop') for r in rows]

    fixed = answer(workers.requests(read_json(root/'inputs/calibration.json'), 0, protocol, calibration=True))
    publish_file(root/'cal4.json', fixed)
    rd.receipt(root, 'cal4', [root/'cal4.json'])
    models = bundle()
    plan = workers.wave_plan(root, models, fixed, protocol, student_key='r1_7')
    assert workers.calibrate(root, models, fixed, plan, protocol, student_key='r1_7', selection='fixed') > 0
    scale = read_json(root/'scale4.json')
    assert scale['selection'] == 'fixed' and scale['student_key'] == 'r1_7'
    assert scale['calibration_id'] == calibration_id(fixed, 'r1_7')
    assert scale['scale_id'] != workers._scale_contract(fixed, plan, 'r1_7', 'jsd')['scale_id']
    peaks = {}

    def sample(snapshot, version, wanted, group):
        peaks.update(rollout_peak_allocated=111, rollout_peak_reserved=222, host_peak_bytes=333)
        assert version.step in (0, 1)
        return answer(wanted)

    options = dict(protocol=protocol, steps=2, code_sha='fixture', scratch=root/'scratch', save_checkpoints=False,
                   model_id=config()['model_revisions'], selection='fixed', export_steps=(2,), student_key='r1_7',
                   overlap_telemetry=True, rollout_metrics=peaks)
    with pytest.raises(ValueError, match='scale or selection'):
        workers.train(root, 'L0', models, sample, **dict(options, selection='jsd'))
    with pytest.raises(ValueError, match='calibration trajectories'):
        workers.train(root, 'D0', models, sample, **dict(options, student_key='qwen4'))
    for arm in rd.ARMS:
        alignment = dict(dynamic_align_schedule='cosine_m2', dynamic_align_rho=.7, dynamic_align_probe_q=P.prompts,
                         schedule_horizon=100, dynamic_align_band_telemetry=True) if arm == 'L0' else {}
        assert workers.train(root, arm, bundle(), sample, **options, **alignment)
        assert rd.verified(root, arm) and rd.verified(root, arm+'@2')
        assert not (root/arm/'steps/3.json').exists()
        row = read_json(root/arm/'steps/2.json')
        assert row['parent_peak_reserved'] == row['parent_peak_allocated'] == 0  # no CUDA in this test
        assert all(row[k] == v for k, v in peaks.items()) and row['wall_s'] > 0
        assert row['overlap_telemetry']['anchors']['O_lo']['count'] == 8
        if arm == 'L0':
            assert row['schedule_horizon'] == 100 and row['schedule_z'] == fs._cosine_m2(2, 100)
    publish_file(root/'frozen.json', dict(doc, runtime=dict(config(), train_steps=2, export_steps=[2])))
    rd.reports(root, protocol, evaluation=False)
    assert rd.verified(root, 'dynamic')


def test_entry_paired_export_options_and_capacity_only(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from transformers import AutoModelForCausalLM
    load, train = MagicMock(), MagicMock()
    monkeypatch.setattr(torch.cuda, 'set_device', lambda _: None)
    monkeypatch.setattr(AutoModelForCausalLM, 'from_pretrained', load)
    monkeypatch.setattr(worker_entry, '_loaded', lambda job: None)
    monkeypatch.setattr(worker_entry, '_spaces', lambda cfg: (None, None))
    monkeypatch.setattr(fs, 'wrap_model', lambda obj, **kw: obj)
    monkeypatch.setattr(workers, 'train', train)
    cfg = dict(config(), models=dict(r1_7='student', justrl='plus', r1_15='base'), code_sha='fixture')
    for arm in rd.ARMS:
        worker_entry._training(dict(task=arm, rank=0, world=1, scratch=tmp_path), tmp_path, cfg, Protocol())
        assert [c.args[0] for c in load.call_args_list[-4:]] == ['student', 'student', 'plus', 'base']
        opts = train.call_args.kwargs
        assert opts['student_key'] == 'r1_7' and opts['steps'] == 40 and opts['export_steps'] == (40,)
        assert opts['selection'] == 'fixed' and opts['overlap_telemetry']
        assert opts.get('schedule_horizon') == (100 if arm == 'L0' else None)
    root, doc = document(tmp_path)
    doc['runtime'].update(cfg, train_steps=3, export_steps=[], save_checkpoints=False)
    with leases.try_lock(root/'supervisor.lock') as lock:
        queue = supervisor.Supervisor(doc, CARDS, Observer(), lock)
        assert queue.keys == {'cal4', 'plan4', 'scale4', 'D0', 'L0'}
        assert all(queue.disk_charge_fn(t) <= 10 for t in queue.tasks)
        assert all(t.min_gpus == 4 for t in queue.tasks if t.key in ('scale4', *rd.ARMS))


def _gloo_actor(rank, folder):
    from unittest.mock import patch
    import safetensors
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoModelForCausalLM
    torch.distributed.init_process_group('gloo', init_method=(folder/'rdzv').as_uri(), rank=rank, world_size=4)
    try:
        mesh = init_device_mesh('cpu', (4,))
        with patch.object(safetensors, 'safe_open', wraps=safetensors.safe_open) as reader:
            actor = fs.load_sharded_actor(folder, mesh, workers.Group(rank, 4), device='cpu')
            assert reader.called == (rank == 0)
        old = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.float32, local_files_only=True)
        for name, p in actor.named_parameters():
            ref = old.get_parameter(name)
            assert p.requires_grad and p.dtype == torch.float32
            assert torch.equal(p.to_local(), ref.chunk(4, 0)[rank])
        assert torch.equal(actor.model.rotary_emb.inv_freq, old.model.rotary_emb.inv_freq)
    finally:
        torch.distributed.destroy_process_group()


def test_r1_meta_rank0_real_four_rank_gloo(tmp_path):
    hf = student.tiny_qwen('qwen2', vocab_size=260).bfloat16()
    hf.save_pretrained(tmp_path, max_shard_size='10KB')
    torch.multiprocessing.spawn(_gloo_actor, args=(tmp_path,), nprocs=4)


def test_frozen_load_serialized_before_rendezvous(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import time
    active = []
    def load(rank):
        def do_load():
            active.append(rank)
            time.sleep(.01)
            assert active == [rank]
            return active.pop()
        return worker_entry._serialized_load(tmp_path, do_load)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(load, range(4))) == list(range(4))


def test_daily_lineage_reopens_both_arms_and_rejects_drift(tmp_path):
    root, doc = document(tmp_path)
    doc['runtime'].update(config(), daily_phase='train40', keep_checkpoint_steps=[40], save_checkpoints=True,
                          sharded_early_eval=4, ram_gib=108, disk_gib=640)
    publish_file(root/'run.json', rd.run_identity(doc))
    publish_file(root/'frozen.json', doc)
    doc = read_json(root/'frozen.json')
    cfg = doc['runtime']
    with leases.try_lock(root/'supervisor.lock') as lock:
        queue = supervisor.Supervisor(doc, CARDS, Observer(), lock)
        assert max(queue.ram.values()) <= 108 and not queue.early_shards
    evaluation = dict(doc, runtime=rd.daily_config(cfg, 'eval4'))
    extended = dict(doc, runtime=rd.daily_config(cfg, 'train100'))
    with pytest.raises(ValueError, match='gen-40'):
        rd.check_resume(root, evaluation)
    for arm in rd.ARMS:
        folder = root/arm/'checkpoints'
        publish_file(folder/'latest.json', {'generation': 40})
        publish_file(folder/'gen-40/COMMITTED', {})
        rd.receipt(root, arm, [folder/'latest.json'])
        file = root/'exports'/(arm+'@40')/'manifest.json'
        publish_file(file, dict(identity=dict(arm=arm, step=40), tensors=[]))
        rd.receipt(root, arm+'@40', [file])
    rd.check_resume(root, evaluation)
    with pytest.raises(ValueError, match='@4 evidence'):
        rd.check_resume(root, extended)
    for arm in rd.ARMS:
        for task in rd.early_shards(4, arm):
            rd.receipt(root, task, [root/'run.json'])
    rd.receipt(root, 'dynamic', [root/'run.json'])
    for change in (dict(lr=1.), dict(dynamic_align_rho=.9), dict(student_key='qwen4'), dict(export_steps=[100])):
        with pytest.raises(ValueError):
            rd.check_resume(root, dict(extended, runtime=extended['runtime'] | change))
    rd.check_resume(root, extended, dry_run=True)
    assert read_json(root/'frozen.json') == evaluation
    rd.check_resume(root, extended)
    assert rd.run_identity(doc) == rd.run_identity(extended)
    assert all(not rd.verified(root, key) for key in (*rd.ARMS, 'dynamic'))
    assert all(rd.verified(root, arm+'@40') for arm in rd.ARMS)
    with pytest.raises(ValueError):
        rd.check_resume(root, evaluation)


def test_daily_adamw_and_cosine_continue_40_to_100(tmp_path, monkeypatch):
    """Real workers.train, checkpoint rotation, AdamW and controller; deterministic synthetic gradient."""
    from itertools import count
    from w2s.latent_opd import checkpoint as cp
    monkeypatch.setattr(workers, 'time', SimpleNamespace(monotonic=count().__next__))
    root, _ = document(tmp_path)
    p = replace(P, dynamic_ot_steps=(0, 50, 100))
    order = [dict(id=str(i), text='q') for i in range(100*p.prompts)]
    publish_file(root/'inputs/order0.json', order)
    publish_file(root/'inputs/split.json', {'split_id': 'same'})
    rows = [dict(id='a', token_ids=[1])]
    plan = torch.ones(1, 1, dtype=torch.float64)
    publish_file(root/'cal4.json', rows)
    publish_file(root/'plan4.json', dict(plan=plan.tolist(), student_key='r1_7', calibration_id=calibration_id(rows, 'r1_7')))
    publish_file(root/'scale4.json', dict(workers._scale_contract(rows, plan, 'r1_7', 'fixed'), lambda_1to1=.2))
    for k in ('plan4', 'scale4'):
        rd.receipt(root, k, [root/(k+'.json')])
    monkeypatch.setattr(pe, 'publish', lambda *args, **kwargs: None)
    monkeypatch.setattr(pe, 'retire_transient', lambda *args: None)
    monkeypatch.setattr(workers, 'validate_outputs', lambda *args: None)
    monkeypatch.setattr(workers, '_batches', lambda *args: ())
    monkeypatch.setattr(workers, '_export', lambda *args: None)
    def audit(root, models, arm, step, *args):
        for kind in ('fixed_cal', 'on_policy'):
            publish_file(root/arm/'audit'/f'{kind}-{step}.json', {})
    monkeypatch.setattr(workers, '_audit', audit)
    seen = []
    def step(actor, *args, step, steps, schedule_horizon, **kw):
        opt, ctrl = args[-2:]
        z = fs._cosine_m2(step, steps, schedule_horizon)
        weight = next(actor.parameters())
        if step == 41:
            state = opt.state[weight]
            assert state['step'].item() == 40 and ctrl.alpha == .04
            assert torch.equal(state['exp_avg'], saved['exp_avg'])
            assert torch.equal(state['exp_avg_sq'], saved['exp_avg_sq'])
            assert torch.equal(weight, saved['weight'])
        weight.grad = torch.full_like(weight, z)
        opt.step()
        ctrl.alpha = step/1000
        seen.append(z)
        return dict(global_tokens=1, m3_shadow_z_next=z)
    monkeypatch.setattr(fs, 'train_step', step)
    def sample(snapshot, version, wanted, group):
        assert int(wanted[0]['id']) == version.step*p.prompts
        return []
    folder = root/'L0/checkpoints'
    for stop in (40, 100):
        models = workers.Models(torch.nn.Linear(2, 1, bias=False), None, None, None, None, None)
        workers.train(root, 'L0', models, sample, steps=stop, protocol=p, code_sha='same', model_id=config()['model_revisions'],
                      scratch=root/'scratch', save_every=20, daily=True, keep_checkpoint_steps=(40,),
                      export_steps=(40,) if stop == 40 else (40, 100), dynamic_align_schedule='cosine_m2',
                      dynamic_align_rho=.7, dynamic_align_probe_q=2, student_key='r1_7', selection='fixed', schedule_horizon=100)
        pointer = read_json(folder/'latest.json')
        assert pointer['generation'] == stop
        if stop == 40:
            saved = cp.read_rank(folder, pointer['run'])['params']['weight']
    assert (folder/'gen-40/COMMITTED').is_file() and (folder/'gen-100/COMMITTED').is_file()
    assert seen == [fs._cosine_m2(i, 100) for i in range(1, 101)]
