"""CPU only: real tiny Qwen backbones, distinct byte vocabularies and native templates."""
import gc
import json
from pathlib import Path
import weakref

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM,
                          Qwen3Config, Qwen3ForCausalLM)

from scripts import eval_v5_gate_probe as probe
from w2s.latent_opd import assets, leases, worker_entry, workers
from w2s.latent_opd.eval_runner import publish_file, read_json
from w2s.latent_opd.spec import MODELS, Model, Protocol, fingerprint
from w2s.latent_opd.tokens import ActionSpace, render


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def tiny(student):
    # Reverse native IDs so that even ordinary tokens must travel via shared ranks.
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet(), reverse=not student)
    backend = Tokenizer(models.BPE({s: i for i, s in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    specials = ['<pad>', '<eos>', '<think>', '</think>'] if student else [
        '<unused0>', '<unused1>', '<unused2>', '<unused3>', '<eos>', '<think>', '</think>']
    backend.add_special_tokens(specials)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<eos>',
                                  pad_token='<pad>' if student else '<eos>')
    suffix = '\n' if student else '\n<think>\n'
    tok.chat_template = "{{ messages[0]['content'] + " + repr(suffix) + " }}"
    contract = Model('tiny', 'qwen3' if student else 'r1', 264, student, tok.eos_token_id,
                     tok.pad_token_id, tuple(tok.convert_tokens_to_ids(['<think>', '</think>'])), 256)
    space = ActionSpace.bind(contract, tok, embedding_rows=264, head_rows=264, tied=student)
    cfg, cls = (Qwen3Config, Qwen3ForCausalLM) if student else (Qwen2Config, Qwen2ForCausalLM)
    model = cls(cfg(hidden_size=16, intermediate_size=32, head_dim=8, num_hidden_layers=1,
                    num_attention_heads=2, num_key_value_heads=1, vocab_size=264,
                    max_position_embeddings=256, tie_word_embeddings=student,
                    pad_token_id=contract.pad, eos_token_id=contract.eos, bos_token_id=0)).eval()
    return model, space


@pytest.mark.parametrize('student', [True, False])
@torch.inference_mode()
def test_tiled_vs_dense_legal_fp64(student):
    model, space = tiny(student)
    model.double()
    hidden = model.model(torch.tensor([[1, 7, 3, 9, 6]])).last_hidden_state[0]
    ranks = torch.tensor([0, 31, 99, 257, 258])
    head = model.lm_head.weight[list(space.actions)]
    for scale in (1., 500.):
        dense = model.lm_head(hidden*scale)[:, list(space.actions)].log_softmax(-1)
        for tile in (31, 256, 1024):
            logp, entropy = probe.tiled_stats(hidden*scale, head, ranks, tile=tile)
            torch.testing.assert_close(logp, dense[torch.arange(len(ranks)), ranks], atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(entropy, -(dense.exp()*dense).sum(-1), atol=1e-11, rtol=1e-11)


def test_full_action_count_fp32_and_midrank():
    h, w = torch.randn(4, 8), torch.randn(151646, 8)
    ranks = torch.tensor([0, 8191, 8192, len(w)-1])
    lp, entropy = probe.tiled_stats(h, w, ranks)
    dense = (h @ w.T).double().log_softmax(-1)
    torch.testing.assert_close(lp, dense[torch.arange(4), ranks], atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(entropy, -(dense.exp()*dense).sum(-1), atol=2e-6, rtol=1e-6)
    sample = [-3., 0., 0., 1.]
    assert [probe.midrank(sample, x) for x in (-4, -3, -1, 0, .5, 1, 2)] == [0, .125, .25, .5, .75, .875, 1]
    assert probe.midrank([1.]*256, 1.) == .5
    with pytest.raises(ValueError):
        probe.midrank([], 0.)
    with pytest.raises(ValueError):
        probe.midrank(sample, float('nan'))


@torch.inference_mode()
def test_native_mapping_and_causal_body_only():
    assert set(MODELS['qwen4'].controls).isdisjoint(MODELS['r1_15'].controls)
    assert MODELS['r1_15'].eos == MODELS['r1_15'].pad
    student, s = tiny(True)
    teacher, t = tiny(False)
    mapping = s.mapping_to(t)
    assert tuple(mapping[i] for i in s.model.controls) == t.model.controls
    a, b, eos = s.model.controls
    prompts = tuple(render(space, 'x').ids for space in (s, t))
    responses = [(a, 7, b, 21, eos), (2, eos), (a, b, eos)]
    routes = [probe.route(s, prompts, 'aime25', 'x', i, i, ids) for i, ids in enumerate(responses)]
    assert [r.body for r in routes] == [(1, 3), (0,), ()]
    with pytest.raises(ValueError):
        probe.route(s, prompts, 'aime25', 'x', 0, 0, [s.model.pad])
    for j, (model, space) in enumerate(((student, s), (teacher, t))):
        model.double()
        head = model.lm_head.weight[list(space.actions)]
        scores = probe.score_batch(model, space, head, routes, j)
        assert scores[2] == [None, None]
        for n, body in enumerate(((1, 3), (0,))):
            ids = tuple(mapping[i] for i in responses[n]) if j else responses[n]
            seq = torch.tensor([prompts[j]+ids])
            logits = model(seq).logits[0, [len(prompts[j])+i-1 for i in body]]
            lp = logits[:, list(space.actions)].log_softmax(-1)
            expected = lp[torch.arange(len(body)), [space.rank[ids[i]] for i in body]].mean()
            assert scores[n] == pytest.approx([expected.item(), -(lp.exp()*lp).sum(-1).mean().item()], abs=1e-10)


def test_equal_route_weight_no_body_and_mad():
    cdfs = {k: [0., 1.] for k in ('C', 'R', 'dH', 'negH')}
    rows = [dict(panel='aime24', qid='x', rep=i, C_qr=c, R_qr=r, dH_qr=1., mean_H_Wp=1.,
                 valid_body_tokens=n) for i, (c, r, n) in enumerate([(2., 2., 1), (-1., 4., 20),
                                                                     (2., -2., 3), (None, None, 0)])]
    question = probe.aggregate(rows, cdfs)
    assert question['g_q'] == .25  # mean of products, not product of means or token-weighted
    assert question['F_C_q'] == question['F_R_q'] == .5
    assert question['F_dH_q'] == .75*.75
    assert question['F_negH_q'] == 0.
    assert question['R_mad'] == 2.
    assert rows[-1]['g_qr'] == 0.


def fixture_files(root, monkeypatch):
    torch.random.default_generator.manual_seed(20261227)
    paths, specs = {}, {}
    for key in ('qwen4', 'r1_15', 'justrl'):
        model, space = tiny(key == 'qwen4')
        folder = root/key
        paths[key], specs[key] = str(folder), space.model
        model.save_pretrained(folder)
        space.tokenizer.save_pretrained(folder)
    monkeypatch.setattr(worker_entry, 'MODELS', specs)
    monkeypatch.setattr(probe, 'LEGAL_ACTIONS', 259)
    monkeypatch.setattr(probe, 'ARCH', {k: ('qwen3' if k == 'qwen4' else 'qwen2', 1, 16) for k in specs})
    protocol = Protocol()
    publish_file(root/'frozen.json', dict(runtime=dict(models=paths), protocol=vars(protocol)))
    cal = workers.requests([dict(id=f'c{i}', text=f'calibration {i}') for i in range(256)],
                           0, protocol, calibration=True)
    a, b, eos = specs['qwen4'].controls
    for i, row in enumerate(cal):
        row.update(token_ids=[a, i, b, i//2, eos], finish_reason='stop')
    publish_file(root/'cal4.json', cal)
    publish_file(root/'plan4.json', dict(calibration_id=fingerprint('calibration', cal)))
    panels = {}
    generated = root/probe.S0_ID/'generated'
    for panel in ('aime24', 'aime25', 'aime26'):
        panels[panel] = [dict(id=str(i), text=f'{panel} problem {i}', gold='NEVER_USE') for i in range(30)]
        for lo, hi in ((0, 8), (8, 16), (16, 32)):
            for start in range(0, 30, 5):
                key = f'{panel}-{lo}-{start}'
                records = [dict(panel=panel, qid=str(i), rep=r, seconds=.1,
                                seed=assets.seed(panel, str(i), r), token_ids=[a, i+r, b, i+50, eos],
                                finish_reason='stop') for r in range(lo, hi) for i in range(start, start+5)]
                digest = fingerprint('generated', [probe.S0_ID, key, records])
                publish_file(generated/(key+'.json'), dict(records=records, sha256=digest))
    publish_file(root/'inputs/panels.json', panels)
    args = probe.parse_args(['--release', str(Path.cwd()), '--r10-dir', str(root), '--s0-eval-dir',
                             str(generated), '--gpu-uuid', 'GPU-cpu-test', '--out-dir', str(root/'out')])
    assert (args.repeats, args.batch_size, args.max_resp_tokens) == (4, 2, 2048)
    args.batch_size, args.max_resp_tokens = 8, 4
    return args


def test_blind_cpu_full_schema_resume_and_integrity(tmp_path, monkeypatch):
    args = fixture_files(tmp_path, monkeypatch)
    loaded, refs = [], []
    real_load = probe.load_model

    def tracked(path, device):
        gc.collect()
        assert not any(ref() for ref in refs)
        model = real_load(path, device)
        refs.append(weakref.ref(model))
        loaded.append(Path(path).name)
        return model

    monkeypatch.setattr(probe, 'load_model', tracked)
    args.dry_run = True
    probe.run(args, 'cpu')
    assert not loaded and not args.out_dir.exists()
    args.dry_run = False
    probe.run(args, 'cpu')
    assert loaded == ['qwen4', 'r1_15', 'justrl'] and all(r() is None for r in refs)
    result = read_json(args.out_dir/'questions.json')
    calibration = read_json(args.out_dir/'calibration.json')
    assert calibration['verified'] and result['calibration_verified']
    assert len(calibration['routes']) == 256
    assert result['calibration_fingerprint'] == calibration['fingerprint']
    for key, array in calibration['cdfs'].items():
        assert len(array) == 256 and array == sorted(array)
        if key == 'C':
            assert array == sorted(r['mean_logp_Wp']-r['mean_logp_S0'] for r in calibration['routes'])
    assert len(result['questions']) == 90
    for q in result['questions']:
        assert [r['rep'] for r in q['routes']] == list(range(4))
        assert q['g_q'] == sum(r['g_qr'] for r in q['routes'])/4
        for r in q['routes']:
            assert r['valid_body_tokens'] == 2 and r['response_tokens'] == 4
            assert r['R_qr'] == r['mean_logp_Wp']-r['mean_logp_W0']
            assert r['dH_qr'] == r['mean_H_W0']-r['mean_H_Wp']
            assert r['g_qr'] == r['F_C']*r['F_R']
    for path in args.out_dir.rglob('*.json'):
        assert 'NEVER_USE' not in json.dumps(read_json(path), allow_nan=False)
    assert not list(args.out_dir.rglob('*.part'))
    # Remove the final committed group to simulate interruption; other models must stay offloaded.
    panels = read_json(tmp_path/'inputs/panels.json')
    panels['aime24'][0]['gold'] = 'DIFFERENT'
    publish_file(tmp_path/'inputs/panels.json', panels)
    sorted((args.out_dir/'Wp').glob('*.json'))[-1].unlink()
    probe.run(args, 'cpu')
    assert loaded == ['qwen4', 'r1_15', 'justrl', 'justrl']
    assert read_json(args.out_dir/'questions.json') == result
    args.max_resp_tokens = 3
    with pytest.raises(ValueError, match='checkpoint'):
        probe.run(args, 'cpu')
    block = args.s0_eval_dir/'aime24-0-0.json'
    bad = read_json(block)
    bad['records'][0]['token_ids'][1] += 1
    publish_file(block, bad)
    with pytest.raises(ValueError, match='checksum'):
        probe.run(args, 'cpu')


def test_wrong_calibration_or_repeat_rejected_before_loading(tmp_path, monkeypatch):
    args = fixture_files(tmp_path, monkeypatch)
    args.dry_run = True
    block = args.s0_eval_dir/'aime24-0-0.json'
    bad = read_json(block)
    bad['records'][0] = bad['records'][1]
    bad['sha256'] = fingerprint('generated', [probe.S0_ID, block.stem, bad['records']])
    publish_file(block, bad)
    with pytest.raises(ValueError, match='duplicate'):
        probe.run(args, 'cpu')
    publish_file(tmp_path/'plan4.json', dict(calibration_id='wrong'))
    with pytest.raises(ValueError, match='cal4'):
        probe.run(args, 'cpu')
    assert not args.out_dir.exists()


def test_uuid_lease_recheck_and_release(tmp_path, monkeypatch):
    from w2s.latent_opd import supervisor
    monkeypatch.setattr(probe, 'ROOT', tmp_path)
    calls = []

    def observe(uuid):
        calls.append(uuid)
        return leases.Observation(uuid, 2048, (42,) if len(calls) == 2 else ())

    observe.close = lambda: None
    observe.index = lambda uuid: 1
    monkeypatch.setattr(supervisor, 'nvml_observer', lambda: observe)
    with pytest.raises(RuntimeError, match='idle'):
        with probe.gpu_lease('GPU-test'):
            pytest.fail('second check must catch new compute PID')
    with probe.gpu_lease('GPU-test'):
        assert leases.try_lock(tmp_path/'locks/GPU-test.lock') is None
    with leases.try_lock(tmp_path/'locks/GPU-test.lock'):
        pass
