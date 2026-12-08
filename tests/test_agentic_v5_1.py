"""Focused checks for frozen V5.1 integrity and continuation semantics."""
from collections import Counter
import hashlib
from pathlib import Path

import pytest

from w2s.agentic_v5_1.analysis import reduce_direction
from w2s.agentic_v5_1.masks import response_masks
from w2s.agentic_v5_1.protocol import (CAP, DEPTHS, PHASES, POOL_COUNTS, PROTOCOL_SHA, STAGE0_PROTOCOL_SHA,
                                     STAGE1_ROSTER, TokenCap, advantages, next_phase, pool_b, select, stage1_roster)


def test_pool_b_and_deterministic_roster():
    types = list(POOL_COUNTS)
    v4 = {f'4-{i}' for i in range(45)}
    v5 = {f'5-{i}' for i in range(120)}
    rows = [dict(task_id=f'4-{i}', scene_group=str(i % 36), template=f'a{i % 42}', task_type=types[0]) for i in range(45)]
    rows.extend(dict(task_id=f'5-{i}', scene_group='36', template=f'b{i % 89}', task_type=types[0]) for i in range(120))
    j = 0
    for kind, count in POOL_COUNTS.items():
        for i in range(count):
            rows.append(dict(task_id=f'candidate-{kind}-{i}', task_type=kind, template=f'{kind}-{i}',
                             scene_group=str(36 + j % 72)))
            j += 1
    rows.extend([dict(task_id='excluded_scene', task_type=types[0], scene_group='0', template='new'),
                 dict(task_id='excluded_template', task_type=types[0], scene_group='100', template='b0')])
    pool = pool_b(rows, v4, v5)
    assert len(pool) == 1108 and not any(r['task_id'].startswith('excluded') for r in pool)
    selected = select(pool, rows)
    assert selected == select(pool[::-1], rows[::-1])
    assert Counter((r['task_type'], r['depth']) for r in selected['diagnostic']) == {(k,d):4 for k in types for d in DEPTHS}
    assert len(selected['calibration']) == 12 and len(selected['stream']) == len(rows) - 108
    with pytest.raises(ValueError, match='Pool B'):
        pool_b(rows[:-3], v4, v5)


@pytest.mark.skipif(not STAGE1_ROSTER.is_file(), reason='requires the pinned Linux roster')
def test_reuse_frozen_roster_without_rescan():
    roster, _ = stage1_roster()
    assert len(roster['stream']) == 3445
    assert all(r['partition'] == 'train' for r in roster['calibration'] + roster['diagnostic'] + roster['stream'])


def test_protocol_hash():
    path = Path(__file__).resolve().parents[1] / 'docs/AGENTIC_V5_1_PROTOCOL_20261204.md'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PROTOCOL_SHA


def test_action_direction_mask_has_no_thought_or_eos():
    class Tok:
        all_special_ids = [99]

        def decode(self, ids, skip_special_tokens=True):
            return ''.join({1:'Thought:',2:' ',3:'plan',4:'\nAction:',5:' ',6:'look',99:''}[x] for x in ids)

    from w2s.agentic_v4_opd.models import action_span
    raw = [1, 2, 3, 4, 5, 6, 99]
    _, masks, audit = response_masks(Tok(), raw, {99}, action_span)
    assert audit['strict_format'] and masks == {'Action':[5], 'Full':[2, 5], 'Thought':[2]}
    result = reduce_direction([-3.]*len(raw), [-2.]*len(raw), masks)
    assert result['Action'] == dict(count=1, student=-3., teacher=-2., direction=1.)
    assert result['Full']['direction'] == 2.
    assert reduce_direction([], [], dict(Action=[], Full=[], Thought=[]))['Action']['direction'] is None


@pytest.mark.parametrize('pieces', [(' look',), (' inventory',), (' help',), (' go', ' to', ' desk', ' ', '1')])
def test_action_mask_covers_qwen_leading_space_bpe(pieces):
    from w2s.agentic_v4_opd.models import action_span

    segments = ('Thought:', ' ', 'plan', '\n', 'Action', ':', *pieces, '', '\n')

    class Tok:
        all_special_ids = [len(segments) - 2]

        def decode(self, ids, **kwargs):
            return ''.join(segments[i] for i in ids)

    text, masks, audit = response_masks(Tok(), list(range(len(segments))), set(Tok.all_special_ids), action_span)
    begin, end = action_span(text)
    covered = {i for j in masks['Action'] for i in range(sum(map(len, segments[:j])), sum(map(len, segments[:j+1])))}
    assert {i for i in range(begin, end) if not text[i].isspace()} <= covered
    assert 6 in masks['Action']
    assert all(i >= len('Thought: plan\nAction:') and i < end for i in covered)
    assert all(segments[i].strip() and i not in Tok.all_special_ids for i in masks['Action'])
    assert masks['Thought'] == [2] and masks['Full'] == sorted(set(masks['Action']) | {2})
    assert audit['strict_format'] and not audit['missing']['Action']


def test_action_mask_rejects_token_with_label_overlap():
    from w2s.agentic_v4_opd.models import action_span

    class Tok:
        all_special_ids = []

        def decode(self, ids, **kwargs):
            return ''.join(('Thought: plan\nAction', ': go', ' to')[i] for i in ids)

    _, masks, audit = response_masks(Tok(), [0, 1, 2], set(), action_span)
    assert masks['Action'] == [2] and audit['crossing'] == 2


def test_stage1_schedules_and_holder_guard(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from agentic_v5_1_stage1_4gpu import B, HOLDERS, M, R, verify_holders
    from w2s.agentic_v5_1.phases import stage1_depth

    assert [stage1_depth(M, i) for i in range(4)] == [stage1_depth(B, i) for i in range(4)] == [0, 1, 0, 1]
    assert [stage1_depth(R, i) for i in range(4)] == [0] * 4
    rows = [dict(index=i, compute_pids=[p], util_percent=0) for i, p in enumerate(HOLDERS)]
    identities = dict.fromkeys(HOLDERS, (1, 1234))
    verify_holders(rows, identities)
    rows[2]['compute_pids'].append(789)
    with pytest.raises(ValueError, match='holder GPU admission mismatch'):
        verify_holders(rows, identities)


def test_pristine_digest_detects_changes_in_both_lora_matrices():
    from types import SimpleNamespace
    import torch
    from w2s.agentic_v5_1.phases import pristine_adapter_digest

    net = torch.nn.Module()
    net.lora_A = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
    net.lora_B = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))
    student = SimpleNamespace(model=net)
    original = pristine_adapter_digest(student)
    with torch.no_grad():
        net.lora_A[0, 0] = 2
    assert pristine_adapter_digest(student) != original
    with torch.no_grad():
        net.lora_B[0, 0] = 1
    with pytest.raises(ValueError, match='LoRA B changed'):
        pristine_adapter_digest(student)


@pytest.mark.skipif(not STAGE1_ROSTER.is_file(), reason='requires the production Linux release environment')
def test_stage1_libc_pidfd(monkeypatch):
    import os

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from agentic_v5_1_stage1_4gpu import pidfd_api

    open_fd, send_signal = pidfd_api()
    fd = open_fd(os.getpid())
    try:
        assert send_signal(fd, 0) == 0
    finally:
        os.close(fd)
    with pytest.raises(OSError):
        send_signal(-1, 0)


def test_homogeneous_rewards_are_exact_zero():
    from types import SimpleNamespace
    from w2s.agentic_v5_1.training import update

    class Optimizer:
        def zero_grad(self, *, set_to_none):
            assert set_to_none

        def step(self):
            pytest.fail('optimizer advanced an empty update')

    model = SimpleNamespace(tokenizer=SimpleNamespace(all_special_ids=[99]), eos={99},
                            model=SimpleNamespace(parameters=lambda: [], eval=lambda: None))
    for rewards in ([0]*4, [1]*4):
        row = dict(task={'depth':0}, complete=True, terminals=[{'won': x} for x in rewards],
                   suffixes=[[dict(raw_ids=[1], masks={'Action':[]}, valid=False)] for _ in range(4)])
        result = update(model, Optimizer(), [row], None, .005, lambda: None)
        assert result['skipped_step'] and result['grpo_norm'] == result['opd_norm'] == 0.
    assert advantages([0]*4) == advantages([1]*4) == (0.,)*4
    assert advantages([1,0,1,0]) == (1.,-1.,1.,-1.)


def test_mixed_forest_grpo_without_actions_and_opd_with_inadmissible_actions(monkeypatch):
    from types import SimpleNamespace
    import torch
    from w2s.agentic_v5_1 import training

    weight = torch.nn.Parameter(torch.tensor(1.))
    net = torch.nn.Module().eval()
    net.register_parameter('weight', weight)

    def response_logprobs(prompt, raw, grad=False):
        with torch.set_grad_enabled(grad):
            return -weight.reshape(1) * raw[0] + (5e-5 if grad else 0.)

    def hidden(prompt, raw):
        assert net.training
        return weight.reshape(1)

    model = SimpleNamespace(tokenizer=SimpleNamespace(all_special_ids=[99]), eos={99},
                            model=net, hidden=hidden, response_logprobs=response_logprobs, check_memory=lambda: None)
    teacher = SimpleNamespace(hidden=lambda *_: None, check_memory=lambda: None, prefill_tokens=0)
    rewards = [1, 0, 1, 0]
    suffixes = [[dict(prompt_ids=[3], raw_ids=[1 + won], masks={'Action': []}, valid=False)] for won in rewards]
    forest = dict(task={'depth': 0}, complete=True, terminals=[{'won': won} for won in rewards], suffixes=suffixes)
    stats, grpo, opd = training.loss_gradients(model, [forest], teacher)
    assert stats['grpo_norm'] > 0 and grpo[0] is not None
    assert stats['opd_tokens'] == stats['opd_norm'] == 0 and opd == [None]
    assert 0. < stats['ratio_max_error'] <= 1e-4 and not net.training
    suffixes[0][0].update(raw_ids=[99], masks={'Action': [0]})
    rows, mixed = training.update_plan(model, [forest])
    assert mixed == 1 and rows[0][2:] == ([], [0], [0])
    monkeypatch.setattr(training, 'forward_kl', lambda student, teacher, sh, th, opd: sh.square())
    stats, _, opd = training.loss_gradients(model, [forest], teacher)
    assert stats['opd_tokens'] == 1 and opd[0].item() == 2. and not net.training

    def fail(*_):
        raise RuntimeError('OPD backward failed')

    monkeypatch.setattr(training, 'forward_kl', fail)
    with pytest.raises(RuntimeError, match='OPD backward failed'):
        training.loss_gradients(model, [forest], teacher)
    assert not net.training


def test_causal_tail_is_equal_length_and_only_first_four_events(monkeypatch):
    from types import SimpleNamespace
    import torch
    from w2s.agentic_v5_1 import training

    def model():
        tails = []

        def logprobs(prompt, raw):
            tails.append(raw[1:])
            return torch.zeros(len(raw))

        return SimpleNamespace(hidden=lambda *_: None, prefill_tokens=0, tails=tails, response_logprobs=logprobs,
                               tokenizer=SimpleNamespace(encode=lambda text, **_: [1, 2] if text == 'look around' else [3]))

    monkeypatch.setattr(training, 'forward_kl', lambda *args: torch.zeros(len(args[-1])))
    student, teacher = model(), model()
    event = dict(prompt_ids=[9], raw_ids=[8], masks=dict(Action=[0], Full=[0], Thought=[]))
    report = training.causal_and_kl(student, teacher, [dict(suffixes=[[event]] * 6)])
    assert report['causal_tail'] == dict(student=0., teacher=0.) and report['causal_cases'] == 4
    assert student.tails == teacher.tails == [[1], [3]] * 4
    assert report['kl_by_span']['Action']['count'] == 6


def test_decode_cap_counts_a_batched_partial_final_tick():
    counter = TokenCap()
    assert counter.take(15) == 15  # one shared prefix, not four copies
    assert counter.take(CAP-15-3) == CAP-15-3
    assert counter.take(4) == 3 and counter.take(4) == 0
    assert counter.generated == CAP and counter.remaining == 0


def test_relay_ignores_predictive_stop_but_halts_on_hard_failure():
    assert next_phase() == PHASES[0]
    assert next_phase('calibration', verdict=dict(verdict='STOP', hard_checks_pass=False)) is None
    for science in ('GO_STAGE1','STOP','INCONCLUSIVE'):
        phase = next_phase('calibration', verdict=dict(verdict=science, hard_checks_pass=True))
        assert phase == 'opd'
        assert next_phase(phase) == 'baseline_and_eval'
        assert next_phase('baseline_and_eval') == 'baseline_eval'
        assert next_phase('baseline_eval') == 'summary'
        assert next_phase('summary') is None


def test_resume_admission_and_token_balanced_score_order():
    from w2s.agentic_v5_1.resume import balanced_score_parts, ordered_score_rows, stable_idle_uuids

    def snapshot(*free):
        return [dict(index=i, uuid=f'gpu-{i}', compute_pids=[] if i in free else [100 + i],
                     util_percent=0, free_mib=65536, used_mib=4096) for i in range(4)]

    streaks = {}
    assert stable_idle_uuids(snapshot(0, 3), streaks, 0) == []
    assert stable_idle_uuids(snapshot(0, 2), streaks, 2) == []
    assert stable_idle_uuids(snapshot(0, 3), streaks, 4) == []  # three probes, too short
    assert stable_idle_uuids(snapshot(0, 3), streaks, 14) == ['gpu-0']
    assert stable_idle_uuids(snapshot(0, 3), streaks, 24) == ['gpu-0', 'gpu-3']

    weights = [9, 8, 7, 6, 4, 4]
    parts = balanced_score_parts(weights)
    assert [sum(weights[i] for i in part) for part in parts] == [19, 19]
    scores = [[dict(task_id=f'task-{i}', scores=[]) for i in part] for part in parts]
    diagnostic = [dict(task_id=f'task-{i}') for i in range(len(weights))]
    assert [r['task_id'] for r in ordered_score_rows(diagnostic, parts, scores)] == [r['task_id'] for r in diagnostic]
    scores[1][0] = scores[0][0]
    with pytest.raises(ValueError, match='score/task alignment'):
        list(ordered_score_rows(diagnostic, parts, scores))


def test_resume_intake_verifies_pinned_sources_and_skips_rollout(tmp_path):
    from w2s.agentic_v5_1.protocol import TRAIN_SHA, encode, list_sha, write_json
    from w2s.agentic_v5_1.resume import PHASE1_SHA256, initial_phase, intake_phase1

    prior = tmp_path / 'v5_1_32b8b_20261204_015203'
    prior.mkdir()
    new = tmp_path / 'resume'
    new.mkdir()
    diag = [dict(task_id=f'task-{i}', depth=0, template='x', task_type='y', scene_group='1') for i in range(96)]
    calibration = [dict(task_id=f'cal-{i}') for i in range(12)]
    write_json(prior / 'roster.json', dict(diagnostic=diag, calibration=calibration, stream=[],
               list_sha=list_sha(t['task_id'] for t in diag + calibration),
               stream_sha=hashlib.sha256(b'').hexdigest(), train_sha=TRAIN_SHA, protocol_sha=STAGE0_PROTOCOL_SHA))
    for p in range(2):
        event = dict(prompt_ids=[1, 2], raw_ids=[3], student_logprobs=[-1.])
        rows = (dict(task=t, prefix=[event], suffixes=[[]] * 4, terminals=[dict(won=0)] * 4,
                     complete=True, tokens=1) for t in diag[p*48:(p+1)*48])
        (prior / f'rollouts_part{p}.jsonl').write_bytes(b''.join(encode(row) + b'\n' for row in rows))
        write_json(prior / f'rollout_done_part{p}.json', dict(forests=48, tokens=48, env_steps=48))
        write_json(prior / f'batched_parity_part{p}.json', {'pass': True, 'teacher_decode_tokens': 0})
    (prior / 'STOP').write_bytes(b'historical stop\n')
    before = {p.name: p.read_bytes() for p in prior.iterdir()}
    hashes = {name: hashlib.sha256(before[name]).hexdigest() for name in PHASE1_SHA256}
    roster = intake_phase1(new, prior, hashes)
    assert roster['diagnostic'] == diag and initial_phase(resume=True) == 'score'
    assert initial_phase(resume=False) == 'rollout'
    assert not (new / 'STOP').exists() and before == {p.name: p.read_bytes() for p in prior.iterdir()}
    import json
    intake = json.loads((new / 'phase1_intake.json').read_bytes())
    assert intake['sha256'] == hashes and intake['score_input_tokens'] == [96, 96]
    (prior / 'rollouts_part0.jsonl').write_bytes(before['rollouts_part0.jsonl'] + b'\n')
    other = tmp_path / 'bad'
    other.mkdir()
    with pytest.raises(ValueError, match='SHA-256'):
        intake_phase1(other, prior, hashes)
    assert not (other / 'phase1_intake.json').exists()


def test_resident_worker_trains_then_evaluates_both_splits(tmp_path, monkeypatch):
    import os
    import sys
    from types import SimpleNamespace
    import torch
    from w2s.agentic_v4_opd.protocol import PROTOCOL_VERSION
    from w2s.agentic_v5_1 import phases
    from w2s.agentic_v5_1.protocol import write_json
    from w2s.agentic.data_manifest import digest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import agentic_v5_1_stage1_4gpu as launcher

    run = tmp_path.resolve()
    uuids = ['gpu0', 'gpu1', 'gpu2', 'gpu3']
    write_json(run / 'config.json', {'gpu_uuids': uuids})
    write_json(run / 'roster.json', {})
    monkeypatch.setattr(launcher, 'ROOT', run)
    monkeypatch.setattr(launcher, 'STAGE1_ROSTER_SHA', digest(run / 'roster.json'))
    monkeypatch.setattr(launcher, 'a800_inventory', lambda *args: pytest.fail('post-admission NVML probe'))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'gpu3')
    monkeypatch.setenv('V51_PARENT', str(os.getppid()))
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(flock=lambda *a: None, LOCK_EX=2, LOCK_NB=4))
    monkeypatch.setattr(torch.cuda, 'init', lambda: None)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    lock = run / 'deployment/locks/gpu3.lock'
    lock.parent.mkdir(parents=True)
    events = []
    student = SimpleNamespace(model=SimpleNamespace(eval=lambda: events.append('eval_mode')), check_memory=lambda: 0)
    monkeypatch.setattr(phases, 'load_model', lambda *args, training: student)

    def train_loaded(run, arm, roster, model, teacher, coefficient):
        assert model is student and teacher is None and coefficient == 0.0
        events.append('train')
        adapter = run / arm / 'final_adapter'
        adapter.mkdir(parents=True)
        files = {name: write_adapter_file(adapter / name) for name in ('adapter_config.json', 'adapter_model.safetensors')}
        write_json(run / f'{arm}_done.json', dict(adapter=str(adapter), adapter_sha256=files))

    def write_adapter_file(path):
        path.write_bytes(b'weights fixture')
        return digest(path)

    monkeypatch.setattr(phases, 'train_loaded', train_loaded)
    monkeypatch.setattr(phases, 'ROOT', run)
    manifest = run / 'manifest.json'
    monkeypatch.setattr(phases, 'MANIFEST', manifest)
    monkeypatch.setattr(phases, 'EVAL', dict.fromkeys(launcher.SPLITS, (1, 0)))
    entries = {}
    for split in launcher.SPLITS:
        path = run / f'{split}.jsonl'
        phases.append(path, dict(task_id=split, partition=split))
        entries[split] = dict(file=path.name, tasks_sha256=digest(path))
    write_json(manifest, dict(protocol=PROTOCOL_VERSION, partitions=entries, data_root=str(run)))

    def greedy(model, rows, root, *, stop, audit):
        stop()
        assert model is student and audit and root.name == rows[0]['task_id']
        events.append(root.name)
        return [dict(won=0)], 0.1

    monkeypatch.setattr(phases, 'greedy_batch', greedy)
    with lock.open('xb') as fd:
        monkeypatch.setenv('V51_LOCK_FDS', f'{{"gpu3": {fd.fileno()}}}')
        launcher.worker(run, 'train', launcher.R)
    assert events == ['train', 'eval_mode', *launcher.SPLITS]
    assert all(phases.read(run / f'{launcher.R}_{split}.json')['pid'] == os.getpid() for split in launcher.SPLITS)


def test_verified_reuse_preserves_historical_files_and_rejects_tampering(tmp_path, monkeypatch):
    from w2s.agentic.data_manifest import digest
    from w2s.agentic_v5_1.protocol import STAGE1_STREAM_SHA, write_json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from agentic_v5_1_stage1_4gpu import B, CALIBRATION_LAMBDA, intake_reuse, read

    source = tmp_path.resolve() / '132801'
    adapter = source / B / 'final_adapter'
    adapter.mkdir(parents=True)
    (source / 'STOP').write_bytes(b'historical stop\n')
    write_json(source / 'roster.json', dict(stream_sha=STAGE1_STREAM_SHA))
    write_json(source / 'calibration.json', dict(lambda_init=CALIBRATION_LAMBDA, self_floor=0.0,
               causal_tail=dict(student=0.0, teacher=0.0), pristine_lora_B=True, adapter_sha256_before='x',
               adapter_sha256_after='x', fallback=False, teacher_decode_tokens=0))
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        (adapter / name).write_bytes(b'adapter fixture')
    ledger = f'{B}_done.json'
    write_json(source / ledger, dict(arm=B, adapter=str(adapter), stream_sha=STAGE1_STREAM_SHA,
               train_gen_tokens=CAP, remaining=0, complete_forests=26, updates=6,
               adapter_sha256={p.name: digest(p) for p in adapter.iterdir()}))
    hashes = {p.relative_to(source).as_posix(): digest(p) for p in source.rglob('*') if p.is_file()}
    run = tmp_path.resolve() / 'new'
    run.mkdir()
    intake_reuse(run, source, hashes)
    assert read(run / 'reused_artifacts.json')['historical_sha256'] == hashes
    assert read(run / ledger)['adapter'] == str(run / B / 'final_adapter')
    assert not (run / 'STOP').exists()
    assert all(digest(source / p) == sha for p, sha in hashes.items())
    assert all(digest(run / p) == sha for p, sha in hashes.items() if p not in ('STOP', ledger))

    (adapter / 'adapter_model.safetensors').write_bytes(b'tampered')
    rejected = tmp_path.resolve() / 'rejected'
    rejected.mkdir()
    with pytest.raises(ValueError, match='SHA-256 mismatch: .*/adapter_model.safetensors'):
        intake_reuse(rejected, source, hashes)
    assert not (rejected / 'reused_artifacts.json').exists()
