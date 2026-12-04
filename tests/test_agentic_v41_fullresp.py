import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_agentic_v4_opd_parallel_queue import Simulation, UUIDS, plan_fixture
from scripts import agentic_v4_opd_parallel_queue as queue
from w2s.agentic_v4_opd import trainer
from w2s.agentic_v4_opd.opd_loss import StreamingGradients, full_response_positions, gated_target, reverse_kl
from w2s.agentic_v4_opd.protocol import Config, OFFICIAL_COUNTS, atomic_json, digest, file_sha


def test_response_only_strips_one_terminal_eos():
    assert full_response_positions([1, 7, 2, 8], {7, 8}) == [0, 1, 2]
    assert full_response_positions([7, 8], {7, 8}) == [0]
    assert full_response_positions([1, 2], {7}) == [0, 1]
    assert full_response_positions([7], {7}) == full_response_positions([], {7}) == []


def test_full_response_step_mean_and_paired_gradients(monkeypatch):
    actor = torch.nn.Linear(3, 3, bias=False)
    actor.generation_config = SimpleNamespace(eos_token_id=7)
    tr = trainer.ForestTrainer(actor, None)
    draw = SimpleNamespace(raw_token_ids=[1, 2, 7], prompt_ids=[4], action_mask=[False, True, False])
    tr.student_score = lambda d: actor.weight.log_softmax(-1)
    tr.arm, tr.teacher = 'C1', object()
    q = torch.tensor([[1., 2., 3.], [1., 1., 5.]], requires_grad=True).log_softmax(-1)
    def forward(model, prompt, raw, ledger, **kw):
        assert model is tr.teacher and prompt == [4] and kw['positions'] == [0, 1]
        return q
    monkeypatch.setattr(trainer, 'response_logprobs', forward)
    lp = tr.student_score(draw)[:2]
    rows = reverse_kl(lp, gated_target(lp.detach(), q))
    expected = torch.autograd.grad(0.012 * rows.mean() / 50, actor.weight)[0]
    assert tr.score_scout({}, draw) == pytest.approx(float(rows.mean().detach()))
    assert tr.paired_scores[0]['action_score'] == pytest.approx(float(rows[1].detach()))
    assert tr.paired_scores[0]['non_action_score'] == pytest.approx(float(rows[0].detach()))
    torch.testing.assert_close(tr.gradients.buffers['opd'][0], expected)


def test_independent_ratio_cosine_and_zero_rl():
    model = torch.nn.Linear(2, 1, bias=False)
    g = StreamingGradients(model)
    opt = torch.optim.SGD(model.parameters(), lr=0)
    g.buffers['rl'][0][0] = torch.tensor([6., 8.])
    g.buffers['opd'][0][0] = torch.tensor([0., 2.])
    g.commit_forest(); g.commit_forest()
    out = g.step(opt)
    assert [out[k] for k in ('rl_grad_norm', 'weighted_opd_grad_norm', 'opd_to_rl_grad_ratio', 'grad_cosine')] == pytest.approx([5., 1., .2, .8])
    g.buffers['opd'][0].fill_(1)
    g.commit_forest()
    out = g.step(opt)
    assert out['rl_grad_norm'] == 0 and out['opd_to_rl_grad_ratio'] is None and out['grad_cosine'] is None


def test_first_informative_gate_prevents_step(monkeypatch):
    tr = trainer.ForestTrainer(torch.nn.Linear(1, 1, bias=False), None)
    tr.arm = 'M2'
    called = []
    monkeypatch.setattr(tr.optimizer, 'step', lambda: called.append(True))
    def update(rl, opd):
        tr.gradients.buffers['rl'][0].fill_(rl)
        tr.gradients.buffers['opd'][0].fill_(opd)
        tr.gradients.forests = 1
        return tr.update()
    assert update(0, 1)['opd_to_rl_grad_ratio'] is None
    assert not tr.opd_scale_checked
    for opd in (0, 3):
        with pytest.raises(FloatingPointError, match='First informative') as err:
            update(1, opd)
        assert err.value.v4_opd_scale['opd_scale_gate']['lambda_star'] == (None if opd == 0 else pytest.approx(.003/3))
    assert len(called) == 1
    assert update(1, .25)['opd_scale_gate']['in_target_range']
    assert 'opd_scale_gate' not in update(1, 3)
    assert len(called) == 3


def test_pinned_official_init_and_five_arm_handoff(tmp_path):
    plan = plan_fixture(tmp_path)
    source = Path(plan['source_run'])
    old = queue.serial.read(source / 'frozen_plan.json')
    cfg = old['config']; cfg.pop('protocol_revision'); cfg.pop('opd_step_denom')
    cfg.update(opd_lambda=.01, opd_denom=4800, stage1_arm_budget_tokens=393216)
    prior = tmp_path / 'runs/prior'
    baseline = dict(old, run_dir=str(prior), source_run=str(source), state_dir=str(prior / 'queue_state'))
    manifest = Path(plan['manifest'])
    results, partitions = {}, {}
    for split in ('valid_unseen', 'valid_seen'):
        n = OFFICIAL_COUNTS[split]
        tasks = [dict(task_id=f'{split}/{i}', won=i == 0) for i in range(n)]
        inventory = manifest.with_name(split + '.jsonl')
        inventory.write_text('\n'.join(map(json.dumps, tasks)) + '\n', encoding='utf-8')
        partitions[split] = dict(file=inventory.name, tasks_sha256=file_sha(inventory))
        results[split] = dict(tasks=tasks, count=n, success_rate=1/n, elapsed_seconds=3000,
            evaluation='pure_student_greedy_success@1', retries=0, costs=dict(teacher_decode_tokens=0, teacher_prefill_tokens=0))
    atomic_json(manifest, dict(partitions=partitions))
    old['assets'][0]['sha256'] = file_sha(manifest)
    plan['assets'][0]['sha256'] = file_sha(manifest)
    atomic_json(source / 'frozen_plan.json', old)
    atomic_json(source / 'state/status.json', dict(status='stopped', plan_sha256=digest(old), jobs=[dict(stage='stage0_verify', status='completed')]))
    atomic_json(prior / 'frozen_plan.json', baseline)
    atomic_json(prior / 'queue_state/status.json', dict(status='stopped', plan_sha256=digest(baseline),
        jobs=[dict(stage='init_eval', status='completed', returncode=0)]))
    atomic_json(prior / 'init_eval/status.json', dict(status='completed'))
    atomic_json(prior / 'init_eval/init_eval.json', results)
    new_receipt = Path(plan['run_dir']) / 'cpu_acceptance_fullresp.json'
    code_hashes = {}
    for rel in queue.FULLRESP_CODE:
        path = Path(plan['code_dir']) / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# fixture', encoding='utf-8')
            plan['assets'].append(dict(path=str(path), sha256=file_sha(path)))
        code_hashes[rel] = file_sha(path)
    atomic_json(new_receipt, dict(platform='test', gate_passed=True, protocol_revision=Config().protocol_revision, code_sha256=code_hashes))
    plan['assets'].append(dict(path=str(new_receipt), sha256=file_sha(new_receipt)))
    plan.update(arms=list(queue.LAM012_ARMS), stage1_arms=list(queue.LAM012_ARMS),
        queue_lock_name=queue.LAM012_LOCK, allowed_gpu_uuids=UUIDS[:2],
        cpu_acceptance_fullresp=str(new_receipt), max_parallel_gpus=2,
        source_plan_sha256=file_sha(source / 'frozen_plan.json'), source_init_eval_run=str(prior),
        source_init_eval_plan_sha256=file_sha(prior / 'frozen_plan.json'),
        source_init_eval_queue_status_sha256=file_sha(prior / 'queue_state/status.json'),
        source_init_eval_status_sha256=file_sha(prior / 'init_eval/status.json'), source_init_eval_sha256=file_sha(prior / 'init_eval/init_eval.json'))
    b0 = tmp_path / 'runs/b0'
    b0_queue = b0 / 'queue_state/status.json'
    old_config = dict(plan['config'], protocol_revision='fullresp-stepmean', opd_lambda=.10)
    b0_plan = dict(plan, queue_lock_name='queue.lock', run_dir=str(b0), state_dir=str(b0_queue.parent),
        arms=list(queue.FULLRESP_ARMS), config=old_config)
    atomic_json(b0 / 'frozen_plan.json', b0_plan)
    plan.update(source_b0_run=str(b0), source_b0_plan_sha256=file_sha(b0 / 'frozen_plan.json'))
    b0_job = dict(stage='stage1_arm', arm='B0', status='running', pid=9940, gpu_uuid=UUIDS[1])
    atomic_json(b0_queue, dict(plan_sha256=digest(b0_plan), jobs=[b0_job]))
    with pytest.raises(ValueError, match='ordered arms'):
        queue.check_plan(dict(plan, arms=list(queue.FULLRESP_ARMS)), local_test=True)
    with pytest.raises(ValueError, match='Independent lock'):
        queue.check_plan(dict(plan, queue_lock_name='../queue.lock'), local_test=True)
    with pytest.raises(ValueError, match='configuration mismatch'):
        queue.check_plan(dict(plan, config=dict(plan['config'], opd_lambda=.01)), local_test=True)
    with pytest.raises(ValueError, match='Frozen source evidence changed'):
        queue.accepted_init(dict(plan, source_init_eval_sha256='0'*64), tmp_path, old)
    sim = Simulation(plan)
    locks = tmp_path / 'deployment/locks'
    locks.mkdir(parents=True)
    summaries = []
    with queue.queue_lock(locks / 'queue.lock'), queue.queue_lock(locks / (UUIDS[1]+'.lock')) as gpu1:
        def tick(seconds):
            if seconds and sim.calls and not gpu1.closed:
                assert sim.calls == [('stage1_arm', 'M2')] and sim.children[0].uuid == UUIDS[0]
                atomic_json(b0_queue, dict(plan_sha256=digest(b0_plan), jobs=[dict(b0_job, status='completed', returncode=0)]))
                atomic_json(b0 / 'stage1_B0/status.json', dict(status='completed', train_gen_tokens=240000))
                atomic_json(b0 / 'stage1_B0/eval.json', results)
                gpu1.close()
            if seconds:
                assert not sim.locks[str(locks / queue.LAM012_LOCK)].closed
                sim.tick += 1
        assert queue.run_queue(plan, local_test=True, query=sim.query, sleep=tick, popen=sim.popen,
            lock=sim.lock, process_info=sim.process_info,
            disk_usage=lambda _: SimpleNamespace(free=10 * 2**30),
            summarizer=lambda _, arms: summaries.append(arms), poll_seconds=1) == 0
    assert sim.calls == [('stage1_arm', arm) for arm in queue.LAM012_ARMS]
    assert any(child.uuid == UUIDS[1] for child in sim.children)
    assert summaries == [list(queue.FULLRESP_ARMS)]
    assert file_sha(Path(plan['run_dir']) / 'stage1_B0/eval.json') == file_sha(b0 / 'stage1_B0/eval.json')
    assert file_sha(Path(plan['run_dir']) / 'init_eval/init_eval.json') == plan['source_init_eval_sha256']
    timing = queue.serial.read(Path(plan['state_dir']) / 'status.json')['timing']
    assert timing['actor_budget_per_arm'] == 262144 and timing['measured_init_eval_seconds'] == 6000
