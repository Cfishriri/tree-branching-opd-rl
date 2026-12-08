import json
from types import SimpleNamespace as NS

import pytest
import torch

from scripts import adopd_v6_chain, gpu02_root_opd_and_v2_chain as chain
from w2s.adopd_v6 import student
from w2s.adopd_v6.optimization import gate_error, optimize
from w2s.musique_frontier_pi import v2
from w2s.musique_frontier_pi.data import append, digest, dump, read


def test_root_rollout_and_action_opd(tmp_path, monkeypatch):
    class Game:
        def reset(self, task, seed, privilege):
            assert privilege
            return NS(observation='public', legal=('open fridge',), done=False), ('training evidence',)

        def step(self, command):
            return NS(done=True)

        def close(self):
            pass

    model = torch.nn.Linear(1, 3, bias=False)
    model.weight.data.zero_()
    pieces = ('Think.\n', 'Action: open', ' fridge')
    tokenizer = NS(apply_chat_template=lambda messages, **_: [1, 2] if 'training evidence' in
                   messages[-1]['content'] else [1], all_special_ids=[],
                   decode=lambda ids, **_: ''.join(pieces[i] for i in ids))
    policy = NS(model=model, name='alfworld', system='system', tokenizer=tokenizer, eos=(), temperature=.8,
                project=model, hidden_batch=lambda turns: [torch.ones(len(t.rows), 1) for t in turns])
    policy.contexts = lambda lane, facts: student.Student.contexts(policy, lane, facts)

    def decode(prompts, lanes, budget, greedy):
        assert prompts == [[1]] * 4 and len({id(lane.game) for lane in lanes}) == 4
        budget.remaining -= 12
        return [([0, 1, 2], [-1.1] * 3, True) for _ in lanes]

    policy.decode = decode
    monkeypatch.setattr(student, 'score_turn', lambda *_: pytest.fail('root mode scored a fork'))
    ids = []

    def teacher(turn, temperature):
        assert turn.privileged == [1, 2] and turn.blind == [1] and turn.has_facts and turn.rows == (2,)
        ids.append(turn.identifier)
        yield turn.rows, torch.tensor([[.1, .8, .1]]).log()

    generator = torch.Generator
    with monkeypatch.context() as patch:
        patch.setattr(torch, 'Generator', lambda device: generator(device='cpu'))
        [(fork, candidates, leaves, tails, mismatch)] = student.forests(
            tmp_path, policy, NS(name='alfworld', search=False, game=Game), [NS(task_id='test')],
            0, student.base.Budget(16, 16), teacher, fork_mode='root')
    assert (fork, candidates, tails, mismatch) == (0, [], [], None)
    assert len({lane.rng.initial_seed() for lane in leaves}) == 4
    turns = [(leaf.turns[0], i, False) for i, leaf in enumerate(leaves)]
    for i, (turn, _, _) in enumerate(turns):
        # Vary the selected action log-probability so the centered rewards do not cancel the toy GRPO gradient.
        turn.old[2] = -1.19 if i == 0 else -1.1
    result = optimize(policy, teacher, [(turns, [0., 0., 1., 1.])], list(model.named_parameters()),
                      torch.optim.SGD(model.parameters(), lr=.01), None)
    assert len(set(ids)) == 4 and result['opd_rows'] == result['action_rows'] == 4
    assert result['g_D'] > 0 and result['g_R'] > 0 and result['ratio'] == pytest.approx(1.)
    row = dict(result, tokens=160_000, forest=16, batch=8)
    assert gate_error(row, 8, benchmark='alfworld', fork_mode='root') is None
    assert gate_error(row, 7, benchmark='alfworld', fork_mode='root')
    assert gate_error(row, 8, benchmark='alfworld')
    assert gate_error(dict(row, opd_rows=3), 8, benchmark='alfworld', fork_mode='root')


def test_v2_resumes_block_22_with_adapter_optimizer_and_ledger(tmp_path, monkeypatch):
    source, run = tmp_path / 'old', tmp_path / 'new'
    source.mkdir()
    run.mkdir()
    slot = dict(arm='G1_PR', slot_id='G1_PR', train_seed=3)
    schedule = [[str(i)] for i in range(1, 33)]
    public = {ids[0]: 'question' for ids in schedule}
    for split in ('train_public', 'train_sealed'):
        dump(source / f'{split}.json', public)
    param = torch.nn.Parameter(torch.ones(1))
    policy = NS(params=[('lora', param)], identity=dict(adapter='initial'),
                model=NS(save_pretrained=lambda _: None), memory=lambda: 0,
                stats=dict(physical_decode=0, teacher_tokens=0, teacher_forwards=0))
    monkeypatch.setattr(v2, 'BM25', NS(load=lambda _: None))
    monkeypatch.setattr(v2, 'Policy', lambda *a, **k: policy)
    monkeypatch.setattr(v2, 'question_blocks', lambda _: schedule)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'test')
    dump(run / 'train_start.json', dict(identity=dict(base='base', teacher_prompt=digest(v2.TEACHER_QUESTION)),
         initial_adapter_sha256='initial', schedule_sha256=digest(*schedule)))
    old = torch.nn.Parameter(torch.tensor([2.]))
    old_opt = torch.optim.AdamW([old], lr=1e-5)
    old.square().sum().backward()
    old_opt.step()
    prior = v2.cost(v2.Spend(42, 0, 0, 0), {'assisted_calls': 0}, dict(policy.stats), 10.)
    checkpoint = source / 'checkpoint.pt'
    torch.save(dict(**slot, block=21, adapter={'lora': old.detach()}, optimizer=old_opt.state_dict(),
                    cost_benefit=prior, lambda_pi=.35, calibrated=True), checkpoint)
    unit_cost = v2.cost(v2.Spend(2, 0, 0, 0), {'assisted_calls': 0}, dict(policy.stats), .1)
    for block, ids in enumerate(schedule[:22], 1):
        append(source / 'G1_PR_blocks.jsonl', dict(block=block, ids=ids, diagnostics={'decisions': 2},
                                                  cost_benefit=unit_cost))
        append(source / 'G1_PR_units.jsonl', dict(block=block, id=ids[0]))

    def collect(*_):
        return NS(k=0, leaves=[0], rewards=[0.], pr_tied=True), v2.Spend(1), {}

    updated, evaluated = [], []

    def update(_p, _i, opt, _units, _arm, block, scale, calibrated, *_):
        assert scale == .35 and calibrated
        if not updated:
            torch.testing.assert_close(param, old)
            torch.testing.assert_close(opt.state[param]['exp_avg'], old_opt.state[old]['exp_avg'])
            assert opt.state[param]['step'].item() == 1
        updated.append(block)
        return {}

    monkeypatch.setattr(v2, 'collect_tree', collect)
    monkeypatch.setattr(v2, 'update', update)
    monkeypatch.setattr(v2, 'eval_run', lambda *args: evaluated.append(args[2]))
    v2.train(run, dict(index=source, model='toy', model_manifest_sha256='base'), **slot, resume_checkpoint=checkpoint)
    summary = read(run / 'G1_PR_train.json')
    assert updated == list(range(22, 33)) and evaluated == ['G1_PR']
    assert summary['resumed_from_block'] == 21 and summary['diagnostics']['decisions'] == 42
    assert summary['cost_benefit']['R'] == 64 and summary['completed_blocks'] == 32
    for name in ('blocks', 'units'):
        rows = (run / f'G1_PR_{name}.jsonl').read_text().splitlines()
        assert [json.loads(row)['block'] for row in rows] == list(range(1, 33))


@pytest.mark.parametrize('failure', [False, True])
def test_supervisor_handoff_only_gpu_0_and_2(tmp_path, monkeypatch, failure):
    followup = tmp_path / 'followup'
    followup.mkdir()
    monkeypatch.setattr(chain, 'ROOT_RUN', tmp_path)
    monkeypatch.setattr(chain, 'FOLLOWUP', followup)
    timeline, clock = [], [0.]
    processes = {}

    class NVML:
        def nvmlDeviceGetHandleByUUID(self, uuid):
            assert uuid in set(chain.GPUS.values())
            return uuid

        def nvmlDeviceGetIndex(self, uuid):
            return next(gpu for gpu, value in chain.GPUS.items() if value == uuid)

        def nvmlDeviceGetMemoryInfo(self, _):
            return NS(free=80 * 2**30)

        def nvmlDeviceGetComputeRunningProcesses(self, _):
            return []

        def nvmlDeviceGetUtilizationRates(self, _):
            return NS(gpu=0)

    def launch(nv, role, gpu):
        assert set(chain.GPUS) == {0, 2} and chain.idle(nv, gpu)
        if role == 'teacher' and clock[0] < .25:
            return None
        if role in ('G1_PR', 'G3_C'):
            assert processes['alfworld'].returncode is not None and processes['teacher'].returncode == 0
            dump(followup / f'{role}_eval.json', {})
        child = processes[role] = NS(pid=100 + len(timeline), returncode=None)
        child.poll = lambda: child.returncode
        if role == 'teacher':
            (tmp_path / 'teacher.ready').touch()
        else:
            child.returncode = 1 if role == 'alfworld' and failure else 0
        timeline.append((role, gpu))
        return child

    def sleep(delay):
        clock[0] += delay
        if (tmp_path / 'teacher.healthy').exists():
            processes['alfworld'].returncode = int(failure)

    def launch_with_wait(nv, role, gpu):
        child = launch(nv, role, gpu)
        if role == 'alfworld':
            child.returncode = None
        return child

    def done():
        timeline.append(('done', 0))
        processes['teacher'].returncode = 0

    monkeypatch.setattr(chain, 'launch', launch_with_wait)
    monkeypatch.setattr(chain, 'verify_alfworld', lambda: None)
    monkeypatch.setattr(chain, 'Client', lambda *_: NS(done=done))
    monkeypatch.setattr(adopd_v6_chain, 'health', lambda run, _: (run / 'teacher.healthy').touch())
    monkeypatch.setattr(chain.time, 'sleep', sleep)
    monkeypatch.setattr(chain.time, 'monotonic', lambda: clock[0])
    chain.supervise(NVML(), dict(git_commit_sha='test', contract={}))
    assert timeline == [('alfworld', 2), ('teacher', 0), ('done', 0), ('G1_PR', 0), ('G3_C', 2)]
    status = read(tmp_path / 'status.json')
    assert status['phase'] == ('finished_with_failures' if failure else 'completed')
    assert not status['retry']
