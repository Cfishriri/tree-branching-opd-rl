import sys
from types import SimpleNamespace as NS

import pytest
import torch

from scripts import gpu02_deferred_opsd_eval_and_v2 as chain
from w2s.adopd_v6 import student
from w2s.musique_frontier_pi.data import append, dump, file_sha, read


def test_deferred_checkpoint_eval(tmp_path, monkeypatch):
    source, run = tmp_path / 'old', tmp_path / 'r02'
    (source / 'adopd_grpo').mkdir(parents=True)
    (source / 'STOP').touch()
    run.mkdir()
    output = source / 'adopd_grpo_deferred_eval'
    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    target = torch.ones_like(model.weight)
    checkpoint = source / 'adopd_grpo/checkpoint.pt'
    state = dict(train_gen_tokens=160_000, updated_at=159_087)
    torch.save(dict(state=state, adapter={'weight': target}), checkpoint)
    sha = file_sha(checkpoint)
    tasks = [NS(task_id=f'test:{i}') for i in range(134)]
    panel = [task.task_id for task in tasks]
    monkeypatch.setattr(student, 'Student', lambda *_: NS(model=model, tokenizer=None))
    monkeypatch.setattr(student, 'load', lambda *_: NS(final=tasks))

    def evaluate(stop_run, policy, bench, path, final, mark, observed):
        assert stop_run == run and len(final) == 134 and mark == 160_000 and observed == state['updated_at']
        assert student.EVAL_BATCH_SIZE == 16
        torch.testing.assert_close(policy.model.weight, target)
        for i, task in enumerate(final):
            append(path, dict(task_id=task.task_id, mark=mark, observed_tokens=observed, won=i < 48))

    monkeypatch.setattr(student, 'evaluate', evaluate)
    with pytest.raises(ValueError, match='SHA256'):
        student.eval_checkpoint(tmp_path, run, output, source, {}, 'wrong')
    dump(source / 'panels.json', dict(final=panel[::-1]))
    with pytest.raises(ValueError, match='frozen OPSD panel'):
        student.eval_checkpoint(tmp_path, run, output, source, {}, sha)
    assert not output.exists()
    dump(source / 'panels.json', dict(final=panel))
    student.eval_checkpoint(tmp_path, run, output, source, {}, sha)
    assert read(output / 'summary.json') == dict(final_count=134, won=48, win_rate=48 / 134,
                                               checkpoint_sha256=sha, state=state, eval_batch_size=16, retry=False)
    assert (source / 'STOP').exists()
    with pytest.raises(ValueError, match='bit-identical'):
        student.eval_checkpoint(tmp_path, run, output, source, {}, sha)


@pytest.mark.parametrize('eval_exit', [0, 1])
def test_handoff_and_two_fixed_gpu_lanes(tmp_path, monkeypatch, eval_exit):
    stage1, old, run, output = (tmp_path / name for name in ('stage1', 'old', 'new', 'eval'))
    for path in (stage1, old, run, output):
        path.mkdir()
    (stage1 / 'supervisor.lock').touch()
    for key, value in dict(ROOT_RUN=stage1, OLD_FOLLOWUP=old, RUN=run, OUTPUT=output).items():
        monkeypatch.setattr(chain, key, value)
    monkeypatch.setitem(sys.modules, 'fcntl', NS(flock=lambda *_: None, LOCK_EX=1, LOCK_NB=2))
    living = {chain.STUDENT, chain.TEACHER, chain.SUPERVISOR}
    trace = []

    def wait_for_student():
        assert not (old / 'STOP').exists() and living == set(chain.STAGE1)
        living.remove(chain.STUDENT)
        trace.append('student exited')

    def sleep(_):
        if living:
            assert (old / 'STOP').is_file()
            trace.append('owner and teacher exited')
            living.clear()
            dump(stage1 / 'status.json', dict(phase='stopped', pid=chain.SUPERVISOR, workers={
                'alfworld': {'pid': chain.STUDENT}, 'teacher': {'pid': chain.TEACHER}}))
        else:
            assert ('opsd_8b_eval', 0) in trace and ('G3_C', 2) in trace
            ended.add('opsd_8b_eval')

    monkeypatch.setattr(chain, 'alive', living.__contains__)
    monkeypatch.setattr(chain, 'wait_for_student', wait_for_student)
    monkeypatch.setattr(chain.time, 'sleep', sleep)
    assert chain.handoff(trace.append)
    ended = set()

    def launch(_, role):
        gpu, _ = chain.ROLES[role]
        assert set(chain.GPUS) == {0, 2} and gpu in chain.GPUS and not living
        if role == 'G1_PR':
            assert 'opsd_8b_eval' in ended
        trace.append((role, gpu))

        def poll():
            if role == 'opsd_8b_eval':
                if role not in ended:
                    return None
                if not eval_exit:
                    dump(output / 'summary.json', {})
                return eval_exit
            dump(run / f'{role}_eval.json', {})
            return 0

        return NS(pid=100 + len(trace), poll=poll)

    monkeypatch.setattr(chain, 'launch', launch)
    status = dict(workers={}, results={}, retry=False)
    chain.run_queue(None, status, trace.append)
    assert trace[:4] == ['waiting_stage1_student', 'student exited', 'waiting_stage1_owner', 'owner and teacher exited']
    assert [item for item in trace if isinstance(item, tuple)] == [('opsd_8b_eval', 0), ('G3_C', 2), ('G1_PR', 0)]
    assert trace[-1] == ('finished_with_failures' if eval_exit else 'completed')
