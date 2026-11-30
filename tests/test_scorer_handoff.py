import json
import os
from pathlib import Path
import socket
import sys

import pytest

from w2s.scorer_handoff import boundary_state


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def plan_for(tmp_path):
    plan = {name: str(tmp_path / name) for name in
            ['reserved_output', 'output', 'labels', 'old_pipeline', 'old_queue']}
    write(tmp_path / 'reserved_output/BATCH_HANDOFF.json', dict(replacement_output=plan['output']))
    write(tmp_path / 'old_pipeline/status.json', dict(status='running', phase='labels'))
    write(tmp_path / 'labels/status.json', dict(status='running'))
    return plan


def test_waits_for_labels_and_supervisor_exit_then_accepts_exact_boundary(tmp_path):
    plan = plan_for(tmp_path)
    assert boundary_state(plan) == 'waiting_for_labels_and_boundary'
    write(tmp_path / 'labels/status.json', dict(status='completed'))
    write(tmp_path / 'old_pipeline/status.json', dict(status='failed', phase='scorer',
          error=str(FileExistsError(17, 'File exists', plan['reserved_output']))))
    assert boundary_state(plan) == 'waiting_for_labels_and_boundary'
    write(tmp_path / 'old_queue/state.json', dict(status='failed', jobs=[dict(returncode=1)]))
    assert boundary_state(plan) == 'ready'


@pytest.mark.parametrize('case', ['oom', 'label_failure', 'missing_marker', 'wrong_output', 'unexpected_completion'])
def test_never_launches_for_unrelated_failure_or_mismatched_reservation(tmp_path, case):
    plan = plan_for(tmp_path)
    if case == 'oom':
        write(tmp_path / 'old_pipeline/status.json', dict(status='failed', phase='scorer', error='OOM'))
    elif case == 'label_failure':
        write(tmp_path / 'labels/status.json', dict(status='failed'))
    elif case == 'missing_marker':
        (tmp_path / 'reserved_output/BATCH_HANDOFF.json').unlink()
    elif case == 'wrong_output':
        write(tmp_path / 'reserved_output/BATCH_HANDOFF.json', dict(replacement_output='/elsewhere'))
    else:
        write(tmp_path / 'old_pipeline/status.json', dict(status='completed'))
    with pytest.raises(RuntimeError):
        boundary_state(plan)


@pytest.mark.skipif(os.name == 'nt', reason='Linux flock and server path contract')
def test_one_shot_handoff_launches_real_cpu_child_under_isolated_locks(tmp_path, monkeypatch):
    from w2s import scorer_handoff as module
    root = Path('/root/data2/w2s_mvp')
    if not tmp_path.resolve().is_relative_to(root):
        pytest.skip('Integration test uses project-local server TMPDIR')
    plan = plan_for(tmp_path)
    write(tmp_path / 'labels/status.json', dict(status='completed'))
    write(tmp_path / 'old_pipeline/status.json', dict(status='failed', phase='scorer',
          error=str(FileExistsError(17, 'File exists', plan['reserved_output']))))
    write(tmp_path / 'old_queue/state.json', dict(status='failed', jobs=[dict(returncode=1)]))
    lock_dir = tmp_path / 'locks'
    lock_dir.mkdir()
    real_lock = module.lock_file
    monkeypatch.setattr(module, 'lock_file', lambda path: real_lock(lock_dir / path.name))
    monkeypatch.setattr(module, 'query_gpus', lambda: [dict(
        uuid='test-gpu', used_mib=0, free_mib=80000, util_percent=0, processes_known=True, processes=[])] )
    code = (
        'import pathlib,json,sys; p=pathlib.Path(sys.argv[1]); (p/"best").mkdir(parents=True); '
        '(p/"best/head.pt").touch(); (p/"best/adapter_model.safetensors").touch(); '
        '(p/"status.json").write_text(json.dumps(dict(status="completed",updates=1)))'
    )
    plan.update(project_root=str(root), hostname=socket.gethostname(), working_dir=str(tmp_path),
                gpu_uuid='test-gpu', env={}, argv=[sys.executable, '-c', code, plan['output']])
    assert module.run(plan, tmp_path / 'state', poll=.01) == 0
    state = json.loads((tmp_path / 'state/status.json').read_text())
    assert state['status'] == 'completed' and state['scorer']['updates'] == 1
    assert (tmp_path / 'reserved_output/BATCH_HANDOFF.json').is_file()
