import os
from pathlib import Path
import pytest
from w2s.gpu_admission import admit_gpu, project_root, validate_inherited
import subprocess
import sys


@pytest.mark.parametrize('source,expected', [
    ('/root/data2/w2s_mvp/releases/reviewed/w2s/gpu_admission.py', '/root/data2/w2s_mvp'),
    ('/root/blockdata/w2s_mvp/releases/reviewed/w2s/gpu_admission.py', '/root/blockdata/w2s_mvp'),
    ('/root/blockdata/w2s_mvp/w2s/gpu_admission.py', '/root/blockdata/w2s_mvp'),
    ('/root/blockdata/w2s_mvp_other/w2s/gpu_admission.py', '/root/data2/w2s_mvp'),
    ('/workspace/w2s/gpu_admission.py', '/root/data2/w2s_mvp'),
])
def test_project_root_uses_authorized_source_ancestry(source, expected, monkeypatch):
    monkeypatch.setenv('W2S_PROJECT_ROOT', '/root/forged')
    assert project_root(source) == Path(expected)


def setup_locks(tmp_path, monkeypatch):
    uuid = 'GPU-deadbeef-1234'
    locks = tmp_path / 'deployment/locks'
    locks.mkdir(parents=True)
    gpu = (locks / (uuid + '.lock')).open('w+')
    queue = (locks / 'queue.lock').open('w+')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', uuid)
    monkeypatch.setenv('W2S_QUEUE_LOCK_PROTOCOL', 'inherited-v1')
    monkeypatch.setenv('W2S_QUEUE_HELD_GPU_LOCK', uuid)
    monkeypatch.setenv('W2S_QUEUE_HELD_GPU_LOCK_PATH', str(locks / (uuid + '.lock')))
    monkeypatch.setenv('W2S_QUEUE_HELD_GPU_LOCK_FD', str(gpu.fileno()))
    monkeypatch.setenv('W2S_QUEUE_HELD_QUEUE_LOCK_FD', str(queue.fileno()))
    monkeypatch.setenv('W2S_QUEUE_PARENT_PID', str(os.getppid()))
    return uuid, gpu, queue


def test_inherited_fd_inode_and_parent_checks(tmp_path, monkeypatch):
    uuid, gpu, queue = setup_locks(tmp_path, monkeypatch)
    with gpu, queue:
        assert validate_inherited(tmp_path, uuid) == (gpu.fileno(), queue.fileno())
        monkeypatch.setenv('W2S_QUEUE_HELD_GPU_LOCK_FD', str(queue.fileno()))
        with pytest.raises(RuntimeError, match='inode'):
            validate_inherited(tmp_path, uuid)


@pytest.mark.parametrize('field,value', [('W2S_QUEUE_PARENT_PID', '-1'),
    ('W2S_QUEUE_HELD_GPU_LOCK', 'GPU-other'), ('W2S_QUEUE_HELD_GPU_LOCK_PATH', '/outside/lock')])
def test_forged_inheritance_rejected(tmp_path, monkeypatch, field, value):
    uuid, gpu, queue = setup_locks(tmp_path, monkeypatch)
    with gpu, queue:
        monkeypatch.setenv(field, value)
        with pytest.raises(RuntimeError):
            validate_inherited(tmp_path, uuid)


def test_inherited_admission_never_reopens_or_checks_zero_processes(monkeypatch):
    import w2s.gpu_admission as admission
    root = Path(__file__).resolve().parents[1]
    uuid = 'GPU-deadbeef-1234'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', uuid)
    monkeypatch.setenv('W2S_QUEUE_LOCK_PROTOCOL', 'inherited-v1')
    monkeypatch.setattr(admission, 'validate_inherited', lambda r, u: (17, 18))
    monkeypatch.setattr(admission, 'query_gpus', lambda: pytest.fail('Must not recheck own allocations'))
    monkeypatch.setattr(admission, 'lock_file', lambda p: pytest.fail('Must not relock inherited FD'))
    with admit_gpu([root / 'runs/new'], root=root) as chosen:
        assert chosen == uuid


@pytest.mark.skipif(sys.platform != 'linux', reason='Real Linux inherited file descriptions')
def test_linux_child_keeps_parent_flock_without_relocking(tmp_path):
    import fcntl
    uuid = 'GPU-deadbeef-1234'
    locks = tmp_path / 'deployment/locks'
    locks.mkdir(parents=True)
    with (locks / (uuid + '.lock')).open('w+') as gpu, (locks / 'queue.lock').open('w+') as queue:
        for handle in (gpu, queue):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, W2S_QUEUE_LOCK_PROTOCOL='inherited-v1',
                   W2S_QUEUE_HELD_GPU_LOCK=uuid, W2S_QUEUE_HELD_GPU_LOCK_PATH=str(locks / (uuid + '.lock')),
                   W2S_QUEUE_HELD_GPU_LOCK_FD=str(gpu.fileno()), W2S_QUEUE_HELD_QUEUE_LOCK_FD=str(queue.fileno()),
                   W2S_QUEUE_PARENT_PID=str(os.getpid()))
        code = '''import os,sys,fcntl
from pathlib import Path
from w2s.gpu_admission import validate_inherited
root=Path(sys.argv[1]); uuid=os.environ['CUDA_VISIBLE_DEVICES']
fds=validate_inherited(root,uuid)
for name in (uuid+'.lock','queue.lock'):
    with (root/'deployment/locks'/name).open('r+') as independent:
        try: fcntl.flock(independent,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: pass
        else: raise AssertionError('Inherited lock not held')
assert all(os.fstat(fd) for fd in fds)
print('inherited-v1 verified')
'''
        result = subprocess.run([sys.executable, '-c', code, str(tmp_path)], env=env,
                                pass_fds=(gpu.fileno(), queue.fileno()), capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        assert 'inherited-v1 verified' in result.stdout
