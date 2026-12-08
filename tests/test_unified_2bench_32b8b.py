from importlib import metadata
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import unified_2bench_32b8b_queue as queue
import unified_3bench_queue as legacy
from musique_frontier_pi_watcher import App, GPU


def test_nf4_teacher_config(monkeypatch):
    import torch
    from transformers import BitsAndBytesConfig
    from w2s.unified_disagreement_opd import train

    version = metadata.version

    def version_with_bitsandbytes(name):
        try:
            return version(name)
        except metadata.PackageNotFoundError:
            if name != 'bitsandbytes':
                raise
            return '0.49.2'

    monkeypatch.setattr(metadata, 'version', version_with_bitsandbytes)
    monkeypatch.setattr(train.base, 'Policy', lambda model, seed, **kwargs:
                        SimpleNamespace(path=model, seed=seed, **kwargs))
    student = SimpleNamespace(tokenizer=object(), system=train.SEARCH_SYSTEM, temperature=1.,
                              privilege_header='Training-only supporting passages:', omit_empty_think=True)
    teacher = train.teacher_policy(Path(queue.TEACHER), 'nf4', student)
    assert Path(teacher.path).as_posix() == '/public/huggingface-models/Qwen/Qwen3-32B'
    assert teacher.seed == 20261207 and teacher.student_tokenizer is student.tokenizer
    assert teacher.local_files_only and teacher.omit_empty_think
    config = teacher.quantization_config
    assert isinstance(config, BitsAndBytesConfig)
    assert config.load_in_4bit and config.bnb_4bit_quant_type == 'nf4'
    assert config.bnb_4bit_use_double_quant and config.bnb_4bit_compute_dtype == torch.bfloat16
    assert train.teacher_policy(Path(queue.TEACHER), 'none', student).quantization_config is None


def test_four_arm_queue_and_worker_args(tmp_path):
    watcher = queue.EmptyGPUQueue(tmp_path, tmp_path)
    assert list(watcher.pending) == [
        ('musique', 'disagreement_opd_grpo'), ('musique', 'root_grpo'),
        ('alfworld', 'disagreement_opd_grpo'), ('alfworld', 'root_grpo'),
    ]
    assert watcher.worker_args == ('--teacher-model', queue.TEACHER, '--teacher-quantization', 'nf4')
    assert watcher.wait_seconds == 36 * 3600 and watcher.poll_seconds == 15
    assert not watcher.allow_signals


def test_holder_coexistence_admission_and_recheck(tmp_path, monkeypatch):
    watcher = queue.EmptyGPUQueue(tmp_path, tmp_path)
    holder = App(10, 'python3', 4308, (10, 50, legacy.HOLDER_ARGV))
    replaced = App(10, 'python3', 4308, (10, 51, legacy.HOLDER_ARGV))
    ray = App(11, 'ray::WorkerDict', 1024, (11, 80, (b'ray::WorkerDict',)))
    vllm = App(12, 'VLLM::EngineCore', 128, (12, 80, (b'VLLM::EngineCore',)))
    unknown = App(13, 'python3', 128, (13, 80, (b'python3', b'train.py')))
    missing = App(14, 'python3', 128, None)
    verified = GPU(2, 'a', 0, 4317, (holder,))
    clean = GPU(2, 'a', 2, 5120, ())
    blocked = (GPU(1, 'a', 0, 4317, (holder,)), GPU(2, 'a', 3, 4317, (holder,)),
               GPU(2, 'a', 2, 5121, ()), GPU(2, 'a', 0, 4317, (ray,)),
               GPU(2, 'a', 0, 4317, (holder, vllm)), GPU(2, 'a', 0, 4317, (unknown,)),
               GPU(2, 'a', 0, 4317, (missing,)))

    def forbidden(*args, **kwargs):
        raise AssertionError('Holder coexistence must never send a signal')

    monkeypatch.setattr(legacy, 'clear_gpu', forbidden)
    monkeypatch.setattr(legacy, 'pidfd_api', forbidden)
    monkeypatch.setattr(queue.os, 'kill', forbidden)

    expected = {holder.pid: holder.identity}
    low = {}
    for t in (0, 15, 29.9):
        assert not watcher.candidates((verified,), low, t)
    assert watcher.candidates((verified,), low, 30) == [('a', expected)]
    assert not watcher.candidates((GPU(2, 'a', 0, 4317, (replaced,)),), low, 31)
    for gpu in blocked:
        assert not watcher.candidates((gpu,), low, 32)
        assert low['a'] is None
        assert not watcher.candidates((verified,), low, 33)
    assert not watcher.candidates((clean,), low, 34)
    assert watcher.candidates((clean,), low, 64) == [('a', {})]

    monkeypatch.setattr(queue, 'query', lambda *args: [('a', '10')])
    monkeypatch.setattr(queue, 'identity', lambda pid: holder.identity)
    for gpu in (*blocked, verified):
        monkeypatch.setattr(queue, 'snapshot', lambda *args, gpu=gpu: (gpu,))
        assert watcher.recheck(('a',), 'a', expected, new_lock=True) == (gpu == verified)
    monkeypatch.setattr(queue, 'identity', lambda pid: replaced.identity)
    assert not watcher.recheck(('a',), 'a', expected, new_lock=True)
    monkeypatch.setattr(queue, 'snapshot', lambda *args: (clean,))
    monkeypatch.setattr(queue, 'query', lambda *args: [])
    assert watcher.recheck(('a',), 'a', {}, new_lock=True)
    monkeypatch.setattr(queue, 'query', forbidden)
    assert not watcher.recheck(('a',), 'a', {}, new_lock=False)
    (tmp_path / 'STOP').touch()
    assert not watcher.recheck(('a',), 'a', {}, new_lock=True)
