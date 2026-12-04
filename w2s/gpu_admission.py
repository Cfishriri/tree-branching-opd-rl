"""Validate inherited-v1 locks or independently claim an actually idle device."""
from contextlib import contextmanager
import os
from pathlib import Path
import re
import stat

from .gpu_queue import is_idle, lock_file, query_gpus

def project_root(source):
    source = Path(source).resolve()
    for root in (Path('/root/data2/w2s_mvp'), Path('/root/blockdata/w2s_mvp')):
        if source.is_relative_to(root.resolve()):
            return root
    return Path('/root/data2/w2s_mvp')


PROJECT = project_root(__file__)


def validate_inherited(root, uuid):
    root = Path(root).resolve()
    env = os.environ
    if env.get('W2S_QUEUE_LOCK_PROTOCOL') != 'inherited-v1':
        raise RuntimeError('Unsupported inherited lock protocol')
    if env.get('W2S_QUEUE_HELD_GPU_LOCK') != uuid:
        raise RuntimeError('Inherited GPU UUID mismatch')
    expected = root / 'deployment/locks' / (uuid + '.lock')
    if Path(env['W2S_QUEUE_HELD_GPU_LOCK_PATH']).resolve() != expected.resolve():
        raise RuntimeError('Inherited GPU lock path mismatch')
    if int(env['W2S_QUEUE_PARENT_PID']) != os.getppid():
        raise RuntimeError('Inherited lock parent PID mismatch')
    queue_name = env.get('W2S_QUEUE_LOCK_NAME', 'queue.lock')
    if queue_name not in ('queue.lock', 'queue_v41_lam012.lock'):
        raise RuntimeError('Unsupported inherited queue lock name')
    descriptors = []
    for key, path in [('W2S_QUEUE_HELD_GPU_LOCK_FD', expected),
                      ('W2S_QUEUE_HELD_QUEUE_LOCK_FD', root / 'deployment/locks' / queue_name)]:
        fd = int(env[key])
        actual, named = os.fstat(fd), path.stat()
        if not stat.S_ISREG(actual.st_mode) or (actual.st_dev, actual.st_ino) != (named.st_dev, named.st_ino):
            raise RuntimeError('Inherited lock FD inode mismatch')
        descriptors.append(fd)
    if descriptors[0] == descriptors[1]:
        raise RuntimeError('Inherited GPU and queue descriptors must be distinct')
    return tuple(descriptors)


@contextmanager
def admit_gpu(paths, *, root=PROJECT):
    root = Path(root).resolve()
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]+', uuid):
        raise RuntimeError('Require one explicit GPU UUID isolation')
    if not Path(__file__).resolve().is_relative_to(root):
        raise RuntimeError('Code must be deployed under project root')
    if any(not Path(p).resolve().is_relative_to(root) for p in paths):
        raise ValueError('Inputs and outputs must remain under project root')
    if os.environ.get('W2S_QUEUE_LOCK_PROTOCOL'):
        validate_inherited(root, uuid)
        # FDs remain open; the queue already performed admission before launching us.
        yield uuid
        return
    if any(key.startswith('W2S_QUEUE_HELD_') for key in os.environ):
        raise RuntimeError('Incomplete inherited lock protocol')
    handle = lock_file(root / 'deployment/locks' / (uuid + '.lock'))
    if handle is None:
        raise RuntimeError('GPU lock is held; no task was started')
    with handle:
        gpu = next((g for g in query_gpus() if g['uuid'] == uuid), None)
        if gpu is None or 'A800' not in gpu.get('name', '') or not is_idle(gpu):
            raise RuntimeError('Assigned A800 GPU is not idle; no task was started')
        yield uuid
