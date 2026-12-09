"""Worker-owned scratch and bounded reuse of TextWorld's native interpreters."""
from contextlib import contextmanager, ExitStack
from dataclasses import replace
import os
from pathlib import Path
import tempfile


@contextmanager
def use_tmp(path):
    previous = {key: os.environ.get(key) for key in ('TMPDIR', 'TEMP', 'TMP')}
    cached = tempfile.tempdir
    try:
        for key in previous:
            os.environ[key] = str(path)
        tempfile.tempdir = str(path)
        yield
    finally:
        tempfile.tempdir = cached
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def batch_tmp():
    role = os.environ.get('EAF_ROLE_TMP')
    if role is None:
        yield
        return
    with tempfile.TemporaryDirectory(prefix='batch-', dir=role) as batch, use_tmp(batch):
        yield


@contextmanager
def pooled_benchmark(bench, role_tmp):
    # TextWorld close does not reliably unload a private libdownward.so. Reload
    # tasks into a bounded set of interpreters, each owned by this worker.
    idle = []
    native = Path(role_tmp) / 'native'
    native.mkdir()
    with ExitStack() as owned:
        class Lease:
            def __init__(self):
                if idle:
                    self.game = idle.pop()
                    self.first_load = False
                else:
                    self.game = bench.game()
                    self.first_load = True
                    owned.callback(self.game.close)

            def reset(self, *args):
                if self.first_load:
                    self.first_load = False
                    with use_tmp(native):
                        return self.game.reset(*args)
                return self.game.reset(*args)

            def step(self, command):
                return self.game.step(command)

            def close(self):
                idle.append(self.game)

        yield replace(bench, game=Lease)
