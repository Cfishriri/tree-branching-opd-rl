"""CPU-only dynamic dispatcher for the frozen three-benchmark suite."""
import argparse
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time

from musique_frontier_pi_watcher import HOST, HOLDER, PYTHON, ROOT, identity, now, pidfd_api, snapshot, write
from musique_v2_preflight_watcher import lock_gpu


ARMS = tuple((benchmark, arm) for benchmark in ('alfworld', 'scienceworld', 'musique')
             for arm in ('disagreement_opd_grpo', 'root_grpo'))
HOLDER_ARGV = (b'python3', b'-u', HOLDER)
POLL, IDLE, WAIT, CLEAR = 15, 600, 48 * 3600, 15
UUID = re.compile(r'GPU-[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}')
RELEASE = re.compile(r'unified_3bench_opd_\d{8}_\d{6}')


def arm_name(arm):
    return '_'.join(arm)


def stopped(run):
    return os.path.lexists(run / 'STOP')


def holder_set(rows, gpu):
    """A dict is safe. None means high utilization or an unqualified compute process."""
    if gpu.util >= 3:
        return None
    result = {}
    for app in gpu.apps:
        proc = app.identity
        if (app.pid <= 1 or proc is None or proc[0] != app.pid or proc[2] != HOLDER_ARGV
                or app.mib is None or not 0 <= app.mib <= 8192
                or any(other.uuid != gpu.uuid and any(a.pid == app.pid for a in other.apps) for other in rows)):
            return None
        result[app.pid] = proc
    return result


def eligible(rows, low_util_since, observed, locked=()):
    ready = []
    for gpu in rows:
        holders = holder_set(rows, gpu)
        if gpu.uuid in locked or holders is None:
            low_util_since[gpu.uuid] = None
            continue
        if low_util_since.get(gpu.uuid) is None:
            low_util_since[gpu.uuid] = observed
        if observed - low_util_since[gpu.uuid] >= IDLE:
            ready.append((gpu.uuid, holders))
    return ready


def gpu_row(rows, uuid):
    return next(gpu for gpu in rows if gpu.uuid == uuid)


def clear_gpu(run, uuids, uuid, expected, *, allow_signals):
    deadline = time.monotonic() + CLEAR
    rows = snapshot(uuids, deadline)
    current = holder_set(rows, gpu_row(rows, uuid))
    if stopped(run) or current is None or current != expected:
        return False
    if current and not allow_signals:
        return False
    if current:
        open_fd, send = pidfd_api()
        if open_fd is None:
            raise RuntimeError('pidfd support is required for holder handoff')
        with ExitStack() as stack:
            fds = {}
            for pid, proc in current.items():
                try:
                    fd = open_fd(pid)
                except ProcessLookupError:
                    return False
                stack.callback(os.close, fd)
                if identity(pid) != proc:
                    return False
                fds[pid] = fd
            for pid, fd in fds.items():
                rows = snapshot(uuids, deadline)
                live = holder_set(rows, gpu_row(rows, uuid))
                if stopped(run) or live is None or live.get(pid) != current[pid] or any(
                        current.get(other) != proc for other, proc in live.items()) or identity(pid) != current[pid]:
                    return False
                try:
                    send(fd, signal.SIGTERM)
                except ProcessLookupError:
                    return False
                print(f'{now()} Per-GPU handoff signaled holder PID {pid} on {uuid}', flush=True)
    while not stopped(run) and time.monotonic() < deadline:
        rows = snapshot(uuids, deadline)
        gpu = gpu_row(rows, uuid)
        live = holder_set(rows, gpu)
        if live is None or any(current.get(pid) != proc for pid, proc in live.items()):
            return False
        if not gpu.apps and gpu.mib <= 4096:
            return True
        if not current:
            return False
        time.sleep(.25)
    return False


@dataclass
class Active:
    arm: tuple
    worker: object
    fd: int


class Queue:
    arms, poll_seconds, wait_seconds = ARMS, POLL, WAIT
    worker_args = ()
    allow_signals = True

    def __init__(self, run, release):
        self.run, self.release = run, release
        self.pending = deque(self.arms)
        self.active = {}
        self.finished = {}
        self.failures = {}
        self.until = float('inf')

    def may_admit(self):
        return not stopped(self.run) and time.monotonic() < self.until

    def candidates(self, rows, low, observed):
        return eligible(rows, low, observed, self.active)

    def recheck(self, uuids, uuid, expected, *, new_lock):
        return clear_gpu(self.run, uuids, uuid, expected, allow_signals=new_lock and self.allow_signals)

    def fail(self, arm, uuid, reason):
        name = arm_name(arm)
        record = dict(arm=name, gpu_uuid=uuid, failed_beijing=now(), retry=False, reason=reason)
        self.failures[name] = record
        write(self.run / f'{name}_failure.json', record)
        if not (self.run / 'first_failure.json').exists():
            write(self.run / 'first_failure.json', record)

    def launch(self, uuid, fd):
        if not self.pending or not self.may_admit():
            return False
        arm = self.pending.popleft()
        name = arm_name(arm)
        out = self.run / name
        try:
            out.mkdir()
            java = ROOT / 'tools/jdk'
            cache = self.run / 'cache'
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONDONTWRITEBYTECODE='1',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HOME=str(cache / 'huggingface'),
                       TORCH_HOME=str(cache / 'torch'), XDG_CACHE_HOME=str(cache),
                       TRITON_CACHE_DIR=str(cache / 'triton'), CUDA_CACHE_PATH=str(cache / 'cuda'),
                       TMPDIR=str(self.run / 'tmp'), JAVA_HOME=str(java), PATH=str(java / 'bin') + ':' + os.environ['PATH'],
                       JAVA_TOOL_OPTIONS=f'-Djava.io.tmpdir={self.run / "tmp"}', OMP_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
            with (out / 'worker.log').open('xb') as log:
                if not self.may_admit():
                    self.pending.appendleft(arm)
                    return False
                proc = subprocess.Popen([str(PYTHON), '-B', '-u', '-m', 'w2s.unified_disagreement_opd.train',
                                         *arm, str(ROOT), str(out), *self.worker_args],
                                        cwd=self.release, env=env, pass_fds=(fd,),
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        except OSError as exc:
            self.fail(arm, uuid, str(exc))
            return False
        self.active[uuid] = Active(arm, proc, fd)
        print(f'{now()} Started {name} PID {proc.pid} on {uuid}', flush=True)
        return True

    def reap(self, uuids, admit):
        for uuid, active in list(self.active.items()):
            code = active.worker.poll()
            if code is None:
                continue
            del self.active[uuid]
            name = arm_name(active.arm)
            out = self.run / name
            try:
                if code:
                    raise ValueError(f'Worker exit code {code}')
                result = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
                if result['train_gen_tokens'] != 160_000 or not (out / 'blind_eval.json').is_file():
                    raise ValueError('Incomplete training ledger or blind eval')
                self.finished[name] = result
            except (OSError, ValueError, KeyError) as exc:
                self.fail(active.arm, uuid, str(exc))
            try:
                if admit and self.pending and self.may_admit() and self.recheck(uuids, uuid, {}, new_lock=False):
                    self.launch(uuid, active.fd)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                print(f'{now()} GPU recheck deferred for {uuid}: {exc}', flush=True)
            finally:
                if uuid not in self.active and active.fd is not None:
                    os.close(active.fd)

    def report(self, state, low):
        write(self.run / 'status.json', dict(state=state, pid=os.getpid(), time_beijing=now(),
              pending=list(map(arm_name, self.pending)), low_util_since=low,
              active={uuid: dict(arm=arm_name(a.arm), pid=a.worker.pid) for uuid, a in self.active.items()},
              completed=list(self.finished), failed=list(self.failures), retry=False,
              allow_signals=self.allow_signals))

    def run_loop(self, uuids):
        self.until = time.monotonic() + self.wait_seconds
        low = dict.fromkeys(uuids)
        while self.pending or self.active:
            self.reap(uuids, self.may_admit())
            admit = self.may_admit()
            if admit and self.pending:
                try:
                    rows = snapshot(uuids, time.monotonic() + self.poll_seconds)
                    ready = self.candidates(rows, low, time.monotonic())
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    low = dict.fromkeys(uuids)
                    ready = []
                    print(f'{now()} GPU inventory unavailable: {exc}', flush=True)
                for uuid, expected in ready:
                    if not self.pending or not self.may_admit():
                        break
                    fd = lock_gpu(uuid)
                    if fd is None:
                        continue
                    try:
                        if self.recheck(uuids, uuid, expected, new_lock=True):
                            self.launch(uuid, fd)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        print(f'{now()} GPU admission deferred for {uuid}: {exc}', flush=True)
                    finally:
                        low[uuid] = None
                        if uuid not in self.active:
                            os.close(fd)
            if not self.active and (not self.pending or not admit):
                break
            self.report('waiting_or_running' if admit else 'draining', low)
            time.sleep(self.poll_seconds)
        if stopped(self.run):
            state = 'stopped'
        elif self.failures:
            state = 'failed'
        else:
            state = 'wait_expired' if self.pending else 'finished'
        self.report(state, low)
        write(self.run / 'summary.json', dict(state=state, completed=self.finished, failures=self.failures,
                                             pending=list(map(arm_name, self.pending)), retry=False))


def main(queue_class=Queue, release_pattern=RELEASE, *, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('run', type=Path)
    parser.add_argument('release', type=Path)
    parser.add_argument('uuids', nargs=4)
    args = parser.parse_args()
    run, release = args.run, args.release
    if (socket.gethostname() != HOST or ROOT.resolve() != ROOT or not release_pattern.fullmatch(run.name)
            or run != ROOT / 'runs' / run.name or release != ROOT / 'releases' / run.name
            or run.resolve() != run or release.resolve() != release or len(set(args.uuids)) != 4
            or not all(UUID.fullmatch(uuid) for uuid in args.uuids)):
        parser.error('Host, project paths, or GPU UUIDs do not match the deployment contract')
    with (run / 'watcher_owner.pid').open('x', encoding='utf-8') as owner:
        owner.write(f'{os.getpid()}\n')
    queue_class(run, release).run_loop(tuple(args.uuids))


if __name__ == '__main__':
    main()
