"""Admit one MuSiQue preflight child under one GPU UUID lock."""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import traceback

from musique_frontier_pi_watcher import (HOST, PYTHON, ROOT, Stopped, holders, identity,
                                         now, pidfd_api, snapshot, stop, write)

POLL_SECONDS, WAIT_SECONDS, HANDOFF_SECONDS = 10, 12 * 3600, 15
RUN_NAME = re.compile(r'musique_v2_qwen3_preflight_(\d{8}_\d{6})')
GPU_UUID = re.compile(r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}')


def verified_holder(rows, uuid):
    gpu = next(row for row in rows if row.uuid == uuid)
    if len(gpu.apps) > 1 or any('vllm' in app.name.lower() for app in gpu.apps):
        return None
    current = holders((gpu,))
    if current is None or gpu.mib > (2500 if current else 256):
        return None
    for _, pid in current:
        if any(app.pid == pid for row in rows if row.uuid != uuid for app in row.apps):
            return None
    return current


def eligible(rows, prior, observed):
    ready = []
    for row in rows:
        current = verified_holder(rows, row.uuid)
        if current is None:
            prior.pop(row.uuid, None)
        elif row.uuid not in prior or prior[row.uuid][0] != current:
            prior[row.uuid] = current, observed
        elif observed - prior[row.uuid][1] >= POLL_SECONDS:
            ready.append((row.uuid, current))
    return ready


def lock_gpu(uuid):
    import fcntl

    path = ROOT / 'deployment/locks' / f'{uuid}.lock'
    if path.resolve() != path:
        raise RuntimeError(f'unsafe lock path: {path}')
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            return None
        raise
    return fd


def recheck(run, uuids, uuid, expected, deadline, signaled):
    stop(run)
    rows = snapshot(uuids, deadline)
    current = verified_holder(rows, uuid)
    if current is None or (current and current != expected):
        return False
    if current:
        process, = current.values()
        pid = process[0]
        open_fd, send = pidfd_api()
        if open_fd is None:
            raise RuntimeError('pidfd is required for holder handoff')
        fd = open_fd(pid)
        try:
            stop(run)
            fresh = snapshot(uuids, deadline)
            if verified_holder(fresh, uuid) != current or identity(pid) != process:
                return False
            stop(run)
            send(fd, signal.SIGTERM)
            signaled.append(pid)
        finally:
            os.close(fd)
    while True:
        stop(run)
        rows = snapshot(uuids, deadline)
        gpu = next(row for row in rows if row.uuid == uuid)
        if any(a.pid not in signaled or 'vllm' in a.name.lower()
               or a.mib is None or a.mib > 2500
               or (a.identity is not None and a.identity != expected.get((uuid, a.pid))) for a in gpu.apps):
            if signaled:
                raise RuntimeError('new compute process appeared after holder handoff')
            return False
        if gpu.util == 0 and gpu.mib <= 256 and not gpu.apps:
            return True
        if not signaled:
            return False
        time.sleep(.25)


def launch(run, release, uuid, lock_fd, notify):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', HF_HOME=str(run / 'cache/huggingface'),
               TORCH_HOME=str(run / 'cache/torch'), XDG_CACHE_HOME=str(run / 'cache'),
               TRITON_CACHE_DIR=str(run / 'cache/triton'), CUDA_CACHE_PATH=str(run / 'cache/cuda'),
               TMPDIR=str(run / 'tmp'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    entry = release / 'scripts/musique_v2_preflight_50q.py'
    stop(run)
    with (run / 'preflight.log').open('xb') as output:
        proc = subprocess.Popen([str(PYTHON), '-B', '-u', str(entry), str(run)], cwd=release, env=env,
                                pass_fds=(lock_fd,), stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT)
        try:
            notify('preflight_running', gpu_uuid=uuid, worker_pid=proc.pid, started_beijing=now(),
                   expected_runtime_seconds=180)
            while proc.poll() is None:
                stop(run)
                time.sleep(.25)
            stop(run)
            if proc.returncode or not (run / 'preflight_50q_report.json').is_file():
                raise RuntimeError(f'preflight exited {proc.returncode}, report missing or incomplete')
            return proc.pid
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def watch(run, release, uuids):
    prior, rows, signaled = {}, [], []
    deadline = time.monotonic() + WAIT_SECONDS

    def notify(status, **fields):
        gpus = [dict(index=g.index, uuid=g.uuid, util=g.util, used_mib=g.mib,
                     apps=[dict(pid=a.pid, name=a.name, used_mib=a.mib) for a in g.apps]) for g in rows]
        write(run / 'watcher_status.json', dict(status=status, pid=os.getpid(), at=now(), retry=False,
                                               gpus=gpus, signaled_pids=signaled, **fields))

    try:
        while time.monotonic() < deadline:
            stop(run)
            try:
                rows = snapshot(uuids, deadline)
            except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as exc:
                prior.clear()
                rows = []
                notify('inventory_unavailable', error=repr(exc))
            if rows:
                observed = time.monotonic()
                for uuid, admitted in eligible(rows, prior, observed):
                    stop(run)
                    fd = lock_gpu(uuid)
                    if fd is None:
                        continue
                    try:
                        if not recheck(run, uuids, uuid, admitted,
                                       min(deadline, time.monotonic() + HANDOFF_SECONDS), signaled):
                            prior.pop(uuid, None)
                            continue
                        worker_pid = launch(run, release, uuid, fd, notify)
                    finally:
                        os.close(fd)
                    notify('preflight_completed', gpu_uuid=uuid, worker_pid=worker_pid)
                    return 0
                notify('watching', first_clean_at_by_uuid={uuid: at for uuid, (_, at) in prior.items()})
            time.sleep(max(0, min(POLL_SECONDS, deadline - time.monotonic())))
        stop(run)
        notify('wait_timeout')
        return 0
    except Stopped:
        notify('stopped_by_user')
        return 0
    except Exception as exc:
        write(run / 'first_failure.json', dict(error=repr(exc), traceback=traceback.format_exc(), at=now(),
                                                 signaled_pids=signaled, retry=False))
        notify('failed', error=repr(exc))
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run
    match = RUN_NAME.fullmatch(run.name)
    if (socket.gethostname() != HOST or run.resolve() != run or run.parent != ROOT / 'runs'
            or not match or not run.is_dir()):
        parser.error('invalid host or run path')
    release = Path(__file__).resolve().parents[1]
    cfg = json.loads((run / 'config.json').read_bytes())
    uuids = tuple(cfg['gpu_uuids'])
    if (release != ROOT / 'releases' / ('musique_v2_qwen3_' + match[1]) or cfg['release'] != str(release)
            or cfg['retry'] is not False or cfg['full_training'] is not False or len(uuids) != 4
            or len(set(uuids)) != 4 or not all(GPU_UUID.fullmatch(uuid) for uuid in uuids)
            or (run / 'watcher_status.json').exists() or (run / 'first_failure.json').exists()):
        parser.error('invalid immutable release, fresh run config, or target UUIDs')
    manifest = (release / 'SHA256.json').read_bytes()
    if (hashlib.sha256(manifest).hexdigest() != cfg['release_manifest_sha256']
            or any(hashlib.sha256((release / j).read_bytes()).hexdigest() != sha
                   for j, sha in json.loads(manifest).items())):
        parser.error('immutable release hash mismatch')
    return watch(run, release, uuids)


if __name__ == '__main__':
    raise SystemExit(main())
