"""Serial queues inside independently held UUID leases. No NVML initialization in dry-run."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ENTRY = Path(__file__).resolve()
RELEASE = ENTRY.parents[1]
sys.path.insert(0, str(RELEASE))
from w2s.adopd_v6.model import process_title
from w2s.epistemic_vcap.report import JOBS, atomic, read, report

ROOT = Path('/root/data2/w2s_mvp')
NAME = 'epistemic_vcap_20261213_r01'
RUN, TMP = ROOT/'runs'/NAME, ROOT/'tmp'/NAME
GPUS = (0, 1)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def title(job):
    return 'epistemic_'+job


def snapshot(nv, gpu):
    if gpu not in GPUS:
        raise ValueError('GPU outside the authorized pair')
    h = nv.nvmlDeviceGetHandleByIndex(gpu)
    uuid = nv.nvmlDeviceGetUUID(h)
    if isinstance(uuid, bytes):
        uuid = uuid.decode()
    if nv.nvmlDeviceGetIndex(h) != gpu or not uuid.startswith('GPU-'):
        raise ValueError('GPU identity mismatch')
    return dict(uuid=uuid, used=nv.nvmlDeviceGetMemoryInfo(h).used,
                pids=[p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h)],
                utilization=nv.nvmlDeviceGetUtilizationRates(h).gpu)


def idle(row):
    return not row['pids'] and row['used'] <= 2048 * 2**20


def lock_path(uuid):
    return ROOT/'deployment/locks'/f'{uuid}.lock'


def lock_gpu(uuid):
    import fcntl
    path = lock_path(uuid)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


def admit(gpu, observe, lock=lock_gpu, release=os.close):
    before = observe(gpu)
    if not idle(before):
        return None
    try:
        fd = lock(before['uuid'])
    except BlockingIOError:
        return None
    try:
        after = observe(gpu)
        if before['uuid'] != after['uuid']:
            raise ValueError('GPU UUID changed during admission')
        if idle(after):
            return before['uuid'], fd
    except BaseException:
        release(fd)
        raise
    release(fd)
    return None


def launch(job, gpu, uuid, fd):
    tmp = TMP/job
    tmp.mkdir(parents=True, exist_ok=True, mode=0o700)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, VCAP_FD=str(fd), __PYVENV_LAUNCHER__=sys.executable,
               TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp))
    with (RUN/f'{job}.log').open('xb') as log:
        return subprocess.Popen([title(job), '-B', '-u', str(ENTRY), '--worker', job, '--gpu', str(gpu)],
                                executable=sys.executable, env=env, pass_fds=(fd,), start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


def worker(nv, job, gpu, cfg):
    import fcntl
    process_title(title(job), title(job))
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    fd = int(os.environ['VCAP_FD'])
    if (gpu not in GPUS or job not in JOBS[gpu] or os.environ['TMPDIR'] != str(TMP/job)
            or not os.path.samestat(os.fstat(fd), lock_path(uuid).stat())):
        raise ValueError('Unexpected worker, scratch directory or GPU lease')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from w2s.epistemic_vcap.experiment import execute
    while not (RUN/'STOP').exists():
        row = snapshot(nv, gpu)
        if row['uuid'] != uuid:
            raise ValueError('GPU UUID/lock mismatch')
        if idle(row):
            execute(RUN, job, cfg)
            return
        time.sleep(3)  # admission race before any CUDA call, never use another process's busy GPU
    raise InterruptedError('STOP')


class Queue:
    def __init__(self, observe, spawn, lock, release, verify, sha):
        self.observe, self.spawn, self.lock, self.release, self.verify = observe, spawn, lock, release, verify
        self.pending = [list(chain) for chain in JOBS]
        self.held, self.running, self.warned = {}, {}, set()
        self.status = dict(state='WAITING', pid=os.getpid(), git_commit_sha=sha, retry=False,
                           jobs={}, warnings=[], started=now(), gpus=GPUS, pending=self.pending)

    def close(self, gpu):
        if gpu in self.held:
            self.release(self.held.pop(gpu)[1])

    def tick(self, stop=False):
        jobs = self.status['jobs']
        for gpu in GPUS:
            waiting = self.pending[gpu]
            if gpu in self.running:
                job, child = self.running[gpu]
                code = child.poll()
                if code is None:
                    row = self.observe(gpu)
                    if row['uuid'] != self.held[gpu][0]:
                        raise ValueError('Active UUID changed')
                    for pid in sorted(set(row['pids']) - {child.pid}):
                        if (gpu, pid) not in self.warned:
                            self.warned.add((gpu, pid))
                            msg = dict(at=now(), level='WARNING', code='foreign_compute_pid', gpu=gpu,
                                       job=job, external_pid=pid, worker_pid=child.pid)
                            self.status['warnings'].append(msg)
                            print(json.dumps(msg), flush=True)
                    continue
                del self.running[gpu]
                ok = code == 0 and self.verify(job)
                jobs[job].update(state='DONE' if ok else ('STOPPED' if stop else 'FAILED'),
                                 ended=now(), returncode=code)
                if not ok:
                    jobs[job]['error'] = f'exit={code} or missing artifact, see {job}.log'
            if stop or not waiting:
                self.close(gpu)
                continue
            # Gate is a shared prerequisite. Gate failure leaves no verified common training budget.
            if waiting[0] != 'gate' and jobs.get('gate', {}).get('state') != 'DONE':
                if jobs.get('gate', {}).get('state') == 'FAILED':
                    self.close(gpu)
                continue
            if gpu not in self.held:
                lease = admit(gpu, self.observe, self.lock, self.release)
                if lease is None:
                    continue
                self.held[gpu] = lease
            uuid, fd = self.held[gpu]
            row = self.observe(gpu)
            if row['uuid'] != uuid:
                raise ValueError('Leased GPU changed before launch')
            if not idle(row):
                continue
            job = waiting.pop(0)
            jobs[job] = dict(gpu=gpu, uuid=uuid, started=now(), title=title(job), retry=False)
            try:
                child = self.spawn(job, gpu, uuid, fd)
            except Exception as exc:
                jobs[job].update(state='FAILED', error=repr(exc), ended=now())
                continue
            self.running[gpu] = job, child
            jobs[job].update(state='RUNNING', pid=child.pid)
        self.status['at'] = now()
        if not self.running and (stop or not any(self.pending) or jobs.get('gate', {}).get('state') == 'FAILED'):
            failed = any(j['state'] == 'FAILED' for j in jobs.values())
            self.status['state'] = 'STOPPED' if stop else ('FAILED' if failed else 'DONE')
            return True
        self.status['state'] = 'RUNNING' if self.running else 'WAITING'
        return False


def simulate():
    from types import SimpleNamespace
    leases, closed, order = [], [], []

    def acquire(uuid):
        leases.append(uuid)
        return uuid

    def start(job, gpu, uuid, fd):
        order.append(job)
        return SimpleNamespace(pid=200+gpu, poll=lambda: 0)

    q = Queue(lambda g: dict(pids=[], used=0, uuid=f'GPU-{g}'), start, acquire, closed.append,
              lambda _: True, 'simulation')
    for _ in range(20):
        if q.tick():
            break
    if (q.status['state'] != 'DONE' or leases != ['GPU-0', 'GPU-1'] or sorted(closed) != leases
            or order[:3] != ['gate', 'A0', 'B0'] or sorted(order) != sorted(JOBS[0]+JOBS[1])):
        raise ValueError('Invalid scheduling simulation')
    return dict(state=q.status['state'], order=order, leases=leases)


def dry_run(cfg):
    import torch
    from transformers import AutoConfig
    from w2s.adopd_v6.model import STUDENT
    from w2s.epistemic_vcap.experiment import contract
    from w2s.epistemic_vcap.tasks import panel, references
    enc, actual = contract()
    model_cfg = AutoConfig.from_pretrained(STUDENT, local_files_only=True)
    if actual != cfg['contract'] or model_cfg.model_type != 'qwen3':
        raise ValueError('Release contract mismatch')
    cases = [c for split in ('dev', 'train', 'curve', 'test') for c in panel(split, 2)]
    tokens = enc.batch(cases)
    if any(references(c)['oracle_planner'] < references(c)['direct_best'] for c in cases):
        raise ValueError('Invalid decision table')
    sim = simulate()
    child_tmp = TMP/'dryrun_cpu'
    child_tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, __PYVENV_LAUNCHER__=sys.executable,
               TMPDIR=str(child_tmp), TMP=str(child_tmp), TEMP=str(child_tmp))
    child = subprocess.check_output([title('cpu'), '-B', '-c',
        'import sys, os, setproctitle; setproctitle.setproctitle("epistemic_cpu"); '
        'print(sys.prefix); print(os.environ["CUDA_VISIBLE_DEVICES"] == "")'],
        executable=sys.executable, env=env, text=True).splitlines()
    if child != [sys.prefix, 'True']:
        raise ValueError('Child interpreter or CUDA isolation changed')
    if RUN.exists() or torch.cuda.is_initialized() or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Dry-run isolation violated')
    print(json.dumps(dict(cuda_initialized=False, run_started=False, run_exists=False, nvml_queried=False,
                          model_contract=actual, families=8, cases=len(cases), histories=len(tokens),
                          max_length=max(map(len, tokens)), leakage_checks='PASS', scheduler=sim,
                          tmpdir=os.environ['TMPDIR'], child_prefix=child[0], model_type=model_cfg.model_type,
                          git_commit_sha=cfg['GIT_COMMIT_SHA'])))


def supervise(nv, cfg):
    import fcntl
    process_title('epistemic_queue', 'epistemic_queue')
    with (RUN/'supervisor.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN/'status.json').exists() or (RUN/'STOP').exists():
            raise FileExistsError('Run already used, retry=false')
        signal.signal(signal.SIGTERM, lambda *_: (RUN/'STOP').touch())
        signal.signal(signal.SIGINT, lambda *_: (RUN/'STOP').touch())
        atomic(RUN/'release.json', cfg)
        queue = Queue(lambda g: snapshot(nv, g), launch, lock_gpu, os.close,
                      lambda j: (RUN/f'{j}.json').is_file() and (j != 'gate' or (RUN/'budget.json').is_file()),
                      cfg['GIT_COMMIT_SHA'])
        try:
            while True:
                done = queue.tick((RUN/'STOP').exists())
                atomic(RUN/'status.json', queue.status)
                if done:
                    break
                time.sleep(3)
            report(RUN, queue.status)
            queue.status['report_ready'] = True
            atomic(RUN/'status.json', queue.status)
        except Exception as exc:
            queue.status.update(state='FAILED', error=repr(exc))
            atomic(RUN/'status.json', queue.status)
            raise
        finally:
            for gpu in GPUS:
                queue.close(gpu)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpus', nargs=2, type=int, default=GPUS)
    p.add_argument('--worker', choices=JOBS[0]+JOBS[1])
    p.add_argument('--gpu', type=int, choices=GPUS)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if (tuple(args.gpus) != GPUS or socket.gethostname() != 'cs-c58a3-afbe0-server'
            or RELEASE != ROOT/'releases'/NAME or bool(args.worker) != (args.gpu is not None)
            or os.environ.get('TMPDIR') != str(TMP/(args.worker or 'supervisor'))):
        raise ValueError('Wrong server, GPU order, release or scratch location')
    cfg = read(RELEASE/'release.json')
    for rel, expected in cfg['files'].items():
        if hashlib.sha256((RELEASE/rel).read_bytes()).hexdigest() != expected:
            raise ValueError('Release hash mismatch '+rel)
    if args.dry_run:
        dry_run(cfg)
        return
    import pynvml as nv
    nv.nvmlInit()
    try:
        if args.worker:
            worker(nv, args.worker, args.gpu, cfg)
        else:
            supervise(nv, cfg)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
