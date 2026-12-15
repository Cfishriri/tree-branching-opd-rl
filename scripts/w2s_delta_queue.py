"""No CUDA calls in the supervisor. One inherited UUID lease per running worker."""
import argparse
import ctypes
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from w2s.w2s_delta.common import CACHE, JOBS, NAME, ROOT, RUN, TMP, atomic, digest, log, now, read
from w2s.w2s_delta.report import report

GPUS = (0, 1, 2, 3)


def title(job):
    return 'w2s_'+('bridge' if job == 'bridge_calib' else job.replace('+', 'p'))


def set_title(name):
    import setproctitle
    setproctitle.setproctitle(name)
    if ctypes.CDLL(None).prctl(15, name.encode(), 0, 0, 0):
        raise OSError('Cannot name process')


def observe(nv, gpu):
    h = nv.nvmlDeviceGetHandleByIndex(gpu)
    uuid = nv.nvmlDeviceGetUUID(h)
    if isinstance(uuid, bytes):
        uuid = uuid.decode()
    if nv.nvmlDeviceGetIndex(h) != gpu or not uuid.startswith('GPU-'):
        raise ValueError('Invalid device')
    return dict(uuid=uuid, used=nv.nvmlDeviceGetMemoryInfo(h).used,
                utilization=nv.nvmlDeviceGetUtilizationRates(h).gpu,
                pids=[x.pid for x in nv.nvmlDeviceGetComputeRunningProcesses(h)])


def idle(r):
    return not r['pids'] and r['used'] <= 2048*2**20


def lockpath(uuid):
    return ROOT/'deployment/locks'/(uuid+'.lock')


def lock(uuid):
    import fcntl
    path = lockpath(uuid)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


def spawn(job, gpu, uuid, fd, supervisor_fd):
    tmp = TMP/job
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp),
               DELTA_LEASE=str(fd), __PYVENV_LAUNCHER__=sys.executable)
    with (RUN/(job+'.log')).open('ab') as out:
        return subprocess.Popen([title(job), '-B', '-u', str(Path(__file__).resolve()), '--worker', job,
                                 '--gpu', str(gpu)], executable=sys.executable, env=env,
                                pass_fds=(fd, supervisor_fd), start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)


class Queue:
    def __init__(self, gpus, snapshot, start, verify, acquire=lock, release=os.close, done=None):
        self.gpus, self.snapshot, self.start, self.verify = gpus, snapshot, start, verify
        self.acquire, self.release = acquire, release
        self.held, self.running, self.warned = {}, {}, set()
        jobs = dict(done or {})
        self.pending = [j for j in JOBS if j not in jobs]
        self.state = dict(state='WAITING', jobs=jobs, warnings=[], pending=self.pending, retry=False,
                          gpus=list(gpus), pid=os.getpid(), started=now())

    def close(self, gpu):
        self.release(self.held.pop(gpu)[1])

    def tick(self, stop=False):
        jobs = self.state['jobs']
        for gpu, (job, child) in list(self.running.items()):
            rc = child.poll()
            if rc is not None:
                del self.running[gpu]
                good = rc == 0 and self.verify(job)
                jobs[job].update(state='DONE' if good else ('STOPPED' if stop else 'FAILED'),
                                 ended=now(), rc=rc)
                if not good:
                    jobs[job]['error'] = f'exit={rc} or missing artifacts; see {job}.log'
                continue
            row = self.snapshot(gpu)
            if row['uuid'] != self.held[gpu][0]:
                raise ValueError('Running UUID mismatch')
            for pid in set(row['pids'])-{child.pid}:
                if (gpu, pid) not in self.warned:
                    self.warned.add((gpu, pid))
                    msg = dict(level='WARNING', code='foreign_compute_pid', gpu=gpu, pid=pid, job=job)
                    self.state['warnings'].append(msg)
                    log(**msg)
        dep = jobs.get('bridge_calib', {}).get('state')
        if dep == 'FAILED':
            for job in ('CR', 'CA'):
                if job in self.pending:
                    self.pending.remove(job)
                    jobs[job] = dict(state='BLOCKED', error='bridge_calib failed', retry=False)
        ready = [j for j in self.pending if j not in ('CR', 'CA') or dep == 'DONE']
        # Hand off on the already-leased GPU before looking for a new one.
        for gpu in sorted(self.gpus, key=lambda g: g not in self.held):
            if stop or not ready:
                break
            if gpu in self.running:
                continue
            if gpu not in self.held:
                before = self.snapshot(gpu)
                if not idle(before):
                    continue
                try:
                    self.held[gpu] = before['uuid'], self.acquire(before['uuid'])
                except BlockingIOError:
                    continue
            uuid, fd = self.held[gpu]
            after = self.snapshot(gpu)
            if after['uuid'] != uuid:
                raise ValueError('Admission UUID mismatch')
            if not idle(after):
                continue
            job = ready.pop(0)
            self.pending.remove(job)
            jobs[job] = dict(gpu=gpu, uuid=uuid, started=now(), title=title(job), retry=False)
            try:
                child = self.start(job, gpu, uuid, fd)
            except OSError as exc:
                jobs[job].update(state='FAILED', error=str(exc))
                continue
            self.running[gpu] = job, child
            jobs[job].update(state='RUNNING', pid=child.pid)
        for gpu in list(self.held):
            if gpu not in self.running:
                self.close(gpu)
                break
        self.state.update(at=now(), held=list(self.held))
        if not self.running and not self.held and (stop or not self.pending):
            failed = any(j['state'] == 'FAILED' for j in jobs.values())
            self.state['state'] = 'STOPPED' if stop else ('FAILED' if failed else 'DONE')
            return True
        self.state['state'] = 'RUNNING' if self.running else 'WAITING'
        return False


def simulate():
    class Child:
        pid = 19
        code = None

        def poll(self):
            return self.code
    rows = [dict(uuid=f'GPU-{g}', pids=[], used=0) for g in GPUS]
    closed = []
    q = Queue(GPUS, rows.__getitem__, lambda *_: Child(), lambda _: True, lambda x: x, closed.append)
    q.tick()
    first = [job for job, _ in q.running.values()]
    assert first == ['bridge_calib', 'D', 'J', 'ref_W0']
    rows[1]['pids'] = [19, 21]
    q.tick()
    q.tick()
    assert len(q.state['warnings']) == 1 and len(q.running) == 4
    rows[1]['pids'] = []
    q.running[0][1].code = q.running[1][1].code = 0
    q.tick()
    assert (q.running[0][0], q.running[1][0]) == ('CR', 'CA') and not closed
    q.running[2][1].code = q.running[3][1].code = 0
    q.tick()
    assert (q.running[2][0], q.running[3][0]) == ('ref_W+', 'ref_S0') and not closed
    for _, child in q.running.values():
        child.code = 0
    for i in GPUS:
        q.tick()
        assert len(closed) == i+1
    assert len(closed) == 4 and q.state['state'] == 'DONE'
    return dict(state='DONE', order=list(q.state['jobs']), first_wave=first, warnings=1, leases=len(closed))


def valid(job, sha):
    path = RUN/job
    if job == 'bridge_calib':
        files = [path/'bridge.pt']
    elif job.startswith('ref_'):
        files = [RUN/'ref_scores'/job[4:]/'scores.json']
    else:
        files = [path/'latest.pt', path/'final/scores.json']
    return ((path/'complete.json').is_file() and read(path/'complete.json')['sha'] == sha
            and all(f.is_file() for f in files))


def supervise(nv, cfg, args):
    import fcntl
    set_title(title('queue'))
    sha = cfg['GIT_COMMIT_SHA']
    with (RUN/'supervisor.lock').open('ab') as supervisor:
        fcntl.flock(supervisor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = {}
        if args.resume:
            old = read(RUN/'status.json')
            if old['sha'] != sha or old['state'] == 'DONE':
                raise ValueError('Not resumable')
            history = RUN/'history'/str(time.time_ns())
            history.mkdir(parents=True)
            atomic(history/'status.json', old)
            if (RUN/'STOP').exists():
                os.replace(RUN/'STOP', history/'STOP')
            done = {j: r for j, r in old['jobs'].items() if r['state'] == 'DONE' and valid(j, sha)}
        elif (RUN/'status.json').exists() or (RUN/'STOP').exists():
            raise FileExistsError('Run already used, retry=false')
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: (RUN/'STOP').touch())
        atomic(RUN/'release.json', cfg)
        q = Queue(args.gpus, lambda g: observe(nv, g), lambda *a: spawn(*a, supervisor.fileno()),
                  lambda job: valid(job, sha), done=done)
        q.state['sha'] = sha
        last = None
        try:
            while True:
                finished = q.tick((RUN/'STOP').exists())
                atomic(RUN/'status.json', q.state)
                statuses = [j['state'] for j in q.state['jobs'].values()]
                if finished or last != statuses:
                    report(RUN, q.state)
                    last = statuses
                if finished:
                    break
                time.sleep(3)
        except Exception as exc:
            q.state.update(state='FAILED', error=repr(exc))
            atomic(RUN/'status.json', q.state)
            raise
        finally:
            for gpu in list(q.held):
                q.close(gpu)


def worker(nv, args, sha):
    import fcntl
    set_title(title(args.worker))
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    fd = int(os.environ['DELTA_LEASE'])
    if not os.path.samestat(os.fstat(fd), lockpath(uuid).stat()):
        raise ValueError('GPU lease mismatch')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from w2s.w2s_delta.engine import execute
    while not (RUN/'STOP').exists():
        snapshot = observe(nv, args.gpu)
        if snapshot['uuid'] != uuid:
            raise ValueError('Worker UUID mismatch')
        if idle(snapshot):
            execute(args.worker, sha)
            return
        time.sleep(3)
    raise InterruptedError('STOP')


def dry_run(cfg):
    import torch
    from w2s.w2s_delta.common import MODELS
    from w2s.w2s_delta.engine import load, blocked
    from w2s.w2s_delta.tokens import contract, paired, prompt
    from w2s.w2s_delta.evaluation import grade, sandbox
    if RUN.exists() or os.environ['CUDA_VISIBLE_DEVICES']:
        raise ValueError('Not an isolated preflight')
    manifest = read(CACHE/'manifest.json')
    c = contract()
    assert manifest['tokens'] == c.info
    for file, row in manifest['files'].items():
        assert Path(file).stat().st_size == row['bytes']
        if Path(file).suffix != '.safetensors':
            assert digest(Path(file)) == row['sha256']
    for name, n in manifest['counts'].items():
        data = read(CACHE/(name+'.json'))
        assert len(data) == n and n > 0
        if name in ('train', 'calib'):
            assert all(set(r) == {'id', 'text'} for r in data)
            paired(c, data[0]['text'])
        if name == 'human':
            assert n == 164 and 'tests' in data[0]
    ids = [r['id'] for panel in ('train', 'dev', 'calib') for r in read(CACHE/(panel+'.json'))]
    assert len(set(ids)) == len(ids)
    assert grade(r'\boxed{42}', dict(gold=['42']))[0]
    assert sandbox('assert sum(range(4)) == 6')[0]
    assert not sandbox('assert False')[0]
    assert not sandbox("open('/etc/passwd').read()")[0]
    loaded = {}
    with torch.no_grad():
        for k in MODELS:
            model = load(k, 'cpu')
            ids = prompt(c.tok[k], '2+2=?')[0]
            logits = model(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1).logits
            assert logits.shape[-1] == model.config.vocab_size and torch.isfinite(logits).all()
            loaded[k] = dict(layers=model.config.num_hidden_layers, blocked=len(blocked(model, c, k)))
            del model, logits
    result = dict(git_commit_sha=cfg['GIT_COMMIT_SHA'], scheduler=simulate(), models=loaded,
                  tokens=c.info, counts=manifest['counts'], sandbox='PASS', math_verify='PASS',
                  cuda_initialized=torch.cuda.is_initialized(), run_started=False,
                  run_exists=RUN.exists(), nvml_queried=False)
    if result['cuda_initialized'] or result['run_exists']:
        raise ValueError('Unexpected GPU or run activity')
    log(**result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=int, choices=GPUS, nargs='+', default=GPUS)
    parser.add_argument('--gpu', type=int, choices=GPUS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--worker', choices=JOBS)
    group.add_argument('--resume', action='store_true')
    group.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if (len(set(args.gpus)) != len(args.gpus) or bool(args.worker) != (args.gpu is not None)
            or socket.gethostname() != 'cs-c58a3-afbe0-server' or RELEASE != ROOT/'releases'/NAME
            or os.environ['TMPDIR'] != str(TMP/(args.worker or 'supervisor'))
            or any(os.environ[k] != '1' for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'))):
        raise ValueError('Hostname, release, offline, GPU or scratch contract mismatch')
    cfg = read(RELEASE/'release.json')
    if cfg['name'] != NAME or cfg['retry'] or cfg['manifest'] != digest(CACHE/'manifest.json'):
        raise ValueError('Release configuration or offline data mismatch')
    for filename, sha in cfg['files'].items():
        if digest(RELEASE/filename) != sha:
            raise ValueError('Release integrity failure: '+filename)
    if args.dry_run:
        return dry_run(cfg)
    import pynvml as nv
    nv.nvmlInit()
    try:
        if args.worker:
            worker(nv, args, cfg['GIT_COMMIT_SHA'])
        else:
            supervise(nv, cfg, args)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
