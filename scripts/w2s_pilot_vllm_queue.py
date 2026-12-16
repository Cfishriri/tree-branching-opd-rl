"""Single-controller, offline pilot. No driver/NVML import along the dry-run path."""
import argparse
import atexit
import ctypes
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RELEASE))
from scripts.w2s_delta_queue import GPUS, idle, lock, lockpath, observe, set_title
from w2s.w2s_delta.common import CACHE, ROOT, atomic, digest, log, now, read
from w2s.w2s_pilot import common as pilot, qwen8
from w2s.w2s_pilot.report import refresh

BIN_PATH = f'{ROOT.as_posix()}/.venv-agentic/bin:/root/data2/zhangminyu/miniconda3/envs/zmy-oprd/bin'


def check_sampler_env():
    if (os.getenv('VLLM_USE_FLASHINFER_SAMPLER') != '0' or not os.getenv('PATH','').startswith(BIN_PATH+':')
            or not shutil.which('ninja')):
        raise ValueError('Require native V1 sampler and ninja on the pilot PATH')


def title(job):
    if job in qwen8.TITLES:
        return qwen8.TITLES[job]
    if job in ('pilot_A','pilot_B'):
        return 'w2s_pilot'+job[-1]
    return 'w2s_'+job.replace('pilot_C_', 'pC_').replace('eval_', 'pv_').replace('queue','pv_queue')


def spawn(job,gpu,uuid,fd,supervisor,profile,*,entry=__file__,process_title=None):
    tmp = profile.TMP/job
    tmp.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ, TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES=str(gpu), PILOT_UUID=uuid, PILOT_LEASE=str(fd), PILOT_SUPERVISOR=str(supervisor),
               __PYVENV_LAUNCHER__=sys.executable, VLLM_CACHE_ROOT=str(tmp/'vllm'),
               VLLM_CONFIG_ROOT=str(tmp/'config'), TORCHINDUCTOR_CACHE_DIR=str(tmp/'inductor'),
               TRITON_CACHE_DIR=str(tmp/'triton'), CUDA_CACHE_PATH=str(tmp/'cuda'), XDG_CACHE_HOME=str(tmp/'cache'))
    flags = ['--qwen3-8b'] if profile is qwen8 else []
    with (profile.RUN/(job+'.log')).open('ab') as out:
        return subprocess.Popen([process_title or title(job),'-B','-u',str(Path(entry).resolve()),*flags,'--worker',job,'--gpu',str(gpu)],
                                executable=sys.executable,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                                start_new_session=True,env=env,pass_fds=(fd,supervisor))


def child_of(pid,parent):
    try:
        return int((Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[1]) == parent
    except (OSError, ValueError, IndexError):
        return False


class Queue:
    def __init__(self,gpus,snapshot,start,verify,acquire=lock,release=os.close,jobs=pilot.JOBS):
        self.gpus, self.snapshot, self.start, self.verify = gpus,snapshot,start,verify
        self.acquire, self.release = acquire,release
        self.held, self.running, self.warned = {},{},set()
        self.pending = list(jobs)
        self.state = dict(state='WAITING',jobs={},pending=self.pending,warnings=[],retry=False,
                          gpus=list(gpus),pid=os.getpid(),started=now())

    def close(self,gpu):
        self.release(self.held.pop(gpu)[1])

    def tick(self,stop=False):
        jobs = self.state['jobs']
        for gpu,(job,child) in list(self.running.items()):
            rc = child.poll()
            if rc is not None:
                del self.running[gpu]
                ok = rc == 0 and self.verify(job)
                jobs[job].update(state='DONE' if ok else ('STOPPED' if stop else 'FAILED'),rc=rc,ended=now())
                if not ok:
                    jobs[job]['error'] = f'exit={rc} or incomplete artifacts; see {job}.log'
                continue
            row = self.snapshot(gpu)
            if row['uuid'] != self.held[gpu][0]:
                raise ValueError('Running UUID mismatch')
            for pid in set(row['pids'])-{child.pid}:
                if (gpu,pid) not in self.warned and not (job == 'pilot_B' and child_of(pid,child.pid)):
                    self.warned.add((gpu,pid))
                    msg = dict(level='WARNING',code='foreign_compute_pid',job=job,gpu=gpu,pid=pid)
                    self.state['warnings'].append(msg)
                    log(**msg)
        dep = jobs.get('eval_S0',{}).get('state')
        if dep == 'FAILED' and 'pilot_A' in self.pending:
            self.pending.remove('pilot_A')
            jobs['pilot_A'] = dict(state='BLOCKED',retry=False,error='eval_S0 failed')
        ready = [j for j in self.pending if j != 'pilot_A' or dep == 'DONE']
        for gpu in sorted(self.gpus,key=lambda g:g not in self.held):
            if stop or not ready:
                break
            if gpu in self.running:
                continue
            if gpu not in self.held:
                row = self.snapshot(gpu)
                if not idle(row):
                    continue
                try:
                    self.held[gpu] = row['uuid'],self.acquire(row['uuid'])
                except BlockingIOError:
                    continue
            uuid,fd = self.held[gpu]
            row = self.snapshot(gpu)
            if row['uuid'] != uuid:
                raise ValueError('Admission UUID mismatch')
            if not idle(row):
                continue
            job = ready.pop(0)
            self.pending.remove(job)
            jobs[job] = dict(gpu=gpu,uuid=uuid,title=title(job),started=now(),retry=False)
            try:
                child = self.start(job,gpu,uuid,fd)
            except OSError as exc:
                jobs[job].update(state='FAILED',error=str(exc))
                continue
            self.running[gpu] = job,child
            jobs[job].update(state='RUNNING',pid=child.pid)
        for gpu in list(self.held):
            if gpu not in self.running:
                self.close(gpu)
                break
        self.state.update(at=now(),held=list(self.held))
        if not self.running and not self.held and (stop or not self.pending):
            failed = any(j['state']=='FAILED' for j in jobs.values())
            self.state['state'] = 'STOPPED' if stop else ('FAILED' if failed else 'DONE')
            return True
        self.state['state'] = 'RUNNING' if self.running else 'WAITING'
        return False


def simulate(jobs=pilot.JOBS):
    class Child:
        pid = 19
        code = None

        def poll(self):
            return self.code
    rows = [dict(uuid=f'GPU-{i}',used=0,pids=[]) for i in GPUS]
    closed,acquired = [],[]
    def acquire(k):
        acquired.append(k)
        return k
    q = Queue(GPUS,rows.__getitem__,lambda *_:Child(),lambda _:True,acquire,closed.append,jobs)
    q.tick()
    first = [j for j,_ in q.running.values()]
    assert first == list(jobs[:4])
    rows[2]['pids'] = [19,22]
    q.tick()
    q.tick()
    assert len(q.state['warnings']) == 1 and len(q.running) == 4
    rows[2]['pids'] = []
    q.running[1][1].code = 0
    q.tick()
    if jobs == qwen8.JOBS:
        assert q.running[1][0] == 'q8_aime2425' and not q.pending and not closed
    else:
        assert q.running[1][0] == 'pilot_B' and 'pilot_A' in q.pending
        q.running[0][1].code = 0
        q.tick()
        assert q.running[0][0] == 'pilot_A' and not closed
    while q.pending:
        for _,child in list(q.running.values())[:min(len(q.pending),4)]:
            child.code = 0
        q.tick()
    assert len(acquired) == 4 and not closed
    for _,child in q.running.values():
        child.code = 0
    for i in GPUS:
        q.tick()
        assert len(closed) == i+1
    assert q.state['state'] == 'DONE'
    return dict(state='DONE',first_wave=first,order=list(q.state['jobs']),leases=len(closed),
                staggered=True,warning_only=True,dependency=None if jobs == qwen8.JOBS else 'eval_S0 -> pilot_A',
                titles=list(map(title,jobs)))


def supervise(nv,cfg,profile):
    import fcntl
    run = profile.RUN
    publish = qwen8.refresh if profile is qwen8 else refresh
    set_title(qwen8.QUEUE_TITLE if profile is qwen8 else title('queue'))
    sha = cfg['GIT_COMMIT_SHA']
    groups = read(CACHE/'pilot_c_blocks.json')
    def valid(job):
        marker = run/job/'complete.json'
        return (marker.is_file() and read(marker) == dict(job=job,sha=sha)
                and (run/job/'scores.json').is_file())
    with (run/'supervisor.lock').open('ab') as supervisor:
        fcntl.flock(supervisor,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run/'status.json').exists():
            raise FileExistsError('Already started; retry=false')
        for sig in (signal.SIGTERM,signal.SIGINT):
            signal.signal(sig,lambda *_:(run/'STOP').touch())
        atomic(run/'release.json',cfg)
        q = Queue(GPUS,lambda g:observe(nv,g),lambda *a:spawn(*a,supervisor.fileno(),profile),valid,jobs=profile.JOBS)
        q.state.update(sha=sha)
        last = None
        try:
            while True:
                finished = q.tick((run/'STOP').exists())
                atomic(run/'status.json',q.state)
                changed = (tuple(j['state'] for j in q.state['jobs'].values()),
                           tuple(sorted((str(f),f.stat().st_mtime_ns) for f in run.glob('*/scores.json'))))
                if finished or changed != last:
                    publish(run,q.state,groups)
                    last = changed
                if finished:
                    break
                time.sleep(3)
        except Exception as exc:
            q.state.update(state='FAILED',error=repr(exc))
            atomic(run/'status.json',q.state)
            raise
        finally:
            for gpu in list(q.held):
                q.close(gpu)


def check_visible_uuid(expected):
    # vLLM 0.11 casts the visible device to int. Verify CUDA's actual numeric mapping before allocation.
    import uuid
    cuda = ctypes.CDLL('libcuda.so.1')
    buf = (ctypes.c_ubyte*16)()
    device = ctypes.c_int()
    if (cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device),0)
            or cuda.cuDeviceGetUuid(ctypes.byref(buf),device)
            or 'GPU-'+str(uuid.UUID(bytes=bytes(buf))) != expected):
        raise ValueError('CUDA/NVML UUID mismatch')
    # Create the actual single-process inference context before heavy imports. No dummy allocation.
    ctx = ctypes.c_void_p()
    if cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx),device):
        raise RuntimeError('CUDA primary context initialization failed')
    atexit.register(cuda.cuDevicePrimaryCtxRelease_v2,device)
    log(event='cuda_primary_context_ready',uuid=expected)


def admit_worker(nv,gpu,profile):
    import fcntl
    uuid = os.environ['PILOT_UUID']
    fd = int(os.environ['PILOT_LEASE'])
    if not os.path.samestat(os.fstat(fd),lockpath(uuid).stat()) or os.environ['CUDA_VISIBLE_DEVICES'] != str(gpu):
        raise ValueError('Wrong device or lease')
    fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
    while not (profile.RUN/'STOP').exists():
        row = observe(nv,gpu)
        if row['uuid'] != uuid:
            raise ValueError('Worker UUID drift')
        if idle(row):
            break
        time.sleep(3)
    else:
        raise InterruptedError('STOP')
    return uuid


def worker(nv,job,gpu,stage,sha,profile):
    set_title(title(job))
    uuid = admit_worker(nv,gpu,profile)
    if job == 'pilot_B' and not stage:
        os.environ['PILOT_B_GPU'] = os.environ.pop('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    else:
        check_visible_uuid(uuid)
    if profile is qwen8:
        return qwen8.execute(job,sha)
    from w2s.w2s_pilot.jobs import execute, b_stage
    if stage:
        b_stage(stage)
    else:
        execute(job,sha)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qwen3-8b',action='store_true')
    parser.add_argument('--gpus',type=int,nargs='+',default=GPUS)
    parser.add_argument('--gpu',type=int,choices=GPUS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--dry-run',action='store_true')
    group.add_argument('--worker',choices=pilot.JOBS+qwen8.JOBS)
    group.add_argument('--b-stage',choices=('D1','CR','D2'))
    args = parser.parse_args()
    check_sampler_env()
    profile = qwen8 if args.qwen3_8b else pilot
    job = 'pilot_B' if args.b_stage else args.worker
    if (tuple(args.gpus) != GPUS or bool(args.worker) != (args.gpu is not None)
            or (job and job not in profile.JOBS)
            or socket.gethostname() != 'cs-c58a3-afbe0-server' or RELEASE != ROOT/'releases'/profile.NAME
            or os.environ.get('TMPDIR') != str(profile.TMP/(job or 'supervisor'))
            or any(os.environ.get(k) != '1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','VLLM_USE_V1'))
            or os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING') != '0'):
        raise ValueError('Invalid pilot environment')
    cfg = read(RELEASE/'release.json')
    if cfg['name'] != profile.NAME or cfg['retry'] or cfg['allowed_gpus'] != list(GPUS):
        raise ValueError('Invalid release')
    for f,h in cfg['files'].items():
        if digest(RELEASE/f) != h:
            raise ValueError('Release hash mismatch: '+f)
    for f,h in cfg['cache'].items():
        if digest(CACHE/f) != h:
            raise ValueError('Cache hash mismatch: '+f)
    if args.dry_run:
        if profile is qwen8:
            return qwen8.dry_run(cfg,simulate(profile.JOBS))
        from w2s.w2s_pilot.preflight import dry_run
        return dry_run(cfg,simulate())
    import pynvml as nv
    nv.nvmlInit()
    try:
        if job:
            gpu = int(os.environ['CUDA_VISIBLE_DEVICES']) if args.b_stage else args.gpu
            worker(nv,job,gpu,args.b_stage,cfg['GIT_COMMIT_SHA'],profile)
        else:
            supervise(nv,cfg,profile)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
