"""Offline JBAN supervisor. Device imports are restricted to the live branch."""
import argparse
import os
from pathlib import Path
import signal
import socket
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RELEASE))
from scripts.w2s_delta_queue import GPUS, idle, lock, observe, set_title
from scripts.w2s_pilot_vllm_queue import admit_worker, check_sampler_env, check_visible_uuid, spawn
from w2s.w2s_delta.common import CACHE, ROOT, atomic, digest, log, now, read
from w2s.w2s_pilot import wave2 as wave
from w2s.w2s_pilot.wave2 import DEPS, JOBS, RUN, TITLES, TMP


class Queue:
    def __init__(self,snapshot,start,verify,complete,loaded,grant,acquire=lock,release=os.close,*,profile=wave):
        self.snapshot,self.start,self.verify = snapshot,start,verify
        self.complete,self.loaded,self.grant = complete,loaded,grant
        self.acquire,self.release = acquire,release
        self.profile = profile
        self.pending,self.held,self.running,self.warned = list(profile.JOBS),{},{},set()
        self.switch = None
        self.state = dict(state='WAITING',jobs={},pending=self.pending,retry=False,warnings=[],
                          gpus=list(GPUS),pid=os.getpid(),started=now())

    def ready(self,gpu):
        jobs = self.state['jobs']
        # A finished training job always retains priority on its original lease.
        for job,dep in self.profile.DEPS.items():
            parent = jobs.get(dep,{})
            if job in self.pending and parent.get('state')=='DONE' and parent['gpu']==gpu:
                return job
        return next((job for job in self.pending if job not in self.profile.DEPS),None)

    def tick(self,stop=False):
        jobs = self.state['jobs']
        waiting = {}
        for gpu,(job,child) in list(self.running.items()):
            rc = child.poll()
            if rc is not None:
                del self.running[gpu]
                ok = rc==0 and self.verify(job)
                jobs[job].update(state='DONE' if ok else ('STOPPED' if stop else 'FAILED'),rc=rc,ended=now())
                if not ok:
                    jobs[job]['error'] = f'exit={rc} or incomplete artifacts; see {job}.log'
                continue
            row = self.snapshot(gpu)
            if row['uuid']!=self.held[gpu][0]:
                raise ValueError('Running UUID mismatch')
            for pid in set(row['pids'])-{child.pid}:
                if (gpu,pid) not in self.warned:
                    self.warned.add((gpu,pid))
                    msg = dict(level='WARNING',code='foreign_compute_pid',job=job,gpu=gpu,pid=pid)
                    self.state['warnings'].append(msg)
                    log(**msg)
            if self.loaded(job):
                jobs[job]['loaded'] = True
                if self.switch is not None and self.switch[0]==gpu and self.switch[1]!=job:
                    self.switch = None
        for job,dep in self.profile.DEPS.items():
            if job in self.pending and jobs.get(dep,{}).get('state')=='FAILED':
                self.pending.remove(job)
                jobs[job] = dict(state='BLOCKED',retry=False,error=dep+' failed')
        released = False
        for gpu in sorted(GPUS,key=lambda g:g not in self.held):
            if gpu in self.running:
                continue
            job = None if stop else self.ready(gpu)
            if job is None:
                if gpu in self.held and not released:
                    self.release(self.held.pop(gpu)[1])
                    released = True
                    if self.switch is not None and self.switch[0]==gpu:
                        self.switch = None
                continue
            if gpu not in self.held:
                row = self.snapshot(gpu)
                if not idle(row):
                    waiting[gpu] = dict(reason='busy',**row)
                    continue
                try:
                    self.held[gpu] = row['uuid'],self.acquire(row['uuid'])
                except BlockingIOError:
                    waiting[gpu] = dict(reason='uuid_lock',**row)
                    continue
            uuid,fd = self.held[gpu]
            row = self.snapshot(gpu)
            if row['uuid']!=uuid:
                raise ValueError('Admission UUID mismatch')
            if not idle(row):
                waiting[gpu] = dict(reason='idle_recheck',**row)
                continue
            self.pending.remove(job)
            jobs[job] = dict(gpu=gpu,uuid=uuid,title=self.profile.TITLES[job],started=now(),retry=False)
            try:
                child = self.start(job,gpu,uuid,fd)
            except OSError as exc:
                jobs[job].update(state='FAILED',error=str(exc))
                continue
            self.running[gpu] = job,child
            jobs[job].update(state='RUNNING',pid=child.pid)
        if self.switch is None and not released:
            for gpu,(job,_) in self.running.items():
                if self.complete(job):
                    self.grant(job)
                    self.switch = (gpu,job)
                    break
        self.state.update(at=now(),held=list(self.held),handoff=self.switch,waiting=waiting)
        if not self.running and not self.held and (stop or not self.pending):
            failed = any(x['state']=='FAILED' for x in jobs.values())
            self.state['state'] = 'STOPPED' if stop else ('FAILED' if failed else 'DONE')
            return True
        self.state['state'] = 'RUNNING' if self.running else 'WAITING'
        return False


def simulate():
    class Child:
        pid = 19
        def __init__(self,job):
            self.job = job
        def poll(self):
            return 0 if self.job in released else None
    rows = [dict(uuid=f'GPU-{i}',used=0,pids=[]) for i in GPUS]
    acquired,closed,loaded,done,released = [],[],set(),set(),[]
    def acquire(uuid):
        acquired.append(uuid)
        return uuid
    def start(job,gpu,uuid,fd):
        assert uuid==fd==f'GPU-{gpu}'
        return Child(job)
    q = Queue(rows.__getitem__,start,done.__contains__,done.__contains__,loaded.__contains__,released.append,
              acquire,closed.append)
    q.tick()
    first = [j for j,_ in q.running.values()]
    assert first==list(JOBS[:4])
    rows[2]['pids'] = [19,22]
    q.tick()
    q.tick()
    assert len(q.state['warnings'])==1 and len(q.running)==4
    rows[2]['pids'] = []
    done.update(first[:2])
    q.tick()
    rows[0]['pids'] = [19]
    q.tick()
    assert 0 in q.held and 0 not in q.running and not closed
    rows[0]['pids'] = []
    q.tick()
    assert q.running[0][0]=='train_A' and len(released)==1
    loaded.add('train_A')
    q.tick()
    q.tick()
    assert q.running[1][0]=='train_N' and not closed
    for _ in range(50):
        loaded.update(job for job,_ in q.running.values())
        done.update(loaded)
        prior = len(closed)
        finished = q.tick()
        assert len(closed)-prior<=1
        if finished:
            break
    jobs = q.state['jobs']
    assert q.state['state']=='DONE' and len(jobs)==len(released)==10 and len(acquired)==len(closed)==4
    assert all(jobs[j]['gpu']==jobs[dep]['gpu'] for j,dep in DEPS.items())
    return dict(state='DONE',first_wave=first,order=list(jobs),leases=len(closed),jobs=len(jobs),
                same_gpu={j:jobs[j]['gpu'] for j in DEPS},dependencies=DEPS,staggered=True,warning_only=True,
                residual_pid_rechecked=True,titles=[wave.QUEUE_TITLE,*TITLES.values()])


def supervise(nv,cfg):
    import fcntl
    set_title(wave.QUEUE_TITLE)
    os.environ['WAVE_PARENT'] = str(os.getpid())
    groups = read(CACHE/'pilot_c_blocks.json')
    baseline = wave.reference()
    sha = cfg['GIT_COMMIT_SHA']
    def valid(job):
        try:
            marker = read(RUN/job/'complete.json')
            if marker['job']!=job or marker['sha']!=sha:
                return False
            if job.startswith('train_'):
                wave.merged(job[-1],sha)
                return (RUN/job/'latest.pt').is_file()
            return (RUN/job/'scores.json').is_file()
        except (OSError,KeyError,ValueError) as exc:
            log(job=job,error=repr(exc))
            return False
    with (RUN/'supervisor.lock').open('ab') as supervisor:
        fcntl.flock(supervisor,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN/'status.json').exists():
            raise FileExistsError('Already started; retry=false')
        for sig in (signal.SIGTERM,signal.SIGINT):
            signal.signal(sig,lambda *_:(RUN/'STOP').touch())
        atomic(RUN/'release.json',cfg)
        def start(job,gpu,uuid,fd):
            return spawn(job,gpu,uuid,fd,supervisor.fileno(),wave,entry=__file__,process_title=TITLES[job])
        q = Queue(lambda g:observe(nv,g),start,valid,lambda j:(RUN/j/'complete.json').is_file(),
                  lambda j:(RUN/j/'loaded.json').is_file(),lambda j:atomic(RUN/j/'exit.ok',now()))
        q.state.update(sha=sha)
        last = None
        try:
            while True:
                finished = q.tick((RUN/'STOP').exists())
                atomic(RUN/'status.json',q.state)
                changed = (tuple(j['state'] for j in q.state['jobs'].values()),
                           len(list(RUN.glob('eval_*/*.summary.json'))),len(list(RUN.glob('train_*/updates/*.json'))))
                if finished or changed!=last:
                    wave.refresh(RUN,q.state,groups,baseline)
                    last = changed
                if finished:
                    break
                time.sleep(.3 if q.switch else 1.)
        except Exception as exc:
            q.state.update(state='FAILED',error=repr(exc))
            atomic(RUN/'status.json',q.state)
            raise
        finally:
            for _,fd in q.held.values():
                os.close(fd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus',type=int,nargs='+',default=GPUS)
    parser.add_argument('--gpu',type=int,choices=GPUS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--dry-run',action='store_true')
    group.add_argument('--worker',choices=JOBS)
    args = parser.parse_args()
    check_sampler_env()
    job = args.worker
    if (tuple(args.gpus)!=GPUS or bool(job)!=(args.gpu is not None) or socket.gethostname()!='cs-c58a3-afbe0-server'
            or RELEASE!=ROOT/'releases'/wave.NAME or os.environ.get('TMPDIR')!=str(TMP/(job or 'supervisor'))
            or any(os.getenv(k)!='1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','VLLM_USE_V1'))
            or os.getenv('VLLM_ENABLE_V1_MULTIPROCESSING')!='0'):
        raise ValueError('Invalid Wave 2 environment')
    cfg = read(RELEASE/'release.json')
    if cfg['name']!=wave.NAME or cfg['retry'] or cfg['allowed_gpus']!=list(GPUS):
        raise ValueError('Invalid release')
    if not job:
        for base,key in ((RELEASE,'files'),(CACHE,'cache'),(wave.BRIDGE,'bridge')):
            for f,h in cfg[key].items():
                if digest(base/f)!=h:
                    raise ValueError('Release hash mismatch: '+f)
    if args.dry_run:
        from w2s.w2s_pilot.wave2_preflight import dry_run
        return dry_run(cfg,simulate())
    import pynvml as nv
    nv.nvmlInit()
    try:
        if job:
            set_title(TITLES[job])
            check_visible_uuid(admit_worker(nv,args.gpu,wave))
            wave.execute(job,cfg['GIT_COMMIT_SHA'])
        else:
            supervise(nv,cfg)
    finally:
        nv.nvmlShutdown()


if __name__=='__main__':
    main()
