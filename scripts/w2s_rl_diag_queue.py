"""CPU-only preflight and single-writer step-100 diagnostic queue."""
import argparse
import os
from pathlib import Path
import signal
import socket
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RELEASE))
from scripts.w2s_delta_queue import GPUS, observe, set_title
from scripts.w2s_pilot_vllm_queue import admit_worker, check_sampler_env, check_visible_uuid, spawn
from scripts.w2s_wave2_queue import Queue as LeaseQueue
from w2s.w2s_delta.common import CACHE, ROOT, atomic, digest, now, read
from w2s.w2s_pilot import rd_eval as rd
from w2s.w2s_pilot.rd_eval import RUN
from w2s.w2s_pilot.rd_report import refresh


class Queue(LeaseQueue):
    def ready(self,gpu):
        jobs = self.state['jobs']
        return next((j for j in self.pending if j not in rd.DEPS or
                     jobs.get(rd.DEPS[j],{}).get('state')=='DONE'),None)


def simulate(pair17=True):
    profile = rd.profile(pair17)
    rows = [dict(uuid=f'GPU-{i}',used=0,pids=[]) for i in GPUS]
    acquired,closed,done,grants,loaded = [],[],set(),[],set()
    class Child:
        pid = 19
        def __init__(self,job):
            self.job = job
        def poll(self):
            return 0 if self.job in grants else None
    def acquire(uuid):
        acquired.append(uuid)
        return uuid
    def start(job,gpu,uuid,fd):
        assert uuid==fd==f'GPU-{gpu}'
        if job=='diag_rank':
            assert q.state['jobs']['diag_S0']['state']=='DONE'
        return Child(job)
    q = Queue(rows.__getitem__,start,done.__contains__,done.__contains__,loaded.__contains__,grants.append,
              acquire,closed.append,profile=profile)
    rows[0]['used'] = 2048*2**20+1
    rows[1]['pids'] = [23]
    q.tick()
    assert list(q.running)==[2,3]
    rows[0]['used'],rows[1]['pids'] = 0,[]
    q.tick()
    first = [j for j,_ in q.running.values()]
    assert first==list(profile.JOBS[:4])
    rows[2]['pids'] = [19,37]
    q.tick()
    q.tick()
    assert len(q.state['warnings'])==1 and len(q.running)==4
    done.add('diag_W0')
    q.tick()
    rows[2]['pids'] = [19]
    q.tick()
    assert 2 in q.held and 2 not in q.running and not closed
    rows[2]['pids'] = []
    q.tick()
    assert q.running[2][0]=='diag_CR100' and len(acquired)==4
    for _ in range(60):
        loaded.update(j for j,_ in q.running.values())
        done.update(loaded)
        prior = len(closed)
        finished = q.tick()
        assert len(closed)-prior<=1
        if finished:
            break
    assert q.state['state']=='DONE' and len(acquired)==len(closed)==4 and len(grants)==len(profile.JOBS)
    assert list(q.state['jobs'])==list(profile.JOBS)
    return dict(state='DONE',first_wave=first,order=list(q.state['jobs']),leases=len(closed),jobs=len(grants),
                staggered=True,warning_only=True,residual_pid_rechecked=True,dependency=rd.DEPS,
                titles=[rd.QUEUE_TITLE,*rd.TITLES.values()])


def valid(job,sha):
    path = RUN/job
    try:
        if read(path/'complete.json')!=dict(job=job,sha=sha):
            return False
        scores = read(path/'scores.json')
        if job=='diag_rank':
            return set(scores['windows'])=={'512','1024','2048'}
        pilot = read(CACHE/'pilot128.json')
        ids = {r['id'] for r in pilot}
        if len(scores['pilot'])!=128 or {r['id'] for r in scores['pilot']}!=ids:
            return False
        if job=='diag_S0':
            return all(len(scores[f'rep{i}'])==64 and {r['id'] for r in scores[f'rep{i}']}==
                       {r['id'] for r in pilot[:64]} for i in (1,2,3))
        if job[5:] in rd.TEACHERS:
            return len(scores['aime'])==len({(r['id'],r['rep']) for r in scores['aime']})==120
        return True
    except (OSError,KeyError,ValueError):
        return False


def supervise(nv,cfg,profile):
    import fcntl
    set_title(rd.QUEUE_TITLE)
    os.environ['WAVE_PARENT'] = str(os.getpid())
    sha = cfg['GIT_COMMIT_SHA']
    with (RUN/'supervisor.lock').open('ab') as supervisor:
        fcntl.flock(supervisor,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN/'status.json').exists():
            raise FileExistsError('Already started; retry=false')
        for sig in (signal.SIGTERM,signal.SIGINT):
            signal.signal(sig,lambda *_:(RUN/'STOP').touch())
        atomic(RUN/'release.json',cfg)
        def start(job,gpu,uuid,fd):
            return spawn(job,gpu,uuid,fd,supervisor.fileno(),profile,entry=__file__,process_title=rd.TITLES[job])
        q = Queue(lambda g:observe(nv,g),start,lambda j:valid(j,sha),lambda j:(RUN/j/'complete.json').is_file(),
                  lambda j:(RUN/j/'loaded.json').is_file(),lambda j:atomic(RUN/j/'exit.ok',now()),profile=profile)
        q.state.update(sha=sha,pair17=cfg['pair17'])
        last = None
        try:
            while True:
                finished = q.tick((RUN/'STOP').exists())
                atomic(RUN/'status.json',q.state)
                changed = (tuple(j['state'] for j in q.state['jobs'].values()),
                           tuple(sorted((str(f),f.stat().st_mtime_ns) for f in RUN.glob('*/scores.json'))))
                if finished or changed!=last:
                    refresh(RUN,q.state)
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
    group.add_argument('--worker',choices=rd.JOBS)
    args = parser.parse_args()
    check_sampler_env()
    job = args.worker
    if (tuple(args.gpus)!=GPUS or bool(job)!=(args.gpu is not None) or socket.gethostname()!='cs-c58a3-afbe0-server'
            or RELEASE!=ROOT/'releases'/rd.NAME or os.getenv('TMPDIR')!=str(rd.TMP/(job or 'supervisor'))
            or any(os.getenv(k)!='1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE','VLLM_USE_V1'))
            or os.getenv('VLLM_ENABLE_V1_MULTIPROCESSING')!='0'):
        raise ValueError('Invalid diagnostic environment')
    cfg = read(RELEASE/'release.json')
    profile = rd.profile(cfg['pair17'])
    if (cfg['name']!=rd.NAME or cfg['retry'] or cfg['allowed_gpus']!=list(GPUS)
            or (job and job not in profile.JOBS)):
        raise ValueError('Invalid release or disabled job')
    if not job:
        for base,k in ((RELEASE,'files'),(CACHE,'cache'),(rd.direct.RUN,'adapters'),(rd.R03,'aime')):
            for f,h in cfg[k].items():
                if digest(base/f)!=h:
                    raise ValueError('Release hash mismatch: '+f)
    if args.dry_run:
        from w2s.w2s_pilot.rd_preflight import dry_run
        return dry_run(cfg,simulate(cfg['pair17']))
    import pynvml as nv
    nv.nvmlInit()
    try:
        if job:
            set_title(rd.TITLES[job])
            check_visible_uuid(admit_worker(nv,args.gpu,profile))
            rd.execute(job,cfg)
        else:
            supervise(nv,cfg,profile)
    finally:
        nv.nvmlShutdown()


if __name__=='__main__':
    main()
