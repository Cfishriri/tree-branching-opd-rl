"""Four independent Direct-budget arms plus frozen references, one lease per worker."""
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
from scripts.w2s_wave2_queue import Queue
from w2s.w2s_delta.common import CACHE, ROOT, atomic, digest, now, read
from w2s.w2s_pilot import direct as d
from w2s.w2s_pilot.direct import RUN
from w2s.w2s_pilot.direct_report import refresh


def simulate():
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
        assert fd==uuid==f'GPU-{gpu}'
        return Child(job)
    q = Queue(rows.__getitem__,start,done.__contains__,done.__contains__,loaded.__contains__,grants.append,
              acquire,closed.append,profile=d)
    q.tick()
    first = [j for j,_ in q.running.values()]
    assert first==list(d.JOBS[:4])
    rows[1]['pids'] = [19,37]
    q.tick()
    q.tick()
    assert len(q.state['warnings'])==1 and len(q.running)==4
    rows[1]['pids'] = []
    done.update(d.WEAK)
    q.tick()
    rows[2]['pids'] = [19]
    q.tick()
    assert 2 in q.held and 2 not in q.running and not closed
    rows[2]['pids'] = []
    q.tick()
    assert q.running[2][0]=='CA' and len(grants)==1
    loaded.add('CA')
    q.tick()
    q.tick()
    assert q.running[3][0]=='B' and not closed
    for _ in range(32):
        loaded.update(j for j,_ in q.running.values())
        done.update(loaded)
        prior = len(closed)
        finished = q.tick()
        assert len(closed)-prior<=1
        if finished:
            break
    assert q.state['state']=='DONE' and len(acquired)==len(closed)==4 and len(grants)==len(d.JOBS)
    return dict(state='DONE',first_wave=first,order=list(q.state['jobs']),leases=len(closed),jobs=len(grants),
                staggered=True,warning_only=True,residual_pid_rechecked=True,titles=[d.QUEUE_TITLE,*d.TITLES.values()])


def valid(job,sha):
    path = RUN/job
    panels = [path] if job in d.WEAK else [path/f'eval_{k}' for k in d.MARKS]
    if job=='CA':
        panels.append(RUN/'ref_S0')
    if job in d.ARMS and not (path/'latest.pt').is_file():
        return False
    try:
        return (read(path/'complete.json')==dict(job=job,sha=sha) and
                all({k:s['n'] for k,s in read(p/'scores.json').items()}==d.PANELS for p in panels))
    except (OSError,KeyError,ValueError):
        return False


def supervise(nv,cfg):
    import fcntl
    set_title(d.QUEUE_TITLE)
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
            return spawn(job,gpu,uuid,fd,supervisor.fileno(),d,entry=__file__,process_title=d.TITLES[job])
        q = Queue(lambda g:observe(nv,g),start,lambda j:valid(j,sha),lambda j:(RUN/j/'complete.json').is_file(),
                  lambda j:(RUN/j/'loaded.json').is_file(),lambda j:atomic(RUN/j/'exit.ok',now()),profile=d)
        q.state.update(sha=sha)
        last = None
        try:
            while True:
                finished = q.tick((RUN/'STOP').exists())
                atomic(RUN/'status.json',q.state)
                changed = (tuple(j['state'] for j in q.state['jobs'].values()),len(list(RUN.glob('*/updates/*.json'))),
                           len(list(RUN.glob('*/probe_*.json'))),
                           tuple(sorted((str(f),f.stat().st_mtime_ns) for f in RUN.rglob('scores.json'))))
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
    group.add_argument('--worker',choices=d.JOBS)
    args = parser.parse_args()
    check_sampler_env()
    job = args.worker
    if (tuple(args.gpus)!=GPUS or bool(job)!=(args.gpu is not None) or socket.gethostname()!='cs-c58a3-afbe0-server'
            or RELEASE!=ROOT/'releases'/d.NAME or os.environ.get('TMPDIR')!=str(d.TMP/(job or 'supervisor'))
            or any(os.getenv(k)!='1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','VLLM_USE_V1'))
            or os.getenv('VLLM_ENABLE_V1_MULTIPROCESSING')!='0'):
        raise ValueError('Invalid Direct budget environment')
    cfg = read(RELEASE/'release.json')
    if cfg['name']!=d.NAME or cfg['retry'] or cfg['allowed_gpus']!=list(GPUS):
        raise ValueError('Invalid release')
    if not job:
        for base,key in ((RELEASE,'files'),(CACHE,'cache'),(d.BRIDGE,'bridge')):
            for f,h in cfg[key].items():
                if digest(base/f)!=h:
                    raise ValueError('Release hash mismatch: '+f)
    if args.dry_run:
        from w2s.w2s_pilot.direct_preflight import dry_run
        return dry_run(cfg,simulate())
    import pynvml as nv
    nv.nvmlInit()
    try:
        if job:
            set_title(d.TITLES[job])
            check_visible_uuid(admit_worker(nv,args.gpu,d))
            d.execute(job,cfg['GIT_COMMIT_SHA'])
        else:
            supervise(nv,cfg)
    finally:
        nv.nvmlShutdown()


if __name__=='__main__':
    main()
