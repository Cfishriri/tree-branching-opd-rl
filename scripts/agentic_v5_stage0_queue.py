#!/usr/bin/env python
"""One-shot V5 Stage 0 pair admission and watcher handoff on the new host."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))

from w2s.gpu_queue import lock_file
from w2s.agentic_v5_stage0.handoff import IDLE_POLICY, idle, inventory, owned, owned_standalone, watcher_state
from w2s.agentic_v5_stage0.roster import ROOT, digest, file_sha, load_roster, require, write_json
from w2s.agentic_v5_stage0.runner import MODEL_PATHS, POLICY, check_stops, now, partition_work, record_failure

PYTHON = ROOT / '.venv-agentic/bin/python-agentic-v4-opd'
ETA_WAITING = 'queue wait unknown; once dispatched 10-110 h provisional envelope pending probe calibration'


class Admission:
    def __init__(self, run, config):
        self.run, self.config = run, config
        self.stability = {}
        self.claimed_uuids = set()

    def observe(self):
        check_stops(self.run,self.config)
        live,state = watcher_state(self.config)
        rows = [row for row in inventory() if row['uuid'] in self.config['allowed_gpu_uuids']]
        require(len(rows)==len(self.config['allowed_gpu_uuids']), 'GPU inventory differs from watcher bound set')
        clock = time.monotonic()
        current, held, available = {}, {}, []
        for row in rows:
            uuid = row['uuid']
            if uuid in self.claimed_uuids:
                continue
            if uuid in self.config.get('standalone_holders',{}):
                holder = owned_standalone(row,self.config)
                if holder:
                    held[uuid] = holder
                    available.append(row)
            elif idle(row):
                count,first = self.stability.get(uuid,(0,clock))
                current[uuid] = count+1,first
                # A live watcher may be starting a holder. Prefer its reservation until
                # its one attempt for this UUID has finished, or the watcher is gone.
                attempt = state.get('attempts',{}).get(uuid,{})
                if (not live or attempt.get('status') in ('exited','failed')) and count+1>=3 and clock-first>=10:
                    available.append(row)
            elif live:
                holder = owned(row,state,self.config)
                if holder:
                    held[uuid] = holder
                    available.append(row)
        self.stability = current
        details = dict(gpu_inventory=rows,watcher_alive=live,watcher_status=state.get('status'),
                       watcher_holders=list(held.values()),claimed_uuids=sorted(self.claimed_uuids))
        available.sort(key=lambda row:(row['uuid'] not in held,row['index']))
        return available,held,details

    def claim(self, pair, rows, held, roster_sha, stack):
        check_stops(self.run,self.config)
        require(shutil.disk_usage(self.run).free >= 10*2**30, 'Stage 0 needs at least 10 GiB free')
        require((self.run/'roster.json').is_file() and all(path.is_dir() for path in MODEL_PATHS), 'roster/model path missing')
        uuids = [row['uuid'] for row in rows]
        require(len(uuids) == len(set(uuids)) == 2 and not self.claimed_uuids.intersection(uuids), 'pair already claimed')
        slot = lock_file(self.run/f'pair{pair}.lock')
        require(slot is not None, 'pair slot already locked')
        stack.enter_context(slot)
        spec = dict(pair=pair, uuids=uuids, holders={uuid:held[uuid] for uuid in uuids if uuid in held},
                    supervisor_pid=os.getpid(), roster_sha=roster_sha)
        with (self.run/f'pair{pair}_handoff.json').open('x',encoding='utf-8') as handle:
            json.dump(spec,handle)
        self.claimed_uuids.update(uuids)
        return uuids, slot


def spawn(run, pair, uuids, slot, queue_lock):
    environ = dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(uuids),W2S_QUEUE_LOCK_PROTOCOL='stage0-handoff-v1',
                   W2S_STAGE0_PAIR_LOCK_FD=str(slot.fileno()),
                   W2S_QUEUE_HELD_QUEUE_LOCK_FD=str(queue_lock.fileno()),
                   W2S_QUEUE_PARENT_PID=str(os.getpid()),PYTHONDONTWRITEBYTECODE='1')
    fds = [slot.fileno(), queue_lock.fileno()]
    with (run/f'pair{pair}.log').open('xb') as log:
        return subprocess.Popen([str(PYTHON),'-B','-u','-m','w2s.agentic_v5_stage0.runner','--run',str(run),
                                 '--pair',str(pair)],cwd=RELEASE,env=environ,pass_fds=fds,
                                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)


def monitor_workers(run, config, save, admission, roster, roster_sha, worker1, queue_lock):
    probe = run/'probe.json'
    assigned = False
    children = {1:worker1}
    with ExitStack() as secondary_locks:
        while True:
            for pair, worker in children.items():
                code = worker.poll()
                if code not in (None,0):
                    record_failure(run,'worker_exit',dict(pair=pair,returncode=code))
            if all(worker.returncode is not None for worker in children.values()):
                break
            if (not assigned and worker1.returncode is None and not (run/'first_failure.lock').exists()
                    and probe.is_file() and json.loads(probe.read_bytes()).get('status') == 'PASS'):
                try:
                    ready,held,details = admission.observe()
                    if len(ready)>=2 and now() < datetime.fromisoformat(config['deadline_beijing']):
                        uuids,slot = admission.claim(2,ready[:2],held,roster_sha,secondary_locks)
                        children[2] = spawn(run,2,uuids,slot,queue_lock)
                        details.update(pair2=uuids,worker2_pid=children[2].pid,
                                       claimed_uuids=sorted(admission.claimed_uuids))
                    work = partition_work(roster,len(children),roster_sha)
                    write_json(run/'assignment.json',work)
                    assigned = True
                    save('running_two_pairs' if 2 in children else 'running_pair1',replicas=work['replicas'],**details)
                except Exception as error:
                    record_failure(run,'stop_barrier' if str(error).startswith('stop_barrier') else 'supervisor_failure',
                                   dict(error=str(error),traceback=traceback.format_exc()))
            elif not assigned and not (run/'first_failure.lock').exists() and (run/'pair1_cuda_claim.json').exists():
                save('running_pair1')
            time.sleep(5)
        statuses = {str(pair):worker.wait() for pair,worker in children.items()}
    if any(statuses.values()) or not (run/'verdict.json').exists():
        record_failure(run,'worker_exit',dict(returncodes=statuses))
        save('failed',worker_returncodes=statuses)
        return 1
    save('complete',worker_returncodes=statuses)
    return 0


def supervise(run, config, queue_lock):
    import pynvml

    pynvml.nvmlInit()
    deadline = datetime.fromisoformat(config['deadline_beijing'])
    check_stops(run,config)
    if 'frozen_roster_sha' in config:
        binding = json.loads((RELEASE/'frozen_roster.json').read_bytes())
        roster = binding['roster']
        require(digest(roster) == binding['sha256'] == config['frozen_roster_sha'], 'frozen relaunch roster')
    else:
        roster = load_roster()
    roster_sha = digest(roster)
    write_json(run/'roster.json',dict(roster=roster,sha256=roster_sha))
    write_json(run/'launch_config.json',dict(**POLICY,host=socket.gethostname(),roster_sha=roster_sha,
               checksums=roster['checksums'],train_sha=roster['train_sha'],protocol_sha=file_sha(run/'protocol.md'),
               deadline_beijing=deadline.isoformat(),watcher_pid=config['watcher_pid'],max_pairs=2))
    state = dict(**POLICY,supervisor_pid=os.getpid(),run=str(run),release=str(RELEASE),
                 phase='starting',worker_pid=None,claimed_uuids=[],eta=ETA_WAITING)
    def save(phase, **info):
        state.update(info,phase=phase,checked_at_beijing=now().isoformat())
        write_json(run/'queue_state.json',state)

    admission = Admission(run,config)
    while now()<deadline:
        ready,held,details = admission.observe()
        save('waiting_for_pair',**details)
        primary = [row for row in ready if row['uuid'] not in config.get('standalone_holders',{})]
        if 'primary_uuids' in config:
            primary = [row for uuid in config['primary_uuids'] for row in ready if row['uuid'] == uuid]
        if len(primary)>=2 and (not config.get('standalone_holders') or len(held)==4):
            with ExitStack() as locks:
                uuids,slot = admission.claim(1,primary[:2],held,roster_sha,locks)
                started = now()
                worker = spawn(run,1,uuids,slot,queue_lock)
                save('pair1_booting',worker_pid=worker.pid,pair=uuids,claimed_uuids=uuids,
                     started_at_beijing=started.isoformat(),eta={
                         'earliest_beijing':(started+timedelta(hours=10)).isoformat(),
                         'latest_beijing':(started+timedelta(hours=110)).isoformat(),
                         'basis':'one-pair provisional envelope pending probe calibration'})
                return monitor_workers(run,config,save,admission,roster,roster_sha,worker,queue_lock)
        time.sleep(5)
    record_failure(run,'pair_queue_deadline',dict(deadline=deadline.isoformat()))
    save('deadline')
    return 1


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    run=args.run.resolve(strict=True)
    require(socket.gethostname()=='cs-c58a3-afbe0-server' and run.parent == ROOT/'runs'
            and RELEASE.parent == ROOT/'releases' and run.name.startswith('v5_stage0_32b4b_20261203_')
            and RELEASE.name==run.name, 'new-server exact release/run boundary')
    config=json.loads((RELEASE/'watcher_receipt.json').read_bytes())
    require(config['watcher_pid'] > 1 and len(set(config['historical_stop_paths_honored']))==8
            and config['retry'] is False and all(config['idle_policy'][k] == v for k,v in IDLE_POLICY.items()), 'watcher config')
    require(not (run/'queue_state.json').exists(), 'Stage 0 supervisor already attempted')
    queue_lock=lock_file(run/'supervisor.lock')
    require(queue_lock is not None, 'Stage 0 run already locked')
    with queue_lock:
        try:
            return supervise(run,config,queue_lock)
        except Exception as error:
            data=dict(error=str(error),traceback=traceback.format_exc())
            record_failure(run,'stop_barrier' if str(error).startswith('stop_barrier') else 'supervisor_failure',data)
            write_json(run/'queue_state.json',dict(**POLICY,phase='failed',supervisor_pid=os.getpid(),failure=data))
            return 1


if __name__=='__main__':
    raise SystemExit(main())
