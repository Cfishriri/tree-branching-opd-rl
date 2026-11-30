"""One static RL lane: pinned assets, actual idle admission and real exit receipts."""
import argparse
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time

from w2s.gate_queue import (atomic_json, digest, execution_env, is_idle, query_gpus,
                            queue_lock, timing, unique_option, within)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_output(job):
    output = Path(job['output'])
    status, manifest = read(output/'status.json'), read(output/'manifest.json')
    tokens = job['expected_tokens']
    if status.get('status') != 'completed' or status.get('rollout_tokens') != tokens:
        raise ValueError('RL did not complete the exact training token budget')
    ledger = status['ledger']
    if (ledger['rollout_tokens'] != tokens or manifest['ledger'] != ledger
            or manifest['generated_tokens'] != tokens or manifest['optimizer_updates'] != status['updates']):
        raise ValueError('RL final ledger or optimizer update count mismatch')
    with (output/'metrics.csv').open(encoding='utf-8',newline='') as stream:
        metrics = list(csv.DictReader(stream))
    if not metrics or int(metrics[-1]['rollout_tokens']) != tokens:
        raise ValueError('Missing final RL metrics')
    for row in metrics:
        if (not math.isfinite(float(row['accuracy']))
                or int(row['total_generated_tokens']) != int(row['rollout_tokens'])+int(row['eval_tokens'])):
            raise ValueError('Nonfinite metric or incorrect evaluation token accounting')
    final_test = read(output/'final_test.json') if (output/'final_test.json').exists() else {}
    if int(metrics[-1]['eval_tokens']) + final_test.get('generated_tokens',0) != ledger['eval_tokens']:
        raise ValueError('Final metrics evaluation ledger differs')
    records = [json.loads(line) for line in (output/'train.jsonl').read_text(encoding='utf-8').splitlines()]
    cumulative = [r['rollout_tokens'] for r in records]
    if not cumulative or cumulative[-1] != tokens or any(a>=b for a,b in zip([0]+cumulative,cumulative)):
        raise ValueError('RL group generation ledger is incomplete or nonmonotone')
    updates = [r for r in records if r['updated']]
    if len(updates) != status['updates']:
        raise ValueError('RL group optimizer update count mismatch')
    if any(not math.isfinite(float(r[key])) for r in updates for key in ('loss','grad_norm')):
        raise ValueError('Nonfinite RL optimizer statistics')
    validation = status['validation']
    if (validation.get('probability_audit_passed') is not True
            or validation.get('finite_gradients') is not True
            or validation.get('audit_tokens',0)<=0
            or not 0<=validation.get('max_logp_delta',math.inf)<=.1
            or not 0<=validation.get('max_abs_logp_p99',math.inf)<=.02
            or validation.get('initial_clip_fraction')!=0):
        raise ValueError('RL probability audit or finite-gradient evidence did not pass')
    return dict(rollout_tokens=tokens,eval_tokens=ledger['eval_tokens'],updates=len(updates),
        training_path_validated=validation.get('training_path_validated') is True,
        probability_audit_passed=True,finite_gradients=True)


def run(plan,lane,*,local_test=False,query=None,poll_seconds=2):
    root = Path(plan['working_dir']).resolve()
    code = within(plan['code_dir'],root/'releases')
    run_dir = within(plan['run_dir'],root/'runs')
    if not local_test and (root != Path('/root/blockdata/w2s_mvp')
            or socket.gethostname() != plan['hostname']
            or Path(__file__).resolve() != code/'scripts/rl_batch_supervisor.py'):
        raise ValueError('Pinned old-server identity or source path mismatch')
    jobs = [j for j in plan['jobs'] if j['lane']==lane]
    if not jobs or any(j['kind'] not in ('preflight','train') for j in jobs):
        raise ValueError('Lane needs explicit preflight/train jobs')
    if len({j['gpu_uuid'] for j in jobs}) != 1:
        raise ValueError('One lane must use one fixed GPU UUID')
    controls,outputs = [],[]
    for job in jobs:
        control,output = within(job['control'],run_dir),within(job['output'],run_dir)
        if control == output or control in output.parents or output in control.parents:
            raise ValueError('RL output and control overlap')
        if output.exists() or control.exists():
            raise FileExistsError('Refusing existing RL output or control')
        if not local_test and (job['argv'][:3] != [str(root/'.venv/bin/python'),'-m','w2s.hard_math_rl']
                or unique_option(job['argv'],'--output') != str(output)
                or ('--preflight' in job['argv']) != (job['kind']=='preflight')):
            raise ValueError('RL command module, output or preflight kind differs')
        controls.append(control);outputs.append(output)
    if len(set(controls+outputs)) != 2*len(jobs):
        raise ValueError('RL lane directories must be distinct')
    lane_dir = run_dir/f'lane{lane}'
    lane_dir.mkdir(parents=True,exist_ok=False)
    query = query or query_gpus
    state = dict(status='starting',pid=os.getpid(),lane=lane,jobs=[],gpu_uuid=jobs[0]['gpu_uuid'])
    started = time.monotonic()
    current = None
    def save(event):
        state.update(wall_seconds=time.monotonic()-started,
            beijing=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat())
        atomic_json(lane_dir/'state.json',state)
        if current is not None:
            atomic_json(Path(current['control'])/'state.json',current)
        with (lane_dir/'events.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(event=event,**state))+'\n')
    def stopped():
        return (run_dir/'STOP').exists() or (lane_dir/'STOP').exists()
    def check_assets():
        for asset in plan['assets']:
            if digest(asset['path']) != asset['sha256']:
                raise ValueError('Pinned RL asset hash mismatch: '+asset['path'])
    try:
        save('lane_started')
        for job in jobs:
            if stopped():
                state['status']='stopped';save('stopped');return 0
            current = dict(name=job['name'],kind=job['kind'],control=job['control'],
                output=job['output'],status='waiting_dependency',queue_wait_seconds=0)
            Path(job['control']).mkdir(parents=True,exist_ok=False)
            state['jobs'].append(current);state['status']='waiting_dependency'
            queued = time.monotonic()
            dependency = job.get('dependency')
            while True:
                if stopped():
                    current['status']=state['status']='stopped';save('stopped');return 0
                if dependency:
                    path = within(dependency['control'],root/'runs')/'state.json'
                    prior = read(path) if path.exists() else None
                    if prior and prior.get('status')=='completed':
                        v=prior.get('validation',{})
                        if (prior.get('returncode')==0 and v.get('updates',0)>0
                                and v.get('training_path_validated') is True
                                and v.get('probability_audit_passed') is True
                                and v.get('finite_gradients') is True):
                            break
                    if prior and prior.get('status') not in ('starting','running','waiting_idle','waiting_dependency'):
                        current['status']=state['status']='stopped_by_dependency'
                        save('stopped_by_dependency');return 2
                else:
                    break
                current['queue_wait_seconds']=time.monotonic()-queued
                save('waiting_dependency');time.sleep(poll_seconds)
            check_assets()
            while True:
                if stopped():
                    current['status']=state['status']='stopped';save('stopped');return 0
                gpu=next((g for g in query() if g['uuid']==job['gpu_uuid']),None)
                locks=root/'deployment/locks';locks.mkdir(parents=True,exist_ok=True)
                handle=queue_lock(locks/(job['gpu_uuid']+'.lock')) if gpu and is_idle(gpu) else None
                if handle is not None:
                    handle.close();break
                current['status']=state['status']='waiting_idle'
                current['queue_wait_seconds']=time.monotonic()-queued
                save('waiting_idle');time.sleep(poll_seconds)
            check_assets()
            if Path(job['output']).exists():
                raise FileExistsError('RL output appeared while waiting')
            env=execution_env(plan,root);env['CUDA_VISIBLE_DEVICES']=job['gpu_uuid']
            current.update(status='starting',timing=timing(job),queue_wait_seconds=time.monotonic()-queued)
            state['status']='starting';save('launch_checked')
            launched=time.monotonic()
            with (Path(job['control'])/'worker.log').open('x',encoding='utf-8') as log:
                child=subprocess.Popen(job['argv'],cwd=code,env=env,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT)
                current.update(status='running',child_pid=child.pid);state['status']='running';save('job_started')
                while child.poll() is None:
                    current['run_seconds']=time.monotonic()-launched
                    save('heartbeat');time.sleep(poll_seconds)
            current.update(returncode=child.returncode,run_seconds=time.monotonic()-launched)
            if child.returncode != 0:
                raise RuntimeError('RL child exited '+str(child.returncode)+'; no retry')
            current['validation']=validate_output(job)
            check_assets()
            if job['kind']=='preflight' and not (current['validation']['updates']>0
                    and current['validation']['training_path_validated']):
                current['status']=state['status']='inconclusive';save('preflight_inconclusive');return 2
            if job['kind']=='train':
                from w2s.hard_math_rl_plot import plot
                current['plots']=str(plot(Path(job['output'])))
            current['status']='completed';save('job_completed')
        state['status']='completed';save('lane_completed');return 0
    except Exception as error:
        state.update(status='failed',error=str(error))
        if current is not None:
            current.update(status='failed',error=str(error))
        save('failed');raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--lane',type=int,choices=(0,1),required=True)
    args=parser.parse_args()
    raise SystemExit(run(read(args.plan),args.lane))
