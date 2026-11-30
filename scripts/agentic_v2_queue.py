"""Independent V2 release queue: stage barriers, UUID locks, no retries or signals."""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time

from scripts.agentic_mve_queue import check_assets, execution_env, is_idle, required_free_gib, PATH_ENV
from w2s.agentic.data_manifest import digest
from w2s.agentic.env_adapter import stable_digest
from w2s.agentic.v2_runner import (V2_STAGES, audit_episode_costs, load_v2_tasks,
    task_units, protocol_gate, summarize_v2, verify_frozen_success_probe)
from w2s.gate_queue import ENV_KEYS, queue_lock, within
from w2s.gpu_queue import IdleGate, atomic_json, query_gpus

BEIJING=dt.timezone(dt.timedelta(hours=8),'Asia/Shanghai')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_plan(plan,*,local_test=False):
    if plan.get('schema_version')!=2 or plan.get('protocol')!='v2' or bool(plan.get('local_test'))!=local_test:
        raise ValueError('V2 plan schema/protocol/local-test mismatch')
    root=Path(plan['working_dir']).resolve()
    if not root.is_dir() or not Path(plan['working_dir']).is_absolute():raise ValueError('Existing absolute project root required')
    code=within(plan['code_dir'],root)
    run=within(plan['run_dir'],root/'runs');state=within(plan['state_dir'],run)
    if run==root/'runs' or state==run:raise ValueError('Named run and independent state directory required')
    if not local_test:
        server=plan['server']
        if os.name!='posix' or root!=Path('/root/data2/w2s_mvp') or server.get('ssh_port')!=34591 or socket.gethostname()!=server.get('hostname'):
            raise ValueError('New-server identity/path mismatch')
        if root/'releases' not in code.parents or Path(__file__).resolve()!=code/'scripts/agentic_v2_queue.py':
            raise ValueError('V2 supervisor must run from an independent release')
    if not code.is_dir():raise ValueError('Missing release code directory')
    executable=Path(os.path.abspath(plan['python']))
    if not executable.is_file() or not local_test and root not in executable.parents:
        raise ValueError('Project Python environment required')
    if type(plan.get('max_parallel_gpus',1)) is not int or not 1<=plan.get('max_parallel_gpus',1)<=4:
        raise ValueError('One to four GPU workers allowed')
    for key,default in (('min_free_mib',65536),('estimated_peak_gib',0),('confirm_delay_seconds',0 if local_test else 3)):
        value=plan.get(key,default)
        if type(value) not in (int,float) or not math.isfinite(value) or value<0:
            raise ValueError('Invalid queue resource value: '+key)
    if not local_test and (plan.get('min_free_mib',65536)<65536 or plan.get('confirm_delay_seconds',3)<3):
        raise ValueError('Production requires >=64 GiB free and >=3s final confirmation')
    if set(plan.get('env',{}))-(ENV_KEYS|set(PATH_ENV)):
        raise ValueError('Unsupported runtime environment override')
    for key,relative in PATH_ENV.items():within(plan.get('env',{}).get(key,root/relative),root)
    for key,value in plan.get('env',{}).items():
        if not isinstance(value,str):raise ValueError('Environment values must be strings')
        if key in PATH_ENV and not Path(value).is_absolute():raise ValueError('Absolute runtime paths required')
    allowed=plan.get('allowed_gpu_uuids')
    if allowed is not None and (not isinstance(allowed,list) or not allowed or len(set(allowed))!=len(allowed)
        or any(not isinstance(u,str) or not re.fullmatch(r'GPU-[A-Za-z0-9-]+',u) for u in allowed)):
        raise ValueError('Invalid allowed GPU UUID list')
    manifest_path=within(plan['data_manifest'],root)
    manifest,subsets=load_v2_tasks(manifest_path)
    if not local_test and manifest['kind']!='alfworld_tw_v1':raise ValueError('Production requires frozen real tasks')
    required={manifest_path.resolve(),code/'scripts/agentic_v2_queue.py',code/'scripts/agentic_mve_queue.py',
              code/'w2s/gate_queue.py',code/'w2s/gpu_queue.py'}
    required.update((code/'w2s/agentic').glob('*.py'))
    if 'continuation' in plan:required.add(code/'scripts/agentic_v2_confirm_continuation.py')
    required.update((manifest_path.parent/entry['file']).resolve() for entry in manifest['partitions'].values())
    if not local_test:
        probe=within(plan['raw_done_probe'],root);required.add(probe)
        verify_frozen_success_probe(probe)
        for role in ('executor_model','controller_model'):
            model=Path(plan[role])
            if not model.is_absolute() or not model.is_dir():raise ValueError('Existing absolute model path required')
            required.update(p.resolve() for p in model.glob('*.safetensors'))
            required.update(p.resolve() for p in model.glob('*.json'))
            required.update(p.resolve() for p in model.glob('*.model'))
            required.update(p.resolve() for p in model.glob('*.txt'))
            if not list(model.glob('*.safetensors')):raise ValueError('Missing model weight assets')
    pinned=check_assets(plan)
    if not local_test and required-pinned:raise ValueError('Unpinned release/data/model/probe assets')
    if type(plan.get('auto_confirm',True)) is not bool:raise ValueError('auto_confirm must be boolean')
    if type(plan.get('iteration_no_idle_wait',False)) is not bool:raise ValueError('iteration_no_idle_wait must be boolean')
    for path in plan.get('stop_paths',[]):within(path,root)
    return root,manifest,subsets


def stage_estimate(stage,episodes,workers,measurement=None):
    now=dt.datetime.now(BEIJING)
    mean=(measurement or {}).get('mean_episode_seconds')
    overhead=(measurement or {}).get('mean_worker_overhead_seconds',300.)
    low,high=((.75*mean,1.5*mean) if mean else (240.,480.))
    seconds=[low*math.ceil(episodes/workers)+.75*overhead,high*math.ceil(episodes/workers)+1.5*overhead]
    return dict(stage=stage,episodes=episodes,gpu_workers=workers,timezone='Asia/Shanghai',
        started_at_beijing=now.isoformat(),estimated_runtime_seconds=seconds,
        expected_finish_beijing=[(now+dt.timedelta(seconds=s)).isoformat() for s in seconds],
        basis='measured preflight mean with 0.75–1.50 range and measured loading overhead' if mean else
              'unmeasured provisional capacity assumption 4–8 min/episode plus loading; will be revised',
        queue_wait_included=False,queue_wait='unknown',uncertainty='task mix and full E=160 failures can exceed the range')


def merge_stage(directory,stage,manifest,subsets,shards):
    directory=Path(directory);rows=[];statuses=[];config_hashes=set()
    for index in range(shards):
        output=directory/('shard_'+str(index))
        status=read(output/'status.json');meta=read(output/'manifest.json')
        if status.get('status')!='completed' or status.get('gate_passed') is not True or status.get('stage')!=stage:
            raise ValueError('V2 shard did not complete its hard gate')
        if meta['shard_index']!=index or meta['shard_count']!=shards or read(output/'noninterference_receipt.json').get('passed') is not True:
            raise ValueError('V2 shard identity/audit mismatch')
        if stable_digest(meta['config'])!=meta['config_sha256']:raise ValueError('Shard configuration hash mismatch')
        config_hashes.add(meta['config_sha256'])
        shard_rows=[json.loads(line) for line in (output/'episodes.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        expected=task_units(manifest,subsets,stage)[index::shards]
        protocol_gate(shard_rows,expected)
        audit_episode_costs(output,shard_rows)
        rows.extend(shard_rows);statuses.append(status)
    if len(config_hashes)!=1:raise ValueError('Workers ran different frozen configurations')
    expected=task_units(manifest,subsets,stage)
    protocol_gate(rows,expected)
    summary=summarize_v2(rows,confirm=stage=='confirm_v2')
    summary['synthetic_only']=manifest['kind']=='synthetic_smoke_v1'
    status=dict(status='completed',stage=stage,protocol='v2',gate_passed=True,
        determinism_verified=True,leakage_audit_passed=True,ledger_conserved=True,
        processed_episodes=len(rows),target_episodes=len(expected),config_sha256=next(iter(config_hashes)),
        shard_outputs=[str(directory/('shard_'+str(index))) for index in range(shards)],
        mean_episode_seconds=sum(r['wall_seconds'] for r in rows)/len(rows),
        mean_worker_overhead_seconds=sum(max(0.,s['wall_seconds']-sum(r['wall_seconds'] for r in rows if
            r['unit_id'] in {u['unit_id'] for u in task_units(manifest,subsets,stage)[i::shards]})) for i,s in enumerate(statuses))/shards,
        peak_cuda_gib=max(s['peak_cuda_gib'] for s in statuses),
        peak_reserved_cuda_gib=max(s['peak_reserved_cuda_gib'] for s in statuses))
    atomic_json(directory/'summary.json',summary)
    atomic_json(directory/'manifest.json',dict(config=read(directory/'shard_0/manifest.json')['config'],
        config_sha256=next(iter(config_hashes)),unit_ids=[u['unit_id'] for u in expected]))
    with (directory/'episodes.jsonl').open('x',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    atomic_json(directory/'status.json',status)
    return status


def run_queue(plan,*,local_test=False,idle_seconds=600,poll_seconds=15,query=None,clock=None,sleep=None,popen=None):
    if idle_seconds<0 or not 0<poll_seconds<=60 or not local_test and idle_seconds<600:
        raise ValueError('Production idle >=600s; poll in (0,60]')
    root,manifest,subsets=check_plan(plan,local_test=local_test)
    run,state_dir=Path(plan['run_dir']).resolve(),Path(plan['state_dir']).resolve()
    query,clock,sleep,popen=query or query_gpus,clock or time.monotonic,sleep or time.sleep,popen or subprocess.Popen
    locks=within(root/'deployment/locks',root);locks.mkdir(parents=True,exist_ok=True)
    owner=queue_lock(locks/'agentic_v2_queue.lock')
    if owner is None:raise RuntimeError('Another V2 supervisor owns the queue')
    previous_handlers={};workers=[];stopping=[False];state={}
    try:
        state_dir.mkdir(parents=True,exist_ok=False)
        state=dict(status='waiting',protocol='v2',active_stage=None,jobs=[],gpus=[],queue_wait='unknown')
        state['iteration_no_idle_wait']=plan.get('iteration_no_idle_wait',False)
        def save():atomic_json(state_dir/'status.json',state)
        def stop_requested():
            return stopping[0] or any(Path(p).exists() for p in [run/'STOP',state_dir/'STOP',*plan.get('stop_paths',[])])
        import threading
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT,signal.SIGTERM):
                previous_handlers[sig]=signal.getsignal(sig)
                signal.signal(sig,lambda *_:stopping.__setitem__(0,True))
        gate=IdleGate(idle_seconds,poll_seconds);measurement=None;save()
        env_base=execution_env(plan,root)
        for stage in V2_STAGES:
            if stage=='confirm_v2' and not plan.get('auto_confirm',True):
                state.update(status='awaiting_review',active_stage=None);save();return 0
            if stop_requested():state.update(status='stopped',active_stage=None);save();return 0
            stage_dir=within(run/stage,run)
            if stage_dir.exists():raise FileExistsError('Stage exists; no automatic retry')
            while True:
                if stop_requested():state.update(status='stopped');save();return 0
                observed=query()
                if not isinstance(observed,list) or len({g['uuid'] for g in observed})!=len(observed):
                    raise ValueError('GPU inventory is invalid')
                candidates=[g for g in observed if re.fullmatch(r'GPU-[A-Za-z0-9-]+',g['uuid']) and
                    (local_test or re.search(r'\bA800\b',g.get('name',''))) and is_idle(g,plan.get('min_free_mib',65536)) and
                    (plan.get('allowed_gpu_uuids') is None or g['uuid'] in plan['allowed_gpu_uuids'])]
                eligible=gate.observe(candidates,clock())
                if plan.get('iteration_no_idle_wait',False):eligible=candidates
                state.update(gpus=observed,status='waiting',active_stage=stage);save()
                held=[]
                try:
                    for gpu in eligible:
                        handle=queue_lock(locks/(gpu['uuid']+'.lock'))
                        if handle is not None:held.append((gpu,handle))
                        if len(held)>=plan.get('max_parallel_gpus',1):break
                    if not held:sleep(poll_seconds);continue
                    sleep(plan.get('confirm_delay_seconds',0 if local_test else 3))
                    confirmed={g['uuid']:g for g in query()}
                    required=required_free_gib(plan,{},measurement.get('peak_reserved_cuda_gib') if measurement else None)
                    for gpu,_ in held:
                        current=confirmed.get(gpu['uuid'])
                        if current is None or not is_idle(current,plan.get('min_free_mib',65536)) or min(current['free_mib'],gpu['free_mib'])/1024<required:
                            raise ValueError('GPU admission changed after UUID lock')
                    check_assets(plan)
                    if stop_requested():state.update(status='stopped');save();return 0
                    stage_dir.mkdir(parents=True,exist_ok=False)
                    estimate=stage_estimate(stage,len(task_units(manifest,subsets,stage)),len(held),measurement)
                    state.update(status='running',timing=estimate);save();print(json.dumps(estimate,ensure_ascii=True),flush=True)
                    workers=[]
                    for index,(gpu,handle) in enumerate(held):
                        output=stage_dir/('shard_'+str(index))
                        argv=[plan['python'],'-m','w2s.agentic.mve_runner','--stage',stage,'--data-manifest',plan['data_manifest'],
                              '--output',str(output),'--shard-index',str(index),'--shard-count',str(len(held))]
                        if local_test:argv+=['--smoke']
                        else:argv+=['--executor-model',plan['executor_model'],'--controller-model',plan['controller_model'],
                                    '--raw-done-probe',plan['raw_done_probe']]
                        if stage!='preflight_v2':argv+=['--previous-stage',str(run/('preflight_v2' if stage=='dev_v2' else 'dev_v2')/'status.json')]
                        env=dict(env_base,CUDA_VISIBLE_DEVICES=gpu['uuid'],W2S_QUEUE_HELD_GPU_LOCK=gpu['uuid'],
                            W2S_QUEUE_HELD_GPU_LOCK_PATH=str(locks/(gpu['uuid']+'.lock')),
                            W2S_QUEUE_LOCK_PROTOCOL='inherited-v1',W2S_QUEUE_PARENT_PID=str(os.getpid()))
                        spawn=dict(cwd=plan['code_dir'],env=env,stdin=subprocess.DEVNULL,start_new_session=True)
                        if os.name=='posix':
                            spawn['pass_fds']=(owner.fileno(),handle.fileno())
                            env.update(W2S_QUEUE_HELD_GPU_LOCK_FD=str(handle.fileno()),W2S_QUEUE_HELD_QUEUE_LOCK_FD=str(owner.fileno()))
                        log=(stage_dir/('shard_'+str(index)+'.log')).open('x',encoding='utf-8')
                        try:child=popen(argv,stdout=log,stderr=subprocess.STDOUT,**spawn)
                        except Exception:log.close();raise
                        workers.append((child,log))
                        state['jobs'].append(dict(stage=stage,shard=index,gpu_uuid=gpu['uuid'],pid=child.pid,output=str(output)))
                        atomic_json(stage_dir/('admission_'+str(index)+'.json'),dict(server_hostname=socket.gethostname(),
                            project_root=str(root),gpu_uuid=gpu['uuid'],lock_path=str(locks/(gpu['uuid']+'.lock')),
                            t0=gpu,t1=confirmed[gpu['uuid']],assets=plan['assets'],timing=estimate,
                            iteration_no_idle_wait=plan.get('iteration_no_idle_wait',False)))
                    save()
                    while any(child.poll() is None for child,_ in workers):
                        if stop_requested():state['status']='stopping_after_stage'
                        save();sleep(min(poll_seconds,5))
                    if any(child.returncode!=0 for child,_ in workers):raise RuntimeError('V2 worker failed; no automatic retry')
                    check_assets(plan)
                    completed=merge_stage(stage_dir,stage,manifest,subsets,len(held))
                    if stage=='preflight_v2':
                        measurement=completed
                        state['revised_estimates']={s:stage_estimate(s,len(task_units(manifest,subsets,s)),len(held),measurement) for s in V2_STAGES[1:]}
                    state.update(status='stage_completed',last_completed_stage=stage);save();gate.reset();break
                finally:
                    # A launch/validation failure never sends signals, including to sibling workers.
                    while any(child.poll() is None for child,_ in workers):sleep(min(poll_seconds,5))
                    for _,log in workers:log.close()
                    workers=[]
                    for _,handle in held:handle.close()
        state.update(status='completed',active_stage=None);save();return 0
    except Exception as error:
        if state:
            state.update(status='failed',error=type(error).__name__+': '+str(error))
            atomic_json(state_dir/'status.json',state)
        return 1
    finally:
        for sig,handler in previous_handlers.items():signal.signal(sig,handler)
        owner.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--local-test',action='store_true')
    parser.add_argument('--idle-seconds',type=float,default=600)
    parser.add_argument('--poll-seconds',type=float,default=15)
    args=parser.parse_args(argv)
    return run_queue(read(args.plan),local_test=args.local_test,idle_seconds=args.idle_seconds,poll_seconds=args.poll_seconds)


if __name__=='__main__':raise SystemExit(main())
