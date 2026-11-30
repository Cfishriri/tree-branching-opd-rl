"""Frozen V2 stage execution and clustered paired statistics (no implicit dispatch)."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import stat
import time

from .controllers import V2_MAIN_ARMS, V2_DIAGNOSTIC_ARMS
from .data_manifest import TASK_TYPES, digest, validate_v2_isolation
from .env_adapter import AlfworldAdapter, stable_digest
from .ledger import Cost, V2Ledger
from .models import AgenticModelBackend
from .tree_runner import V2TreeRunner
from .v2_validation import run_noninterference_audit

V2_STAGES=('preflight_v2','dev_v2','confirm_v2')


def validate_v2_admission(args):
    """Real workers must inherit both locks from the isolated V2 supervisor."""
    root=Path('/root/data2/w2s_mvp')
    if os.name!='posix' or root/'releases' not in Path(__file__).resolve().parents:
        raise RuntimeError('Real V2 execution requires an independent new-server release')
    for path in (args.output,args.data_manifest,args.raw_done_probe):
        if path is None or root not in Path(path).resolve().parents:
            raise ValueError('V2 inputs and outputs must remain under the new-server project root')
    env=os.environ;uuid=env.get('CUDA_VISIBLE_DEVICES','')
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]+',uuid) or env.get('W2S_QUEUE_HELD_GPU_LOCK')!=uuid or \
       env.get('W2S_QUEUE_LOCK_PROTOCOL')!='inherited-v1' or int(env.get('W2S_QUEUE_PARENT_PID','-1'))!=os.getppid():
        raise RuntimeError('Real V2 worker requires one UUID and inherited supervisor admission')
    gpu_path=root/'deployment/locks'/(uuid+'.lock')
    if Path(env['W2S_QUEUE_HELD_GPU_LOCK_PATH']).resolve()!=gpu_path:
        raise RuntimeError('V2 inherited GPU lock path mismatch')
    descriptors=[]
    for key,path in (('W2S_QUEUE_HELD_GPU_LOCK_FD',gpu_path),
                     ('W2S_QUEUE_HELD_QUEUE_LOCK_FD',root/'deployment/locks/agentic_v2_queue.lock')):
        descriptor=int(env[key]);actual,named=os.fstat(descriptor),path.stat()
        if not stat.S_ISREG(actual.st_mode) or (actual.st_dev,actual.st_ino)!=(named.st_dev,named.st_ino):
            raise RuntimeError('V2 inherited lock FD inode mismatch')
        descriptors.append(descriptor)
    if descriptors[0]==descriptors[1]:raise RuntimeError('V2 GPU and supervisor lock FDs must differ')
    return uuid


def load_v2_tasks(path):
    path=Path(path)
    manifest=json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('schema_version')!=2 or manifest.get('protocol')!='v2' or manifest.get('confirmation_size')!=90:
        raise ValueError('Requires frozen V2 90-task manifest')
    subsets={}
    expected={'preflight_v2_6':6,'dev_v2_24':24,'dev_v2_diag12':12,'confirm_v2_90':90}
    for name,count in expected.items():
        entry=manifest['partitions'][name]
        file=path.parent/entry['file']
        if digest(file)!=entry['sha256']:
            raise ValueError('V2 subset SHA-256 mismatch: '+name)
        rows=[json.loads(line) for line in file.read_text(encoding='utf-8').splitlines() if line.strip()]
        if len(rows)!=count or entry['count']!=count or len({r['task_id'] for r in rows})!=count:
            raise ValueError('V2 subset count/identity mismatch')
        for kind in TASK_TYPES:
            typed=[r for r in rows if r['task_type']==kind]
            if len(typed)!=count//6 or name=='confirm_v2_90' and len({r['scene_group'] for r in typed})!=15:
                raise ValueError('V2 stratification/distinct-scene mismatch')
        subsets[name]=rows
    if not {r['task_id'] for r in subsets['dev_v2_diag12']} <= {r['task_id'] for r in subsets['dev_v2_24']}:
        raise ValueError('Diagnostic tasks must be preselected within development tasks')
    validate_v2_isolation({key:subsets[key] for key in ('preflight_v2_6','dev_v2_24','confirm_v2_90')},
                          manifest['group_isolation_mode'])
    if len(manifest.get('confirmation_seeds',[]))!=2 or len(set(manifest['confirmation_seeds']))!=2:
        raise ValueError('Exactly two confirmation seeds must be frozen')
    return manifest,subsets


def task_units(manifest,subsets,stage):
    seeds=manifest['confirmation_seeds'] if stage=='confirm_v2' else [manifest['confirmation_seeds'][0]]
    definitions=([('preflight_v2_6',V2_MAIN_ARMS)] if stage=='preflight_v2' else
        [('dev_v2_24',V2_MAIN_ARMS),('dev_v2_diag12',V2_DIAGNOSTIC_ARMS)] if stage=='dev_v2' else
        [('confirm_v2_90',V2_MAIN_ARMS)] if stage=='confirm_v2' else None)
    if definitions is None:raise ValueError('Unknown V2 stage')
    units=[]
    for subset,arms in definitions:
        typed={kind:sorted((r for r in subsets[subset] if r['task_type']==kind),key=lambda r:r['task_id']) for kind in TASK_TYPES}
        for task_index in range(len(subsets[subset])//6):
            for seed_index,seed in enumerate(seeds):
                for arm_index in range(len(arms)):
                    for slot in range(len(TASK_TYPES)):
                        # Rotate classes so modulo GPU sharding does not pin a class to one card.
                        type_index=(slot+arm_index+task_index+seed_index)%len(TASK_TYPES)
                        kind=TASK_TYPES[type_index]
                        arm=arms[(arm_index+type_index+task_index+seed_index)%len(arms)]
                        task=typed[kind][task_index]
                        units.append(dict(task=task,arm=arm,seed=seed,
                            unit_id=stable_digest([stage,task['task_id'],arm,seed])))
    return units


def protocol_gate(rows,expected_ids):
    if expected_ids and isinstance(expected_ids[0],dict):
        expected={unit['unit_id']:unit for unit in expected_ids}
        for row in rows:
            unit=expected.get(row['unit_id'])
            if unit is None or any(row[key]!=unit[key] for key in ('arm','seed')) or any(
                row[key]!=unit['task'][key] for key in ('task_id','task_type','scene_group')):
                raise ValueError('Episode metadata does not match its frozen task unit')
        expected_ids=list(expected)
    ids=[r['unit_id'] for r in rows]
    if len(ids)!=len(set(ids)) or set(ids)!=set(expected_ids):
        raise ValueError('Missing, duplicate or unexpected V2 episode units')
    for row in rows:
        cost=row['cost']
        if row['episode_stop_reason'] not in ('public_success','exploration_exhausted'):
            raise ValueError('Engineering error cannot count as a completed episode')
        if cost['E']!=cost['live_steps']+cost['spec_steps'] or cost['P']!=cost['replay_steps']:
            raise ValueError('V2 E/P conservation failed')
        if row['episode_stop_reason']!='public_success' and cost['E']!=160:
            raise ValueError('Failed V2 episode did not exhaust E=160')
        if not 0<cost['E']<=160 or cost['reset_calls']>=cost['R_guard']:
            raise ValueError('Exploration/reset guard failed')
        if not all(row.get(flag) is True for flag in ('ledger_conserved','leakage_audit_passed','determinism_verified')):
            raise ValueError('V2 audit flag failed')
    return True


def audit_episode_costs(output,rows):
    """Recompute all token/step/time costs from the actual append-only charge log."""
    summed={}
    with (Path(output)/'events.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            event=json.loads(line)
            if event['category']=='charge':
                key=event['task_id'],event['arm'],event['seed']
                summed[key]=summed.get(key,Cost())+Cost(**event['cost'])
    if set(summed)!={(row['task_id'],row['arm'],row['seed']) for row in rows}:
        raise ValueError('Charge log episode identities differ from stage records')
    for row in rows:
        for key,value in asdict(summed[row['task_id'],row['arm'],row['seed']]).items():
            if value!=row['cost'][key]:raise ValueError('Charge-log cost mismatch: '+key)
    return True


def verify_frozen_success_probe(path,*,verify_live=True):
    probe=json.loads(Path(path).read_text(encoding='utf-8'))
    samples=probe.get('samples',[])
    if probe.get('public_success_contract_verified') is not True or probe.get('cuda_visible_devices')!='' or \
       {s['task_type'] for s in samples}!=set(TASK_TYPES) or len(samples)!=6 or not all(
           s.get('success_at_L50') is True and s.get('raw_done_equivalence') is True and len(s.get('steps',[]))==50
           and all(step['raw_done']==(step['won'] and not step['lost']) for step in s['steps']) for s in samples):
        raise ValueError('Frozen CPU probe lacks six valid exact-L success trajectories')
    for name,source in probe['frozen_sources'].items():
        if hashlib.sha256(source.encode()).hexdigest()!=probe['source_sha256'][name]:
            raise ValueError('Frozen native source evidence hash mismatch')
    if 'self.state["lost"] = False' not in probe['frozen_sources']['PddlEnv']:
        raise ValueError('Frozen package failure-terminal contract is not verified')
    if verify_live:
        import inspect
        from textworld.envs.pddl.pddl import PddlEnv
        from alfworld.agents.environment.alfred_tw_env import AlfredInfos
        for name,obj in [('PddlEnv',PddlEnv),('PddlEnv.step',PddlEnv.step),('AlfredInfos',AlfredInfos)]:
            if hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()!=probe['source_sha256'][name]:
                raise ValueError('Runtime native package differs from CPU-verified source')
    return True


def frozen_configuration(args,manifest):
    return dict(protocol='v2',E=160,L=50,k=2,h=12,architecture='X',
        confirmation_size=90,confirmation_seeds=manifest['confirmation_seeds'],
        data_manifest_sha256=digest(args.data_manifest),
        code_sha256={p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
        executor_model=args.executor_model,controller_model=args.controller_model,
        raw_done_probe_sha256=digest(args.raw_done_probe) if args.raw_done_probe else None)


def validate_previous_stage(path,expected,config,manifest,subsets):
    path=Path(path);status=json.loads(path.read_text(encoding='utf-8'))
    if status.get('status')!='completed' or status.get('stage')!=expected or status.get('gate_passed') is not True:
        raise ValueError('Previous V2 stage gate did not pass')
    meta=json.loads((path.parent/'manifest.json').read_text(encoding='utf-8'))
    if meta.get('config')!=config or status.get('config_sha256')!=stable_digest(config):
        raise ValueError('Previous V2 stage ran a different frozen configuration')
    rows=[json.loads(line) for line in (path.parent/'episodes.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    protocol_gate(rows,task_units(manifest,subsets,expected))
    if status.get('shard_outputs'):
        merged=[]
        for shard in status['shard_outputs']:
            output=Path(shard).resolve()
            if path.parent.resolve() not in output.parents:raise ValueError('Previous stage shard escapes its stage directory')
            shard_rows=[json.loads(line) for line in (output/'episodes.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
            audit_episode_costs(output,shard_rows)
            merged.extend(shard_rows)
        if sorted(merged,key=lambda r:r['unit_id'])!=sorted(rows,key=lambda r:r['unit_id']):
            raise ValueError('Merged previous-stage records differ from their audited shards')
    else:audit_episode_costs(path.parent,rows)
    return status


def summarize_v2(rows,*,samples=2000,seed=20261129,confirm=False):
    from .mve_runner import exact_mcnemar
    arms={arm:dict(n=len(subset),Y_commit=sum(r['Y_commit'] for r in subset)/len(subset),
        Y_any=sum(r['Y_any'] for r in subset)/len(subset),
        public_success_rate=sum(r['episode_stop_reason']=='public_success' for r in subset)/len(subset),
        selector_regret=sum(r['Y_any']-r['Y_commit'] for r in subset)/len(subset),
        mean_E=sum(r['cost']['E'] for r in subset)/len(subset),
        K_eff=[k for r in subset for k in r['cost']['K_eff']],
        first_success_E=[r['public_success_E'] for r in subset if r['public_success_E'] is not None],
        costs={key:sum(r['cost'][key] for r in subset) for key in
            ('live_steps','spec_steps','replay_steps','reset_calls','executor_seconds','controller_seconds','wall_seconds')},
        task_types={kind:dict(n=len(typed),Y_commit=sum(r['Y_commit'] for r in typed)/len(typed))
            for kind in TASK_TYPES if (typed:=[r for r in subset if r['task_type']==kind])})
        for arm in dict.fromkeys(r['arm'] for r in rows) if (subset:=[r for r in rows if r['arm']==arm])}
    result=dict(arms=arms,comparisons={},inference='development descriptive only')
    if not confirm:return result
    if samples<100:raise ValueError('Cluster bootstrap requires at least 100 draws')
    keyed={(r['task_id'],r['seed'],r['arm']):r for r in rows}
    if len(keyed)!=len(rows):raise ValueError('Duplicate paired episode')
    task_ids=sorted({r['task_id'] for r in rows});seeds=sorted({r['seed'] for r in rows})
    if len(seeds)!=2 or any((task,s,arm) not in keyed for task in task_ids for s in seeds for arm in V2_MAIN_ARMS):
        raise ValueError('Incomplete task/seed/arm paired confirmation')
    for baseline in ('N_X','T_rule','H4','D_no_fork'):
        clusters={}
        for task in task_ids:
            difference=sum(keyed[task,s,'D3_1B']['Y_commit']-keyed[task,s,baseline]['Y_commit'] for s in seeds)/len(seeds)
            group=keyed[task,seeds[0],'D3_1B']['scene_group']
            clusters.setdefault(group,[]).append(difference)
        values=list(clusters.values());rng=random.Random(seed)
        bootstrap=[]
        for _ in range(samples):
            draws=[values[rng.randrange(len(values))] for _ in values]
            bootstrap.append(sum(sum(group) for group in draws)/sum(map(len,draws)))
        bootstrap.sort();alpha=.05/3 if baseline!='D_no_fork' else .05
        def q(probability):
            position=(len(bootstrap)-1)*probability;low=int(position)
            return bootstrap[low]+(bootstrap[min(low+1,len(bootstrap)-1)]-bootstrap[low])*(position-low)
        per_seed={}
        for s in seeds:
            dynamic_only=sum(keyed[t,s,'D3_1B']['Y_commit']==1 and keyed[t,s,baseline]['Y_commit']==0 for t in task_ids)
            baseline_only=sum(keyed[t,s,'D3_1B']['Y_commit']==0 and keyed[t,s,baseline]['Y_commit']==1 for t in task_ids)
            per_seed[str(s)]=dict(dynamic_only=dynamic_only,baseline_only=baseline_only,p_value=exact_mcnemar(dynamic_only,baseline_only))
        result['comparisons'][baseline]=dict(difference=sum(sum(v) for v in values)/len(task_ids),
            interval=[q(alpha/2),q(1-alpha/2)],alpha=alpha,tasks=len(task_ids),scene_clusters=len(values),
            seeds_averaged_within_task=2,per_seed_exact_mcnemar=per_seed,
            mcnemar_note='single-seed descriptive check; task dependence within scenes is handled by the primary cluster bootstrap',
            task_type_differences={kind:sum(keyed[t,s,'D3_1B']['Y_commit']-keyed[t,s,baseline]['Y_commit']
                for t in task_ids if keyed[t,seeds[0],'D3_1B']['task_type']==kind for s in seeds)/
                (len(seeds)*sum(keyed[t,seeds[0],'D3_1B']['task_type']==kind for t in task_ids))
                for kind in TASK_TYPES if any(keyed[t,seeds[0],'D3_1B']['task_type']==kind for t in task_ids)})
    result['inference']='paired task means; scene_group cluster bootstrap; Bonferroni simultaneous 95% family for three primary comparisons; mechanism 95%'
    return result


def run_v2(args):
    from .mve_runner import atomic_json
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    status=dict(status='loading',stage=args.stage,protocol='v2',gate_passed=False,processed_episodes=0,
        target_episodes=0,determinism_verified=False,leakage_audit_passed=False,ledger_conserved=False,
        mean_episode_seconds=0.,peak_cuda_gib=0.,peak_reserved_cuda_gib=0.,error=None)
    atomic_json(args.output/'status.json',status)
    rows=[]
    try:
        if args.arms or args.budget_mode!='all_in' or args.max_steps_per_episode is not None or args.max_total_env_steps is not None or args.max_resets is not None:
            raise ValueError('V2 protocol does not allow arm/budget overrides')
        manifest,subsets=load_v2_tasks(args.data_manifest)
        if args.smoke != (manifest['kind']=='synthetic_smoke_v1'):
            raise ValueError('V2 real/synthetic mode mismatch')
        all_units=task_units(manifest,subsets,args.stage)
        if not 0<=args.shard_index<args.shard_count:
            raise ValueError('Invalid V2 shard index/count')
        units=all_units[args.shard_index::args.shard_count]
        if not units:raise ValueError('Empty shard')
        verified=args.smoke
        if not args.smoke:
            validate_v2_admission(args)
            if not args.raw_done_probe:raise ValueError('Real V2 requires a verified frozen CPU probe')
            verified=verify_frozen_success_probe(args.raw_done_probe)
            for unit in units:
                task=unit['task']
                if digest(task['game_file'])!=task['game_sha256']:raise ValueError('Game asset SHA-256 mismatch')
        config=frozen_configuration(args,manifest)
        if args.stage!='preflight_v2':
            if not args.previous_stage:raise ValueError('V2 development/confirmation requires previous stage receipt')
            expected='preflight_v2' if args.stage=='dev_v2' else 'dev_v2'
            validate_previous_stage(args.previous_stage,expected,config,manifest,subsets)
        audit=run_noninterference_audit()
        atomic_json(args.output/'noninterference_receipt.json',audit)
        backend=AgenticModelBackend(args.executor_model,args.controller_model,smoke=args.smoke,seed=manifest['confirmation_seeds'][0])
        if args.stage=='preflight_v2':
            calibration_started=time.perf_counter()
            backend.calibrate_cost_rates(args.output/'cost_rates.json')
            calibration_seconds=time.perf_counter()-calibration_started
        else:calibration_seconds=0.
        atomic_json(args.output/'manifest.json',dict(config=config,config_sha256=stable_digest(config),
            stage=args.stage,shard_index=args.shard_index,shard_count=args.shard_count,
            unit_ids=[u['unit_id'] for u in units],synthetic_only=args.smoke))
        status.update(status='running',target_episodes=len(units),leakage_audit_passed=True)
        atomic_json(args.output/'status.json',status)
        with (args.output/'episodes.jsonl').open('x',encoding='utf-8') as stream:
            for unit in units:
                task=unit['task'];episode_started=time.perf_counter()
                ledger=V2Ledger(160,log_path=args.output/'events.jsonl',task_id=task['task_id'],arm=unit['arm'],seed=unit['seed'])
                adapter=AlfworldAdapter(task['game_file'],task['seed'],protocol='v2',max_active_envs=4)
                result=V2TreeRunner(adapter,backend,unit['arm'],ledger,dict(task_id=task['task_id'],seed=unit['seed'],public_success_verified=verified)).run()
                row=dict(unit_id=unit['unit_id'],task_id=task['task_id'],task_type=task['task_type'],scene_group=task['scene_group'],
                    seed=unit['seed'],arm=unit['arm'],Y_commit=result.y_commit,Y_any=result.y_any,cost=result.cost,
                    committed_branch=result.chosen.branch_id,branches=[asdict(b) for b in result.branches],
                    episode_stop_reason=result.episode_stop_reason,local_end_reasons=result.local_end_reasons,
                    committed_stop_reason=result.committed_stop_reason,public_success_E=result.public_success_E,
                    ledger_conserved=result.ledger_conserved,leakage_audit_passed=result.leakage_audit_passed,
                    determinism_verified=result.determinism_verified,wall_seconds=time.perf_counter()-episode_started)
                rows.append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                memory=backend.memory_metrics()
                status.update(processed_episodes=len(rows),mean_episode_seconds=sum(r['wall_seconds'] for r in rows)/len(rows),**memory)
                atomic_json(args.output/'status.json',status)
        protocol_gate(rows,units)
        audit_episode_costs(args.output,rows)
        summary=summarize_v2(rows,confirm=args.stage=='confirm_v2' and args.shard_count==1)
        summary.update(calibration_seconds=calibration_seconds,synthetic_only=args.smoke,
                       paired_inference_pending_shard_merge=args.stage=='confirm_v2' and args.shard_count>1)
        atomic_json(args.output/'summary.json',summary)
        status.update(status='completed',gate_passed=True,determinism_verified=True,ledger_conserved=True,
                      wall_seconds=time.perf_counter()-started,config_sha256=stable_digest(config))
        atomic_json(args.output/'status.json',status)
        return 0
    except Exception as error:
        status.update(status='failed',error=type(error).__name__+': '+str(error),wall_seconds=time.perf_counter()-started)
        atomic_json(args.output/'status.json',status)
        return 1
