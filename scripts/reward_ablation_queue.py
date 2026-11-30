"""One dependency-gated reward trial; preserve all prior queue STOP files."""
import argparse
import datetime as dt
import math
import os
from pathlib import Path
import json
import socket
import subprocess
import time
from scripts.rl_batch_supervisor import read, validate_output
from w2s.gate_queue import digest, execution_env, is_idle, query_gpus, queue_lock, timing, unique_option, within
from w2s.gpu_queue import atomic_json


def dependency_status(job):
    path = Path(job['control'])/'state.json'
    if not path.exists():
        raise ValueError('Expected dependency control is missing: '+str(path))
    state = read(path)
    if state.get('status') in ('starting','running','waiting_idle','waiting_dependency'):
        return None
    if state.get('status') != 'completed' or state.get('returncode') != 0:
        raise ValueError('Dependency did not finish successfully: '+str(path))
    validated = validate_output(job)
    final = read(Path(job['output'])/'final_test.json')
    if final.get('eval_n') != job['final_eval_n'] or not 0 <= final.get('accuracy',math.inf) <= 1:
        raise ValueError('Dependency final evaluation count/accuracy mismatch')
    rows = [json.loads(s) for s in (Path(job['output'])/'final_test.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(rows) != job['final_eval_n'] or len({r['example_id'] for r in rows}) != len(rows):
        raise ValueError('Dependency final evaluation records incomplete/duplicated')
    if sum(len(r['tokens']) for r in rows) != final.get('generated_tokens'):
        raise ValueError('Dependency final evaluation token ledger mismatch')
    correct = sum(r['verification']['reward'] for r in rows)
    if not math.isclose(correct/len(rows),final['accuracy'],abs_tol=1e-12):
        raise ValueError('Dependency final accuracy differs from raw outcomes')
    return dict(validated,final_eval_n=len(rows),final_accuracy=final['accuracy'],
                final_test_sha256=digest(Path(job['output'])/'final_test.json'))


def validate_result(output):
    status,summary = read(output/'status.json'),read(output/'summary.json')
    if status.get('status') != 'completed' or summary.get('no_controller_training') is not True:
        raise ValueError('Reward ablation did not complete')
    if status.get('blocks_completed') != summary.get('n_blocks') or not summary.get('n_blocks',0)>0:
        raise ValueError('Reward ablation blocks incomplete')
    tokens = summary['common_training_generated_tokens']
    if type(tokens) is not int or tokens <= 0:
        raise ValueError('Missing common generation budget')
    if set(summary['per_arm']) != {'proxy','proxy_mixed','proxy_grad','proxy_both','static_random'}:
        raise ValueError('Five reward ablation arms required')
    for arm in summary['per_arm'].values():
        if arm['charged_training_generated_tokens'] != tokens or not 0 <= arm['accuracy'] <= 1:
            raise ValueError('Invalid arm budget or accuracy')
        if not math.isfinite(arm['accuracy_delta']):
            raise ValueError('Nonfinite accuracy difference')
        if len(arm['records']) != summary['n_blocks']:
            raise ValueError('Arm missing paired update blocks')
        outcomes=[r for block in arm['records'] for r in block['outcomes']]
        if len(outcomes) != arm['evaluation_questions'] or len({r['id'] for r in outcomes}) != len(outcomes):
            raise ValueError('Independent evaluation coverage incomplete or duplicated')
        if not math.isclose(sum(r['correct'] for r in outcomes)/len(outcomes),arm['accuracy'],abs_tol=1e-12):
            raise ValueError('Arm accuracy differs from raw outcomes')
    coverage=[{r['id'] for b in arm['records'] for r in b['outcomes']} for arm in summary['per_arm'].values()]
    if any(ids != coverage[0] for ids in coverage):
        raise ValueError('Arms evaluated on different questions')
    costs = summary['costs']
    measured = costs['reference']['rollout_tokens']+costs['candidate_collection']['rollout_tokens']+costs['evaluation']['eval_tokens']
    if measured != costs['actual_total_generated_tokens']:
        raise ValueError('Total actual generation ledger mismatch')
    return dict(tokens=tokens,arms=5,summary_sha256=digest(output/'summary.json'))


def run(plan,*,local_test=False,query=None,poll_seconds=15):
    root=Path(plan['working_dir']).resolve()
    code=within(plan['code_dir'],root/'releases')
    run_dir=within(plan['run_dir'],root/'runs')
    control=within(plan['control'],run_dir)
    job=plan['job'];output=within(job['output'],run_dir)
    if control == output or control in output.parents or output in control.parents:
        raise ValueError('Output and control must be separate')
    if not local_test and (root != Path('/root/blockdata/w2s_mvp') or socket.gethostname() != plan['hostname']
            or Path(__file__).resolve() != code/'scripts/reward_ablation_queue.py'):
        raise ValueError('Pinned old-server identity/source mismatch')
    if control.exists() or output.exists():
        raise FileExistsError('Refusing existing control or trial output')
    if not local_test:
        if job['argv'][:3] != [str(root/'.venv/bin/python'),'-m','w2s.reward_ablation']:
            raise ValueError('Only the authorized reward ablation can be dispatched')
        if unique_option(job['argv'],'--output') != str(output) or len(plan['dependencies']) != 2:
            raise ValueError('Pinned output and two dependencies required')
    for dep in plan['dependencies']:
        within(dep['control'],root/'runs');within(dep['output'],root/'runs')
    locks=root/'deployment/locks';locks.mkdir(parents=True,exist_ok=True)
    owner=queue_lock(locks/'reward_ablation_queue.lock')
    if owner is None:
        raise RuntimeError('Another reward ablation queue owns the dispatch lock')
    query=query or query_gpus
    started=time.monotonic()
    state=dict(status='waiting_dependency',pid=os.getpid(),dependencies={},
               source_sha256=digest(__file__),plan_sha256=plan.get('plan_sha256'),authorized_direct_handoff=True)
    def save(event):
        state.update(wall_seconds=time.monotonic()-started,
            beijing=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat())
        atomic_json(control/'state.json',state)
        with (control/'events.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(event=event,**state))+chr(10))
    def stop():
        return (run_dir/'STOP').exists() or (control/'STOP').exists()
    def check_assets():
        for asset in plan['assets']:
            if digest(asset['path']) != asset['sha256']:
                raise ValueError('Pinned source/data/model changed: '+asset['path'])
    try:
        control.mkdir(parents=True,exist_ok=False);save('queue_started')
        while True:
            if stop():
                state['status']='stopped';save('stopped');return 0
            for dep in plan['dependencies']:
                if dep['name'] not in state['dependencies']:
                    receipt=dependency_status(dep)
                    if receipt:state['dependencies'][dep['name']]=receipt
            if len(state['dependencies']) == len(plan['dependencies']):break
            save('waiting_dependency');time.sleep(poll_seconds)
        check_assets()
        state['status']='waiting_idle';save('dependencies_validated')
        while True:
            if stop():
                state['status']='stopped';save('stopped');return 0
            selected=None
            for gpu in query():
                if gpu['uuid'] not in job['gpu_uuids'] or (not local_test and 'A800' not in gpu.get('name','')) or not is_idle(gpu):continue
                handle=queue_lock(locks/(gpu['uuid']+'.lock'))
                if handle is not None:
                    handle.close();selected=gpu['uuid'];break
            if selected is not None:break
            save('waiting_idle');time.sleep(poll_seconds)
        if output.exists():raise FileExistsError('Output appeared while waiting')
        if stop():
            state['status']='stopped';save('stopped');return 0
        state.update(status='starting',gpu_uuid=selected,timing=timing(job));save('launch_checked')
        env=execution_env(plan,root);env['CUDA_VISIBLE_DEVICES']=selected
        with (control/'worker.log').open('x',encoding='utf-8') as stream:
            child=subprocess.Popen(job['argv'],cwd=code,env=env,stdin=subprocess.DEVNULL,
                stdout=stream,stderr=subprocess.STDOUT)
            state.update(status='running',child_pid=child.pid);save('job_started')
            while child.poll() is None:
                state['stop_after_current']=stop();save('heartbeat');time.sleep(poll_seconds)
        state['returncode']=child.returncode
        if child.returncode != 0:raise RuntimeError('Worker failed; no automatic retry')
        state['validation']=validate_result(output)
        check_assets()
        state['status']='completed';save('completed');return 0
    except Exception as error:
        state.update(status='failed',error=str(error));save('failed');raise
    finally:owner.close()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args();plan=read(args.plan);plan['plan_sha256']=digest(args.plan)
    raise SystemExit(run(plan))
