"""Independent one-stage offline queue; no Main auto-transition and no retries."""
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
import threading
import time

from scripts.agentic_mve_queue import check_assets, execution_env, is_idle, PATH_ENV
from w2s.agentic_grpo_info.protocol import Config, COMPARISONS, CORE_ARMS, MECHANISM_ARMS, PROTOCOL_VERSION, digest, file_sha, stage_config
from w2s.agentic_grpo_info.runner import job_units, load_tasks, merge_stage, read
from w2s.gate_queue import ENV_KEYS, queue_lock, within
from w2s.gpu_queue import IdleGate, atomic_json, query_gpus

def check_plan(plan,*,local_test=False):
    if plan.get("protocol")!=PROTOCOL_VERSION or plan.get("schema_version")!=1 or bool(plan.get("local_test"))!=local_test:
        raise ValueError("Protocol/schema/mode mismatch")
    stage=plan["stage"]; stage_config(stage); Config(**plan.get("config",{}))
    if plan.get("auto_main") is not False: raise ValueError("Main may never auto-follow Pilot")
    if plan.get('comparisons')!=[list(pair) for pair in COMPARISONS] or len(COMPARISONS)!=14:
        raise ValueError('Frozen 14-comparison Holm family required')
    if plan.get('config',{}).get('c_max')!=19200 or plan.get('config',{}).get('protocol_version')!=PROTOCOL_VERSION:
        raise ValueError('Explicit V1.1 budget/version required')
    root=Path(plan["working_dir"]).resolve(); code=within(plan["code_dir"],root)
    run=within(plan["run_dir"],root/"runs"); state=within(plan["state_dir"],run)
    if not Path(plan["working_dir"]).is_absolute() or not root.is_dir() or run==root/"runs" or state==run: raise ValueError("Independent absolute paths required")
    if not code.is_dir(): raise ValueError("Release missing")
    if type(plan.get("iteration_no_idle_wait",False)) is not bool: raise ValueError("Boolean iteration flag")
    if type(plan.get("max_parallel_gpus",1)) is not int or not 1<=plan.get("max_parallel_gpus",1)<=4: raise ValueError("One to four GPUs")
    if not Path(plan["python"]).is_file(): raise ValueError("Python missing")
    for key,default in (("min_free_mib",65536),("confirm_delay_seconds",3),("estimated_tokens_per_second",32.4)):
        value=plan.get(key,default)
        if type(value) not in (float,int) or not math.isfinite(value) or value<0: raise ValueError("Invalid resource estimate")
    if plan.get("min_free_mib",65536)<65536 or not local_test and plan.get("confirm_delay_seconds",3)<3: raise ValueError("64 GiB / 3 second admission required")
    if set(plan.get("env",{}))-(ENV_KEYS|set(PATH_ENV)): raise ValueError("Unsupported environment override")
    for key,value in plan.get("env",{}).items():
        if not isinstance(value,str): raise ValueError("String environment required")
        if key in PATH_ENV: within(value,root)
    for key,relative in PATH_ENV.items(): within(plan.get("env",{}).get(key,root/relative),root)
    allowed=plan.get("allowed_gpu_uuids")
    if allowed is not None and (not isinstance(allowed,list) or not allowed or len(set(allowed))!=len(allowed) or any(not re.fullmatch(r"GPU-[A-Za-z0-9-]+",s) for s in allowed)): raise ValueError("GPU UUID allowlist")
    for path in plan.get("stop_paths",[]): within(path,root)
    tasks_file=within(plan["tasks_file"],root); tasks=load_tasks(tasks_file,stage)
    required={tasks_file,code/"scripts/agentic_grpo_info_queue.py",code/"scripts/agentic_mve_queue.py",
        code/"w2s/gate_queue.py",code/"w2s/gpu_queue.py",code/"w2s/gpu_admission.py",
        code/"monitor/remote_probe.py",code/"w2s/agentic/env_adapter.py"}
    required.update((code/"w2s/agentic_grpo_info").glob("*.py"))
    required.update((code/"w2s/agentic").glob("*.py"))
    required.update(Path(t["game_file"]).resolve() for t in tasks)
    if not local_test:
        if os.name!="posix" or root!=Path("/root/data2/w2s_mvp") or plan["server"].get("ssh_port")!=34591 or socket.gethostname()!=plan["server"].get("hostname"):
            raise ValueError("New server identity mismatch")
        if root/"releases" not in code.parents or Path(__file__).resolve()!=code/"scripts/agentic_grpo_info_queue.py": raise ValueError("Independent release required")
        within(plan["python"],root)
        for role,kind in (("actor_model","qwen3"),("controller_model","qwen3")):
            model_path=Path(plan[role])
            if not model_path.is_absolute() or not model_path.is_dir(): raise ValueError("Frozen local model required")
            config=read(model_path/"config.json")
            if config.get("model_type")!=kind: raise ValueError("Qwen3 model required")
            hidden=config.get("hidden_size")
            if role=="actor_model" and hidden!=4096 or role=="controller_model" and hidden!=5120: raise ValueError("Expected Qwen3-8B Actor / Qwen3-14B Controller")
            required.update(p.resolve() for p in model_path.rglob("*") if p.is_file())
            if not list(model_path.glob("*.safetensors")): raise ValueError("Weight assets missing")
        for key in ("prereq_forensics","cpu_acceptance"):
            path=within(plan[key],root); required.add(path); receipt=read(path)
            if receipt.get("gate_passed") is not True: raise ValueError("Remote prerequisite/CPU acceptance incomplete")
            if key=="prereq_forensics":
                if receipt.get("absorbing_contract_verified") is not True or receipt.get("anomaly_attribution_verified") is not True:
                    raise ValueError("Absorbing/PDDL semantics not independently closed")
                subset="pilot" if stage=="pilot_grpo_info" else "main"
                frozen=receipt["metadata_matching"][subset]
                if [t["task_id"] for t in tasks]!=[t["task_id"] for t in frozen]:
                    raise ValueError("Task list differs from frozen metadata-only matching")
        if stage=="main_grpo_info":
            review=within(plan["pilot_review"],root); required.add(review); r=read(review)
            if r.get("user_approved_main") is not True or r.get("pilot_gate_passed") is not True: raise ValueError("Separate explicit Main approval required")
    pinned=check_assets(plan)
    if not local_test and required-pinned: raise ValueError("Unpinned code/data/model/forensics assets")
    if "plan_file" in plan and read(plan["plan_file"])!=plan: raise ValueError("Frozen plan file differs")
    return root,tasks

def estimate(plan,workers):
    spec=stage_config(plan["stage"]); speed=plan.get("estimated_tokens_per_second",32.4)
    if speed<=0: raise ValueError("Positive throughput estimate required")
    # Pilot includes mechanism upper caps and separately billed references.
    decode=spec["b_cap"]*spec["repeats"]*(len(CORE_ARMS)+len(MECHANISM_ARMS) if spec["mechanisms"] else len(CORE_ARMS))
    reference=spec["tasks"]*2*8*4*50*40
    base=(decode+reference)/speed/workers
    seconds=[base+600,base*2+1800]
    now=dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    return dict(experiment=plan["stage"],gpu_workers=workers,core_repeat_B_cap=spec["b_cap"],
        estimated_runtime_seconds=seconds,expected_finish_beijing=[(now+dt.timedelta(seconds=s)).isoformat() for s in seconds],
        timezone="Asia/Shanghai",queue_wait="unknown; excluded",basis="historical sampling throughput; 1–2x plus loading allowance; full Pilot measurements must revise this",
        uncertainty="backward, prefill, controller and environment costs are not calibrated; range is provisional")

def run_queue(plan,*,local_test=False,query=None,sleep=None,clock=None,popen=None,merger=None,poll_seconds=15):
    root,tasks=check_plan(plan,local_test=local_test)
    if not 0<poll_seconds<=60: raise ValueError("Poll in (0,60]")
    query=query or query_gpus; sleep=sleep or time.sleep; clock=clock or time.monotonic
    popen=popen or subprocess.Popen; merger=merger or merge_stage
    run=Path(plan["run_dir"]); state_dir=Path(plan["state_dir"]); stage_dir=run/plan["stage"]
    locks=root/"deployment/locks"; locks.mkdir(parents=True,exist_ok=True)
    owner=queue_lock(locks/"queue.lock")
    if owner is None: raise RuntimeError("Queue owned; no dispatch")
    state={}; held=[]; workers=[]; handlers={}; stopping=[False]
    def stop(): return stopping[0] or any(Path(p).exists() for p in (run/"STOP",state_dir/"STOP",*plan.get("stop_paths",[])))
    def save(): atomic_json(state_dir/"status.json",state)
    try:
        if stage_dir.exists(): raise FileExistsError("Stage exists; no automatic retry")
        state_dir.mkdir(parents=True,exist_ok=False)
        state.update(status="waiting",stage=plan["stage"],jobs=[],plan_sha256=digest(plan)); save()
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM,signal.SIGINT):
                handlers[sig]=signal.getsignal(sig); signal.signal(sig,lambda *_:stopping.__setitem__(0,True))
        gate=IdleGate(600,poll_seconds)
        while True:
            if stop(): state["status"]="stopped"; save(); return 0
            gpus=query()
            if not isinstance(gpus,list) or len({g["uuid"] for g in gpus})!=len(gpus): raise ValueError("GPU inventory invalid")
            candidates=[g for g in gpus if re.fullmatch(r"GPU-[A-Za-z0-9-]+",g["uuid"]) and (local_test or "A800" in g.get("name",""))
                and is_idle(g,plan.get("min_free_mib",65536)) and (plan.get("allowed_gpu_uuids") is None or g["uuid"] in plan["allowed_gpu_uuids"])]
            eligible=gate.observe(candidates,clock())
            if plan.get("iteration_no_idle_wait",False): eligible=candidates
            for gpu in eligible:
                h=queue_lock(locks/(gpu["uuid"]+".lock"))
                if h is not None: held.append((gpu,h))
                if len(held)>=plan.get("max_parallel_gpus",1): break
            if held: break
            sleep(poll_seconds)
        sleep(plan.get("confirm_delay_seconds",3))
        latest={g["uuid"]:g for g in query()}
        for gpu,_ in held:
            other=latest.get(gpu["uuid"])
            if not other or not is_idle(other,plan.get("min_free_mib",65536)) or not local_test and "A800" not in other.get("name",""): raise ValueError("GPU admission changed after UUID lock")
        check_assets(plan)
        if stop(): state["status"]="stopped"; save(); return 0
        stage_dir.mkdir(parents=True,exist_ok=False)
        frozen=run/(plan["stage"]+"_plan.json")
        frozen.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding="utf-8")
        env_base=execution_env(plan,root); timing=estimate(plan,len(held))
        state.update(status="running",timing=timing); save(); print(json.dumps(timing),flush=True)
        for index,(gpu,handle) in enumerate(held):
            env=dict(env_base,CUDA_VISIBLE_DEVICES=gpu["uuid"],W2S_QUEUE_LOCK_PROTOCOL="inherited-v1",
                W2S_QUEUE_HELD_GPU_LOCK=gpu["uuid"],W2S_QUEUE_HELD_GPU_LOCK_PATH=str(locks/(gpu["uuid"]+".lock")),W2S_QUEUE_PARENT_PID=str(os.getpid()))
            spawn=dict(cwd=plan["code_dir"],env=env,stdin=subprocess.DEVNULL,start_new_session=True)
            if os.name=="posix":
                spawn["pass_fds"]=(owner.fileno(),handle.fileno())
                env.update(W2S_QUEUE_HELD_GPU_LOCK_FD=str(handle.fileno()),W2S_QUEUE_HELD_QUEUE_LOCK_FD=str(owner.fileno()))
            argv=[plan["python"],"-m","w2s.agentic_grpo_info.runner","--plan",str(frozen),"--shard-index",str(index),"--shard-count",str(len(held))]
            log=(stage_dir/("shard_"+str(index)+".log")).open("x",encoding="utf-8")
            try: child=popen(argv,stdout=log,stderr=subprocess.STDOUT,**spawn)
            except Exception: log.close(); raise
            workers.append((child,log)); state["jobs"].append(dict(shard=index,gpu_uuid=gpu["uuid"],pid=child.pid))
            atomic_json(stage_dir/("admission_"+str(index)+".json"),dict(t0=gpu,t1=latest[gpu["uuid"]],assets=plan["assets"],timing=timing))
        save()
        while any(child.poll() is None for child,_ in workers):
            if stop(): state["status"]="stopping_after_workers"; save()
            sleep(min(poll_seconds,5))
        if any(child.returncode!=0 for child,_ in workers): raise RuntimeError("Worker failed; no retry")
        check_assets(plan); merger(plan,len(held))
        state.update(status="awaiting_review" if plan["stage"]=="pilot_grpo_info" else "completed",gate_passed=True); save()
        return 0
    except Exception as exc:
        if state: state.update(status="failed",error=type(exc).__name__+": "+str(exc)); save()
        return 1
    finally:
        # Never signal or release a GPU while an admitted worker is still alive.
        while any(child.poll() is None for child,_ in workers): sleep(min(poll_seconds,5))
        for _,log in workers: log.close()
        for _,handle in held: handle.close()
        for sig,handler in handlers.items(): signal.signal(sig,handler)
        owner.close()

def main(argv=None):
    p=argparse.ArgumentParser(allow_abbrev=False); p.add_argument("--plan",required=True,type=Path)
    p.add_argument("--local-test",action="store_true"); args=p.parse_args(argv)
    return run_queue(read(args.plan),local_test=args.local_test)

if __name__=="__main__": raise SystemExit(main())
