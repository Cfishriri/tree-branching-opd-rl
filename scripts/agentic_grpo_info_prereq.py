"""One-shot CPU-only forensics; read smoke/dev and three already exposed games only."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor.gpu_monitor import read_credential

REMOTE = r'''
import contextlib, functools, hashlib, inspect, io, json, os, socket
from pathlib import Path
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
root = Path("/root/data2/w2s_mvp")
assert Path.cwd().resolve() == root and root.is_dir()
base = root / "data/alfworld/manifests_20261128_v1"
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
dev_path, smoke_path = base/"train_dev.jsonl", base/"train_smoke.jsonl"
dev = [{k:r[k] for k in ("task_id","task_type","scene_group")} for r in
       (json.loads(s) for s in dev_path.read_text().splitlines() if s.strip())]
smoke = [json.loads(s) for s in smoke_path.read_text().splitlines() if s.strip()]
import textworld
from textworld.envs.pddl.pddl import PddlEnv
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos, AlfredExpert, AlfredExpertType
samples=[]
env=None
for kind in sorted({r["task_type"] for r in smoke}):
    row=next(r for r in smoke if r["task_type"]==kind)
    with contextlib.redirect_stdout(io.StringIO()):
        if env is None:
            env=textworld.start(row["game_file"], request_infos=textworld.EnvInfos(
                admissible_commands=True, won=True,lost=True,moves=True,extras=["expert_plan","goal"]),
                wrappers=[AlfredDemangler,AlfredInfos,functools.partial(AlfredExpert,expert_type=AlfredExpertType.PLANNER)])
        else: env.load(row["game_file"])
        env.seed(row["seed"])
        state=env.reset()
        plan=list(state.get("extra.expert_plan") or [])
        assert 0<len(plan)<=50
        trajectory=[]
        for action in plan:
            state,_,done=env.step(action)
            trajectory.append(dict(action=action,raw_env_done=bool(done),won=bool(state.get("won")),lost=bool(state.get("lost"))))
            if done: break
        terminal=dict(trajectory[-1])
        # Deliberate post-terminal API observation solely for this semantics test.
        post=[]
        for action in ("look","inventory"):
            try:
                state,_,done=env.step(action)
                post.append(dict(action=action,raw_env_done=bool(done),won=bool(state.get("won")),lost=bool(state.get("lost"))))
            except Exception as exc: post.append(dict(action=action,error=type(exc).__name__))
    ever=any(s["won"] for s in trajectory)
    samples.append(dict(task_type=kind,task_id=row["task_id"],game_sha256=sha(Path(row["game_file"])),
        steps=trajectory,post_terminal=post,ever_success=ever,final_reward=int(terminal["won"]),
        no_intermediate_success=all(not s["won"] for s in trajectory[:-1]),
        absorbing=all(s.get("raw_env_done") and s.get("won") and not s.get("lost") for s in post)))
if env: env.close()
names=("pick_cool_then_place_in_recep-Mug-None-CoffeeMachine-30",
       "pick_cool_then_place_in_recep-Pan-None-StoveBurner-16",
       "pick_heat_then_place_in_recep-Mug-None-CoffeeMachine-30")
train_roots={p for r in smoke for p in Path(r["game_file"]).parents if p.name=="train"}
assert train_roots, "Frozen train root unavailable"
anomalies=[]
for name in names:
    files=sorted({p for train in train_roots for p in (train/name).glob("*/game.tw-pddl")})
    assert files, "Exposed anomaly source missing: "+name
    for p in files:
        obj=json.loads(p.read_text())
        anomalies.append(dict(task=name,path=str(p),sha256=sha(p),source=obj))
sources={"PddlEnv.step":inspect.getsource(PddlEnv.step),"PddlEnv._gather_infos":inspect.getsource(PddlEnv._gather_infos)}
ok=len(samples)==6 and all(s["absorbing"] and s["no_intermediate_success"] and s["ever_success"]==bool(s["final_reward"]) and s["steps"][-1]["raw_env_done"] for s in samples)
print("FORENSICS_JSON:"+json.dumps(dict(hostname=socket.gethostname(),port=34591,project_root=str(root),
    cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],partition_accessed=["train_dev_metadata","train_smoke"],
    untouched_partition="train_sealed",dev_metadata=dev,dev_sha256=sha(dev_path),smoke_sha256=sha(smoke_path),
    smoke_samples=samples,absorbing_contract_verified=ok,pddl_sources=sources,anomalies=anomalies)))
'''

def main():
    target=Path("runs/agentic_grpo_info_20261130/prereq_forensics_v2.json")
    if target.exists():
        raise FileExistsError("One-shot result exists; no automatic retry")
    configs=json.loads(Path("monitor/servers.json").read_text(encoding="utf-8-sig"))
    import paramiko
    config=next(c for c in configs if int(c["port"])==34591)
    server=paramiko.SSHClient()
    server.load_host_keys(str(Path("~/.ssh/known_hosts").expanduser()))
    server.set_missing_host_key_policy(paramiko.RejectPolicy())
    result={"attempts":1,"read_only":True,"gpu_started":False,"handshake_timeout_seconds":30}
    try:
        auth=dict(look_for_keys=False,allow_agent=False)
        if config.get("credential_file"):
            auth["password"]=read_credential(config["credential_file"])
        else:
            auth.update(key_filename=str(Path(config["key_file"]).expanduser()),allow_agent=True)
        server.connect(config["host"],port=config["port"],username=config["username"],timeout=30,banner_timeout=30,auth_timeout=30,**auth)
        i,o,e=server.exec_command("cd /root/data2/w2s_mvp && CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR=/root/data2/w2s_mvp/tmp /root/data2/w2s_mvp/.venv-agentic/bin/python -",timeout=240)
        i.write(REMOTE)
        i.channel.shutdown_write()
        out,err=o.read().decode(),e.read().decode()
        result["exit_code"]=o.channel.recv_exit_status()
        if result["exit_code"]: result["error"]=err[-4000:]
        else: result.update(json.loads(next(s for s in out.splitlines() if s.startswith("FORENSICS_JSON:"))[15:]))
    except Exception as exc:
        result["error_type"]=type(exc).__name__
    finally:
        server.close()
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("dev_metadata","smoke_samples","pddl_sources","anomalies")},ensure_ascii=True))
    return 0 if result.get("absorbing_contract_verified") else 1

if __name__=="__main__": raise SystemExit(main())
