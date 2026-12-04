"""Explicitly authorized V4 serial queue; Stage 2 never follows automatically."""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import threading
import time

from w2s.gate_queue import BEIJING, ENV_KEYS, queue_lock, runtime_env, within
from w2s.gpu_queue import IdleGate, is_idle, query_gpus
from w2s.agentic_v4_opd.protocol import (COMPARISONS, Config, PROTOCOL_VERSION, STAGE1_ARMS,
    atomic_json, digest, file_sha, load_manifest)

OLD_GPU0 = "GPU-463c9e8f-323a-23c8-74ac-e3f5000396b1"
OLD_GPU1 = "GPU-5df0b4d6-8e4f-8aa6-0d06-a3e52f3e4f62"
SERVERS = {32186: ("cs-d225a-8d1f2-server", "/root/blockdata/w2s_mvp"),
           34591: ("cs-c58a3-afbe0-server", "/root/data2/w2s_mvp")}
MIN_FREE_BYTES = 3 * 2**30 + 300 * 2**20


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_identity(server, root, allowed_gpu_uuids, *, hostname=None, continuation=False):
    port = server.get("ssh_port")
    expected = SERVERS.get(port)
    if expected is None or (server.get("hostname"), str(root)) != expected or (hostname or socket.gethostname()) != expected[0]:
        raise ValueError("Exact hostname/SSH-port/project-root whitelist mismatch")
    if not isinstance(allowed_gpu_uuids, list) or not allowed_gpu_uuids or len(set(allowed_gpu_uuids)) != len(allowed_gpu_uuids) or any(
            not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid) for uuid in allowed_gpu_uuids):
        raise ValueError("Explicit GPU UUID whitelist required")
    if port == 32186 and (not set(allowed_gpu_uuids) <= {OLD_GPU0, OLD_GPU1} or
            not continuation and allowed_gpu_uuids != [OLD_GPU0]):
        raise ValueError("Old server Stage 0 requires GPU 0; continuation requires known UUIDs")


def check_assets(plan, *, fast=False):
    pinned = set()
    for asset in plan["assets"]:
        path = Path(asset["path"]).resolve()
        if path in pinned or not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]):
            raise ValueError("Duplicate/invalid asset pin")
        if not (fast and path.suffix == ".safetensors") and file_sha(path) != asset["sha256"]:
            raise ValueError("Frozen asset hash mismatch: " + str(path))
        pinned.add(path)
    return pinned


def check_plan(plan, *, local_test=False):
    if plan.get("protocol") != PROTOCOL_VERSION or plan.get("schema_version") != 1 or plan.get("auto_stage2") is not False:
        raise ValueError("V4 protocol/schema/auto_stage2=false required")
    if bool(plan.get("local_test", False)) != local_test:
        raise ValueError("Local-test/production mode mismatch")
    Config(**plan.get("config", {}))
    if plan.get("stage1_arms") != list(STAGE1_ARMS):
        raise ValueError("Frozen Stage 1 arm order required")
    root = Path(plan["working_dir"]).resolve()
    code = within(plan["code_dir"], root)
    run = within(plan["run_dir"], root / "runs")
    state = within(plan["state_dir"], run)
    if not root.is_dir() or not code.is_dir() or run == root / "runs" or state == run or not Path(plan["python"]).is_file():
        raise ValueError("Independent run/state/release/Python paths required")
    if not isinstance(plan.get("iteration_no_idle_wait", False), bool):
        raise ValueError("Boolean iteration admission policy")
    delay = plan.get("confirm_delay_seconds", 3)
    if type(delay) not in (int, float) or not math.isfinite(delay) or delay < (0 if local_test else 3):
        raise ValueError("Three-second locked GPU recheck required")
    if set(plan.get("env", {})) - ENV_KEYS:
        raise ValueError("Unsupported environment override")
    for path in plan.get("stop_paths", []):
        within(path, root)
    manifest = within(plan["manifest"], root)
    pools = load_manifest(manifest, require_official_counts=not local_test)
    pinned = check_assets(plan)
    if not local_test:
        if os.name != "posix":
            raise ValueError("Production requires Linux")
        validate_identity(plan["server"], root, plan.get("allowed_gpu_uuids"))
        if root / "releases" not in code.parents or Path(__file__).resolve() != code / "scripts/agentic_v4_opd_queue.py":
            raise ValueError("Queue must execute from the immutable named release")
        within(plan["python"], root)
        receipt_path = within(plan["cpu_acceptance"], root)
        receipt = read(receipt_path)
        if receipt.get("gate_passed") is not True or receipt.get("platform") != "linux":
            raise ValueError("Task 2 Linux CPU acceptance required")
        required = {manifest, receipt_path, code / "scripts/agentic_v4_opd_queue.py",
            code / "w2s/gate_queue.py", code / "w2s/gpu_queue.py", code / "w2s/gpu_admission.py",
            code / "w2s/agentic/env_adapter.py", code / "w2s/agentic/data_manifest.py",
            code / "monitor/remote_probe.py"}
        required.update((code / "w2s/agentic_v4_opd").glob("*.py"))
        required.update(manifest.parent / entry["file"] for entry in read(manifest)["partitions"].values())
        required.update(Path(row["game_file"]).resolve() for rows in pools.values() for row in rows)
        for role, hidden in (("actor_model", 4096), ("teacher_model", 5120)):
            path = Path(plan[role])
            config = read(path / "config.json")
            if not path.is_absolute() or not list(path.glob("*.safetensors")) or config.get("model_type") != "qwen3" or config.get("hidden_size") != hidden:
                raise ValueError("Existing frozen Qwen3-8B/14B assets required")
            required.update(p.resolve() for p in path.rglob("*") if p.is_file())
        if required - pinned:
            raise ValueError("Unpinned source/data/model/CPU assets")
    if plan.get("plan_file") and read(plan["plan_file"]) != plan:
        raise ValueError("Frozen plan differs")
    return root


def disk_gate(root, disk_usage=shutil.disk_usage):
    free = disk_usage(root).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Disk gate: {free} < {MIN_FREE_BYTES} bytes; no files deleted")
    return free


def estimate(plan, *, stage0=None, arms=6):
    now = dt.datetime.now(BEIJING)
    if stage0 is None:
        seconds = [11.5*3600, 21*3600]
        basis = "Approved provisional 11.5–21h envelope; includes load/train/eval; uncalibrated"
    else:
        speed = stage0["measured_tokens_per_second"]
        if not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
            raise ValueError("Finite positive measured throughput required")
        # Worst-case eval token count is reported separately. A provisional
        # 50–100% response-cap occupancy envelope remains until init_eval runs.
        train_seconds = arms * Config().stage1_arm_budget_tokens / speed
        eval_cap = (arms+1) * 274 * 50 * 96
        seconds = [train_seconds + 0.5*eval_cap/speed + 600,
            1.5*train_seconds + eval_cap/speed + 1800]
        basis = "Measured Stage 0 end-to-end training throughput; eval occupancy/loading remain uncertain"
    return dict(experiment="V4 Stage0 → InitEval → Stage1", gpu_workers=1,
        actor_budget_per_arm=393216, stage0_budget=262144, timezone="Asia/Shanghai",
        started_at_beijing=now.isoformat(), estimated_runtime_seconds=seconds,
        expected_finish_beijing=[(now+dt.timedelta(seconds=s)).isoformat() for s in seconds],
        queue_wait="unknown; excluded from run-time range", basis=basis)


def _paired_p(a, b):
    if set(a) != set(b):
        raise ValueError("Paired evaluation task identities differ")
    plus = sum(a[k] > b[k] for k in a)
    minus = sum(a[k] < b[k] for k in a)
    n = plus + minus
    p = min(1.0, 2*sum(math.comb(n, k) for k in range(min(plus, minus)+1))/2**n) if n else 1.0
    return dict(delta=(sum(a.values())-sum(b.values()))/len(a), discordant_plus=plus, discordant_minus=minus, p_raw=p)


def stage1_summary(run, arms):
    run = Path(run)
    reports = {arm: read(run / ("stage1_"+arm) / "eval.json") for arm in arms}
    comparisons = []
    for a, b in COMPARISONS:
        aa = {r["task_id"]: r["won"] for r in reports[a]["valid_unseen"]["tasks"]}
        bb = {r["task_id"]: r["won"] for r in reports[b]["valid_unseen"]["tasks"]}
        comparisons.append(dict(arms=[a, b], **_paired_p(aa, bb)))
    running = 0.0
    for rank, item in enumerate(sorted(comparisons, key=lambda r: r["p_raw"])):
        running = max(running, min(1.0, (len(comparisons)-rank)*item["p_raw"]))
        item["p_holm_screening"] = running
    table = []
    initial = read(run / "init_eval/init_eval.json")
    for arm in arms:
        status = read(run / ("stage1_"+arm) / "status.json")
        if status.get("status") != "completed":
            raise ValueError("Incomplete Stage 1 arm")
        table.append(dict(arm=arm, unseen=reports[arm]["valid_unseen"]["success_rate"],
            seen=reports[arm]["valid_seen"]["success_rate"],
            unseen_vs_init=reports[arm]["valid_unseen"]["success_rate"]-initial["valid_unseen"]["success_rate"],
            train_gen_tokens=status["train_gen_tokens"], updates=status["updates"],
            train_pool_coverage=status["first_epoch_fraction"]))
    report = dict(status="completed", table=table, comparisons=comparisons, auto_stage2=False,
        interpretation="Single training seed screening only; task-paired Holm/McNemar cannot establish training-seed significance",
        historical_benchmark_reuse="Official sets were inspected before V4; no new tuning or best-checkpoint selection")
    atomic_json(run / "stage1_summary.json", report)
    return report


def run_queue(plan, *, local_test=False, query=None, sleep=None, clock=None, popen=None,
              disk_usage=None, summarizer=None, poll_seconds=15):
    root = check_plan(plan, local_test=local_test)
    if not 0 < poll_seconds <= 60:
        raise ValueError("Poll seconds in (0,60]")
    query, sleep, clock = query or query_gpus, sleep or time.sleep, clock or time.monotonic
    popen, disk_usage = popen or subprocess.Popen, disk_usage or shutil.disk_usage
    summarizer = summarizer or stage1_summary
    run, state_dir = Path(plan["run_dir"]), Path(plan["state_dir"])
    locks = root / "deployment/locks"
    locks.mkdir(parents=True, exist_ok=True)
    owner = queue_lock(locks / "queue.lock")
    if owner is None:
        raise RuntimeError("Existing queue owns lock")
    state, held, child, log = {}, None, None, None
    stopping, handlers = [False], {}
    def stop():
        return stopping[0] or any(Path(p).exists() for p in (run/"STOP", state_dir/"STOP", *plan.get("stop_paths", [])))
    def save():
        atomic_json(state_dir / "status.json", state)
    try:
        state_dir.mkdir(parents=True, exist_ok=False)
        state.update(status="waiting", jobs=[], auto_stage2=False, plan_sha256=digest(plan), timing=estimate(plan))
        save()
        print(json.dumps(state["timing"], ensure_ascii=False), flush=True)
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, lambda *_: stopping.__setitem__(0, True))
        stages = [("stage0_verify", None), ("init_eval", None)] + [("stage1_arm", arm) for arm in STAGE1_ARMS]
        index = 0
        while index < len(stages):
            if stop():
                state["status"] = "stopped"
                save()
                return 0
            stage, arm = stages[index]
            name = "stage1_" + arm if arm else stage
            output = run / name
            if output.exists():
                raise FileExistsError("Stage output exists; no auto retry")
            free_bytes = disk_gate(root, disk_usage)
            gate = IdleGate(600, poll_seconds)
            while True:
                if stop():
                    state["status"] = "stopped"
                    save()
                    return 0
                gpus = query()
                if len({g["uuid"] for g in gpus}) != len(gpus):
                    raise ValueError("Duplicate GPU inventory UUIDs")
                candidates = [g for g in gpus if g["uuid"] in plan["allowed_gpu_uuids"] and
                    is_idle(g) and g["free_mib"] >= 65536 and (local_test or "A800" in g.get("name", ""))]
                eligible = candidates if plan.get("iteration_no_idle_wait", False) else gate.observe(candidates, clock())
                for gpu in eligible:
                    handle = queue_lock(locks / (gpu["uuid"] + ".lock"))
                    if handle is not None:
                        held = (gpu, handle)
                        break
                if held:
                    break
                sleep(poll_seconds)
            # Hashing large frozen weights is slow; the GPU recheck must follow it.
            check_assets(plan, fast=True)
            disk_gate(root, disk_usage)
            sleep(plan.get("confirm_delay_seconds", 3))
            latest = next((g for g in query() if g["uuid"] == held[0]["uuid"]), None)
            if latest is None or not is_idle(latest) or latest["free_mib"] < 65536 or not local_test and "A800" not in latest.get("name", ""):
                held[1].close()
                held = None
                state.update(status="waiting", admission_deferred="GPU changed before any worker launch")
                save()
                continue
            if stop():
                state["status"] = "stopped"
                save()
                return 0
            frozen = run / "frozen_plan.json"
            if not frozen.exists():
                atomic_json(frozen, plan)
            env = runtime_env(root, plan.get("env"))
            env.update(PYTHONPATH=plan["code_dir"], PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES=held[0]["uuid"], W2S_QUEUE_LOCK_PROTOCOL="inherited-v1",
                W2S_QUEUE_HELD_GPU_LOCK=held[0]["uuid"],
                W2S_QUEUE_HELD_GPU_LOCK_PATH=str(locks / (held[0]["uuid"] + ".lock")),
                W2S_QUEUE_PARENT_PID=str(os.getpid()))
            spawn = dict(cwd=plan["code_dir"], env=env, stdin=subprocess.DEVNULL, start_new_session=True)
            if os.name == "posix":
                spawn["pass_fds"] = (owner.fileno(), held[1].fileno())
                env.update(W2S_QUEUE_HELD_GPU_LOCK_FD=str(held[1].fileno()), W2S_QUEUE_HELD_QUEUE_LOCK_FD=str(owner.fileno()))
            argv = [plan["python"], "-m", "w2s.agentic_v4_opd.trainer", "--plan", str(frozen),
                "--stage", stage, "--output", str(output)]
            if arm:
                argv.extend(["--arm", arm])
            log = (run / (name + ".log")).open("x", encoding="utf-8")
            child = popen(argv, stdout=log, stderr=subprocess.STDOUT, **spawn)
            job = dict(stage=stage, arm=arm, pid=child.pid, gpu_uuid=held[0]["uuid"],
                admitted_free_bytes=free_bytes, status="running")
            state["jobs"].append(job)
            state["status"] = "running"
            save()
            while child.poll() is None:
                if stop():
                    state["status"] = "stopping_after_worker"
                    save()
                sleep(min(5, poll_seconds))
            if child.returncode != 0:
                job["status"] = "failed"
                raise RuntimeError("Stage failed; no automatic retry")
            log.close()
            log = None
            held[1].close()
            held = None
            child = None
            check_assets(plan, fast=True)
            status = read(output / "status.json")
            if status.get("status") != "completed":
                raise RuntimeError("Child result incomplete")
            job["status"] = "completed"
            if stage == "stage0_verify":
                report = read(output / "stage0_report.json")
                if report.get("gate_passed") is not True or report.get("causal_self_nonzero") is not True:
                    state.update(status="halted_stage0", stage0_report=report)
                    save()
                    return 1
                if report.get("c1_vram_eligible") is True:
                    stages.append(("stage1_arm", "C1"))
                if plan.get('handoff_after_stage0') is True:
                    state.update(status='stopped', reason='successful_stage0_for_parallel_handoff')
                    save()
                    return 0
                state["timing"] = estimate(plan, stage0=report, arms=7 if report.get("c1_vram_eligible") else 6)
                print(json.dumps(state["timing"], ensure_ascii=False), flush=True)
            save()
            index += 1
        if stop():
            state["status"] = "stopped"
            save()
            return 0
        disk_gate(root, disk_usage)
        summarizer(run, [arm for stage, arm in stages if arm])
        state.update(status="completed_screening", auto_stage2=False)
        save()
        return 0
    except Exception as exc:
        if state:
            state.update(status="failed", error=type(exc).__name__ + ": " + str(exc), retry=False)
            save()
        return 1
    finally:
        # Never release UUID ownership while an admitted child is alive.
        while child is not None and child.poll() is None:
            sleep(min(5, poll_seconds))
        if log is not None:
            log.close()
        if held is not None:
            held[1].close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        owner.close()


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--local-test", action="store_true")
    args = parser.parse_args(argv)
    return run_queue(read(args.plan), local_test=args.local_test)


if __name__ == "__main__":
    raise SystemExit(main())
