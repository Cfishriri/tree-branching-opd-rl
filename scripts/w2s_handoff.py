"""Event-driven cross-run handoff and active-launch watcher for W2S Latent-OPD.

Drives single-card staggered retirement and target-task confirmation strictly from
live state files (status.json, receipts/*.json, loaded.json) and live nvidia-smi
idle checks — never from guessed sleep durations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from w2s.latent_opd import launch
from w2s.latent_opd.eval_runner import publish_file, read_json

BJ = timezone(timedelta(hours=8), "Asia/Shanghai")


def _now_bj() -> str:
    return datetime.now(BJ).isoformat()


def query_gpu_nvidia_smi(uuid: str, *, max_mib: int = 2048) -> dict:
    """Read-only live NVML check via nvidia-smi for one GPU UUID."""
    gpu_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    used_mib = None
    util = None
    for line in gpu_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0] == uuid:
            used_mib = int(parts[1])
            util = int(parts[2])
            break
    if used_mib is None:
        raise ValueError(f"GPU UUID not found in nvidia-smi: {uuid}")
    app_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    pids: list[int] = []
    for line in app_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0] == uuid and parts[1].isdigit():
            pids.append(int(parts[1]))
    idle = (not pids) and used_mib <= max_mib
    return {"uuid": uuid, "used_mib": used_mib, "utilization": util, "compute_pids": pids, "idle": idle}


def _read_status(run_dir: Path) -> dict | None:
    path = run_dir / "status.json"
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def _has_receipt(run_dir: Path, name: str) -> bool:
    return (run_dir / "receipts" / f"{name}.json").is_file()


def _active_gpu_count(status: dict | None) -> int:
    if not status:
        return 0
    cards = {u for uuids in status.get("active", {}).values() for u in uuids}
    cards.update(status.get("parked", ()))
    return len(cards)


def _active_loaded(run_dir: Path, task: str, min_gpus: int) -> bool:
    status = _read_status(run_dir)
    if not status:
        return False
    assigned = status.get("active", {}).get(task) or []
    if len(assigned) < min_gpus:
        return False
    attempts = run_dir / "attempts"
    if not attempts.is_dir():
        return False
    for attempt in sorted(attempts.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not attempt.is_dir():
            continue
        loaded = 0
        for rank_idx in range(len(assigned)):
            slot = attempt / str(rank_idx)
            job_file = slot / "job.json"
            loaded_file = slot / "loaded.json"
            if not (job_file.is_file() and loaded_file.is_file()):
                continue
            try:
                job = read_json(job_file)
                info = read_json(loaded_file)
            except (OSError, ValueError):
                continue
            if job.get("task") == task and info.get("allocated", 0) > 0:
                loaded += 1
        if loaded >= min_gpus:
            return True
    return False


def _stop_protocol(protocol_path: Path) -> dict:
    return launch.control(["stop", "--protocol", str(protocol_path)])


def run_handoff(
    target_protocol: Path,
    *,
    retire_protocols: tuple[Path, ...] = (),
    wait_receipts: tuple[str, ...] = (),
    wait_idle_gpus: tuple[str, ...] = (),
    expect_active: str | None = None,
    expect_min_gpus: int = 1,
    require_loaded: bool = False,
    state_path: Path | None = None,
    poll_seconds: float = 2.0,
    timeout_seconds: float | None = None,
    query_gpu=query_gpu_nvidia_smi,
    stop_fn=_stop_protocol,
    sleep_fn=time.sleep,
    now_fn=time.monotonic,
) -> dict:
    target_doc = read_json(target_protocol)
    target_run = Path(target_doc["run_dir"])
    retire_runs = [(p, Path(read_json(p)["run_dir"])) for p in retire_protocols]
    start = now_fn()
    last_phase = None

    def record(phase: str, **extra) -> dict:
        nonlocal last_phase
        payload = {
            "phase": phase,
            "target_run": str(target_run),
            "target_run_id": target_doc["run_id"],
            "updated_at": _now_bj(),
            "elapsed_seconds": round(now_fn() - start, 2),
            **extra,
        }
        if state_path is not None and phase != last_phase:
            publish_file(state_path, payload)
        last_phase = phase
        return payload

    def check_timeout(phase: str, detail: str) -> None:
        if timeout_seconds is not None and (now_fn() - start) >= timeout_seconds:
            payload = record("TIMEOUT", failed_phase=phase, detail=detail)
            if state_path is not None:
                publish_file(state_path, payload)
            raise TimeoutError(f"handoff timed out in {phase}: {detail}")

    def check_target_health(status: dict | None) -> None:
        if not status:
            return
        if status.get("status") in ("STOPPED", "BLOCKED"):
            raise RuntimeError(f"target run entered {status.get('status')}: {status}")
        if expect_active and expect_active in status.get("failed", ()):
            raise RuntimeError(f"target task {expect_active} failed (retry=false)")

    # Phase 1: wait for required target receipts (e.g. data, cal4, plan4).
    for receipt in wait_receipts:
        while not _has_receipt(target_run, receipt):
            status = _read_status(target_run)
            check_target_health(status)
            record("WAIT_RECEIPT", waiting_on=receipt, target_status=(status or {}).get("status"))
            check_timeout("WAIT_RECEIPT", receipt)
            sleep_fn(poll_seconds)

    # Phase 2: wait for specified external/shared GPUs to become naturally idle.
    if wait_idle_gpus:
        while True:
            status = _read_status(target_run)
            check_target_health(status)
            obs = {u: query_gpu(u) for u in wait_idle_gpus}
            if all(o["idle"] for o in obs.values()):
                break
            busy = [u for u, o in obs.items() if not o["idle"]]
            record("WAIT_IDLE_GPUS", waiting_on=busy, observations=obs)
            check_timeout("WAIT_IDLE_GPUS", ",".join(busy))
            sleep_fn(poll_seconds)

    # Phase 3: strictly staggered single-run retirement (never free multiple GPUs at once).
    for idx, (retire_proto, retire_run) in enumerate(retire_runs):
        before_cards = _active_gpu_count(_read_status(target_run))
        stop_fn(retire_proto)
        record("RETIRE_STOP_SENT", retiring=str(retire_run), index=idx)
        while True:
            rstat = _read_status(retire_run)
            tstat = _read_status(target_run)
            check_target_health(tstat)
            if rstat is not None and rstat.get("status") in ("STOPPED", "DONE", "BLOCKED") and not rstat.get("active"):
                break
            record("WAIT_RETIRE_STOPPED", retiring=str(retire_run), retire_status=(rstat or {}).get("status"))
            check_timeout("WAIT_RETIRE_STOPPED", str(retire_run))
            sleep_fn(poll_seconds)
        # If more retirements remain, wait until target acquires at least one more GPU before releasing the next.
        if idx + 1 < len(retire_runs):
            while True:
                tstat = _read_status(target_run)
                check_target_health(tstat)
                if _active_gpu_count(tstat) > before_cards:
                    break
                record("WAIT_STAGGERED_ACQUIRE", before_cards=before_cards, current_cards=_active_gpu_count(tstat))
                check_timeout("WAIT_STAGGERED_ACQUIRE", f"target did not acquire freed GPU after {retire_run}")
                sleep_fn(poll_seconds)

    # Phase 4: confirm expected target task is actively running (or already committed).
    final_status = _read_status(target_run)
    if expect_active:
        while True:
            final_status = _read_status(target_run)
            check_target_health(final_status)
            if _has_receipt(target_run, expect_active):
                break
            active_cards = (final_status or {}).get("active", {}).get(expect_active) or []
            ready = len(active_cards) >= expect_min_gpus
            if ready and require_loaded:
                ready = _active_loaded(target_run, expect_active, expect_min_gpus)
            if ready:
                break
            record(
                "WAIT_ACTIVE",
                expect_active=expect_active,
                expect_min_gpus=expect_min_gpus,
                target_status=(final_status or {}).get("status"),
                active=(final_status or {}).get("active", {}),
                reasons=(final_status or {}).get("reasons", {}).get(expect_active),
            )
            check_timeout("WAIT_ACTIVE", expect_active)
            sleep_fn(poll_seconds)

    result = {
        "ok": True,
        "phase": "DONE",
        "target_run": str(target_run),
        "target_run_id": target_doc["run_id"],
        "expect_active": expect_active,
        "active": (final_status or {}).get("active", {}),
        "receipts": (final_status or {}).get("receipts", []),
        "status": (final_status or {}).get("status"),
        "completed_at": _now_bj(),
        "elapsed_seconds": round(now_fn() - start, 2),
    }
    if state_path is not None:
        publish_file(state_path, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-protocol", required=True, type=Path, help="Target run protocol.json")
    parser.add_argument("--retire-protocol", action="append", default=[], type=Path,
                        help="Old run protocol.json to retire sequentially (repeatable)")
    parser.add_argument("--wait-receipt", action="append", default=[],
                        help="Wait for target receipt(s) before retiring/continuing (e.g. data, plan4)")
    parser.add_argument("--wait-idle-gpu", action="append", default=[],
                        help="Wait for GPU UUID(s) to be idle in nvidia-smi before retiring")
    parser.add_argument("--expect-active", help="Wait until this target task is active (e.g. D0)")
    parser.add_argument("--expect-min-gpus", type=int, default=1, help="Min GPUs for --expect-active")
    parser.add_argument("--require-loaded", action="store_true",
                        help="Require loaded.json with allocated > 0 on all expected ranks")
    parser.add_argument("--state-file", type=Path, help="Atomic JSON state file path")
    parser.add_argument("--poll-seconds", type=float, default=2.0, help="Polling interval in seconds")
    parser.add_argument("--timeout-seconds", type=float, default=None, help="Optional hard timeout in seconds")
    args = parser.parse_args(argv)
    result = run_handoff(
        args.target_protocol,
        retire_protocols=tuple(args.retire_protocol),
        wait_receipts=tuple(args.wait_receipt),
        wait_idle_gpus=tuple(args.wait_idle_gpu),
        expect_active=args.expect_active,
        expect_min_gpus=args.expect_min_gpus,
        require_loaded=args.require_loaded,
        state_path=args.state_file,
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
