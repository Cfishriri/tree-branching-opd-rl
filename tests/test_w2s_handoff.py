"""Unit tests for event-driven cross-run handoff watcher (no live GPUs)."""
from pathlib import Path
import pytest

from scripts import w2s_handoff as handoff
from w2s.latent_opd.eval_runner import publish_file, read_json


def _make_proto(tmp_path: Path, name: str) -> tuple[Path, Path]:
    run_dir = tmp_path / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    proto = tmp_path / f"{name}.protocol.json"
    publish_file(proto, {"run_id": name, "run_dir": str(run_dir)})
    return proto, run_dir


def test_staggered_handoff_waits_for_receipt_idle_gpu_and_acquire(tmp_path):
    target_proto, target_run = _make_proto(tmp_path, "r04")
    old1_proto, old1_run = _make_proto(tmp_path, "r03")
    old2_proto, old2_run = _make_proto(tmp_path, "r02")
    state_file = tmp_path / "handoff_state.json"

    publish_file(target_run / "status.json", {"status": "WAITING", "active": {}, "parked": [], "failed": [], "receipts": []})
    publish_file(old1_run / "status.json", {"status": "RUNNING", "active": {"S0.4.eval": ["GPU-1"]}})
    publish_file(old2_run / "status.json", {"status": "RUNNING", "active": {"S0.4.eval": ["GPU-0"]}})

    events = []
    tick = {"n": 0}
    gpu_busy = {"GPU-1": True}

    def query_gpu(uuid):
        return {"uuid": uuid, "used_mib": 68000 if gpu_busy[uuid] else 0, "compute_pids": [6218] if gpu_busy[uuid] else [], "idle": not gpu_busy[uuid]}

    def stop_fn(proto):
        events.append(("stop", proto.name))
        if proto == old1_proto:
            publish_file(old1_run / "status.json", {"status": "STOPPED", "active": {}})
        elif proto == old2_proto:
            publish_file(old2_run / "status.json", {"status": "STOPPED", "active": {}})

    def fake_sleep(_sec):
        tick["n"] += 1
        n = tick["n"]
        if n == 1:
            publish_file(target_run / "receipts" / "plan4.json", {"task": "plan4"})
        elif n == 2:
            gpu_busy["GPU-1"] = False
        elif n == 3:
            # Target acquires GPU-1 before old2 is retired.
            publish_file(target_run / "status.json", {"status": "RUNNING", "active": {"cal4": ["GPU-1"]}, "parked": [], "failed": [], "receipts": ["plan4"]})
        elif n == 4:
            # Target upgrades to 2-GPU D0 with loaded.json on both ranks.
            attempt = target_run / "attempts" / "a1"
            for r in (0, 1):
                publish_file(attempt / str(r) / "job.json", {"task": "D0", "rank": r})
                publish_file(attempt / str(r) / "loaded.json", {"allocated": 8_000_000_000})
            publish_file(target_run / "status.json", {"status": "RUNNING", "active": {"D0": ["GPU-0", "GPU-1"]}, "parked": [], "failed": [], "receipts": ["plan4"]})

    result = handoff.run_handoff(
        target_proto,
        retire_protocols=(old1_proto, old2_proto),
        wait_receipts=("plan4",),
        wait_idle_gpus=("GPU-1",),
        expect_active="D0",
        expect_min_gpus=2,
        require_loaded=True,
        state_path=state_file,
        poll_seconds=0.0,
        query_gpu=query_gpu,
        stop_fn=stop_fn,
        sleep_fn=fake_sleep,
        now_fn=lambda: float(tick["n"]),
    )
    assert result["ok"] is True
    assert result["active"] == {"D0": ["GPU-0", "GPU-1"]}
    assert events == [("stop", "r03.protocol.json"), ("stop", "r02.protocol.json")]
    assert read_json(state_file)["phase"] == "DONE"


def test_handoff_fails_closed_when_target_task_fails(tmp_path):
    target_proto, target_run = _make_proto(tmp_path, "r04")
    publish_file(target_run / "status.json", {"status": "WAITING", "active": {}, "failed": ["D0"], "receipts": []})
    with pytest.raises(RuntimeError, match="D0 failed"):
        handoff.run_handoff(
            target_proto,
            expect_active="D0",
            expect_min_gpus=2,
            poll_seconds=0.0,
            sleep_fn=lambda _: None,
        )


def test_handoff_timeout(tmp_path):
    target_proto, target_run = _make_proto(tmp_path, "r04")
    publish_file(target_run / "status.json", {"status": "WAITING", "active": {}, "failed": [], "receipts": []})
    clock = {"t": 0.0}

    def advance(_):
        clock["t"] += 5.0

    with pytest.raises(TimeoutError, match="WAIT_ACTIVE"):
        handoff.run_handoff(
            target_proto,
            expect_active="D0",
            expect_min_gpus=2,
            poll_seconds=0.0,
            timeout_seconds=10.0,
            sleep_fn=advance,
            now_fn=lambda: clock["t"],
        )
