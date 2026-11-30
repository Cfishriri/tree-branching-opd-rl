"""Four-stage, fail-closed MVE entry point. See the 2026-11-27 interface contract."""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

from .controllers import ARMS, BASELINES, DEFAULT_TRIGGER_CONFIG
from .env_adapter import AlfworldAdapter, NodeView, TASK_TYPES, stable_digest
from .ledger import AgenticLedger, Budget, CostRateTable
from .models import AgenticModelBackend
from .tree_runner import TreeRunner

STAGES = ("preflight", "dev_calibrate", "seen_lock", "sealed_test")
NODE_FIELDS = {"t", "goal", "obs", "admissible", "history_messages", "history_digest",
               "remaining_compute_units", "remaining_env_steps", "remaining_resets",
               "repeat_count", "invalid_count", "steps_since_progress", "config_hash"}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def exact_mcnemar(dynamic_only, b_star_only):
    if type(dynamic_only) is not int or type(b_star_only) is not int or min(dynamic_only, b_star_only) < 0:
        raise ValueError("Discordant counts must be nonnegative integers")
    n = dynamic_only + b_star_only
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(dynamic_only, b_star_only) + 1)) / 2**n)


def paired_bootstrap_ci(dynamic, baseline, seed=20261127, samples=2000):
    if len(dynamic) != len(baseline) or not dynamic or samples < 1:
        raise ValueError("Need nonempty paired outcomes and positive bootstrap count")
    differences = [a - b for a, b in zip(dynamic, baseline)]
    if any(a not in (0, 1) or b not in (0, 1) for a, b in zip(dynamic, baseline)):
        raise ValueError("Outcomes must be binary")
    rng = random.Random(seed)
    n = len(differences)
    values = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    def quantile(q):
        position = (samples - 1) * q
        low = int(position)
        return values[low] + (values[min(low + 1, samples - 1)] - values[low]) * (position - low)
    return [quantile(0.025), quantile(0.975)]


def wilson_ci(successes, n):
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("Invalid binomial counts")
    z = 1.959963984540054
    p, z2 = successes / n, z * z
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    radius = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [0.0 if successes == 0 else max(0.0, center - radius),
            1.0 if successes == n else min(1.0, center + radius)]


def _percentile(values, q):
    values = sorted(values)
    return values[round((len(values) - 1) * q)] if values else 0.0


def _arm_summary(episodes):
    result = {}
    for arm in dict.fromkeys(row["arm"] for row in episodes):
        rows = [row for row in episodes if row["arm"] == arm]
        n, y = len(rows), sum(row["Y_commit"] for row in rows)
        by_type = {}
        for task_type in TASK_TYPES:
            subset = [r for r in rows if r["task_type"] == task_type]
            by_type[task_type] = {"n": len(subset), "y_commit_rate":
                                  sum(r["Y_commit"] for r in subset) / len(subset) if subset else None}
        numeric = {key: sum(row["cost"][key] for row in rows)
                   for key in rows[0]["cost"] if isinstance(rows[0]["cost"][key], (float, int))}
        model_calls = {role: sum(sum(e["category"] == "charge" and e.get("stage") == role
                                    for e in row["events"]) for row in rows)
                       for role in ("executor", "controller")}
        costs = {
            "model": {**{key: value for key, value in numeric.items()
                          if key.startswith(("executor_", "controller_"))},
                      "calls": model_calls, "selector_calls": 0, "selector_decode": 0},
            "environment": {key: numeric.get(key, 0) for key in
                            ("live_steps", "spec_steps", "replay_steps", "invalid_steps", "null_steps", "reset_calls", "clone_calls")},
            "exploration": {"k_eff": [k for row in rows for k in row["k_eff"]],
                            "explored_branches": sum(len(row["branches"]) for row in rows)},
            "hardware_latency": {"wall_seconds": sum(row["wall_seconds"] for row in rows),
                                 "p50_episode_seconds": _percentile([r["wall_seconds"] for r in rows], .5),
                                 "p95_episode_seconds": _percentile([r["wall_seconds"] for r in rows], .95),
                                 "env_seconds": numeric.get("env_seconds", 0),
                                 "model_seconds": numeric.get("executor_seconds", 0) + numeric.get("controller_seconds", 0),
                                 "peak_cuda_gib": max(row["peak_cuda_gib"] for row in rows),
                                 "peak_reserved_cuda_gib": max(row["peak_reserved_cuda_gib"] for row in rows),
                                 "restore_seconds": numeric.get("restore_seconds", 0)},
            "outcomes": {"Y_commit": y, "Y_any": sum(row["Y_any"] for row in rows),
                         "budget_exhausted": sum(row["stop_reason"] == "budget_exhausted" for row in rows)},
            "offline": {"training_gpu_hours": 0, "label_generation_gpu_hours": 0,
                        "note": "Frozen inference only; no controller fitting or actor training"}}
        result[arm] = {"n": n, "y_commit_rate": y / n, "wilson_95_ci": wilson_ci(y, n),
                       "y_any_rate": sum(row["Y_any"] for row in rows) / n,
                       "oracle_any_rate": sum(row["Y_any"] for row in rows) / n,
                       "mean_all_in_cost": numeric["all_in_cost"] / n,
                       "all_in_cost": numeric["all_in_cost"], "cost_totals": numeric,
                       "six_dimensional_costs": costs, "task_types": by_type,
                       "micro_average": y / n,
                       "macro_average": sum(v["y_commit_rate"] for v in by_type.values() if v["n"]) /
                                        sum(v["n"] > 0 for v in by_type.values())}
    return result


def summarize(episodes, b_star=None, seed=20261127):
    result = {"arms": _arm_summary(episodes)}
    if b_star:
        keyed = {(row["task_id"], row["arm"]): row for row in episodes}
        tasks = sorted({row["task_id"] for row in episodes})
        if any((task, arm) not in keyed for task in tasks for arm in ("llm_dynamic", b_star)):
            raise ValueError("Incomplete paired confirmatory outcomes")
        dynamic = [keyed[task, "llm_dynamic"]["Y_commit"] for task in tasks]
        baseline = [keyed[task, b_star]["Y_commit"] for task in tasks]
        table = {"both_success": 0, "dynamic_only": 0, "b_star_only": 0, "both_fail": 0}
        for a, b in zip(dynamic, baseline):
            table[{(1, 1): "both_success", (1, 0): "dynamic_only",
                   (0, 1): "b_star_only", (0, 0): "both_fail"}[a, b]] += 1
        result.update({"paired_table": table, "selected_b_star": b_star,
                       "mcnemar_p_value": exact_mcnemar(table["dynamic_only"], table["b_star_only"]),
                       "paired_difference": sum(a - b for a, b in zip(dynamic, baseline)) / len(tasks),
                       "paired_bootstrap_95_ci": paired_bootstrap_ci(dynamic, baseline, seed)})
    return result


def select_b_star(scores):
    priority = ["entropy_branch", "invalid_backtrack", "independent_retry", "fixed_branch", "single_react"]
    if not scores or any(arm not in BASELINES for arm in scores):
        raise ValueError("Baseline pool must contain only nondynamic methods")
    return min(scores, key=lambda arm: (-scores[arm]["y_commit_rate"],
                                        scores[arm]["mean_all_in_cost"], priority.index(arm)))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    from .v2_runner import V2_STAGES
    parser.add_argument("--stage", required=True, choices=STAGES + V2_STAGES)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--executor-model")
    parser.add_argument("--controller-model")
    parser.add_argument("--cost-rates", type=Path)
    parser.add_argument("--locked-config", type=Path)
    parser.add_argument("--budget-mode", choices=("all_in", "actor_only"), default="all_in")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--max-steps-per-episode", type=int)
    parser.add_argument("--max-total-env-steps", type=int)
    parser.add_argument("--max-resets", type=int)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--raw-done-probe", type=Path)
    parser.add_argument("--previous-stage", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    return parser


def _configuration(args, rates):
    steps = args.max_steps_per_episode if args.max_steps_per_episode is not None else (12 if args.smoke else 50)
    env_steps = args.max_total_env_steps if args.max_total_env_steps is not None else (36 if args.smoke else 160)
    resets = args.max_resets if args.max_resets is not None else (3 if args.smoke else 4)
    if steps < 1 or env_steps < 1 or resets < 1:
        raise ValueError("Step/reset limits must be positive")
    # Fixed reference actor allowance in calibrated GPU seconds, equal for all methods.
    units = steps * (1024 * rates.executor["prefill"] + 96 * rates.executor["decode"]) * 2
    code_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(Path(__file__).parent.glob("*.py")) if path.name != "data_manifest.py"}
    return {"max_steps_per_episode": steps, "max_total_env_steps": env_steps, "max_resets": resets,
            "compute_units_limit": units, "budget_mode": args.budget_mode, "seed": args.seed,
            "smoke": args.smoke, "executor_model": args.executor_model, "controller_model": args.controller_model,
            "trigger_config": DEFAULT_TRIGGER_CONFIG, "max_new_tokens": 96,
            "data_manifest_sha256": hashlib.sha256(args.data_manifest.read_bytes()).hexdigest(),
            "cost_rates_sha256": stable_digest(asdict(rates)), "code_sha256": code_hashes}


ALL_PARTITIONS = ("train_smoke", "train_dev", "valid_seen", "valid_unseen", "train_sealed")
TRAIN_ISOLATED_PARTITIONS = ("train_smoke", "train_dev", "train_sealed")


def _lock_digest(payload):
    return stable_digest({"selected_b_star": payload["selected_b_star"],
                          "valid_seen_scores": payload["valid_seen_scores"],
                          "config": payload["config"],
                          "config_sha256": payload["config_sha256"]})


def _tasks(manifest_path, partitions, smoke):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("kind") != ("synthetic_smoke_v1" if smoke else "alfworld_tw_v1"):
        raise ValueError("Manifest schema/kind mismatch")
    declared = manifest.get("partitions", {})
    if not isinstance(declared, dict) or not set(ALL_PARTITIONS) <= set(declared):
        raise ValueError("Manifest missing required five-partition table")
    mode = manifest.get("group_isolation_mode", "scene_group")
    if mode not in ("scene_group", "trial_id"):
        raise ValueError(f"Unsupported group_isolation_mode: {mode}")
    by_partition, task_ids, game_hashes, train_groups = {}, set(), set(), set()
    for partition in ALL_PARTITIONS:
        entry = declared[partition]
        path = manifest_path.parent / entry["file"]
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError(f"Partition SHA-256 mismatch: {partition}")
        rows = [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
        if len(rows) != entry["count"] or not rows:
            raise ValueError(f"Partition count mismatch/empty partition: {partition}")
        groups = set()
        for row in rows:
            if row["partition"] != partition or row["task_type"] not in TASK_TYPES:
                raise ValueError("Task partition/type mismatch")
            if row["task_id"] in task_ids or row["game_sha256"] in game_hashes:
                raise ValueError("Duplicate task or game across partitions")
            task_ids.add(row["task_id"])
            game_hashes.add(row["game_sha256"])
            if smoke != row["game_file"].startswith("synthetic://"):
                raise ValueError("Synthetic tasks are restricted to smoke mode")
            if not smoke and partition in partitions:
                if hashlib.sha256(Path(row["game_file"]).read_bytes()).hexdigest() != row["game_sha256"]:
                    raise ValueError("Game SHA-256 mismatch")
            if partition in TRAIN_ISOLATED_PARTITIONS:
                groups.add(row["scene_group"] if mode == "scene_group" else row["isolation_group"])
        if partition in TRAIN_ISOLATED_PARTITIONS:
            if train_groups.intersection(groups):
                raise ValueError(f"Cross-partition training group leakage in {partition}")
            train_groups.update(groups)
        by_partition[partition] = rows
    tasks = [row for partition in partitions for row in by_partition[partition]]
    return manifest, tasks


def _leakage_audit():
    if {f.name for f in fields(NodeView)} != NODE_FIELDS:
        raise AssertionError("NodeView whitelist mismatch")
    if hasattr(NodeView, "__dict__") and "__slots__" not in NodeView.__dict__:
        raise AssertionError("NodeView must be slotted")
    return True


def run(args):
    # mkdir(exist_ok=False) is the atomic no-overwrite barrier, before any output write.
    args.output.mkdir(parents=True, exist_ok=False)
    started, episodes = time.perf_counter(), []
    status = {"status": "loading", "stage": args.stage, "budget_mode": args.budget_mode,
              "processed_episodes": 0, "target_episodes": 0, "determinism_verified": False,
              "leakage_audit_passed": False, "ledger_conserved": False, "gate_passed": False,
              "gate_reasons": [], "peak_cuda_gib": 0.0, "peak_reserved_cuda_gib": 0.0,
              "wall_seconds": 0.0, "mean_episode_seconds": 0.0, "selected_b_star": None, "error": None}
    atomic_json(args.output / "status.json", status)
    (args.output / "episodes.jsonl").touch()
    try:
        if args.stage != "preflight" and not args.cost_rates:
            raise ValueError("--cost-rates is required after preflight")
        if args.stage == "sealed_test" and not args.locked_config:
            raise ValueError("--locked-config is required for sealed_test")
        backend = AgenticModelBackend(args.executor_model, args.controller_model, smoke=args.smoke, seed=args.seed)
        rates = (backend.calibrate_cost_rates(args.output / "cost_rates.json") if args.stage == "preflight"
                 else CostRateTable.from_json(args.cost_rates, require_measured=not args.smoke))
        status.update(peak_cuda_gib=rates.peak_cuda_gib, peak_reserved_cuda_gib=rates.peak_reserved_cuda_gib)
        config = _configuration(args, rates)
        locked = None
        if args.locked_config:
            locked = json.loads(args.locked_config.read_text(encoding="utf-8"))
            if locked.get("config_sha256") != stable_digest(locked["config"]):
                raise ValueError("Locked configuration hash mismatch")
            if locked.get("lock_sha256") != _lock_digest(locked):
                raise ValueError("Locked baseline payload hash mismatch")
            if locked["config"] != config:
                raise ValueError("Runtime configuration differs from frozen baseline configuration")
            if locked["selected_b_star"] not in BASELINES or select_b_star(locked["valid_seen_scores"]) != locked["selected_b_star"]:
                raise ValueError("Invalid or inconsistent locked baseline")
            status["selected_b_star"] = locked["selected_b_star"]
        partitions = {"preflight": ["train_smoke"], "dev_calibrate": ["train_dev"],
                      "seen_lock": ["valid_seen"], "sealed_test": ["valid_unseen", "train_sealed"]}[args.stage]
        data_manifest, tasks = _tasks(args.data_manifest, partitions, args.smoke)
        defaults = {"preflight": ["single_react", "fixed_branch", "llm_dynamic"],
                    "dev_calibrate": list(ARMS), "seen_lock": list(BASELINES),
                    "sealed_test": list(dict.fromkeys(["llm_dynamic", status["selected_b_star"],
                                                        "single_react", "independent_retry"]))}
        arms = [arm.strip() for part in args.arms for arm in part.split(",")] if args.arms else defaults[args.stage]
        arms = list(dict.fromkeys(arms))
        arms_complete = (arms == defaults[args.stage])
        if not arms or any(arm not in ARMS for arm in arms):
            raise ValueError("Unknown/empty arm selection")
        if args.stage == "seen_lock" and any(arm not in BASELINES for arm in arms):
            raise ValueError("seen_lock permits only baseline methods")
        if args.stage == "sealed_test" and ("llm_dynamic" not in arms or status["selected_b_star"] not in arms):
            raise ValueError("sealed_test must include both confirmatory paired arms")
        atomic_json(args.output / "manifest.json", {"schema_version": 1, "stage": args.stage, "config": config,
                    "config_sha256": stable_digest(config), "data_manifest": str(args.data_manifest.resolve()),
                    "data_manifest_sha256": hashlib.sha256(args.data_manifest.read_bytes()).hexdigest(),
                    "kind": data_manifest["kind"], "arms": arms, "arms_override": bool(args.arms),
                    "arms_complete": arms_complete, "partitions": partitions,
                    "cost_rates": asdict(rates), "synthetic_only": args.smoke})
        status.update(status="running", target_episodes=len(tasks) * len(arms), leakage_audit_passed=_leakage_audit())
        atomic_json(args.output / "status.json", status)
        for task in tasks:
            for arm in arms:
                episode_started = time.perf_counter()
                backend.reseed(int(stable_digest([args.seed, task["task_id"]])[:15], 16))
                budget = Budget(config["compute_units_limit"], config["max_total_env_steps"], config["max_resets"])
                ledger = AgenticLedger(budget, rates, args.budget_mode, log_path=args.output / "events.jsonl",
                                       task_id=task["task_id"], arm=arm, split=task["partition"], seed=args.seed,
                                       game_sha256=task["game_sha256"], config_hash=stable_digest(config))
                adapter = AlfworldAdapter(task["game_file"], task["seed"], config["max_steps_per_episode"])
                result = TreeRunner(adapter, backend, arm, ledger,
                                    {**config, "verify_replay": args.stage == "preflight"}).run(task)
                memory = backend.memory_metrics()
                status.update(memory)
                row = {"task_id": task["task_id"], "partition": task["partition"], "task_type": task["task_type"],
                       "arm": arm, "Y_commit": result.y_commit, "Y_any": result.y_any,
                       "cost": result.cost, "events": result.events, "k_eff": result.k_eff,
                       "stop_reason": result.chosen.stop_reason, "committed_branch": result.chosen.branch_id,
                       "branches": [asdict(b) for b in result.branches],
                       "determinism_verified": result.determinism_verified,
                       "leakage_audit_passed": result.leakage_audit_passed,
                       "ledger_conserved": result.ledger_conserved,
                       "wall_seconds": time.perf_counter() - episode_started, **memory}
                episodes.append(row)
                with (args.output / "episodes.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    handle.flush()
                status.update(processed_episodes=len(episodes), wall_seconds=time.perf_counter() - started,
                              mean_episode_seconds=sum(r["wall_seconds"] for r in episodes) / len(episodes),
                              ledger_conserved=all(r["ledger_conserved"] for r in episodes),
                              determinism_verified=(all(r["determinism_verified"] for r in episodes)
                                                    if args.stage == "preflight" else
                                                    all(r["determinism_verified"] for r in episodes
                                                        if any(k > 0 for k in r["k_eff"]))))
                atomic_json(args.output / "status.json", status)
        summary = summarize(episodes, seed=args.seed)
        summary.update(stage=args.stage, budget_mode=args.budget_mode, synthetic_only=args.smoke,
                       arms_override=bool(args.arms), arms_complete=arms_complete)
        if args.stage == "preflight":
            atomic_json(args.output / "preflight_receipt.json", {key: status[key] for key in
                        ("peak_cuda_gib", "peak_reserved_cuda_gib", "mean_episode_seconds",
                         "determinism_verified", "leakage_audit_passed", "ledger_conserved")})
        elif args.stage == "dev_calibrate":
            headroom = (max(s["y_any_rate"] for s in summary["arms"].values()) - summary["arms"]["single_react"]["y_commit_rate"]
                        if "single_react" in summary["arms"] else None)
            atomic_json(args.output / "dev_calibration.json", {"config": config, "config_sha256": stable_digest(config),
                        "trigger_config": config["trigger_config"], "oracle_headroom": headroom,
                        "oracle_headroom_warning": ("single_react absent; headroom unavailable" if headroom is None else
                                                    "Limited observed search headroom; diagnostic only" if headroom < .05 else None),
                        "arms": summary["arms"], "arms_complete": arms_complete})
        elif args.stage == "seen_lock":
            status["selected_b_star"] = select_b_star(summary["arms"])
            lock_payload = {"selected_b_star": status["selected_b_star"],
                            "valid_seen_scores": summary["arms"], "frozen_at": datetime.now(timezone.utc).isoformat(),
                            "config": config, "config_sha256": stable_digest(config), "arms_complete": arms_complete}
            lock_payload["lock_sha256"] = _lock_digest(lock_payload)
            atomic_json(args.output / "locked_b_star.json", lock_payload)
        else:
            for partition in ("valid_unseen", "train_sealed"):
                summary[partition] = summarize([r for r in episodes if r["partition"] == partition], status["selected_b_star"], args.seed)
            summary["combined_confirmatory"] = summarize(episodes, status["selected_b_star"], args.seed)
        status["gate_passed"] = (status["determinism_verified"] and status["leakage_audit_passed"]
                                 and status["ledger_conserved"] and status["processed_episodes"] == status["target_episodes"])
        status["gate_reasons"] = [] if status["gate_passed"] else ["Engineering audit or episode count failed"]
        status.update(status="completed" if status["gate_passed"] else "failed", wall_seconds=time.perf_counter() - started)
        summary.update(gate_passed=status["gate_passed"], selected_b_star=status["selected_b_star"])
        atomic_json(args.output / "summary.json", summary)
        atomic_json(args.output / "status.json", status)
        return 0 if status["gate_passed"] else 1
    except Exception as exc:
        status.update(status="failed", gate_passed=False, error=f"{type(exc).__name__}: {exc}",
                      gate_reasons=[str(exc)], wall_seconds=time.perf_counter() - started)
        atomic_json(args.output / "status.json", status)
        atomic_json(args.output / "summary.json", {"stage": args.stage, "gate_passed": False, "error": status["error"]})
        if not (args.output / "manifest.json").exists():
            atomic_json(args.output / "manifest.json", {"stage": args.stage, "incomplete": True})
        return 1


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        from .v2_runner import V2_STAGES, run_v2
        if args.stage in V2_STAGES:
            return run_v2(args)
        return run(args)
    except FileExistsError:
        print(f"Refusing to overwrite existing output: {args.output}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
