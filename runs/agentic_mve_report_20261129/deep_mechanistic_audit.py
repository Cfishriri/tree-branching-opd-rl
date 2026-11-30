import collections
import json
from pathlib import Path

repo = Path(r"C:\Users\23008\orca\workspaces\orca-workspace\实验")
raw_dir = repo / "runs/agentic_mve_report_20261129/raw_remote"
out_dir = repo / "runs/agentic_mve_report_20261129"
bundle = json.loads((raw_dir / "all_three_runs_bundle.json").read_text(encoding="utf-8"))

deep = {}
for rname, rdata in bundle.items():
    r_deep = {}
    for st_name, sdata in rdata.get("stages", {}).items():
        eps = sdata.get("episodes_slim", [])
        if not eps:
            continue
        by_arm = collections.defaultdict(list)
        for e in eps:
            by_arm[e["arm"]].append(e)
        st_deep = {}
        for arm, rows in by_arm.items():
            n = len(rows)
            stops = dict(collections.Counter(r["stop_reason"] for r in rows))
            keff_flat = [k for r in rows for k in (r.get("k_eff") or [])]
            keff_dist = dict(collections.Counter(keff_flat))
            # Budget utilization ratios if config exists
            cfg = (sdata.get("manifest.json") or {}).get("config", {})
            comp_lim = cfg.get("compute_units_limit", 1.0)
            step_lim = cfg.get("max_total_env_steps", 160)
            rst_lim = cfg.get("max_resets", 4)
            comp_util = [r["cost"]["charged_compute_units"] / comp_lim for r in rows]
            step_util = [r["cost"]["env_steps"] / step_lim for r in rows]
            rst_util = [r["cost"]["reset_calls"] / rst_lim for r in rows]
            ctrl_share = [
                (r["cost"]["controller_compute_units"] / r["cost"]["all_in_cost"])
                if r["cost"]["all_in_cost"] > 0 else 0.0
                for r in rows
            ]
            # Task type breakdown
            tt_map = {}
            for tt in sorted({r["task_type"] for r in rows}):
                sub = [r for r in rows if r["task_type"] == tt]
                tt_map[tt] = {
                    "n": len(sub),
                    "y_commit": sum(r["Y_commit"] for r in sub),
                    "y_commit_rate": round(sum(r["Y_commit"] for r in sub) / len(sub), 4),
                    "y_any": sum(r["Y_any"] for r in sub),
                    "y_any_rate": round(sum(r["Y_any"] for r in sub) / len(sub), 4),
                }
            st_deep[arm] = {
                "n": n,
                "stop_reasons": stops,
                "keff_distribution": keff_dist,
                "mean_compute_utilization_pct": round(100.0 * sum(comp_util) / n, 2),
                "mean_env_steps_utilization_pct": round(100.0 * sum(step_util) / n, 2),
                "mean_resets_utilization_pct": round(100.0 * sum(rst_util) / n, 2),
                "mean_controller_share_of_all_in_pct": round(100.0 * sum(ctrl_share) / n, 2),
                "mean_invalid_steps": round(sum(r["cost"]["invalid_steps"] for r in rows) / n, 2),
                "mean_null_steps": round(sum(r["cost"]["null_steps"] for r in rows) / n, 2),
                "mean_live_steps": round(sum(r["cost"]["live_steps"] for r in rows) / n, 2),
                "mean_spec_steps": round(sum(r["cost"]["spec_steps"] for r in rows) / n, 2),
                "mean_replay_steps": round(sum(r["cost"]["replay_steps"] for r in rows) / n, 2),
                "mean_executor_prefill": round(sum(r["cost"]["executor_prefill"] for r in rows) / n, 1),
                "mean_executor_cached": round(sum(r["cost"]["executor_cached"] for r in rows) / n, 1),
                "mean_executor_decode": round(sum(r["cost"]["executor_decode"] for r in rows) / n, 1),
                "mean_controller_prefill": round(sum(r["cost"]["controller_prefill"] for r in rows) / n, 1),
                "mean_controller_decode": round(sum(r["cost"]["controller_decode"] for r in rows) / n, 1),
                "task_types": tt_map,
            }
        # Union Y_any across ALL arms on this stage (true multi-arm empirical search ceiling!)
        by_task = collections.defaultdict(list)
        for e in eps:
            by_task[e["task_id"]].append(e)
        any_arm_solved = sum(any(x["Y_any"] == 1 for x in rs) for rs in by_task.values())
        any_arm_committed = sum(any(x["Y_commit"] == 1 for x in rs) for rs in by_task.values())
        r_deep[st_name] = {
            "n_unique_tasks": len(by_task),
            "union_y_any_across_all_arms": any_arm_solved,
            "union_y_any_rate": round(any_arm_solved / len(by_task), 4),
            "union_y_commit_across_all_arms": any_arm_committed,
            "union_y_commit_rate": round(any_arm_committed / len(by_task), 4),
            "arms": st_deep,
        }
    deep[rname] = r_deep

(out_dir / "deep_mechanistic_audit.json").write_text(json.dumps(deep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

for rname, rd in deep.items():
    print(f"=== {rname} ===")
    for st, sd in rd.items():
        print(f"  Stage {st}: unique_tasks={sd['n_unique_tasks']} union_Y_any={sd['union_y_any_across_all_arms']} ({sd['union_y_any_rate']*100:.1f}%)")
        for arm, ad in sd["arms"].items():
            print(f"    {arm:18s}: comp_util={ad['mean_compute_utilization_pct']:5.1f}% step_util={ad['mean_env_steps_utilization_pct']:5.1f}% "
                  f"rst_util={ad['mean_resets_utilization_pct']:5.1f}% ctrl_share={ad['mean_controller_share_of_all_in_pct']:5.1f}% "
                  f"keff={ad['keff_distribution']} stops={ad['stop_reasons']}")
