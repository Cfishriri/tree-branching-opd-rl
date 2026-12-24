import json, math, random
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"C:\Users\23008\orca\workspaces\orca-workspace\实验\reports\l0_vs_d0_forensics_20261225")
l0 = json.loads((ROOT / "pro6000_l0.json").read_text(encoding="utf8"))
ds = json.loads((ROOT / "shared_d0_s0.json").read_text(encoding="utf8"))

lines = []
def log(s=""):
    print(s)
    lines.append(s)

# 1. Exact paired comparison on matched (panel, qid, rep) keys available in L0.early (29/36 blocks = 1160)
l0_map = {(r["panel"], r["qid"], r["rep"]): r for r in l0["records"]}
d0_map = {(r["panel"], r["qid"], r["rep"]): r for r in ds["d0_early"]["records"]}
s0_map = {(r["panel"], r["qid"], r["rep"]): r for r in ds["s0_aime16"]["records"]}
keys = sorted(set(l0_map) & set(d0_map) & set(s0_map))

log(f"=== 1. EXACT PAIRED EVALUATION ON {len(keys)} MATCHED (panel, qid, rep) REQUESTS (r09 zero-error grader) ===")
for panel in ("aime24", "aime25", "aime26", "ALL"):
    pkeys = [k for k in keys if panel == "ALL" or k[0] == panel]
    n = len(pkeys)
    s_ok = sum(s0_map[k]["ok"] for k in pkeys)
    d_ok = sum(d0_map[k]["ok"] for k in pkeys)
    l_ok = sum(l0_map[k]["ok"] for k in pkeys)
    s_tr = sum(s0_map[k]["trunc"] for k in pkeys)
    d_tr = sum(d0_map[k]["trunc"] for k in pkeys)
    l_tr = sum(l0_map[k]["trunc"] for k in pkeys)
    s_tk = sum(s0_map[k]["n_tok"] for k in pkeys) / n
    d_tk = sum(d0_map[k]["n_tok"] for k in pkeys) / n
    l_tk = sum(l0_map[k]["n_tok"] for k in pkeys) / n
    log(
        f"  {panel:6s} (n={n:4d}): "
        f"S0={100*s_ok/n:5.2f}% ({s_ok:3d}, tr={100*s_tr/n:4.1f}%, tok={s_tk:5.0f}) | "
        f"D0={100*d_ok/n:5.2f}% ({d_ok:3d}, tr={100*d_tr/n:4.1f}%, tok={d_tk:5.0f}) | "
        f"L0={100*l_ok/n:5.2f}% ({l_ok:3d}, tr={100*l_tr/n:4.1f}%, tok={l_tk:5.0f}) | "
        f"L0-D0={100*(l_ok-d_ok)/n:+5.2f}pp | L0-S0={100*(l_ok-s_ok)/n:+5.2f}pp"
    )

# Paired bootstrap over questions (cluster bootstrap by (panel, qid))
by_q = defaultdict(list)
for k in keys:
    by_q[(k[0], k[1])].append(k)
qlist = sorted(by_q)
rng = random.Random(42)
diffs_ld, diffs_ds, diffs_ls = [], [], []
for _ in range(5000):
    sample = [rng.choice(qlist) for _ in range(len(qlist))]
    n_tot = sum(len(by_q[q]) for q in sample)
    l_sum = sum(l0_map[k]["ok"] for q in sample for k in by_q[q])
    d_sum = sum(d0_map[k]["ok"] for q in sample for k in by_q[q])
    s_sum = sum(s0_map[k]["ok"] for q in sample for k in by_q[q])
    diffs_ld.append(100 * (l_sum - d_sum) / n_tot)
    diffs_ds.append(100 * (d_sum - s_sum) / n_tot)
    diffs_ls.append(100 * (l_sum - s_sum) / n_tot)
for name, arr in [("L0 - D0", diffs_ld), ("D0 - S0", diffs_ds), ("L0 - S0", diffs_ls)]:
    arr.sort()
    p_pos = sum(x > 0 for x in arr) / len(arr)
    log(f"  Question-clustered bootstrap {name}: median={arr[2500]:+.2f}pp, 95%CI=[{arr[125]:+.2f}, {arr[4875]:+.2f}]pp, P(>0)={p_pos:.3f}")

# Per-question biggest L0 vs D0 divergences
q_deltas = []
for (p, qid), ks in by_q.items():
    n = len(ks)
    ls = sum(l0_map[k]["ok"] for k in ks)
    ds_ = sum(d0_map[k]["ok"] for k in ks)
    ss = sum(s0_map[k]["ok"] for k in ks)
    q_deltas.append((ls - ds_, p, qid, n, ss, ds_, ls))
q_deltas.sort()
log("\n  Biggest L0 < D0 losses (top 10 questions):")
for d, p, qid, n, ss, ds_, ls in q_deltas[:10]:
    log(f"    {qid:10s} (n={n:2d}): S0={ss:2d} D0={ds_:2d} L0={ls:2d} (L0-D0={d:+d})")
log("  Biggest L0 > D0 wins (top 10 questions):")
for d, p, qid, n, ss, ds_, ls in q_deltas[-10:][::-1]:
    log(f"    {qid:10s} (n={n:2d}): S0={ss:2d} D0={ds_:2d} L0={ls:2d} (L0-D0={d:+d})")

# 2. Training dynamics Step 1..100 (D0 vs L0)
log("\n=== 2. TRAINING DYNAMICS COMPARISON (STEPS 1..100: D0 vs L0) ===")
d_steps = {int(k): v for k, v in ds["d0_steps"].items() if int(k) <= 100}
l_steps = {int(k): v for k, v in l0["steps"].items() if int(k) <= 100}
sample_keys = sorted(set(l_steps[1].keys()) | set(d_steps[1].keys()))
log(f"  Logged step metric keys: {sample_keys}")

def stats(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return "empty"
    s = sorted(vals)
    return f"mean={sum(vals)/len(vals):.4g} med={s[len(s)//2]:.4g} p90={s[int(0.9*len(s))]:.4g} max={s[-1]:.4g} min={s[0]:.4g}"

for m in sorted(sample_keys):
    if m in ("arm", "step", "committed", "training_eta", "world_size", "export_s", "rollout_s", "update_audit_s", "wall_s", "peak_allocated", "peak_reserved", "free_bytes"):
        continue
    dv = [d_steps[i].get(m) for i in range(1, 101) if i in d_steps]
    lv = [l_steps[i].get(m) for i in range(1, 101) if i in l_steps]
    if all(isinstance(x, (int, float)) for x in dv if x is not None) and any(x is not None for x in lv):
        log(f"  {m:24s} | D0: {stats(dv)}")
        log(f"  {'':24s} | L0: {stats(lv)}")

log("\n  Trajectory snapshots (Step 1, 10, 20, 30, 50, 75, 100):")
for s in (1, 5, 10, 20, 30, 40, 50, 60, 75, 90, 100):
    ds_ = d_steps.get(s, {})
    ls_ = l_steps.get(s, {})
    log(
        f"    step={s:3d} | "
        f"D0: gnorm={ds_.get('grad_norm',0):.3f} alpha={ds_.get('alpha',0):.3f} kl={ds_.get('kl', ds_.get('kl_mean', 0)):.4f} tok={ds_.get('global_tokens',0)} | "
        f"L0: gnorm={ls_.get('grad_norm',0):.3f} alpha={ls_.get('alpha',0):.3f} kl={ls_.get('kl', ls_.get('kl_mean', 0)):.4f} tok={ls_.get('global_tokens',0)}"
    )

# Inspect scale4 & grad_norm spikes in L0
log("\n=== 3. SCALE4 CALIBRATION & L0 GRAD_NORM SPIKES ===")
log("  scale4.json: " + json.dumps(l0["scale4"], sort_keys=True))
l_gnorms = sorted([(l_steps[i].get("grad_norm", 0), i) for i in l_steps], reverse=True)
d_gnorms = sorted([(d_steps[i].get("grad_norm", 0), i) for i in d_steps], reverse=True)
log("  Top 10 L0 grad_norm steps: " + str([(i, round(g, 3)) for g, i in l_gnorms[:10]]))
log("  Top 10 D0 grad_norm steps: " + str([(i, round(g, 3)) for g, i in d_gnorms[:10]]))
log(f"  Count L0 grad_norm > 5.0: {sum(g > 5.0 for g, _ in l_gnorms)}/100; > 10.0: {sum(g > 10.0 for g, _ in l_gnorms)}/100")
log(f"  Count D0 grad_norm > 5.0: {sum(g > 5.0 for g, _ in d_gnorms)}/100; > 10.0: {sum(g > 10.0 for g, _ in d_gnorms)}/100")

# 4. Dynamic OT Audits (Step 0, 50, 100 for D0 vs L0)
log("\n=== 4. DYNAMIC OT AUDITS (STEP 0, 50, 100: D0 vs L0) ===")
for src in ("fixed_cal", "on_policy"):
    log(f"\n  --- Source: {src} ---")
    for step in (0, 50, 100):
        k = f"{src}-{step}"
        da = ds["d0_audits"].get(k, {})
        la = l0["audits"].get(k, {})
        scalar_keys = [x for x in sorted(set(da) | set(la)) if not isinstance(da.get(x, la.get(x)), (list, dict))]
        log(f"    Step {step:3d}:")
        for sk in scalar_keys:
            if sk in ("arm", "step", "trajectory_source", "trajectories", "expected_trajectories"):
                continue
            log(f"      {sk:32s} | D0={da.get(sk)} | L0={la.get(sk)}")
        # Also check nested summary dicts if any
        for dk in sorted(set(da) | set(la)):
            if isinstance(da.get(dk), dict) or isinstance(la.get(dk), dict):
                d_sub = da.get(dk, {})
                l_sub = la.get(dk, {})
                if isinstance(d_sub, dict) and isinstance(l_sub, dict):
                    sub_scalars = [x for x in sorted(set(d_sub) | set(l_sub)) if not isinstance(d_sub.get(x, l_sub.get(x)), (list, dict))]
                    if sub_scalars:
                        log(f"      [{dk}]:")
                        for sk in sub_scalars:
                            log(f"        {sk:30s} | D0={d_sub.get(sk)} | L0={l_sub.get(sk)}")

(ROOT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
log("\nSaved summary to " + str(ROOT / "summary.txt"))
