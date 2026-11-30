# Utility-guided RL, 2026-11-26

Update: v1 engineering preflight stopped on `KeyError: reward` before any actor training. `Verification.reward` is a computed property and was missing from `asdict`. The corrected engine explicitly exports it; new non-smoke tests exercise the real symbolic verifier through evaluation and training. v1 artifacts stay unchanged. The corrected run/release suffix is `20261126_v2`; use its plan/status for current execution. Original startup estimates below are historical, not current completion predictions.

The user removed the assistant-created 15% mixed-node launch threshold. Historical G2 decisions are retained; this batch does not use them for eligibility. Numeric, verifier, lock, identity, and exact-budget correctness checks remain.

Source: `w2s/hard_math_rl.py`, `w2s/utility_scorer.py`, `scripts/rl_batch_supervisor.py`, `w2s/hard_math_rl_plot.py`. Server release: `/root/blockdata/w2s_mvp/releases/hard_math_rl_utility_20261126_v1`. Outputs: `/root/blockdata/w2s_mvp/runs/hard_math_rl_utility_20261126_v1`.

All 511 labeled nodes, including all-correct/all-wrong, enter the scorer's question-separated train/validation/development holdout. Success head: unweighted soft-label BCE on m/4. Utility head: unweighted soft-label BCE on u=4*p_hat*(1-p_hat); separate weighted-head ablation uses w=1+u. For m=0,1,2,3,4, utility is 0,.75,1,.75,0 and ablation weights are 1,1.75,2,1.75,1. These noisy empirical utility values are not success probabilities or measured training gains. For four independent binary draws E[u|p]=3*p*(1-p), so even its scale differs from the population 4*p*(1-p).

The 14B actor correctness reward remains binary and group weight remains1. Sampling and optimization use FP32 arithmetic, new samples and their actual recorded behavior log-probabilities. No BF16 historical denominator is reused or relabeled. Four same-parent fresh siblings use suffix-only clipped GRPO; main rollout cost is charged but it is not mixed into the sibling group. Before every optimizer step, enforce finite values, p99 absolute log-probability difference<=.02, maximum<=.10, and no initial ratio clipping. Preserve raw batches on failure and stop, with no automatic retry.

Four single-seed arms: grpo, random, entropy, utility. Each receives524288 training generation tokens; development256 at0/262144/524288; complete sealed original-test2706 only after training at the fixed final checkpoint. This is the first empirical comparison, not evidence of superiority or a multi-seed confidence statement.

GPU0 first executes utility co-resident32768-token engineering preflight with8 development questions. Valid finite optimizer updates are needed to validate the training path; no minimum mixed-rate is imposed. On successful exit and exact-budget/numeric acceptance, GPU0 starts grpo then entropy; GPU1 starts utility then random. Each child independently claims the existing GPU UUID lock and rechecks actual idle status. The user waived the initial ten-minute wait. `STOP` at batch/lane level prevents future dispatch and lets an active job finish.

Separate preparation costs:873576 label-generation tokens,212960 frozen3B feature-forward tokens,12.546 seconds CPU utility fit/holdout evaluation; no new generation or actor updates during fitting. Runtime `weak_forward_tokens` and `scoring_seconds` record online scorer cost; evaluation and optimization forward counts are separate from exact training generation. Equal generated tokens do not imply equal FLOPs.

Automatic per-arm plots use measured development metrics only: accuracy vs training generation tokens, train+evaluation generated tokens, and wall-clock seconds. Sealed-test summaries are separate. Batch comparison command after all arms finish:

```bash
cd /root/blockdata/w2s_mvp/releases/hard_math_rl_utility_20261126_v1
/root/blockdata/w2s_mvp/.venv/bin/python -m w2s.hard_math_rl_plot --root /root/blockdata/w2s_mvp/runs/hard_math_rl_utility_20261126_v1/arms
```

Linux acceptance:111 tests passed. Pinned plan has86 assets; local `plan.json` and `launch_receipt.json` preserve hashes and launch estimates. Startup15:23:06 Beijing, actual worker dispatch15:24:15; initial estimated preflight finish15:39–16:13. Formal per-arm provisional6–18 hours includes full final evaluation and must be revised from measured FP32 throughput. Latest confirmed state belongs in `latest_check.txt` and `STATE.md`; these estimates are not completion claims.
