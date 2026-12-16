# W2S Pilot vLLM r01 Implementation Plan

**Goal:** Measure transfer and truncation using read-only r02 checkpoints. No training, no GPU work before coordinator handoff.

**Architecture:** Use a fresh run/release, immutable inputs, one inherited GPU lease per worker, one report writer. Use existing exact prompt/anchor code and sandbox. Keep raw token records separate from small paired-score summaries.

**Stack:** Python, PyTorch, PEFT, vLLM 0.11.0 V1, math_verify, Linux flock. No shared environment updates.

## Global constraints

`w2s_pilot_vllm_20261216_r01`, `/root/data2/w2s_mvp`, offline runtime, job-local scratch, atomic files. No mutation of r02. Coordinator alone executes the managed one-card-at-a-time handoff. No retry or termination upon observation of a foreign PID.

## Steps

- [ ] `tests/test_w2s_pilot.py`: cover exact prefix, EOS, masks, merge equivalence, causal metrics, paired-only aggregation, handoff and STOP.
- [ ] `w2s/w2s_pilot/{common,assets,backend}.py`: freeze 30+33 inputs, seeded blocks and token contract, CPU merge and single-process vLLM.
- [ ] `w2s/w2s_pilot/{jobs,latent,report}.py`: implement frozen panels, causal S0 trajectory analysis, staged continuation, blockwise 2026 evaluation and reports.
- [ ] `scripts/w2s_pilot_vllm_queue.py`, `scripts/wake_w2s_pilot_vllm_r01.sh`: simulate leases, blocked dependencies and staggered shutdown, guard remote CPU preflight.
- [ ] Run only the pilot pytest module and pyflakes. Sync scoped Git objects with `scripts/sync_git.py --version w2s-pilot-vllm-r01`, verify the release and CPU-only dry-run, record the receipt in `tmp/`.
