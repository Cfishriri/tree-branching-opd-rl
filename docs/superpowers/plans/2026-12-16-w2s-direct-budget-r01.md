# W2S Direct-OPD budget r01 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether adding relational RL deltas improves long-horizon accuracy over D and the untrained student, under the training budget of arXiv:2607.05394v2, Table 3 and the short-prefix hypothesis in section 4.2.

**Architecture:** One resident single-GPU vLLM engine per training arm. Roll out the entire on-policy batch with current merged projections, accumulate gradients over microbatches, update exactly once, then replace projections from frozen base plus current LoRA. Run milestone inference only after releasing training state.

**Tech Stack:** PyTorch, Qwen3-4B, DeepSeek-R1-Distill-Qwen-1.5B / JustRL-1.5B, PEFT, vLLM 0.11.0, pytest, pyflakes, Bash.

## Global Constraints

`w2s_direct_budget_20261216_r01` under `/root/data2/w2s_mvp` on :34591. Four dynamic UUID leases, staggered exits, no preemption, no automatic retries, no GPU/NVML in dry-run, offline immutable assets. Git sync before release. Inline execution, coordinator launches.

## 1. Budget and policy identity

- [ ] In `tests/test_w2s_direct.py` test 64 distinct questions x 4 independent seeds x 2,048 max tokens x 300 updates (157,286,400 maximum per arm), token-budget independence, one step after all microbatches, PEFT merge equivalence and replacement without stale KV or accumulation.
- [ ] In `w2s/w2s_delta/engine.py` allow update-based progress without changing the old token schedule. In `w2s/w2s_pilot/direct.py` implement persistent vLLM sampling, checkpoint/reload, and D, CR, CA, B using existing objectives, bridge and calibration. Log actual lengths, EOS, gradients, signal, throughput and memory. No answer fields in train.
- [ ] Use matching training budgets, not a claim of exact replication: retain local LoRA r32, AdamW, warmup/cosine, existing adaptive KL (D/CR/CA), shared-byte mask, student top-16. B has no output objective. Training temperature/top-p 1/1.

## 2. Evaluation and scheduler

- [ ] Fresh Dev-256 and MATH-500 only, 31,744 answer tokens, paired seeds, strict primary/legacy secondary, budget curves. Start D and CR first; fill remaining slots with W+, W0 then CA and B, evaluate S0 before CA changes weights. Steps 40/100/200 exploratory, step 300 final. Keep latest optimizer state and small milestone adapters only.
- [ ] `w2s/w2s_pilot/direct_report.py`: report by question paired bootstrap 95% CI, wins/losses and truncation. Primary contrast CR-D on MATH-500, Dev as development; report CR-S0 and D-S0 to distinguish recovery from positive transfer, CA-D and B-D as controls. Report W+ vs W0 and W+ vs S0 before interpreting specialist transfer vs strict W2S. One training seed; CIs do not quantify training variance. No automatic efficacy stops.
- [ ] `scripts/w2s_direct_queue.py`, `scripts/w2s_wave2_queue.py`, `scripts/wake_w2s_direct_r01.sh`: reuse tested same-card handoff, UUID safety and offline environment. Only release one job per handoff; foreign PID warning only.

## 3. Acceptance

- [ ] Run targeted pytest and pyflakes, sync isolated allowlist via `scripts/sync_git.py --version w2s-direct-budget-r01`, verify pushed Git objects and release hashes.
- [ ] `w2s/w2s_pilot/direct_preflight.py`: verify offline assets, real sampler, hot-update interface, schedule, masks, contexts and no CUDA/NVML/run. Save JSON, timing assumptions, launch/health/logs/stop in `tmp/w2s_direct_budget_20261216_r01_receipt.md`; notify coordinator. Measure actual speed and memory on first live step.
