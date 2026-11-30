# Queue coordination takeover

Workday: 2026-11-25. Server verification continues into 2026-11-26 Beijing time. User asked GPT to take over the offline Gemini coordinator and ensure the approved queue proceeds.

Observed at2026-11-26 01:29 Beijing: queue PID15125 is alive, imports w2s.gate_queue from the v3 release, holds the shared queue.lock, and reports waiting without an error. All four GPUs have other tasks; no experiment child has started. Launch receipt alone was not treated as proof: process cwd, module, PID, live state, strict idle settings and flock conflict were checked. Local proof is runs/queue_takeover_20261125_v3/verified_queue.json; state_snapshot.json is a saved observation, not a live local monitor.

## Locked scope

- New server SSH34591, hostname cs-c58a3-afbe0-server. Every new file/cache/temp/log/output is under /root/data2/w2s_mvp. Existing shared model files are read-only.
- Immutable code: releases/gate_ready_20261125_v3. Project root remains the shared lock/cache/output root; code_dir, subprocess cwd and PYTHONPATH all point to this release.
- Queue sequence: BF16/SDPA fixed-action log-prob diagnostic with gradient comparison, contract-B G1 (200 independent train-side questions), then contract-B G2 (128 other questions, up to two uniform nodes and four fresh siblings per node). No train job.
- Response cap2048, seed20261125, candidate rule step_gap32_v1, pinned MATH revision21a5633873b6a120296cce3e2df9d5550074f4a3. No sealed-test outputs are generated. Maximum new tokens: G1 409600; G2 2359296; audit0. These are caps, not fixed training budgets or predicted use.
- Every stage waits afresh for observed idle strictly greater than600 seconds, polling15 seconds. A800 must have zero compute processes, used memory<=256 MiB, free>=24576 MiB and utilization<=2%. No immediate-start override is used.
- Failed/missing probe gate stops the queue; failures have no automatic retry. An audit that completes but leaves formal_training_ready=false may permit the explicitly configured frozen probes, and cannot permit training.
- The Linux-only CPU report scope is frozen probes only. check_plan rejects any train job using it, regardless of a later audit flag. The original cross-platform G0 blocked conclusion is preserved; Windows OS-level file/network isolation remains unavailable.
- G1 accuracy outside35%-75% is a warning; the frozen G2 diagnosis is allowed to measure actual mixed opportunity. Probe gates are engineering/data checks, not formal-training or efficacy acceptance.

## Evidence

- Local full suite before the final scope guard:208 passed/12 platform skips. Final queue targeted suite:43 passed.
- v3 server full CPU suite:220 passed/1 platform skip,37.87 seconds pytest time. Linux sandbox self-test confirms default-deny seccomp and512 MiB limit. Real inherited-FD/flock test is included.
- Both new-release synthetic CPU probes complete with zero optimizer updates and intentionally fail formal gates. They establish plumbing only.
- The unchanged verifier/data/candidate source hashes match the prior full12500-gold census. Every A/B partition hash/count/split is checked, with disjoint question hashes. Unsupported gold grammar is excluded, and no unresolved worker timeout/unknown is accepted.
- All8 model shards, index/config/generation config and tokenizer files are hashed. The actual snapshot and four-group/16-suffix audit input are checked; suffix count3267 and cached-logprob lengths/finite values agree.
- Server CPU evidence: runs/queue_takeover_20261125_cpu_v3/{cpu_results.json,linux_g0_report.json,assets.json}; package/source manifest is in the immutable release. Local source/package evidence: runs/queue_takeover_20261125_v3/.
- v2 packaging failed before GPU admission because monitor/gpu_monitor.py was omitted from the CPU test package. v2 is preserved, never used for a production plan. v3 includes monitor Python modules and excludes credential/config files.
- Independent read-only review found no blocking defect in the final deployment binding, locks, output/cache preservation or frozen-only guard. Detached PID and waiting state were subsequently verified as recorded above.

## Expected runtime and operations

The audit uses a conservative historical estimate (3267 suffixes in137.76 seconds in a different four-question diagnostic, adjusted for replay controls): approximately8-27 minutes after actual GPU launch, including estimated loading overhead. This is not same-configuration measured throughput. G1/G2 have no direct throughput reference: launch events explicitly record pending_first_samples and no fabricated finish date. Reserve hours, then estimate from actual question progress. Every launch event records start/finish-range timestamps in Asia/Shanghai when a reference is supplied. Queue wait is unknown and separate.

Queue path after preparation: /root/data2/w2s_mvp/runs/hard_math_gates_20261125_v3. Inspect queue/state.json, queue/events.jsonl and the active job log. Create queue/STOP to finish the active child then stop; it does not terminate someone else's process. Do not rerun the launcher against an existing launch receipt or reuse experiment output directories.

## Learning entry

Core concept: a manifest must bind the code actually imported by the child, not just the files that were reviewed. Read gate_queue.check_plan -> execution_env -> subprocess.Popen. Optional scratch exercise: change code_dir outside the project and predict which check refuses it; run the existing path-escape test. This records exposure only; no independent user exercise or mastery has been demonstrated.
