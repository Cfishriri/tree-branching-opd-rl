# Idle GPU Experiment Queue Implementation Plan

**Goal:** Prepare the real-model MVP on SSH port 34591 and run a server-side queue that starts a job only after the same GPU has been observed idle for more than 600 seconds.

**Architecture:** Isolated project under /root/data2/w2s_mvp, pinned Python environment and offline model/data inputs. A standard-library queue polls NVIDIA every 15 seconds, tracks GPU UUIDs, rechecks immediately before launching, runs one job at a time and persists status/logs. GPU work begins only through the ten-minute gate.

**Constraints:** Do not stop existing workloads or change their environments. Use an exclusive queue lock and per-GPU advisory locks for our own workers; these cannot reserve GPUs against unrelated schedulers. Missing metrics, query errors, long sampling gaps and non-idle samples reset the timer. Stop on failed validation; never silently retry a training output. No SSH credentials deployed.

## Tasks

- [x] Inspect remote Python, disk, instructions, models, network and dataset availability; create isolated directory/environment.
- [x] Prepare local dataset loading and artifact identity; verify tokenizers and all required assets on CPU.
- [x] Implement queue state, monotonic idle timing, final recheck, locks, detached launch and per-job output validation.
- [x] Queue weak-model preflight (8192 tokens), then grpo/random/weak pilot (65536 tokens each, seed 42, eval 32 every 32768). Fail closed if preflight has no actual update or weak branching.
- [x] Test exact timing boundary, brief activity, unknown GPU metrics, gaps, GPU identity, failed jobs and duplicate launch exclusion with synthetic commands; run current training tests and CPU tiny-model smoke.
- [x] Upload verified source; install pinned dependencies; prepare data/model hashes; save deployment manifest.
- [x] Start the real queue detached with idle threshold 600 seconds and polling 15 seconds. Verify PID, waiting state, heartbeat and launch configuration.
- [x] Document status, logs, stopping the queue and evidence boundaries; update STATE.md.

Deployment evidence: docs/QUEUE_DEPLOYMENT.md. Server uses tested Torch 2.8.0 runtime preset; local original remains 2.6.0. Real GPU training is pending the production idle gate, not claimed as verified.
