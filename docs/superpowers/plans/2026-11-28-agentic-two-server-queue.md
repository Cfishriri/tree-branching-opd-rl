# Agentic Two-Server Queue Implementation Plan

> **For agentic workers:** Execute inline with review checkpoints. Use the requesting-code-review skill for an independent read-only review before production deployment.

**Goal:** Deploy the frozen ALFWorld experiment on the old server and let the first eligible single GPU on either server claim the complete four-stage run exactly once.

**Architecture:** A small standard-library TCP authority on the new server durably records one experiment owner. Both supervisors keep the existing per-GPU UUID locks and strict idle admission, and request the permanent claim immediately before the first child launch. The winning server runs all four stages, keeping measured cost rates on the same hardware; the other supervisor exits without launching. No expiring leases or automatic failover.

**Tech Stack:** Existing Python supervisors, standard-library socketserver/HMAC/flock, project-local virtual environments, existing SSH/SFTP deployment.

## Global Constraints

- New host `cs-c58a3-afbe0-server`, SSH34591: all project writes under `/root/data2/w2s_mvp`.
- Old host `cs-d225a-8d1f2-server`, SSH32186: all project writes under `/root/blockdata/w2s_mvp`.
- Keep every historical STOP and all existing outputs. Never interrupt an active GPU child.
- One A800, continuously idle strictly >600 seconds, processes empty, used <=256 MiB, utilization <=2%, free >=65536 MiB; retain final checks and peak-memory margin.
- No changes to task partitions, seed, model pair, budgets, arms, rewards, stage acceptance, or failure/retry policy.
- Authority claims are immutable and durable before an authenticated grant is returned. Network/authority failures cannot grant permission. A failed owner is never automatically replaced.

### Task 1: Durable ownership and queue integration

**Files:** Create `w2s/agentic/cluster_claim.py`, `tests/test_agentic_cluster.py`; modify `scripts/agentic_mve_queue.py`, `tests/test_agentic_queue.py`, `monitor/remote_probe.py`.

**Interfaces:** `claim_run(config, attempt_id, run_dir)` returns an authenticated `{acquired, owner}` result; `ClaimAuthority.claim(owner)` persists a single owner. Optional plan `cluster_claim` contains `host`, `port`, `token_file`, `node_id`, and `experiment_id`. Each fresh supervisor receives a unique attempt ID.

- [x] Add race tests: two concurrent distinct owners yield exactly one grant; authority restart retains the original claim; a different attempt cannot reacquire; damaged persistent state fails closed.
- [x] Add network tests: authenticated round trip works, wrong key and tampered reply fail, unavailable authority cannot launch.
- [x] Implement atomic exclusive claim creation with file and directory fsync, process/thread exclusion, bounded requests, request/reply HMAC, and no lease expiry.
- [x] Integrate optional claim after final GPU/assets/output checks and before receipts/Popen. Denial records `claimed_on_peer` and returns without any child. Legacy plans keep existing behavior.
- [x] Run `.venv/Scripts/python.exe -m pytest tests/test_agentic_cluster.py tests/test_agentic_queue.py tests/test_gpu_monitor.py -q` (use the existing monitor test filenames discovered in the checkout). Expected: all selected tests pass, including legacy queue tests.
- [x] Request independent read-only review against the user requirement and this plan; fix material findings before deployment.

### Task 2: Project-local old-server deployment

**Files:** Local deployment helper and receipts under `runs/agentic_cluster_20261128/`; immutable releases/plans and environment under each server's project root.

- [x] Inspect old Python/dependency versions, disk headroom, pinned model configuration hashes, and existing project paths.
- [x] Create old `.venv-agentic` without changing the existing `.venv` or shared environments; install only missing compatible ALFWorld/TextWorld dependencies.
- [x] Copy the frozen ALFWorld assets from the new server; change only project-root paths. Verify every task ID, seed, scene group, order, and game SHA against the original partition.
- [x] Deploy a new immutable release on both servers; regenerate each plan's path-specific hashes while preserving experiment settings.
- [x] Run relevant CPU tests and a real `.tw-pddl` replay on the old host with CUDA hidden; validate both production plans and model anchors without loading GPU models.

### Task 3: Safe queue handoff and verification

- [x] Recheck the original new-server queue is still waiting with zero started/completed stages. Add STOP, wait for its normal exit, and verify there are no Agentic GPU children. If a child has started, preserve it and reassess; do not duplicate it.
- [x] Start the authenticated claim authority on new host internal address `10.238.128.84:19586`, state and token inside the project. Verify old-to-new authenticated status, including restart persistence with a separate CPU test experiment.
- [x] Announce experiment, single-GPU budget, runtime estimate and uncertainty in Beijing time before enabling both queues. Start both fresh supervisors without `--start-now`.
- [x] Verify both PIDs, states, shared authority endpoint/experiment ID, preserved STOPs, asset hashes, and current GPU occupancy. Do not claim a GPU experiment has passed before it runs.
- [x] Save deployment evidence and update `STATE.md`/handoff documentation, including the permanent-owner learning concept and a small optional exercise. Ordinary completion does not trigger Word work records.
