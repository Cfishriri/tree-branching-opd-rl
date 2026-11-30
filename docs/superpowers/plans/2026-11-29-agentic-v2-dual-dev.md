# Agentic V2 Dual GPU Dev Implementation Plan

> Later user instruction on 2026-11-29 supersedes the Confirm waiting policy below: approved experiment iterations may skip the 600-second duration gate. This completed plan remains a historical record. See [the continuation plan](2026-11-29-agentic-v2-iteration-no-wait.md) for the follow-up implementation; active Dev workers must not restart.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Use the user's explicit immediate-start and two-card authorization to run the existing 168-unit Dev on GPUs 0 and 3, preserving the passed preflight and the superseded single-card attempt.

**Architecture:** A small continuation entry point imports the unchanged frozen V2 queue. It validates and reuses the preflight receipt, continues with Dev/Confirm, and grants a one-time idle-duration exemption to exactly two selected Dev cards. Existing UUID locks, two resource checks, pinned assets, worker admission, shard merge, STOP barriers and no-retry behavior remain in force. A spawn guard rejects any Dev allocation other than two shards. Confirm uses the original idle policy and maximum parallelism.

**Tech Stack:** Python standard library; existing `scripts.agentic_v2_queue` and `w2s.agentic.v2_runner`; pytest; existing project SSH access.

## Global Constraints

- All remote writes stay under `/root/data2/w2s_mvp`; verify hostname `cs-c58a3-afbe0-server` and SSH port 34591.
- Preserve the original immutable release, original plan, all preflight data, all STOP files and all single-card logs.
- Do not change research protocol, arms, task IDs, seeds, E=160, L=50, k=2, h=12 or model weights.
- No duplicate supervisors or overlapping live Dev attempts. Intentional supersession is recorded separately from an engineering failure; no automatic retries.
- The exemption applies only to the first resumed Dev; Confirm retains normal waiting.

## Task 1: Validate and deploy the continuation

**Files:** Create `scripts/agentic_v2_resume.py`, `tests/test_agentic_v2_resume.py`; remote copy of the entry point and plan under a new independent run.

**Interfaces:** `run_dev_resume(plan, gpu_uuids, local_test=False, **queue_options)` consumes an existing successful preflight inside the named run, and returns the unchanged queue's exit code. The new run's `preflight_v2` points to the original passed stage. Workers continue to run from the original immutable release.

- [x] Stop only the identified original V2 supervisor and its identified single-card Dev worker after writing an intentional-supersession receipt. Keep original output in place. Verify both exited.
- [x] Write regression tests using the existing synthetic V2 fixture. Test two workers × 84 Dev units, exact 168-unit merged coverage, no first-stage duration wait, normal Confirm waiting, rejection of one-card launch, invalid preflight rejection and retained STOP. Run `.venv/Scripts/python.exe -m pytest tests/test_agentic_v2_resume.py -q` to establish failure.
- [x] Implement the narrow continuation adapter using `validate_previous_stage`, the frozen queue's `run_queue`, an IdleGate subclass for this first Dev, and a Popen guard checking `--shard-count == 2`. Patch only the imported queue's stage list, gate class and estimate fallback inside a scoped context. Inject the measured preflight peak into the plan's resource estimate. Record the user's manual exemption in a receipt.
- [x] Run the new tests plus `tests/test_agentic_v2_pipeline.py`; preserve existing passing behavior.
- [x] Create a fresh remote run, pin the continuation script, copy the original plan with only run/state paths and the added script asset changed, and link the passed original preflight. Confirm no original worker/supervisor remains; launch the continuation detached with its own log and PID receipt.
- [x] Verify the supervisor, both worker PIDs, GPU UUIDs, inherited locks, 84/84 manifest split with disjoint IDs and total 168, actual GPU allocation, and no worker errors. Report estimated time from measured preflight throughput and actual worker count.

The user already authorized execution in this chat; execute inline without a separate approval round. Do not commit the broadly untracked workspace.
