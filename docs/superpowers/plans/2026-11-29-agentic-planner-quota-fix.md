# Agentic planner library cleanup implementation plan

**Goal:** Bound per-environment Fast Downward library allocation while preserving experiment behavior and all existing outputs.

**Architecture:** TextWorld 1.7.0 PddlEnv inherits a no-op close, while fast_downward.load_lib copies and unlinks a 32,247,424-byte library. Real CPU validation rejects explicit unload/reload because it segfaults in dlopen. Keep a process-local idle interpreter list in env_adapter.py instead. close detaches and stores only successfully closed real interpreters; _load reloads the next game and seed on an idle interpreter. Active peers remain independent; synthetic environments are never pooled. Allocation is bounded by peak concurrent environments.

**Constraints:** No GPU experiments or failed-run restarts. No changes to running releases, shared packages, claims, STOP files, model settings, costs or budgets. All remote artifacts stay under /root/data2/w2s_mvp. No deletion of existing files or outputs.

## Tasks

- [x] Add regression tests in `tests/test_agentic_planner_cleanup.py`: closed interpreter reuse reloads game and seed exactly once; active peers are not reused; failed close is not pooled; synthetic close remains repeatable. Initial cleanup regression reproduced failures.
- [x] Modify only lifecycle code in `w2s/agentic/env_adapter.py` and run regression plus existing agentic tests. The initial explicit-unload v1 candidate is rejected and retained as evidence.
- [x] Create isolated v2 candidate under `/root/data2/w2s_mvp/releases/agentic_planner_cleanup_20261129_v2`, using an exclusive directory, retaining original and failed v1 releases. Pin changed file and CPU validation script hashes. Do not alter installed dependencies.
- [x] In fresh CPU-only subprocesses compare original and candidate real ALFWorld action/replay digests. For 24 instances and two simultaneously live interpreters, original retains 24 mappings and candidate two. All tested trajectories match; Linux134 and Windows134 tests pass. Evidence is local and remote. This is engineering validation, not a model experiment.
- [x] Record confirmed facts and uncertainty in a diagnosis report and STATE.md. Report the lack of Lustre quota tools and absence of historical allocation telemetry. Leave running experiments untouched and failed experiments stopped.

## Diagnosis evidence

Both failed jobs stopped around 2026-11-29 02:12 Asia/Shanghai with EDQUOT while copying libdownward.so. At inspection the mounted Lustre volume has roughly 129 GiB free and 14% inode usage. The active actor-only child has 524 distinct deleted library mappings (16,897,650,176 bytes of backing files). tmp directory visible usage is 137 MiB, runs 1.6 GiB, cache 172 MiB; the apparent small tmp directory excludes unlinked mapped libraries. Six concurrent/batched same-path library copy/hash/fsync probes pass. These observations establish a native-library lifetime leak and current writability; they do not identify the precise historical user/group/project/OST quota limit.
