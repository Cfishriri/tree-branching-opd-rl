# Native process progress implementation plan

> For agentic workers: execute the isolated title module and integration with delegated implementation and independent review.

**Goal:** New RL workers update their native process title with measured stage and progress for NVIDIA/Linux process viewers.

**Architecture:** A small optional `setproctitle` adapter receives the existing status dictionary from `hard_math_rl.run.save()`. It changes only its own process title, preserves the original invocation in the manifest, and catches display errors so training semantics remain intact. Current immutable releases, running workers and pending jobs in their supervisors are not changed.

**Tech stack:** Python, optional installed `setproctitle`, stdlib ctypes NVML reader, pytest.

**Latest display requirement:** Only method and a single measured `done/total` counter during active work, e.g. `W2S:utility 50/500`. Evaluation uses question counts; training uses generated Token counts. No percentages, update counts or simultaneous training/evaluation counters. Loading and terminal states retain a short status.

## Constraints

- Old-server writes stay under `/root/blockdata/w2s_mvp`; confirm hostname before deployment.
- No restarts, signals, ptrace, external memory writes, GPU placeholders or new CUDA contexts.
- Set `SPT_NOENV=1` before importing `setproctitle`; never print credentials or full environment.
- No title-based claim of whole-run completion from training Token100%; final evaluation remains a separate phase.
- Current published RL source hashes and budget/reward/queue logic remain unchanged.

## Task 1: Current-process title adapter

Files: `w2s/process_progress.py`, `tests/test_process_progress.py`.

- [x] Implement `ProcessProgress` with injected setter for CPU tests, optional native setter, ASCII progress text and duplicate suppression.
- [x] Test loading/training/development/final-test/completed/failed plus missing dependency and failing setter without changing RL control flow.

## Task 2: RL integration and provenance

Files: `w2s/hard_math_rl.py`, `tests/test_hard_math_rl.py`, monitor helper/tests.

- [x] Capture `list(sys.argv)` before the first title update and save as `command_argv` in the run manifest.
- [x] Call the adapter from existing `save()` after durable state write; make final-test start counters0/len(final) after loading the sealed partition.
- [x] Preserve native W2S title readability in the existing local monitor after cmdline changes.
- [x] Run real tiny RL engine and semantic regressions; verify titles do not alter budgets/rewards/updates. Adapter/RL suite: 33 passed; monitor suite: 39 passed.

## Task 3: Isolated Linux verification

Files: `runs/queue_deploy/verify_simple_process_title.py`; local evidence under runs. The CPU script is sent over SSH stdin; no remote deployment directory is needed.

- [x] Use a separate short-lived Python process, sample its own cmdline plus `nvmlSystemGetProcessName`, change title twice, and verify both names. No CUDA context. Both APIs returned `W2S:utility 50/500`, then `W2S:utility 51/500`; original environment marker retained.
- [x] Store a narrowly scoped proof at `runs/rl_utility_20261126_v2/native_title_verification.json` (CPU native-name API, not actual GPU-list membership). Current immutable workers/queued jobs remain unchanged; a future release using local `w2s.hard_math_rl` will enable titles.
