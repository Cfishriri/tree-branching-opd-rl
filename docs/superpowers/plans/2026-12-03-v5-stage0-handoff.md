# V5 Stage 0 Handoff Implementation Plan

> **For agentic workers:** Execute the plan directly; no helper workers are authorized.

**Goal:** Keep reservations alive until the assigned worker is ready to allocate CUDA on both cards.

**Architecture:** Share one NVML predicate. Freeze each pair before spawn; only the worker releases its verified holders and keeps both UUID locks through exit.

**Tech Stack:** Python, NVML, POSIX flock and the frozen Stage 0 release.

## Global Constraints

Only `tests/test_agentic_v5_stage0.py` on Windows and Linux; no game opens in verification. Preserve old releases, run files and STOP barriers; never signal external processes. No retry, Stage 1 or extension.

- [x] Share inventory and ownership checks in `handoff.py`; use them in the watcher launcher and supervisor.
- [x] Freeze each pair before spawning; finish CPU-only checks before releasing, locking and allocating. Gate pair 2 behind probe PASS and cover both regression paths with targeted tests.
- [x] Publish a unique release on `:34591`; verify old identities before their single SIGTERM and record tests and live status in the receipt.
