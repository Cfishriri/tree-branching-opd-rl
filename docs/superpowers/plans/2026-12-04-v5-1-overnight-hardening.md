# V5.1 Overnight Hardening Implementation Plan

> **For agentic workers:** Execute directly; no helper workers or automatic retries are authorized.

**Goal:** Launch a fresh V5.1 relay on GPU 1 and GPU 2 and verify both are collecting.

**Architecture:** Keep the existing two-UUID supervisor and frozen assets; publish a new read-only release.

**Tech Stack:** Python, PyTorch, pytest, NVML, POSIX flock.

## Global Constraints

Preserve both previous STOP barriers and runs. Do not act on GPU 0 or 3. Run only `tests/test_agentic_v5_1.py` on Windows and Linux. No automatic retry.

- [x] Update both p99 limits, cap equal-length causal tail checks at four events without capping KL, and make the OPD training mode and ratio tolerance explicit. Update the protocol SHA and add targeted assertions.
- [x] Run `python -m pytest tests/test_agentic_v5_1.py` locally and in the new immutable Linux release, verify GPU availability, and launch the detached supervisor on the two fixed UUIDs.
- [x] Reconnect to confirm both PASS reports, both progress files, and live compute activity. Record locks, PIDs, measured throughput if available, and a qualified Beijing ETA.
