# Stage 1 Resident Evaluation Implementation Plan

**Goal:** Run both official evaluation splits sequentially on each resident student and reuse completed `132801` inputs.

**Architecture:** `phases.py` retains the trained student; the Stage 1 launcher verifies historical artifact hashes before admitting a single set of three workers. The auxiliary worker cannot stop primary workers on failure.

**Tech stack:** Python, PyTorch, Linux pidfds, GPU UUID locks, NVML.

- [x] Cover resident ordering and tampered reuse in `tests/test_agentic_v5_1.py`; run only that suite on Windows and the new Linux release.
- [x] Implement resident evaluation and verified intake in `w2s/agentic_v5_1/phases.py` and `scripts/agentic_v5_1_stage1_4gpu.py`.
- [x] Stage a fresh release on `:34591`, preserve the stopped run, and switch the four confirmed holder processes to three workers under UUID locks.
- [x] Reconnect to verify CUDA, locks, progress and historical hashes, then record the launch and Beijing ETA.
