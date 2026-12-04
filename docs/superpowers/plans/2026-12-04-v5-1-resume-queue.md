# V5.1 Phase 2 Resume Queue Implementation Plan

**Goal:** Resume the completed `015203` Phase 1 through Stage 1 on any two genuinely idle A800s on SSH port 34591.

**Architecture:** Pin and validate the Phase 1 artifacts before GPU admission. The detached relay polls on CPU, then holds both UUID locks across all compute phases. Workers read the verified snapshot and only write in the fresh run.

**Tech stack:** Python, NVML, Linux `flock`, existing V5.1 model workers.

## Implementation and Acceptance

- [x] Add two focused tests for admission and ordered, token-balanced scoring, and for hash-verified Phase 1 intake and the first phase.
- [x] Implement pinned intake and score assignment in `w2s/agentic_v5_1/resume.py`, and wire scoring and ordered merge into `phases.py`.
- [x] Add 10-second CPU-only polling, a 24-hour deadline, three consecutive idle probes spanning at least 10 seconds, dynamic UUID locks, and bounded CUDA teardown to `scripts/agentic_v5_1_relay.py`.
- [x] Run only `pytest tests/test_agentic_v5_1.py` on Windows and Linux. Deploy a fresh immutable copy of the historical release with the targeted changes.
- [x] Launch and reconnect over SSH to verify status, GPU usage, external processes and historical hashes. Save the receipt with the Beijing deadline and timing estimates.
