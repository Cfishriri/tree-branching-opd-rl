# GPU 2 log-prob audit implementation plan

> Execute inline in the current authorized session, preserving existing experiments.

**Goal:** Prepare reproducible fixed-sequence numerical diagnostics before admitting further actor training.

**Architecture:** Reuse the frozen mixed-node snapshot and sampled tokens. Compare full-sequence likelihoods with forced cached decoding without drawing new tokens or changing the behavior-policy denominator. Keep all work independent of GPU 3.

**Tech Stack:** Existing PyTorch, Transformers 4.51.3, PEFT and pytest.

## Constraints

- New server: SSH 34591, project `/root/data2/w2s_mvp`; GPU 2 UUID `GPU-34c88f6b-c903-1130-23d0-91735daf479c` only.
- Hold the existing GPU UUID lock and recheck idleness before any future GPU execution.
- Do not modify GPU 3 releases, runs, environments or processes. No automatic failed-job retries.
- GPU 2 was busy at 2026-11-25 17:42 Beijing: 74513 MiB, 80%; GPU execution is blocked and no GPU job is submitted.
- CPU verification is preparation, not 14B numerical acceptance or a formal method comparison.

## Tasks

- [x] Verify server identity, absolute root and GPU usage; download the existing immutable diagnostic inputs read-only.
- [x] Add `w2s/logprob_audit.py`: forced cached batch/single decoding, full-sequence controls, numerical summaries and optional clipping-gradient comparison.
- [x] Add `tests/test_logprob_audit.py`: tiny CPU model checks for causal alignment, finished-row dummy handling, summary statistics and real gradient comparison. Run `./.venv/Scripts/python.exe -m pytest tests/test_logprob_audit.py tests/test_backend.py tests/test_mixed_node_probe.py -q`. Result: 21 passed, one existing PEFT warning; includes busy-GPU and owned-lock refusal.
- [x] Record preparation results and input SHA256 in `runs/gpu2_verify_20261125`; update `STATE.md` with the actual blocker and validation scope.
- [ ] GPU-only follow-up: CPU tests on server, immutable release hash validation, UUID lock + idle checks, bounded audit with a Beijing ETA; only after the numerical gate is resolved consider 14B development and batched-eval measurements. No queue has been installed.
