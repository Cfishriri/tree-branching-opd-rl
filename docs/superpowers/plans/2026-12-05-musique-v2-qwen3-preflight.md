# MuSiQue V2 Qwen3 Preflight Implementation Plan

**Goal** Run the frozen 50-question forward-only diagnostic once on one verified A800.

**Architecture** Reuse the frozen MuSiQue BM25 index and shared policy parser. Batch public rollouts and counterfactual query draws, then score the same candidate pools under both teacher evidence modes. A CPU watcher owns one UUID lock for the preflight child lifetime.

- [x] Wire the Qwen3 model path, template flags, and action limits in `policy.py` and the V2 configuration. Preserve V1 behavior.
- [x] Implement `preflight_50q.py` and its script. Preserve the 512-token leaf budget, 256-token action limit, 6 searches, 8192-token context, and 12-token query cap. Use frozen weights and train IDs only.
- [x] Implement the CPU watcher with independent 10-second samples per card, verified pidfd handoff, and lock inheritance. Respect STOP and stop on failure.
- [x] Run only the focused V2 and single-card watcher tests locally and on the verified server. Stage and hash the immutable release and verify the active watcher in a fresh SSH connection. The initial watcher was stopped before its replacement started.
- [x] Save the result or watcher receipt. Full training remains held for user review.
