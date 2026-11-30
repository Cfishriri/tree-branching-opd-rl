# Dual GPU G2 Handoff Implementation Plan

> **For agentic workers:** Execute the worker, merger, and supervisor tasks in parallel, then review and deploy a separate immutable release.

**Goal:** Keep G1 running, give GPU0 a useful numerical control, then preload and run two disjoint 64-question G2 shards after the G1 gate passes.

**Architecture:** A worker loads its frozen model before waiting for the accepted G1 state. Question identity determines the sampling seed and shard. A dual supervisor owns the transition and merges the two result streams for the original 128-question gate.

**Tech Stack:** Existing PyTorch/Transformers frozen sampler, Python subprocesses, UUID flock, pytest.

## Global Constraints

- Old server: `/root/blockdata/w2s_mvp` only; verify hostname `cs-d225a-8d1f2-server`.
- Preserve active G1 PID279363 and immutable releases. STOP only its supervisor's pending serial G2 transition.
- No new questions, doubled budget, optimizer updates, relaxed verifier, or relaxed G1/G2 gates.
- G2: existing ordered 128-question partition, response cap2048, seed20261125, two nodes and four siblings.
- GPU admission retains actual idleness and the existing UUID locks; the user waived the extra ten-minute handoff wait.
- Only frozen probes are admitted by the current G0 report; formal training remains blocked.

## Worker task

Files: `w2s/hard_math_probe.py`, `tests/test_hard_math_shard_worker.py`.

- [x] Add `--shard-index` and `--shard-count`; choose the ordered slice `items[index::count]`.
- [x] Use G2 question seeds derived from SHA256 of `(seed, example_id)`; record `seed_protocol=question_sha256_v1`, full IDs and shard IDs. Preserve G1 behavior.
- [x] Add `--wait-for-g1-state`; load the model, keep the UUID lock, write `waiting_for_g1`, and generate zero tokens until the predecessor job exits0 with completed status and a strict true gate.
- [x] A completed partial shard remains ineligible for a gate by itself. Test ID coverage, seeds, waiting and failure, and tiny-model shard equivalence.

Expected worker command:

```text
python -m w2s.hard_math_probe --stage g2 --partition g2 --data-manifest DATA --model MODEL --max-new-tokens 2048 --seed 20261125 --shard-index 0 --shard-count 2 --wait-for-g1-state G1_STATE --output SHARD0
```

## Merger task

Files: `w2s/hard_math_merge.py`, `tests/test_hard_math_merge.py`.

- [x] Implement `merge(shards, output)` and CLI `--shards p0 p1 --output merged`.
- [x] Require completed shards, all shard indices once, exact interleaved coverage, consistent data/config/source hashes, complete siblings, finite aligned logprobs, and actual token sums matching the ledger.
- [x] Preserve original question order and recompute `probe_summary(records, 'g2')` once for all128 questions. Refuse existing output directories.
- [x] Test valid128, gate rejection, missing/duplicate/mismatched fragments and accounting.

## Supervisor task

Files: `scripts/g2_dual_handoff.py`, `tests/test_g2_dual_handoff.py`.

- [x] Check production host/root, G0, pinned assets and original handoff STOP/pending G2.
- [x] Use a separate `dual_g2.lock`; launch preloading GPU0 worker once its useful audit releases the UUID. Wait for G1 acceptance and old supervisor stop before launching GPU1 worker.
- [x] Clear inherited queue environment, preserve caches under the project root, record events/heartbeat/timing, stop on any failure and never retry automatically.
- [x] Merge only after both real child exit codes are0 and statuses completed. Test the live child transition, gate failures, STOP and mutual exclusion.

## Deployment and acceptance

- [x] Launch the existing BF16/eager fixed-token audit on idle GPU0 while implementation proceeds; record 6–15 minute estimate including load.
- [x] Overlay changed files onto a new named copy of the accepted old_v2 release; do not alter active old_v2.
- [x] Run affected CPU tests, Linux inherited-lock tests, synthetic shard/merge plumbing, and source/data/model acceptance before starting the new supervisor.
- [x] Verify old G1 continues, old G2 remains unclaimed, GPU0 has a real preloaded waiting worker, and the dual supervisor heartbeat advances.
- [x] Record evidence in STATE.md. Give G2 a provisional1–3 hour dual-card runtime range, separate from waiting for G1.
