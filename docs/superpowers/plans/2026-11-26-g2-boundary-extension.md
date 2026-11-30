# Predeclared G2 Boundary Extension

**Goal:** Execute the already reserved 128 new questions on two idle old-server GPUs, then adjudicate all 256 questions once.

**Architecture:** Reuse the unchanged accepted dual-v1 frozen sampler and its per-question seeds. A separate supervisor records real exits and tokens. A CPU adjudicator preserves the first failed gate and evaluates the complete, disjoint original-plus-reserve sample.

**Constraints:** Old-server writes stay under `/root/blockdata/w2s_mvp`; preserve original releases and outputs; exactly one extension; unchanged 15% point/10% lower-bound gates; no optimizer updates or formal RL admission.

- [x] Verify original128 completed, only mixed-rate gate failed, and interval crosses15%; verify the predeclared reserve and specification.
- [x] Add a small supervisor with STOP/lock/process-exit checks and tests; pin existing source/model/data hashes.
- [x] Start two unchanged frozen workers, each64 reserve questions, cap2048/seed20261125/four siblings. Estimate50–90min including loading from the prior measured55/65min shards.
- [x] Verify real GPU PIDs, progressing outputs and UUID locks; save evidence.
- [x] Validate independent CPU adjudicator and arrange one combined256-question decision, with no further sampling or automatic formal training.

Deployment evidence: supervisor17 CPU tests passed locally and on Linux; adjudicator75 CPU tests plus real prior-artifact eligibility passed on Linux. Both real shards progressed to7/64 at13:13 Beijing; the independent CPU watcher is alive and waiting. The256-question decision is pending actual completion.
