# Phase 2 batching — 2026-11-25

User request: improve 7B scorer specialization throughput with a larger real batch.

- Preserve the effective optimizer batch of eight records, seed, sample grouping,
  learning rate, three epochs, labels, and full prefix lengths. Add right-padded
  microbatches, attention masks, and last-valid-token pooling. Batch evaluation too.
- Compare microbatches 1, 4, and 8 on the same training examples with synchronized
  CUDA timing. Stress the longest training prefix before fitting; log capacity,
  padding, real-token throughput, and the selected size. This bounded preflight
  does not perform optimizer updates. Never restart a failed training run.
- Verify logits, gradients, tail-batch weighting, and evaluation against serial
  execution on a tiny model. Keep training tokens and padded compute slots distinct.
- Deploy a new immutable release. The running pipeline imported its old scorer
  before labeling, so editing files cannot update that process. Reserve its old
  scorer output with an explicit handoff marker: its existing mkdir guard will
  stop it at the phase boundary, after label completion and before old fitting.
  A one-shot watcher waits for that exact expected boundary failure and released
  locks, checks the assigned GPU, and runs the new scorer into a separate output.
  Preserve the original failure/labels/logs and record the intentional replacement.
- Verify the watcher, reservation, deployed hashes, and unchanged live label worker.
  GPU benchmarks and final throughput remain pending until phase 1 completes.

Deployment verified at 2026-11-25 16:06 Beijing: release
/root/data2/w2s_mvp/releases/scorer_batch_20261125_v2; server tests 84 passed,
1 skipped. Handoff PID 31563 waits for label worker 16598 to complete. Its state
is runs/teachability_20261125/phase2_batch_handoff/status.json and the replacement
output is runs/teachability_20261125/scorer_batched. The original scorer directory
contains the explicit BATCH_HANDOFF.json reservation. Original pipeline failure
at this specific reservation is expected and is not overwritten as a success.

Learning entry: inspect backward_batch in w2s/node_scorer.py. With eight examples,
microbatch 4 performs two backwards and one optimizer step; microbatch 8 performs
one backward and one optimizer step. Run tests/test_scorer_batch.py in a copy to
check a five-example tail. This is introduced knowledge, not verified user mastery.
