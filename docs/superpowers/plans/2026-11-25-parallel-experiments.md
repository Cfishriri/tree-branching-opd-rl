# Parallel experiments

User authorized using idle GPUs to run costly experiments now and analyze later. New server only; all writes under /root/data2/w2s_mvp.

- [x] Verify real-model preflight and GPU availability; stop old dispatcher without stopping workers.
- [x] Implement a bounded four-job parallel runner with GPU locks, prelaunch checks, persistent state and no retries.
- [x] Prepare frozen-model labels: 64 train questions after the first 1024 pilot questions; split 48/16 by question; up to four stratified random nodes and four branches each.
- [x] Verify collector accounting, prefix-only features and real tiny-model sampling; test GPU exclusion and failure handling.
- [x] Launch GRPO/random/weak at exactly 65536 training tokens on three GPUs, labels on the fourth.
- [x] Verify GPU activity, model loading and first label output; record PIDs, source identity and concurrent timing conditions. Pilot initial evaluation and full runs are still in progress.

Label-generation costs are separate from pilot budgets. Parallel wall time shares host CPU/I/O and is not an isolated runtime comparison. OPD/value-head training depends on labels and is not silently added to this batch.
