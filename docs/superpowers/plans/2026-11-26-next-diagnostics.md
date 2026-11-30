# Next idle-GPU experiments

Goal: use the two confirmed idle old-server A800s for numerical diagnosis, then evaluate a frozen-prefix scorer on saved development labels without formal actor updates.

Constraints: all writes under /root/blockdata/w2s_mvp; preserve immutable releases and runs; exact UUID admission; no retries or formal RL bypass. The fixed256 G2 decision failed its original15% gate and is retained. User has waived the initial10-minute idle delay after personal idle confirmation.

- [x] Confirm original and reserve workers completed and exited0, CPU256 adjudication completed, both GPUs and shared UUID locks free; no previous bridge deployment exists.
- [x] Independently review existing logprob_bridge controls: no weight updates or replaced behavior probabilities;12 CPU tests passed.
- [x] Add a small receipt runner; verify real child success/failure, no output overwrite and asset hash checks locally and on Linux (26 Linux tests).
- [x] Deploy copied immutable sampler release plus isolated bridge/runner; pin source, model and audit data hashes. Start BF16/SDPA on GPU0 and FP32/SDPA on GPU1, both with gradient controls and fixed4 groups/3267 suffix tokens. Budget0 new generation/optimizer steps. Estimate6–20min and10–25min respectively, including load, based prior375/417s audits plus additional backward controls.
- [x] Verify real worker PIDs/cwd/UUID locks, progressing status, actual GPU occupation; save receipts and Beijing estimates. Both completed/exit0 by14:51, wall102/194sec; original G2 gate false retained. Preserve invalid >1 FP32 cosine values as diagnostics requiring future float64 reduction; no formal acceptance.
- [x] Independently implement/review a small frozen scorer development adapter using complete question+prefix only, fixed question splits and recorded predictions. Exact saved511 nodes from256 development questions; no new14B sampling or sealed-test use. Ten independent scorer tests passed; runner+admission+scorer local28 passed/1 skipped.
- [x] Deploy frozen3B after Linux29 CPU tests and real input/hash checks; verify real process/UUID lock and completed exit0 plus artifact coverage/input/model hashes. Supervisor wall46.42sec, peak6.526GiB, exact511 nodes/212960 forward tokens, zero generation/actor updates. Both GPUs released by14:56. Fixed development52-question result6 hits vs random5 expected is descriptive only; Brier matches constant/depth. Formal training remains blocked.
