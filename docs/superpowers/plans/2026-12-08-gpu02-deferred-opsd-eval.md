# GPU 0+2 Deferred OPSD Evaluation Implementation Plan

**Goal:** Complete the frozen 134-task blind eval on GPU 0 before its MuSiQue resume, with G3_C on GPU 2.

- [x] In `w2s/adopd_v6/student.py`, verify the checkpoint and final panel, restore the adapter, and call the V6 greedy evaluator using the new directory's STOP.
- [x] In `scripts/gpu02_deferred_opsd_eval_and_v2.py`, wait on the pinned r01 student before closing the old follow-on queue, verify r01 exit and lock release, then dispatch two independent GPU lanes under canonical UUID locks.
- [x] Run only `python -m pytest -q tests/test_gpu02_deferred_opsd_eval.py`. Test checkpoint validation, frozen panel and summary, and the ordered two-lane transition after both successful and failed evaluation.
- [ ] Sync as `OPSD-Eval-Chain`, stage r02 from the pushed SHA, verify frozen assets, and capture the waiting supervisor and its commands in the local receipt.
