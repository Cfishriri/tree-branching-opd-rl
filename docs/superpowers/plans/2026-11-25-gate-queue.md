# GPU gate queue implementation plan

Goal: safely dispatch audit → frozen probes → training on the first qualifying GPU after a fresh, strictly greater than 600 second idle window.

Architecture: reuse gpu_queue's observations, timer, atomic status writer and Linux locks. Add a stage-aware runner and CPU preparation/launch scripts; keep all experiment modules untouched. The production runner accepts only a prepared, hashed plan under the verified server root.

Constraints: no edits to core.py, data.py, train.py, sympy_verifier.py or existing experiment outputs. New-server writes stay under /root/data2/w2s_mvp; old-server writes stay under /root/blockdata. Local-test plans cannot launch in production. A failed probe stops immediately; a failed audit can allow frozen probes only when explicitly configured, never training.

1. Define the plan/status/lock-handoff schema; implement validation of stage order, paths, CPU G0 evidence and source/asset hashes. Test rejected plans and existing directories.
2. Implement stage transitions, fresh idle windows, lock inheritance, final GPU recheck, optional postprocess, stop behavior and Beijing timing records. Exercise actual harmless subprocesses with injected GPU observations and clock.
3. Implement offline preparation and detached startup. Run focused tests and existing queue regressions. Check that protected files are unchanged.
4. Publish CLI examples, handshake requirements and test limitations to Coordinator. No deployment or experiment launch in this task.
