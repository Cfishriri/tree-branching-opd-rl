# V2 iteration idle-duration exemption — engineering report

Work date: 2026-11-29, Asia/Shanghai. Final remote evidence: 20:35:39.451902+08:00.

## Local implementation

- scripts/agentic_v2_queue.py: explicit iteration_no_idle_wait boolean, default false. Only idle-duration eligibility changes. Resource checks, UUID locks, final delay/recheck, assets, STOP and protocol gates remain. State and admission record the policy.
- scripts/agentic_v2_confirm_continuation.py: independent Confirm-only entry; requires explicit policy, source PID/start-ticks/cmdline identity, all source STOP barriers, exact source Dev directory, successful graceful Dev handoff, complete frozen config/unit/ledger validation and queue-lock release. Abnormal/failed source, STOP, duplicate Confirm or queue admission error never retries. STOP remains stopped.
- tests/test_agentic_v2_confirm_continuation.py: 10 tests for immediate Confirm through the source directory link, source failures/tampering/identity, STOP preservation, live-source/lock waiting, waiting STOP and admission exceptions.
- tests/test_agentic_v2_pipeline.py: existing resource-race, failure/no-retry and STOP checks also run with policy true.
- No scientific files under w2s/agentic were edited. Coordinator reviewed code and deployment/launch/switch scripts. Original release and active Dev were preserved.

## Verification

From project root: .venv/Scripts/python.exe -X utf8 -m pytest -q tests/test_agentic_v2_confirm_continuation.py tests/test_agentic_v2_resume.py tests/test_agentic_v2_pipeline.py

Result: 34 passed in 169.64s. Earlier isolated continuation suite: 7 passed in 46.87s. The first Windows run hit symlink privilege; test fixtures now use an NTFS junction on Windows and a real symlink on Linux. Full tests then passed.

Two defensive process checks (dead/empty-command process handling and unexpected source-stage rejection) were added after the full pytest process had started. Final source therefore still needs a completed fresh acceptance run. Remote Linux CPU acceptance was never started.

## Remote boundary: policy is not active

Exact evidence: runs/agentic_v2_20261129/iteration_remote_final_snapshot.json. Partial paths retained: /root/data2/w2s_mvp/releases/agentic_v2_20261129_iteration_v1 and /root/data2/w2s_mvp/runs/agentic_v2_20261129_confirm_iteration_v1.

Original release was copied. Updated queue, continuation and resume scripts reached the new release. Pipeline/resume tests exist; new continuation test and new execution plan are missing. AGENTS/design copies remain historical. Full file sizes/hashes are in the snapshot. New run has no plan.json, deployment/launch/switch receipt, CPU acceptance result, handoff/queue state or Confirm output.

SSH was intermittent: handshake/authentication failures, SFTP timeout and 55-second exec-result timeouts, including compressed transfer. Only partial deployment was attempted. All local deploy/remote-run helpers had exited at final local inventory. Snapshot lists several python3- remote helpers; their exit is not claimed. Launch and switch scripts were never called; deployment payloads contain no source signal or experiment launch, so no late source signal is queued. No experiment was retried.

At 20:35:39 source run agentic_v2_20261129_dev_dual_v2 remained running Dev:

- Supervisor 60251, start ticks 235178889.
- Worker 61245, start ticks 235193125, 9/84 episodes.
- Worker 61246, start ticks 235193126, 10/84 episodes.

All identities match earlier evidence; no restart/signal occurred. Total 19/168, no worker error. Active supervisor still uses the old Confirm idle rule: current Dev-to-Confirm exemption has NOT taken effect. Original Dev estimate remains November 29 22:47 to November 30 01:24 Beijing; no guaranteed saving or new ETA is claimed.

## Resume steps after network recovery

1. Reconcile partial files, then use tmp/deploy_iteration_continuation.py --resume-partial only after verifying plan/handoff do not exist. It preserves partial paths, streams code hashes, reuses unchanged model/data pins and leaves full real asset validation to check_plan. Receipt must prove scientific bytes unchanged and every source STOP retained.
2. Use tmp/start_iteration_cpu_acceptance.py and tmp/check_iteration_acceptance.py for the related 34 Linux CPU tests (CUDA_VISIBLE_DEVICES empty).
3. After acceptance, tmp/launch_iteration_continuation.py must reach waiting_for_dev, policy=true, Confirm-only, with no GPU work.
4. Only then tmp/switch_iteration_handoff.py rechecks identities/STOP and uses pidfd to signal source supervisor only. Its SIGTERM handler finishes current Dev and never signals workers.
5. Verify source stopping_after_stage, unchanged workers and waiting continuation. Only successful audited Dev plus released lock permits Confirm. Failure stops without retry; existing source Confirm blocks duplicate dispatch.

No further remote writes or network requests were made after coordinator instructed ending remote attempts.
