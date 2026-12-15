# Dynamic OPSD interruption investigation

Read-only inspection: 2026-12-13 01:10–01:15 Asia/Shanghai. Host cs-c58a3-afbe0-server, SSH 34591. No training, GPU allocation, signal, restart or remote modification performed.

## Outcome and ETA

P1F completed normally on Dec 12 at 23:31:51: 128 forests, evaluation 274/274, 128 wins (46.72%).

Dynamic OPSD planned two independent 256-forest arms on GPU 1/3, milestones 128/256, LR 1e-4, configured runtime 9.8 hours. Original process titles estimated release at Dec 13 09:19. This ETA became invalid after failure. Any fresh run requires a new actual start time; approximately start plus 10 hours is a provisional estimate, not a measured guarantee.

## Timeline (Asia/Shanghai)

| Time | Evidence |
| --- | --- |
| Dec 12 23:31:51 | P1F supervisor phase completed; student and teacher finished. |
| Dec 12 23:31:52 | Our dyn_OR_s0 PID 58287 and dyn_OF_s0 PID 58288 launched on GPU 1/3. |
| Dec 12 23:31:55 | External PowerOPD ddp_v2 queue PID 31226 recorded smoke_running on identical GPU UUIDs. Its torchrun PID was 58304; workers were 58573/58574. |
| Dec 12 23:32:04 | Historical GPU telemetry: GPU 1/3 each 0 MiB. CPU-side startup/loading did not yet appear as GPU occupancy. |
| Dec 12 23:33:04–05 | Our supervisor recorded GPU 1/3 UUID changed or foreign compute process appeared, terminated its own workers (exit_code -15), released leases and exited failed with retry=false. |
| Dec 12 23:34:04 | GPU telemetry still records 4451 MiB per card after our workers exited. |
| Dec 13 00:12:06–07 | External PowerOPD torchrun received SIGTERM; its queue recorded failed. Logs do not identify the sender; this investigation sent no signals. |
| Dec 13 00:20:03 | External EOPD queue recorded full_running on GPU 0/1. |
| Dec 13 00:25:37 | External AOPD queue recorded full_running on GPU 2/3. |
| Dec 13 01:10–01:15 | All four current GPU workers resolve to the external OPRD environment. Our supervisor/workers no longer exist; no active project training or experiment queue found. An old CPU cluster_claim service remains, without a training supervisor. |

## Root cause and limits

GPU 1: GPU-6e7bdb7c-f0c1-d0b3-44f0-66304ca60f1c. GPU 3: GPU-ae212387-94cc-b493-b854-9d73b3d55476.

Our scheduler uses UUID flock files under /root/data2/w2s_mvp/deployment/locks. External PowerOPD uses a separate dynamic_gpu_claims.lock and claims registry. They do not share an exclusion mechanism. Both accepted the same cards during startup before CUDA contexts were visible. Identical UUIDs, the three-second launch separation, external smoke logs and our guard failure strongly support concurrent admission.

The immediate stopping cause is the foreign-compute guard, not a logged NaN or CUDA OOM. Worker logs stop at loading checkpoint shard 2/5. No role output directories, training updates, checkpoints or completed evaluations were produced in this run. retry=false means it will not resume when GPUs later become free.

Our error combines UUID drift and foreign-compute detection and does not save the offending PID snapshot. Exact detection cannot be reconstructed from our logs alone. Current Ray PIDs started later and are not evidence of the original offending PIDs.

## Server evidence

- /root/data2/w2s_mvp/runs/eaf_dyn_opsd_256_20261212_r01/: status.json, supervisor.log, dyn_OR_s0.log, dyn_OF_s0.log, gpu_plan.json
- /root/data2/w2s_mvp/releases/eaf_dyn_opsd_256_20261212_r01/eaf_launch.json; commit 63b2b0aa0f15ce525fec1543615942f5221452e1
- /root/data2/w2s_mvp/runs/eaf_p1f_hard_gate_20261212_r01/: status.json, P1F_s0/complete.json, P1F_s0/eval_P1F_s0@128.progress.json
- /root/data2/zhangminyu/jspace/merge/table1_native_20261211/poweropd_ddp_v2/: queue.log, queue_status.json, smoke.log
- /root/data2/zhangminyu/jspace/merge/table1_native_20261211/: eopd_queue_status.json, aopd_queue_status.json
- /root/data2/zhangminyu/jspace/vanilla/depth_screen_wiki_20261123/depth_transport_layerwise_pure_wiki_rerun_20261201/gpu_profile.csv

## Follow-up, not executed

Establish mutually recognized GPU reservations spanning CPU startup/model loading. Do not modify external project files without authorization. Preserve collision hard stops and retry=false; retain actual/expected UUIDs and offending PIDs in future diagnostics. Preserve this failed run and use a fresh identifier for any authorized recovery. Currently occupied GPUs cannot be used for recovery.
