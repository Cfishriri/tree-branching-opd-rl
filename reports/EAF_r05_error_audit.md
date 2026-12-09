# EAF r05 historical failure audit

Ordered by the headings in error.md at the r05 review. Applies to the unified supervisor and both waves. CPU tests and source inspection cover the paths described here. GPU model loading, real training and runtime resource use require a separate authorized launch.

| Entry in error.md | r05 evidence or scope |
|---|---|
| 1. G1_PR checkpoint verification compared access time (2026-12-08) | Published checkpoint identity uses seed, forest counter and adapter contract. This release never compares file access times. |
| 2. OPSD-8B-Priv staging assumed a standalone Run06 contract (2026-12-08) | Reuse the frozen predecessor config at staging. Validate its required fields at preflight. No predecessor handoff or PID signal. |
| 3. MuSiQue V2 dynamic queue stopped after a clean delivery gate (2026-12-08) | A/F failures record per-arm exit codes and independent arms continue. Incomplete dependent comparisons cannot publish a final report. |
| 4. ADOPD-V6 fused action fixture row index (2026-12-08) | Production parser produces zero-based payload indices. Splice checks exact shifted indices against the client response. |
| 5. M11结束时间估算偏晚（2026-12-07） | No historical ETA is embedded. The update ledgers carry actual cumulative time and forest counts for a later estimate. |
| 6. 三基准队列首轮评测静默且退出状态失真（2026-12-07） | Record launch PID/UUID, model readiness, per-batch eval progress, exit code and STOP. A dead supervisor requires external health verification. |
| 7. Colab 笔记本识别提示不明确（2026-12-07） | Outside EAF. Neither wave operates a Colab UI. |
| 8. GPU 监控登录流程错误（2026-12-07） | Outside EAF. Neither wave performs browser sign-in. |
| 9. ERR-001｜防御性实验设置导致核心方案完全退化为空壳补丁（2026-12-04，V5.1 Stage 1 复盘） | E uses the root control. A/F receive full dense supervision with gradient parity. F adds a directed intervention and branch-specific credit. |
| 10. ERR-002 \| Literal song title misclassified as a hop reference (2026-12-05) | Outside EAF. ALFWorld does not parse MuSiQue hop references. |
| 11. ERR-003 \| Official graph suffix omitted from ID validation (2026-12-05) | Outside EAF. ALFWorld uses its own 140/134 roster and task IDs. |
| 12. ERR-004 \| Focused pacing test assumed every final block fits (2026-12-05) | Four forests per update and complete rollout batches; no variable token cutoff or partial final unit in these budgets. |
| 13. ERR-005 \| Paramiko exclusive create did not enable write access (2026-12-05) | Stage through an isolated incoming directory and publish the complete release. No exclusive read-only SFTP write. |
| 14. ERR-006 \| Remote environment shadowed the staged watcher test import (2026-12-05) | Staged scripts package includes its initializer and both CLI imports resolve under the release root. |
| 15. ERR-007 \| Watcher deployment counted its test STOP fixtures as historical (2026-12-05) | Own run STOP exclusively. Never enumerate or delete historical or fixture STOP files. |
| 16. ERR-008 \| Two-seed deployment read historical STOP paths relative to the SSH login directory (2026-12-05) | Absolute verified project root and own run STOP. No relative historical paths. |
| 17. ERR-009 \| Ray process title qualification depended on its current training phase (2026-12-05) | Foreign PIDs and UUIDs come from live NVML. No Ray titles or historical PIDs are required. |
| 18. ERR-010 \| V2 intake assumed the older watcher STOP baseline schema (2026-12-05) | No watcher baseline schema or old STOP inventory is consumed. |
| 19. ERR-011 \| V2 intake rejected a successful pytest summary containing warnings (2026-12-05) | Pytest exit code governs success. Warning counts are informational. |
| 20. MuSiQue V2 preflight fixture \| Incorrect standard deviation expectation (2026-12-05) | Outside EAF. No teacher-score population-standard-deviation gate. |
| 21. MuSiQue V2 watcher \| Dispatch-time holder PIDs expired before admission (2026-12-05) | No holders, PID allowlists or eviction. Both UUID leases and NVML recheck precede launch. |
| 22. Colab ALFWorld \| Teacher lifetime retained through validation (2026-12-06) | Wave 2 teacher owns its separate GPU. Evaluation uses the student with blind contexts and no teacher calls. |
| 23. Colab ALFWorld \| Thought fixture expected a leading-space token to survive (2026-12-06) | F retains original thought IDs and validates the shifted Action mask. Thought and EOS rows are excluded from intervention loss. |
| 24. Unified 3-benchmark setup \| ScienceWorld wheel download stalled (2026-12-07) | Outside EAF. No ScienceWorld package installation. |
| 25. Unified 3-benchmark tests \| Global close mock captured unrelated descriptors (2026-12-07) | Lock fixture replaces only uuid_lock. It observes simultaneous ownership and release after post-lock contention. |
| 26. Unified two-benchmark tests \| Linux model path compared literally on Windows (2026-12-07) | Linux deployment paths used on Linux. Synthetic files use the pytest tmp_path on Windows. |
| 27. Unified two-benchmark setup \| Direct bitsandbytes wheel transfer stalled (2026-12-07) | Outside EAF. No bitsandbytes wheel or quantized teacher. |
| 28. ScienceWorld 单卡设计擅自增加多余“熵分叉”训练臂（2026-12-07） | Only E and the approved A/F queue are dispatched. No entropy arm. |
| 29. Unified two-benchmark Linux focused tests \| Five-second target exceeded (2026-12-07) | Record measured test and preflight durations. Cold imports may exceed an approximate timing estimate. |
| 30. Rented ScienceWorld A800 setup (2026-12-07) | Direct argv for workers, bash array argument test, model/tokenizer fingerprint verification at load, masked legal actions and replay equality. No ScienceWorld JVM or NF4 model. |
| 31. Rented ScienceWorld A800 \| Evaluation CUDA OOM (2026-12-07) | Evaluation, decoding and fork scoring use inference mode. Production memory under a real GPU load remains unmeasured. |
| 32. 部署/修复验收后未同步交付可直接复制的启动命令（2026-12-07） | Wake prints PID, status/log paths and cooperative STOP command. |
| 33. 给自租独享卡派单时仍夹带共享机式多余检验（2026-12-07） | Shared host admission only. No changes to self-rented launchers. |
| 34. SSH 桌面快捷方式 \| 嵌套引号导致工具调用解析失败（2026-12-07） | No Windows desktop shortcut. Wake is a Bash file with explicit arguments. |
| 35. ADOPD-V6 handoff \| Stale MuSiQue V2 prompt assertion (2026-12-08) | No MuSiQue template changes. ALFWorld student decodes blind prompts, teacher receives privileged context only during training. |
| 36. ADOPD-V6 handoff \| Remote scripts import shadowing (2026-12-08) | Release root precedes installed modules and contains scripts/__init__.py. |
| 37. ADOPD-V6 handoff \| Linux Python lacks memfd and pidfd wrappers (2026-12-08) | Existing memfd/libc fallback. Short Unix socket path; no pidfd dependency for EAF. |
| 38. ADOPD-V6 handoff \| Immediate post-exit GPU admission rejected (2026-12-08) | Recheck after both UUID locks, then just before every spawn. Queue waits for residual driver memory to clear. |
| 39. ADOPD-V6 run02 \| ScienceWorld required public prompt overflow (2026-12-08) | Outside EAF. The 6144-token ALFWorld model contract and crop logic remain active. |
| 40. ADOPD-V6 run02 \| Three hotfixes for run03 (2026-12-08) | Zero-row skip and finite numeric checks remain. Fixed forest budget removes historical token ceiling. ScienceWorld prompt packing is outside scope. |
| 41. ADOPD-V6 run04 \| Shared GPU admission refused after run03 stop (2026-12-08) | Admission records the first rejected sample. Worker release waits for memory and compute PID clearance. |
| 42. ADOPD-V6 run05 \| ScienceWorld stochastic prefix replay (2026-12-08) | Verify exact replay state at every command and compare blind prompts. No ScienceWorld stochastic fallback for ALFWorld. |
| 43. ADOPD-V6-NoPriv \| Dispatcher pidfd compatibility (2026-12-08) | No external signaling or pidfd operations. |
| 44. ADOPD-V6 run06 \| Deployment verification at the shell boundary (2026-12-08) | Remote preparation runs CPU-only and never submits a launch. No pytest-text gates or retry-on-SSH-timeout launch. |
| 45. MuSiQue V2 dynamic queue \| Heavy CPU import and missing training gate (2026-12-08) | CPU supervisor imports only lightweight evaluation contracts. Baselines must be completely validated before the smoke starts. |
| 46. MuSiQue V2 动态队列 v3 \| 外部作业 1 秒切换间隙抢入 GPU 3 致 `G1_PR` OOM（2026-12-08） | Two clean snapshots around pair locks, per-spawn recheck and live foreign-process monitoring. The requested immediate queue supersedes the historical 30-second gate; external uncooperative schedulers can still race. |
| 47. ADOPD-V6 给 32B 教师注入特权信息却未同步安排无特权 32B 消融臂（2026-12-08） | F/A compares two privileged-teacher mechanisms. No isolated causal attribution to privilege and no additional arm beyond the approved design. |
| 48. 过度防御地细化实验设计导致 ALFWorld 分叉与师生分歧主线长期误判、迟迟未出结果（2026-12-08 复盘） | Dense OPD with parity, branch RL mask and real conversion ledger. Signal strength and delivered updates are measured when trained. |
| 49. GPU 0/2 r02 \| Post-launch receipt assertion (2026-12-08) | Non-target evidence is recorded independently. Later, check for owned PIDs on non-target GPUs and allow unrelated external jobs to change. |
| 50. GPU 0/2 three-benchmark queue \| GPU evidence during cold initialization (2026-12-08) | PID and UUID are recorded on spawn. No fixed cold-start VRAM or wall-clock threshold. |
| 51. ALFWorld 640k \| Remote log prefix truncation (2026-12-09) | Health and completion use structured JSON. Human-readable log fragments are not parsed as gates. |
| 52. ALFWorld 640k \| Update-8 的 144k Token 上限未随 640k 总预算放宽致 `adopd_s0` 误停（2026-12-09） | No token-based Update-8 stop. +6 pp, LR tripwires and 25% conversion are informational or warning-only. |
| 53. ALFWorld s0 recovery audit clarification (2026-12-09) | Only in-place E smoke continuation. Pinned evaluation validates seed, learned tensor contract and forest counter from the saved checkpoint. |
| 54. 2026-12-09 �� EAF Wave 1 handoff audit | Exercise both LR winners and dynamic devices, publish per-GPU baseline files and the winner decision, and write E_s0 outputs under the new arm name. |
| 55. 2026-12-09 �� EAF Wave 1 stop and startup observability | Write the CPU waiting phase before admission; STOP is checked during polling and rollouts, and the teacher socket loop observes it while idle. |
| 56. 2026-12-09 �� EAF determinism fallback | Mismatch pins subsequent evaluations to GPU_A. The second smoke and missing milestone results are filled using saved checkpoints. |
| 57. 2026-12-09 EAF Wave 1 r01/r02/r03 启动连环故障（r04 已修复） | Static checks include time members and unresolved globals; use real TrainLane objects and validate 35/50-turn and read-only token budgets. |
| 58. 2026-12-09 EAF Wave 1 r04 崩溃丢卡重大事故（三大根因） | Role and batch temp ownership, interpreter reuse, exact-roster fsync and atomic replacement, coordinator-visible completion markers and end-to-end simulation cover the r04 failure paths. |
| 59. 2026-12-09 EAF r05 local audit | Newline-delimited metrics are independently parsed; the real constrained splice and optimizer are exercised with small CPU tensors. |
