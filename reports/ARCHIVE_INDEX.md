# 实验归档索引（更新于 2026-12-04）

本仓库保存代码、协议、测试及精选实验结果。首次快照为 2026-11-30；本次补入此后至 2026-12-04 的更新，不还原未提交时期的修改历史。聊天记录另行整理，设计讨论提示词和对话导出不在本次范围内。当前归档文件大小与 SHA-256 见 [archive_manifest_20261204.json](archive_manifest_20261204.json)；[首次清单](archive_manifest_20261130.json) 仅描述首次提交的文件版本。

## 当前路线：V5.1 Action-only OPD + GRPO

- [V5.1 冻结协议](../docs/AGENTIC_V5_1_PROTOCOL_20261204.md)：32B → 8B；主对照为浅层交替分叉 `d∈{0,1}` 的 `M_action_OPD` vs `B_shallow_GRPO`，另有根节点独立多链 `B_root_GRPO` 辅助参考。每臂严格 150,000 训练生成 tokens；官方 `valid_unseen` 134 / `valid_seen` 140 独立贪心评测，单 seed 筛选不等于确证。
- [Stage 0 离线报告](../runs/agentic_v4_opd_20261130/v5_1_stage0_results_20261204/stage0_report_offline.json)、[科学裁定](../runs/agentic_v4_opd_20261130/v5_1_stage0_results_20261204/stage0_verdict_offline.json)、[分析与局限](../runs/agentic_v4_opd_20261130/gpt_astra_v5_1_stage0_analysis_20261204.md)、[深度诊断](../runs/agentic_v4_opd_20261130/v5_1_stage0_results_20261204/deep_diagnostics.json)、[互异命令审计](../runs/agentic_v4_opd_20261130/v5_1_stage0_results_20261204/diff_cmd_audit.json)。96 题采样和教师打分完整，科学裁定为 `INCONCLUSIVE`；校准阶段的工程 `STOP` 保留，不解释为科学结论。
- [首次过夜运行回执](../runs/agentic_v4_opd_20261130/v5_1_overnight_launch_receipt_20261204.json)、[复用采样续跑回执](../runs/agentic_v4_opd_20261130/v5_1_resume_queue_receipt_20261204.json)、[四卡 Stage 1 启动回执](../runs/agentic_v4_opd_20261130/v5_1_stage1_4gpu_launch_receipt_20261204.json)。截至 2026-12-04 13:37（北京时间）的快照，三臂已在新机四张 A800 启动；本次没有 Stage 1 最终训练或评测结果，不表示 GitHub 实时同步运行状态。
- 关键代码：[动作掩码](../w2s/agentic_v5_1/masks.py)、[训练](../w2s/agentic_v5_1/training.py)、[分析](../w2s/agentic_v5_1/analysis.py)、[四卡编排](../scripts/agentic_v5_1_stage1_4gpu.py)。历史失败运行和 STOP 未覆盖；修订使用独立 run。

## V4.1：六臂结果已结项

- [OPD for RL 协议](../docs/AGENTIC_V4_OPD_FOR_RL_PROTOCOL_20261130.md)、[Stage 1 实验报告](../runs/agentic_v4_opd_20261130/V4_1_STAGE1_EXPERIMENTAL_REPORT_20261202.md)、[六臂统计分析](../runs/agentic_v4_opd_20261130/gpt_astra_v41_6arm_analysis.md)、[结构化汇总](../runs/agentic_v4_opd_20261130/v41_stage1_6arm_results_20261202/analysis_summary.json)。
- 六臂与初始模型的逐题 `eval.json`、训练臂 `metrics.jsonl`、完成状态及冻结计划保留于 [结果目录](../runs/agentic_v4_opd_20261130/v41_stage1_6arm_results_20261202/)。初始 unseen `43/134`，B0 `46/134`，M1 `44/134`，M2 `39/134`；四项预注册对照 Holm 校正 p 均为 1，未证实收益，不自动进入 Stage 2。
- [Full-response 数值修复说明](../runs/agentic_v4_opd_20261130/v41_fullresp_report.md)、[离线信号审计](../runs/agentic_v4_opd_20261130/v41_offline_signal_audit_20261202.json)、[旧机到新机迁移回执](../runs/agentic_v4_opd_20261130/old32186_to_new34591_migration_receipt.json)、[M1 评测启动回执](../runs/agentic_v4_opd_20261130/v41_m1_eval_new34591_launch_receipt_v2.json)。Stage 0 历史失败与完成证据另见 [历史目录](../runs/agentic_v4_opd_20261130/v41_stage0_archive/)。

## V5：32B → 4B Stage 0 已结项，科学裁定 STOP

- [冻结协议](../docs/AGENTIC_V5_STAGE0_PROTOCOL_20261203.md)、[分析报告](../runs/agentic_v4_opd_20261130/gpt_astra_v5_stage0_analysis_20261204.md)、[留出报告](../runs/agentic_v4_opd_20261130/v5_stage0_results_20261204/heldout_report.json)、[科学裁定](../runs/agentic_v4_opd_20261130/v5_stage0_results_20261204/verdict.json)、[成本账本](../runs/agentic_v4_opd_20261130/v5_stage0_results_20261204/accounting.json)。
- 完整 120 题已落盘，数值与执行完成不等于方法成立。教师增量指标、留出类数及 shadow 触发率未达冻结条件，维持 `STOP`，未进入该版本 Stage 1；逐题摘要、冻结名单、拟合锁和探针随附于 [结果目录](../runs/agentic_v4_opd_20261130/v5_stage0_results_20261204/)。

## 资源与运行取证

- [占位信号诊断](../runs/agentic_v4_opd_20261130/HOLDER_SIGNAL_DIAGNOSIS_20261203.md)、[退出快照](../runs/agentic_v4_opd_20261130/holder_exit_inspection_20261203.json)、[信号取证](../runs/agentic_v4_opd_20261130/holder_signal_forensics_20261203.json)：2026-12-03 的两个占位记录 `reason=signal`，不足以追溯信号发送者。
- 最新资源规则见 [AGENTS.md](../AGENTS.md)：短时占位上限 10 分钟，优先真实实验负载，遵守空卡检查、UUID 互斥与历史 STOP。历史报告中的长时占位安排仅作为当时事实保留。
- 本次同步工作树中已删除的 `monitor-gpus.cmd`；监控入口为 [monitor/start.ps1](../monitor/start.ps1)，本机配置和认证资料继续排除。运行辅助脚本仍可能依赖服务器冻结发布包，归档不是完整部署镜像。

## 历史路线：V3 离线采样信息量实验

- [正式协议](../docs/AGENTIC_GRPO_TREE_OFFLINE_INFO_PROTOCOL_20261130.md)：相同 Actor 生成 Token 上限，比较独立轨迹与不同选点方式的树状采样；以初始 LoRA 梯度误差为主指标，不更新权重。
- [工程验收与部署回执](../runs/agentic_grpo_info_20261130/gpt_task2_receipt_final.md)：本地与 Linux CPU 验收、冻结资产、Pilot 队列、运行成本估算及证据边界。
- [本地最终验收](../runs/agentic_grpo_info_20261130/local_task2_final_acceptance.json)、[Linux CPU 验收](../runs/agentic_grpo_info_20261130/linux_cpu_validation.json)、[冻结发布清单](../runs/agentic_grpo_info_20261130/release_payload_manifest.json)。
- [冻结环境语义与选样取证](../runs/agentic_grpo_info_20261130/prereq_forensics_v4.json)、[Pilot 计划验证](../runs/agentic_grpo_info_20261130/pilot_plan_validation.json)。
- [2026-11-30 17:41 新机状态](../runs/agentic_grpo_info_20261130/v3_status_user_check_20261130_b.json)：当时监督器存活、等待资源、尚未派发 worker；[旧机检查](../runs/agentic_grpo_info_20261130/v3_old_status_user_check_20261130_b.json)。

这些是工程与排队证据，尚无 V3 方法收益结果。Pilot 完成后需审阅完整报告，Main 不会自动启动。历史回执和状态文件均按其自身时间解释。

## V2：结果、轨迹与训练信号审计

- [V2 设计](../docs/AGENTIC_V2_OPTIMIZATION_PLAN_20261129.md)。
- [联合结果报告](../runs/agentic_v2_20261129/analysis_20261130/V2_JOINT_ANALYSIS_REPORT_20261130.md)、[指标汇总](../runs/agentic_v2_20261129/analysis_20261130/metrics_digest.json)、[复核记录](../runs/agentic_v2_20261129/analysis_20261130/verification_receipt.json)。
- [执行器训练信号审计](../runs/agentic_v2_20261129/executor_training_signal_20261130/TRAINING_SIGNAL_REVIEW.md)、[汇总](../runs/agentic_v2_20261129/executor_training_signal_20261130/TRAINING_SIGNAL_SUMMARY.json)、[同节点续路案例](../runs/agentic_v2_20261129/executor_training_signal_20261130/TRAINING_SIGNAL_EXAMPLES.json)。
- [节点信息量审查](../runs/agentic_v2_20261129/node_information_analysis_20261130/SCIENTIFIC_REVIEW.md)、[逐 episode 指标](../runs/agentic_v2_20261129/node_information_analysis_20261130/episode_metrics.csv)。
- [具体题目轨迹](../runs/agentic_v2_20261129/trajectory_review_20261130/CASES.md)、[问题诊断](../runs/agentic_v2_20261129/trajectory_review_20261130/CASE_DIAGNOSIS.md)、[精选原始轨迹](../runs/agentic_v2_20261129/trajectory_review_20261130/selected_traces.json)。
- Dev、Confirm 与 Preflight 的汇总保留于 runs/agentic_v2_20261129/results_dev_dual_v2_20261130/。

混合节点数不等于独立题目数，也不直接证明训练收益；旧轨迹的早停、受控排除及 Token 记录限制见训练信号审计。

## 更早的实验与方向演变

- [Agentic MVE 报告](../runs/agentic_mve_report_20261129/AGENTIC_MVE_EXPERIMENT_REPORT_20261129.md)、[数值摘要](../runs/agentic_mve_report_20261129/computed_metrics_digest.json)。
- [配额故障诊断](../runs/agentic_quota_20261129/REPORT.md)、[V1 停止决定](../runs/agentic_quota_20261129/V1_STOP_DECISION.md)。
- [2026-11-26 综合报告](../runs/summary_report_20261126/REPORT.md)、[早期数学实验分析](../runs/analysis_20261125/REPORT.md)。
- 历史设计、部署说明与协议在 docs/。其中 P1 为暂停提案，旧路线及其授权按各自时间解释；当前路线与修订见上方 V5.1 协议。

## 归档边界与使用

- 代码、依赖文件、测试、协议和精选结果保持原路径。runs/ 默认仍被 Git 忽略，本次明确选择的证据被单独纳入；后续新结果须逐次选择提交。
- 完整服务器数据、模型与适配器权重、虚拟环境、缓存、临时文件、生成的 PDF 导出、本地服务器配置和认证资料不上传。本仓库不是完整服务器镜像，也不保证离线即可复现实验。
- 原报告可能引用未精选的原始日志、设计讨论或服务器绝对路径。它们是来源线索，不表示对应文件已进入 GitHub；归档清单才是本次文件范围的依据。
- 使用监控前按 monitor/README.md 创建本机配置。实际实验须核查冻结资产、运行环境和最新授权，不直接照搬历史启动命令。
- 以后按可验证的改动提交，并在新实验记录中保存 Git commit 与发布资产 SHA。首次快照保留原工作树的真实代码与结果，不伪造过去的提交日期。
