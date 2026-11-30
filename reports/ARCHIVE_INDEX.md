# 实验归档索引（2026-11-30）

本次保存代码、协议、测试及精选实验结果。它是现有工程的首次完整 Git 快照，不还原此前未提交的修改历史。聊天记录另行整理，设计讨论提示词和对话导出不在本次范围内。具体文件大小与 SHA-256 见 [archive_manifest_20261130.json](archive_manifest_20261130.json)。

## 当前路线：V3 离线采样信息量实验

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
- 历史设计、部署说明与协议在 docs/。其中 P1 为暂停提案，历史训练与推理成功率路线不覆盖当前 V3 目标。

## 归档边界与使用

- 代码、依赖文件、测试、协议和精选结果保持原路径。runs/ 默认仍被 Git 忽略，本次明确选择的证据被单独纳入；后续新结果须逐次选择提交。
- 完整服务器数据、模型与适配器权重、虚拟环境、缓存、临时文件、生成的 PDF 导出、本地服务器配置和认证资料不上传。本仓库不是完整服务器镜像，也不保证离线即可复现实验。
- 原报告可能引用未精选的原始日志、设计讨论或服务器绝对路径。它们是来源线索，不表示对应文件已进入 GitHub；归档清单才是本次文件范围的依据。
- 使用监控前按 monitor/README.md 创建本机配置。实际实验须核查冻结资产、运行环境和最新授权，不直接照搬历史启动命令。
- 以后按可验证的改动提交，并在新实验记录中保存 Git commit 与发布资产 SHA。首次快照保留原工作树的真实代码与结果，不伪造过去的提交日期。
