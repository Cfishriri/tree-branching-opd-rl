# 当前四卡并行批次

日期：2026-11-25，Asia/Shanghai。用户明确要求先把耗算力任务运行起来，后续再分析。真实预检已通过，原串行队列已停止。新服务器项目路径为 /root/data2/w2s_mvp。

当前由 w2s.parallel_batch 管理四个单卡任务：GPU 0 GRPO、GPU 1 random、GPU 2 weak、GPU 3 节点价值标签采集。通过空闲检查、项目锁和各 GPU UUID 锁后同时启动；这次明确授权的并行批次无需再等待十分钟。

- 配置：runs/queued_20261125/parallel_plan.json。
- 当前状态：runs/queued_20261125/parallel_queue/state.json。原 queue/state.json 为已停止的串行队列历史。
- 各任务日志：parallel_queue/{pilot_grpo,pilot_random,pilot_weak,node_labels}.log。
- 三组 pilot 的输出路径和 65536 训练 Token / seed 42 / 固定 32 题评测不变。
- 标签输出：runs/queued_20261125/node_labels/{nodes,questions}.jsonl。64 道题取自 GSM8K train 中原 pilot 前 1024 道之后的样本；按题分为 48 训练/16 验证。每题至多 4 个分层随机节点，每节点 4 条续采，全部新生成量上限 557056 Token，单独记账。
- 标签 features 仅包含题目 Token、节点前缀、节点位置及预设剩余长度。未来续写、答案和结果在 labels/evidence 或 questions 文件中，只能用于训练目标/核验，不能作为评分器输入。
- 小模型原始分歧和大模型熵一并保存作为基线。该批生成监督数据，不训练 OPD 或价值头。
- 任一已启动任务失败会被记录，不重试；其他已启动的独立任务继续完成。三组 pilot 成功后自动生成图，图仅供后续分析，不据初步输出宣称方法有效。
- 并发运行共享 CPU、磁盘与宿主资源。Token 预算仍严格一致，墙钟曲线注明并发条件；最终速度优势需独立复测。

当前四个任务已同时启动，STOP 文件不会中断它们。需要提前终止某个正在运行的实验时，应明确指定任务并先检查 PID；不向旧串行队列发送停止指令来冒充终止当前批次。

## 启动证据

服务器完整测试 62 passed / 1 Windows 专用 skipped。并行调度 PID 1299；GRPO/random/weak/标签进程 PID 为 1308/1316/1324/1332。13:47:53 四进程分别占用指定 GPU，权重分片已加载，缓存和临时路径逐项核验在项目内。该时点还未完成初始评测，后续状态读取 state.json。

13:49:50 标签已产出 3 题、12 个节点、7560 个新增 Token。13:50:19 四卡显存约 6733/6733/7723/7975 MiB，利用率 40/40/40/49%，本地监控已正确显示各任务。三组 pilot 仍在初始评测，完整运行与效果尚未验收。监控变更的 14 项本地测试通过；不因预检成功或进程运行认定方法有效。

## 学习入口

代码入口：w2s/parallel_batch.py 的 run，以及 w2s/collect_labels.py 的 collect_question。当前接触到“任务并行”和“训练预算公平性”是两件不同的事。小练习：从 questions.jsonl 选一题，用主链长度加该题各节点所有新后缀长度，核对 generated_tokens；不要重复计入分支共享前缀。用户未实际练习，暂不记录为独立掌握。
