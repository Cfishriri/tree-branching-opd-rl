# V4.1 fullresp-stepmean：旧机实施与交接

- 方案：GPT-6.2-Astra 审定稿与实施简报；V4.1 实验版本不变，`fullresp-stepmean` 为协议修订标识。
- 远端：`:32186` / `cs-d225a-8d1f2-server`。独立发布 `/root/blockdata/w2s_mvp/releases/v41_fullresp_old_20261201_203636`，运行目录 `/root/blockdata/w2s_mvp/runs/v41_fullresp_old_20261201_203636`。
- 状态：旧 `init_eval` 已自然完成并固定 SHA；`λ=0.10` 的 M2 按尺度门禁停下，B0 继续；`λ=0.012` 的 M2 已在 GPU 0 上卡并写出首条行为诊断。

## 实现和最小验证

1. 保留串行采样和官方评测。OPD 使用全响应有效位置（只去掉末尾单个 EOS），同一组 Reverse-KL 行分别用于每步均值选点、`0.10 × step_mean / 50` 梯度及 Action/非 Action 配对诊断。
2. 从独立 FP32 缓冲计算 RL 和已加权 OPD 的范数、比值与余弦。`g_R = 0` 时比值不可定义；仅首个 `g_R > 0` 批次在优化器步骤前检查 `[0.05, 2.0]`。失败记录证据，不改 λ、不重试。
3. 队列固定 `M2 → B0 → M1 → B2 → B1 → B0m`，各臂上限 `262,144` 训练生成 token，完整更新阈值 `32,768`；禁止本轮单卡 C1，`auto_stage2=false`。继承已验收清单 `/root/blockdata/w2s_mvp/runs/v41_cache_old_20261201_133859/manifest/manifest.json` 和模型哈希；只核对冻结清单摘要及已有评测资产，不重扫 3,553 个训练题文件。
4. 同一组五条测试：EOS、步均值与配对梯度、独立范数与零分母、更新前尺度门禁、基线证据复用与六臂调度。本地 Windows `5 passed in 3.12s`，旧机 Linux `5 passed in 2.07s`。命令：`python -B -m pytest -p no:cacheprovider -q tests/test_agentic_v41_fullresp.py`。远端证据：run 内 `cpu_acceptance_fullresp.json`、`cpu_acceptance_fullresp.log`。

## GPU 交接和结果

20:37（北京时间）复核时，PID 360379 仍在 GPU 0 评测，PID 360352 为 `stopping_after_workers`。GPU 0 有界占位守候 PID 390235 等旧进程退出，未实际加载占位模型；交接 PID 393027 等待基线自然结束和旧队列锁释放。未发送信号、未写 STOP、未触碰 GPU 1 外部进程。

官方 InitEval：`valid_unseen` 43/134（32.09%），`valid_seen` 48/140（34.29%），耗时 17,675.81 秒。SHA-256：`a5dfffe8a2a1763346b72452199fae6d8bfff3319aa2d8fca06db03ab6f1e23c`。

原队列于 2026-12-01 23:22:29（北京时间）派发。`λ=0.10` 的 M2 首个有信息批次（5 棵树、39,570 token）测得 RL 梯度范数 0.002297、加权 OPD 梯度范数 0.004753，比例 2.0691 超出上限 2.0，门禁阻止更新。B0 不使用 OPD，继续由旧监督器排空，旧失败产物保留。

## λ=0.012 接续

- 解析校准 `λ*=0.01208277`；冻结值 `0.012` 在原批次上预测 `r≈0.2483`，不等于新 run 实测。仅跑 `tests/test_agentic_v41_fullresp.py`：本地和远端各 5 项通过，未跑全仓回归或重扫训练集。
- 首次计划误带原 `cpu_acceptance_fullresp.json` pin，门禁拒绝，未派发 worker。获明确批准后，仅移除误带 pin，保留失败 run，复用不可变 release `v41_fullresp_lam012_old_20261202_005911`，从独立 run `v41_fullresp_lam012_old_20261202_010414` 通过 `check_plan` 后启动一次。
- 2026-12-02 01:04:15（北京时间）启动新监督器 `463599`，队列通过 `RELEASE` 释放占位 `460998`。01:06:23 核验 M2 `463657` 在 GPU 0 使用 20,034 MiB，写出首条行为诊断；尚未见完整首棵树或新梯度门禁证据。GPU 1 的 B0 `437134` 和监督器 `437117` 仍运行，已有两次更新。磁盘可用 6,551,769,088 字节（6.10 GiB）。
- 新队列只排 `M2 → M1 → B2 → B1 → B0m`，每臂 262,144 训练生成 token；独立队列锁仍共享每卡 UUID 锁。B0 完成并释放 UUID 锁后，新队列可接管 GPU 1，六臂汇总复用原 B0。
- 预计完成（北京时间）：双卡情景 12 月 3 日 12:40–15:46，单卡情景 12 月 4 日 12:24–17:34。依据 Stage 0 的 9.8212 tok/s、InitEval 实测和加载时间；GPU 1 实际接续时刻及各臂吞吐仍会影响 ETA。详见 `v41_fullresp_lam012_launch_receipt.json`。

## 复盘入口

关键入口：`trainer.ForestTrainer.score_scout` 与 `opd_loss.StreamingGradients.step`。练习：给定 `g_R` 范数 0.002、未加权 OPD 范数 0.006、λ=0.10，计算日志中的比值，再说明 RL 范数为零为何应为 null。该练习没有授予额外上卡任务，用户尚未实操。
