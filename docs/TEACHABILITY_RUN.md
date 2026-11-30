# GRPO 节点可教性实施与运行方案

2026-11-25：用户授权执行层次 B。14B 策略、7B 评分器；替代暂停的梯度投影/硬筛设计。首先占用实际空闲 GPU 做标注与真实预检，忙卡不启动。新服务器所有写入仍在 /root/data2/w2s_mvp。

对同一前缀的四条独立续采，标签 y=1 当且仅当分支奖励同时含 0 和 1。主轨迹奖励不加入。若独立同分布成功率为 p，混合概率为 g4=1-p^4-(1-p)^4；p=.5 时为 .875。有限四次全错不等于真实 p=0，混合也不保证泛化收益。成本单独预测，不假设 p 接近 .5 就更短。

固定 512 题标签池，每题按深度分层随机取至多 4 节点，每节点四分支；题级 384/64/64 训练/验证/留出。完整前缀、14B 因果窗口熵/最大概率及深度特征为输入，未来分支与答案只作标签/证据。512 题后另保留 256 题 development，在线训练排除这些 768 题；test 1319 题完整评测。初始完整回答上限 2048，记录截断并在正式训练前锁定是否统一升级 4096。

7B LoRA rank 8，混合事件用 BCE，成本以实际四后缀 Token/该节点最大四后缀预算作归一化 MSE；两头同时训练。节点分数为 sigmoid(mixed)/(主链生成成本+预测四后缀成本)。相同问题/节点间比较，保留深度基线以识别仅选短后缀的捷径。

实施顺序：
1. w2s/teachability_labels.py：参数化标注，正确的四分支标签、精确账本、因果特征、分割与状态。验证主链不能改变标签；CPU tiny 真模型检查。
2. 在空闲卡启动冻结 14B 标注并核验真实输出；保存不可变源码快照与完整参数。标注不依赖重要性采样比值，不能冒称 actor 训练预检已通过。
3. w2s/node_scorer.py：7B LoRA 双头训练与加载；检查参数有更新、基座冻结、模型保存重载一致、题级隔离、Brier/成本误差/选择效率。
4. w2s/rollout.py、w2s/train.py：接入同父节点四分支 GRPO；标注池和 development 排除，增加数值概率诊断，再做真实 actor 预检。通过前不启动正式大批次。
5. 同预算比较 GRPO/random/entropy/learned（原始 weak 作消融）；训练生成硬对齐，评测、标签与评分器训练成本独立记录。

此次启动目标优先完成第 1–2 步并准备后续可运行代码，不把数据采集称为已完成特化或已完成 RL。正式训练规模须以真实吞吐、长度、数值预检决定，保留全 1319 题评测。每次实际启动报告北京时间、GPU、预算、预计结束区间；日志进度用于修正估时。

当前约束：web 工具对 TA-OPD 检索未返回可核验来源，因此不声称复现该论文；实现根据用户给出的明确四分支监督定义。

## 实际启动与验收

- **16:06 phase 2 更新**：用户要求真实批量前向。新快照为 releases/scorer_batch_20261125_v2，接续监控 PID 31563，输出改为 scorer_batched/；phase2_batch_handoff/status.json 为接续权威状态，phase2_batch_handoff/scorer.log 为新训练日志。以下同进程接续描述为原始启动记录。
- 旧进程提前载入单样本实现，不能热改。原 scorer/ 下的 BATCH_HANDOFF.json 在其 mkdir 保护处有意阻止旧拟合，旧 pipeline/queue 保留 expected FileExistsError；接续仅接受该精确错误及完整标签，并等待原锁释放和同一 GPU 空闲。其他失败不会自动启动/重试。
- 有效 batch 仍为 8，microbatch 对照 1/4/8；完整前缀、同一随机分组与学习率不变。最长前缀容量检查及三次同步计时后选择最快可用档；初估 phase 2 1–4 小时，实际 preflight/epoch 日志修正。训练真实 Token 与 padded slots 分列，预检不更新参数。
- 新版本地测试 75 passed / 10 skipped，服务端 84 passed / 1 skipped。测试证明小模型实现一致性与交接流程，不代表 7B 加速效果或研究增益。GPU 批量预检待标注结束后运行。
- 北京时间 2026-11-25 15:20:03，新服务器 GPU 3，监督进程 16585、工作进程 16598。
- 运行目录 `/root/data2/w2s_mvp/runs/teachability_20261125`，`labels/` 为标注，`scorer/` 为随后自动训练的 7B，`queue/labels_then_7b_specialization.log` 为合并日志；`pipeline_plan.json` 固定参数。
- 不可变源码快照 `/root/data2/w2s_mvp/releases/teachability_20261125_v1`，全局与 GPU 锁仍位于项目根目录 `deployment/locks`。服务端 CPU 验收 66 passed / 1 skipped。
- 15:21:47 首个真实节点已落盘，四条后缀共 623 Token，连同主链共 838 Token；四条均正确，混合标签为零。Torch 峰值 allocation 27.95 GiB。
- 初估标注 2–8 小时、7B 训练 1–4 小时；准备流水线预计北京时间 11月25日18:20 至 11月26日03:20 完成。首题不足以代表总吞吐，后续检查据实修正。没有自动启动正式四组 RL。
- 15:23:14 已完成 6 题、5 节点、20 后缀、4907 Token，未截断。v1 的显存峰值为同进程累计峰值；评分器标签对应初始 14B，后续 RL 中的策略漂移仍须验证。

## 后续 RL 接口（已在本地接入，未改动运行快照）

- `--method learned --scorer-path <scorer/best> --sibling-groups --group-size 4 --top-k 1`：使用特化评分器，主链只用于选点并照常计入预算，四个同父节点后缀计算相对优势。`random`、`entropy` 使用相同分组规则；`grpo` 为独立四链。
- `--train-offset 768 --train-size 6705`：排除最前 512 题标注池及随后 256 题 development；所有组使用相同训练池。learned 额外检查标签 ID 不与训练 ID 重叠。
- `--max-new-tokens 2048 --eval-max-new-tokens 2048 --max-prompt-tokens 2048 --eval-size 1319`：长度必须与评分器元数据一致，真实截断检查通过后才锁定正式实验。
- 数值诊断记录 log-prob 差的 99 百分位、ratio 超界比例和真正激活的 clipping 比例。CPU 测试不代替 14B BF16 预检。
- 本地新增接口测试后 62 passed / 9 skipped；四兄弟随机分叉 CPU smoke 256 个训练 Token、96 个评测 Token、4 次 optimizer 更新，账本验证通过。该结果只验工程链路，不用于数学结论。
