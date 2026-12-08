# Agentic ALFWorld：GRPO 树状采样实验（该实验推进到V5发现ALFworld短程agnetic任务存在严重前缀依赖，选点分叉收益已达边界，接下来放弃并且转向multihop）

当前目标是在相同执行器生成 Token 预算下，验证树状采样与教师指导能否提供更有效的 GRPO 学习信号。当前路线为 V5.1：Qwen3-32B 指导 Qwen3-8B，在浅层分叉上比较纯 GRPO 与 GRPO + Action-only OPD；每臂训练生成预算为 150,000 tokens，并在官方 valid_unseen / valid_seen 上独立贪心评测。

- 当前实验协议：[V5.1 冻结协议及 Stage 1 修订](docs/AGENTIC_V5_1_PROTOCOL_20261204.md)。
- 实现入口：[采样](w2s/agentic_v5_1/rollout.py)、[动作掩码](w2s/agentic_v5_1/masks.py)、[训练](w2s/agentic_v5_1/training.py)、[四卡编排](scripts/agentic_v5_1_stage1_4gpu.py)。
- 归档范围、结果与证据索引：[ARCHIVE_INDEX](reports/ARCHIVE_INDEX.md)。
- 项目历史与各次检查的时间：[STATE.md](STATE.md)。状态文档中的运行信息是带时间的历史快照，不代表 GitHub 上有实时监控。

本仓库首次归档于 2026-11-30，最近更新于 2026-12-04。本次补入 V4.1 六臂完整结果、V5 / V5.1 Stage 0 分析与关键运行回执。截至 2026-12-04 13:37（北京时间）的已核查快照，V5.1 Stage 1 三臂已在四张 A800 上启动，尚无最终结果。克隆或上传仓库不会启动实验。模型权重、环境、凭据、大量原始运行产物及聊天记录不在本次归档范围内。以下保留项目早期 GSM8K MVP 的说明与运行方式，不能据此替代当前 Agentic 协议及启动授权。

## 历史起点：Weak-to-Strong 节点预算分配 MVP

目标：验证冻结小模型选点，能否在相同**训练探索生成 Token** 下提高大模型的 GSM8K 准确率。当前是轻量 LoRA GRPO 实现，**没有 OPD 蒸馏损失**。用户确认两张 A800，每卡显存待启动检测；每张卡独立跑一个实验组，不做跨卡 DDP。

本地验证使用随机初始化 tiny Qwen 和合成奖励，只验证代码路径。服务器真实训练、显存、吞吐及效果仍须实测。默认规模是 pilot，不能保证一天内出现提升。

Windows 双服务器实时监控：在项目根目录运行 `powershell -NoProfile -ExecutionPolicy Bypass -File .\monitor\start.ps1`，默认每 10 秒刷新 GPU、进程和已知队列，Ctrl+C 退出。使用已有 SSH 密钥和加密凭据，详细说明见 [monitor/README.md](monitor/README.md)。

## 极简技术栈与实验定义

- Python 3.11、PyTorch 2.6.0、Transformers 4.51.3、PEFT 0.15.2，固定版本，不宣称最新版。
- Strong：Qwen2.5-3B-Instruct，BF16 + LoRA rank=16，训练 q/k/v/o projection。
- Weak：Qwen2.5-0.5B-Instruct，冻结，仅 teacher-forcing 前向，不生成答案、不更新参数。
- GSM8K main：固定 1024 道 train、64 道 test；data_seed=123，test 不参与选点或训练。
- 默认 131072 个训练探索 Token，每 32768 Token 评测，初始模型也评测。
- 每组最多 5 条轨迹；分叉组为主链 1 条 + Top-1 节点的 4 条续采。可设 Top-K，预算均分并分配整数余数。
- 三个必跑组：grpo 独立采样、random 随机分叉、weak 弱模型分歧选点分叉。另提供 entropy 强模型熵选点消融。
- 温度固定为 1、全分布抽样，无 top-p/top-k 截断，行为概率与训练分布一致。
- 完成长度上限 512，包括分叉共享的 completion 前缀。提示最长 512，过长题目过滤而非静默截断。

首日选轻量自研路径的理由：需要直接改树形采样和精确预算截断，单卡 LoRA 共用一条训练路径更容易核查。当前不提供 veRL/OpenRLHF 的分布式调度、vLLM 吞吐或故障续训能力。

### 可教性代理：因果窗口内的弱强似然差

对主链 token x_t，p_s、p_w 是强/弱模型在相同 token 前缀上的概率。节点 n 表示在第 n 个 completion token 后分叉：

    S(n) = mean_{t=max(1,n-w+1)..n} clip(log p_s(x_t|x_<t) - log p_w(x_t|x_<t), 0, 10)

默认 w=32；候选点步长 32、最多 8 个，保留至少 32 token 的原主链尾部。选分数最高的 K 个节点。核心实现：w2s/core.py 的 teachability，只有两行计算。

它表示“强模型已接受、弱模型不易解释”的片段；不是精确 KL、校准价值函数，也不能预先认定分歧就是可教性。评分只看节点前内容；整条主链用于发现候选位置，离线排序不等价于在线逐 token 决策。

第二代理由 entropy 实现：节点前窗口内强模型预测熵均值，用于检验收益是否只是一般不确定性选点。弱模型熵/探针及 OPD 不在首版额外堆叠。

### 更新定义与边界

同一道题的最终 0/1 reward 做组内均值和标准差归一化：

    A_i = (r_i - mean(r)) / (std_population(r) + 1e-4)
    ratio_it = exp(log pi_current(x_it) - log pi_behavior(x_it))
    loss = -mean_i mean_{t in new_suffix_i} min(ratio_it*A_i, clip(ratio_it,0.8,1.2)*A_i)

主链训练全部生成 token 一次；分叉只训练新采样后缀。前缀仍作为条件参与计算和梯度传播，“掩码”指不对复制前缀重复施加 token 似然损失，并非 detach 所有前缀激活。

每组一次 optimizer step，单轮 on-policy 更新，KL 系数 beta=0，没有 reference model。第一轮 ratio 接近 1，clip 主要是保护和接口一致性，不宣称多轮 PPO。全 0/全 1 组跳过更新并记录，生成仍计费。预算末尾可能仅一条轨迹，照常计费但不能产生组内相对优势。

这是 GRPO 目标与条件分支采样的实验变体：分支相关，选点不求导，问题组内优势不是严格的逐节点无偏价值估计。首版没有完整细粒度信用分配理论。弱模型只指导预算，不能称为 OPD 蒸馏已验证。

## 服务器一键启动

复制项目到 Linux 服务器，在项目根目录执行。需要 Python 3.11、可用 NVIDIA 驱动，以及模型/数据 Hub 网络或缓存访问权限。

~~~bash
bash scripts/setup.sh && bash scripts/run_all.sh
~~~

setup.sh 创建项目 .venv，安装固定 CUDA 12.4 PyTorch wheel 与依赖，跑测试并检查 CUDA/BF16。不要复制本机 Windows .venv。

run_all.sh 默认 GPUS="0 1"，前两组各占一张卡，完成后启动第三组；每组从同一基础模型重新初始化 LoRA，默认 seed=42。sweep 开始时将模型/数据 main 解析为 commit SHA，所有组使用相同 SHA。依赖清单和显卡信息随结果保存。

先做真实 GPU 小预算贯通：

~~~bash
TOTAL_TOKENS=4096 EVAL_EVERY=4096 EVAL_SIZE=8 MAX_NEW=256 \
RUN_DIR=runs/gpu_preflight bash scripts/run_all.sh
~~~

这是真模型 + 真 GSM8K，区别于 --smoke。检查三组 status.json 完成、train.jsonl 存在非零梯度更新，以及 weak 确实出现 selected 和非零 weak_forward_tokens。全同奖励导致零更新时，不能写“RL 更新已跑通”；先看样本、答案格式和截断。

然后跑 pilot；扩大预算前依据实际吞吐估算时间：

~~~bash
RUN_DIR=runs/pilot_3b bash scripts/run_all.sh

# 显存和小预算已验证后，可切 7B。
STRONG_MODEL=Qwen/Qwen2.5-7B-Instruct RUN_DIR=runs/pilot_7b bash scripts/run_all.sh

# 扩展实验，显著增加耗时。
SEEDS="42 43 44" TOTAL_TOKENS=262144 EVAL_EVERY=65536 EVAL_SIZE=128 \
METHODS="grpo random entropy weak" RUN_DIR=runs/expanded bash scripts/run_all.sh

# 只有一张卡时顺序执行。
GPUS="0" RUN_DIR=runs/single_gpu bash scripts/run_all.sh

tail -f runs/pilot_3b/weak_42.log
~~~

已有输出目录拒绝覆盖。失败不自动换参数重试。checkpoint 保存 LoRA adapter，携带固定基础模型 revision；首版没有 optimizer/RNG 续训，故障后在新目录重跑相同设置。

双卡并行仍共享 CPU/磁盘，墙钟结论适用于记录的负载条件。正式时间效率结论必要时用 GPUS="0" 顺序复验。每组记录显存容量和 GPU 编号。

## 等预算与输出

用户确认主口径：**训练探索生成 Token 严格相等，评测单列**。

| 字段 | 定义 |
|---|---|
| rollout_tokens | 新采样训练 Token，含主链、分支后缀、EOS、失败/截断/无优势组 |
| eval_tokens | greedy held-out 评测实际生成 Token |
| total_generated_tokens | 前两项之和，评测早停可不同，不声称严格相同 |
| strong_forward_tokens | rollout+eval 输入 token 槽位，含 prefix prefill、结束 batch 行的计算 |
| weak_forward_tokens | 弱模型完整前向输入 token 数，没有 weak 生成 token |
| train_forward_tokens | 更新前向输入 token 数，含作为条件的前缀 |
| train_loss_tokens | 实际进入非零优势更新损失的 token 数 |
| scoring_seconds | 弱模型评分 CUDA 同步耗时 |
| training_seconds | 采样+评分+更新，不含 held-out 评测/保存 |
| wall_seconds | 就绪后的训练、评测、此前 checkpoint 保存累计时间 |
| end_to_end_seconds | 另含本组模型与数据加载时间 |

输入 token 数不是 FLOPs：attention 长度、激活重算、反向和模型尺寸都不同。**等生成 Token 不能直接证明等算力有效**；需要同时看时间曲线和打分开销。

同一节点的兄弟分支共用一次 prefix prefill。主链和不同节点之间暂不保存全部 KV 快照，选点后会重算该前缀；开销已进入 forward 计数和墙钟。共享前缀不再次计为新生成 Token。

每组输出：

- manifest.json：参数、来源 SHA、依赖版本、数据指纹、题目 ID、代码哈希和硬件。
- metrics.csv：初始点和严格 Token checkpoint 的准确率及成本。
- train.jsonl：奖励、分数、选点、后缀边界、轨迹 token ID、梯度、零更新及 log-prob 重算误差。
- eval.jsonl：逐题答案、预测、截断与奖励，供核查。
- adapter_tokens_N：各点 LoRA adapter。
- status.json：loading / running / completed / failed，不把启动视为成功。

sweep 完成自动出图，也可：

~~~bash
source .venv/bin/activate
python -m w2s.plot --root runs/pilot_3b
~~~

生成 PNG + SVG：accuracy_vs_rollout_tokens、accuracy_vs_total_tokens、accuracy_vs_wall_clock，以及 final_summary.csv。使用实际横坐标、不插值。绘图前核查配置、数据、代码和 Token 网格，拒绝混用不同版本或 synthetic smoke。

阴影为逐点 Wilson 题目抽样区间，不是跨 seed 训练方差。单 seed、64 题只适合观察趋势；不能据此认定假设成立。若看 test 曲线后继续选超参，后续需要另留最终评测集。

## 模块与验证

服务端错峰排队见 [docs/IDLE_QUEUE.md](docs/IDLE_QUEUE.md)：先做 CPU 验证，再由 GPU 连续空闲超过 10 分钟的门槛启动真模型预检和三个等训练 Token 的 pilot。

| 文件 | 职责 |
|---|---|
| w2s/backend.py | KV 前缀复用、批量续采、行为概率、weak 前向 |
| w2s/rollout.py | 主链、候选节点、各组采样、后缀损失边界 |
| w2s/core.py | Token 账本、可教性、数值奖励、GRPO 目标 |
| w2s/train.py | LoRA、训练循环、评测和日志 |
| w2s/data.py | 固定 GSM8K 切分和提示 |
| w2s/prepare.py | 固定模型/数据 revision |
| w2s/plot.py | 对比一致性、曲线与汇总 |
| scripts/*.sh | Linux 安装、双卡编排和 CPU smoke |

离线验证无需下载模型/数据：

~~~bash
python -m pytest -q
python -m w2s.train --smoke --method grpo --output runs/smoke/grpo
python -m w2s.train --smoke --method random --output runs/smoke/random
python -m w2s.train --smoke --method weak --output runs/smoke/weak
python -m w2s.plot --root runs/smoke
~~~

或一次核查四组、逐条计数和绘图：

~~~bash
python scripts/verify_local.py --output runs/local_check
~~~

当前验证结果见 docs/VERIFICATION.md：24 项测试通过，四组真实 tiny 模型闭环及曲线生成通过；真实 GPU 实验待运行。

smoke 使用真实 tiny Qwen + LoRA 前向/反向，奖励为 token ID 和的奇偶性，不是数学正确率。图上强制标注合成验证。不要放进效果汇报作为实证。

测试覆盖：预算边界、EOS 后不再抽样、缓存与完整前向概率一致、weak 索引、分叉前缀掩码、冻结参数、LoRA 实际变化、全同奖励不更新、adapter revision。固定版本接口由本机源码与 tiny 模型验证；真实 Hub 下载在本机超时，远端真权重兼容性仍待服务器验证。

## 一天内的推进顺序

1. 安装与真实 GPU 小预算贯通：排查下载、tokenizer、显存和 reward。
2. 三组 pilot：确认非零优势更新、实际分叉、截断率，再根据吞吐定剩余预算。
3. 先比较 weak vs random 隔离选点贡献，再比较 branching vs 独立 GRPO。
4. weak 更好但更慢时如实呈现 token/时间效率差异；无收益时先看选点、零优势比例、长度和格式，每次改一个变量。OPD 后续独立消融。
5. 周四会前展示真实曲线与边界。本次日期 2026-11-24，周四是 2026-11-26；一天是工程目标，不是吞吐承诺。

## 30 分钟学习入口：共享前缀与信用分配

- 3 分钟预测：主链 120 Token，在第 80 Token 处分 4 条各 40 Token 后缀，账本记多少？前缀应在 token 损失里出现几次？
- 7 分钟阅读：Sample.train_start → sequence_logps → update，再看 Ledger.charge，区分生成、前向条件和损失 Token。
- 15 分钟练习：在新目录跑 weak smoke，选一条 train.jsonl，用 sum(completion_lengths)-sum(train_starts) 手算本组新生成量，与相邻 rollout_tokens 差核对。损失 Token 还受零优势跳过影响。
- 5 分钟复述：为什么不重复施加前缀 token 损失，不等于前缀不参与反向？为什么等生成量不等于等算力？

提示：只把新抽样后缀加到主链上，不能反复计完整分支文本。当前仅记录为“接触到的知识”，实际练习/回答后再记掌握证据。
