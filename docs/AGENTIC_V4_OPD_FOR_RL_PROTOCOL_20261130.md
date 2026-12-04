# Agentic ALFWorld V4 战略重构方案：`LG-TreeOPD`（单次前向 Logits 指导的树状 On-Policy 蒸馏）

- **日期**：2026-11-30 / 2026-12-01（Asia/Shanghai）
- **状态**：`USER_APPROVED_FOR_STAGE0_AND_STAGE1_OVERNIGHT`（2026-12-01 00:26 用户明确批准：采用 `Causal-Self` + Stage 0 同步探针 `Ext-14B`、1 侦察+4 新鲜续写+完整森林硬 cap，并安排 9 小时及以上过夜任务充分利用 `:32186` GPU 0 卡时；锁定 `update_batch_tokens=32,768`、`B_stage1=393,216` = 12 次完整 LoRA 更新/臂、预计总运行 ~11.5–21 小时）
- **联合审定依据**：导师研讨会裁定（2026-11-30 23:49）、2025–2026 一手文献核查、协调者机制设计、[gpt_ultra_v4_opd_design.md](../runs/agentic_v4_opd_20261130/gpt_ultra_v4_opd_design.md)（GPT Ultra `effort=ultra` 红队审定稿）与 [v4_old_gpu0_hold_receipt.json](../runs/agentic_grpo_info_20261130/v4_old_gpu0_hold_receipt.json)（`:32186` 全量 ALFWorld 盘点与 GPU 0 占位回执）。

---

## 一、前沿文献调研与机制精确对齐

| 代表工作 | 核心机制 | 成本/特权特征 | 核心局限（本方案瞄准的缺口） |
|---|---|---|---|
| **Tree-GRPO** (`arXiv:2509.21240`, ICLR 2026) | 共享前缀树状采样 + 树内/树间终局奖励优势 | 无外部教师，纯 RL | 缺乏有理论依据的分叉选点信号；同回报（全错 `0/4`）树仍无梯度 |
| **TreeOPSD** (`arXiv:2610.23181`, Oct 2026) | 共享前缀树 + 终局回报递归回传 → 行为相对 turn-level Bernoulli 有界后验前向 KL 蒸馏 | 无外部教师、无 critic | 均匀抽 anchor 分叉（§2.2），同回报组在行为点无信用梯度（§2.3）；无额外前向 Logits 监督 |
| **SEED** (`arXiv:2607.14777`, Jul 2026) | 先外部标注 + SFT 分析能力，RL 期单模型兼任 Actor/Analyzer **文本解码** hindsight skill，再前向重评分 sampled tokens | 需 SFT 预热 + 在线文本解码 skill；依赖未来成败（特权训练信息） | 线性单轨重评分，关键错步缺乏反事实分支探索；保留文本解码开销与事后信息差 |
| **OPID / Skill-SD** (`arXiv:2606.26790` / `2604.10674`, 2026) | 从完整轨迹提取 episode/step 层级 hindsight skill + critical-first 路由 / 重要性加权 reverse-KL | 需完整轨迹事后总结 + 技能提取成本 | 同样属线性轨迹事后重评分，存在潜在 **Imitation Gap**（未来信息泄漏致推理分布错配） |
| **SDAR** (`arXiv:2605.15155`, May 2026，实测 Qwen3 + ALFWorld) | 指出多轮 OPSD 中负向教师拒绝会导致策略塌缩，提出 sigmoid 门控辅助 OPSD + GRPO 主干 | 门控可稳住优化强度 | 线性采样无反事实树分叉；门控本身不能消除未来特权信息带来的 Imitation Gap |

### 本方案（V4）的唯一干净科学贡献
> **在部分可观测长程交互中，彻底砍掉一切大模型文本解码与未来特权泄漏，用一个不增加隐藏状态信息的单次前向教师分布差异（有界门控 Full-Vocab Reverse-KL），同时统一驱动“树状分叉点选择（Where to Branch）”与“密集 Action-Token 蒸馏信用分配（Dense Credit Assignment）”，并在全量训练集上系统检验其协同增益及“自蒸馏（`Causal-Self`）vs 外部强教师（`Ext-14B`）”的边界。**

---

## 二、核心研究问题（RQ）与技术方案

### 1. 两条可证伪核心研究问题
- **RQ1（核心收益）**：在 ALFWorld 全量训练集（`3,553` 题）与固定 Actor 训练生成预算下，用零解码、零未来泄漏的单次前向分布差异同时指导新鲜树分叉与 Action-Token 蒸馏（`LG-TreeOPD`），能否在**纯独立 `Qwen3-8B`（无教师、无摘要、无分叉、单轨 greedy）**的官方 `valid_unseen` / `valid_seen` 评测上显著超越纯 GRPO、随机树 RL 与线性 OPD？
- **RQ2（归因与教师来源）**：该收益有多少来自“指导选点”与“密集蒸馏”的协同（`M2` vs `M1/B2/B1/A1`）？且该单次前向教师能否完全由 `Qwen3-8B` 自身的因果工作记忆摘要自蒸馏（`Causal-Self`，零外部模型）提供，还是需要外部冻结强教师（`Ext-14B` 同上下文前向 Logits）？

### 2. 防 Imitation Gap 铁律：`Causal-Self` 因果摘要（严禁未来特权泄漏）
- **为什么否决原始 Hindsight Memory（注入未来发现的物体坐标/最终成败/成功兄弟）**：在部分可观测的 ALFWorld 中，若自教师在 $d=0$ 提前得知“苹果在冰箱 1 里”（未来步骤才打开），会产生 $I(S_{\text{hidden}}; M_d \mid c_d) > 0$ 的**事后先知幻觉（Imitation Gap）**，迫使推理期看不到记忆的学生去死记/瞎猜特定容器，直接破坏 `valid_unseen` 泛化并违背“零特权污染”原则。
- **V4 主线锁定 `Causal-Self`**：
  - 教师输入 $M_d = f(c_d)$ **严格仅由当前步 $d$ 学生已可见的公开上下文 $c_d$ 确定性构造**（**零额外 LLM 解码、零未来信息、零 PDDL/walkthrough、零 `won/reward`**），满足可逐字节验收的**因果不变性**：对共享相同 $c_d$ 的任意两条不同未来轨迹 $\tau, \tau'$，必有 $M_d(c_d, \tau) \equiv M_d(c_d, \tau')$，保证 $I(S_{\text{hidden}}; M_d \mid c_d) = 0$。
  - $M_d$（硬上限 `≤ 256` tokens，超长确定性截断）仅整理已公开环境观察中的 4 类客观事实（绝不采信模型 Thought 猜测、绝不把未提及对象写成“容器为空”）：① 已访问地点与对应步号；② 关键物体的最后一次公开观察与步号；③ 在相同公开条件下触发过的无效动作；④ 重复公开观察（局部循环标记）。
  - **训练期**自教师 $\pi_T = \text{sg}[\pi_{\theta_{\text{old}}}(\cdot \mid c_d \oplus M_d)]$ 将长程工作记忆注意力内化进学生权重；**推理/评测期完全移除 $M_d$**，学生始终是纯净单轨 `Qwen3-8B`。
- **对照教师 `Ext-14B`**：冻结 `Qwen3-14B`（`bf16, no_grad`）输入**逐字节相同的公开上下文 $c_d$**（无任何摘要），零解码、零未来泄漏，纯测外部同族强模型前向 Logits 迁移。两类教师绝不混拼在同一臂中。

### 3. 单次前向统一信号：有界门控 Full-Vocab Reverse-KL
冻结当前批次行为策略 $\theta_{\text{old}}$（采样与评分严格同温 $T=0.8$、全词表、无 top-k/top-p）：
1. 对已采侦察主干 $\tau_0$ 的每个非终局决策步 $d \in \{0,\dots,T_0-1\}$，做**一次** teacher-forced 前向评分（仅在响应目标位置输出 logits，FP32 归约，不存盘全词表张量）。
2. 在明确解析出的 **Action 命令 Token 区间 $A_d$**（排除 Thought、分隔符与 EOS，防长度/措辞捷径）每个位置 $i \in A_d$：
   $$p_{0,v} = \pi_{\theta_{\text{old}}}(v \mid c_d, y_{<i}), \quad q_v = \pi_T(v \mid c_{T,d}, y_{<i}), \quad \Delta_v = \log q_v - \log p_{0,v}$$
   $$u_v = \sigma(\Delta_v)\cdot\mathrm{clip}(\Delta_v, -2, 2), \quad t_v = \mathrm{sg}\!\left[\frac{p_{0,v}\exp(u_v)}{\sum_w p_{0,w}\exp(u_w)}\right]$$
   $$K_i(\theta) = \sum_v p_{\theta,v}\log\frac{p_{\theta,v}}{t_v}$$
   - **三重保证**：① 真全词表求和，消除给定前缀下 sampled-token Monte Carlo 方差；② $0 \le K_i(\theta_{\text{old}}) \le 4$ 且 $q=p_0 \Rightarrow K_i=0, \nabla K_i=0$；③ $\sigma(\Delta_v)$ 抑制强负向拒绝防塌缩（保留正向教师引导）。
3. **同一信号驱动分叉选点**：
   $$s_d = \frac{1}{|A_d|}\sum_{i\in A_d} K_i(\theta_{\text{old}}), \quad q(d) = \frac{0.2}{T_0} + 0.8\cdot U(\arg\max_d s_d)$$
   （全缺失则均匀回退并记日志；任何 `NaN/Inf` 立即停机不回退）。

### 4. 新鲜树结构与联合优化目标（消除主干选择偏置）
- **侦察主干 + 四条新鲜续写（放弃“主干 + 3 续写”）**：由于 $d^*$ 依赖已完成的侦察主干 $\tau_0$，若保留 $\tau_0$ 后缀会引入选择偏置。V4 改为在 $d^*$ 处精确 replay 环境与历史文本后，用独立 keyed RNG 采样 **4 条全新 on-policy 学生续写**（始终无 $M_d$、跑到真实 `raw_env_done` 或绝对 $L=50$、无成功早停）。主干不进四兄弟均值，但其全部 decode tokens 计入预算。
- **联合损失（仅对侦察主干做一次教师前向 OPD，零额外分支教师开销）**：
  - 终局二值奖励 $R_j \in \{0,1\}$（取官方 `.tw-pddl` 的 `won`），均中心化优势 $A_j = R_j - \frac{1}{4}\sum_{k=1}^4 R_k$（不除组内 std），固定分母防长度利用：
    $$\mathcal{L}_{\text{RL}} = -\frac{1}{4\cdot 4800}\sum_{j=1}^4 \sum_{e\in\text{suffix}_j}\sum_{i\in\text{resp}_e}\min\big(\rho_{ei}A_j, \mathrm{clip}(\rho_{ei},0.8,1.2)A_j\big)$$
    （共享前缀 $\sum_j A_j=0$ 自然抵消，不重复反传）。
  - 主干 Action-Token 密集蒸馏：
    $$\mathcal{L}_{\text{OPD}} = \frac{1}{4800}\sum_{d=0}^{T_0-1}\sum_{i\in A_d} K_i(\theta)$$
  - 批次联合目标：$\mathcal{L} = \mathrm{mean}_{\text{forests}}\big(\mathcal{L}_{\text{RL}} + \lambda \mathcal{L}_{\text{OPD}}\big)$，锁定 $\lambda = 0.01$；每累计 `131,072` Actor decode tokens 在完整森林边界做 1 次 on-policy AdamW 更新（`LoRA q/v, r=16, alpha=32, dropout=0, lr=1e-5, wd=0, grad_clip=1.0, ref_KL=0`）。

---

## 三、全量训练集下的干净实验设计（V4 草案）

### 1. 数据集与零泄漏评测协议
- **全量训练池**：ALFWorld `json_2.1.1/train` **全部 `3,553` 题（`108` 场景，6 类全覆盖）**，每 epoch 按冻结 `data_seed + epoch` 确定性洗牌，所有臂逐森林同序访问，不做难易筛选。
- **官方独立评测**：**`valid_unseen`（`134` 题，4 场景，主泛化指标）** 与 **`valid_seen`（`140` 题，76 场景，并列支持指标）**，仅在初始与预定最终快照评测 `success@1`（纯独立 `Qwen3-8B`、greedy、$L=50$、每步 `≤ 96` tokens、无教师/摘要/树），**严禁用于调参或挑 best checkpoint**（同时诚实披露历史 `STATE.md` 曾测过官方集）。

### 2. 最小完备对照矩阵（无拼凑感，每一步增量单因子可归因）

| 阶段 | 臂名 | 采样结构 | 教师 / OPD | 剥离的唯一因果变量 |
|---|---|---|---|---|
| **Stage 1 核心 6 臂** | **`B0`** | 根节点独立 4 轨（无侦察） | 无 | 纯 GRPO（mean-centered）基线 |
| | **`B0m`** | 侦察主干 + 根节点 4 新鲜轨 | 无 | 匹配侦察开销的线性 RL 锚点 |
| | **`B1`** | 侦察主干 + 均匀随机 $d$ + 4 新鲜轨 | 无 | 纯随机树结构收益（`B1 − B0m`） |
| | **`B2`** | 侦察主干 + 根节点 4 新鲜轨 | `Causal-Self`（主干 OPD） | 纯线性自蒸馏收益（`B2 − B0m`） |
| | **`M1`** | 侦察主干 + 均匀随机 $d$ + 4 新鲜轨 | `Causal-Self`（主干 OPD） | 树对线性 OPD 的增量（`M1 − B2`）与 OPD 对树的增量（`M1 − B1`） |
| | **`M2`（主）** | 侦察主干 + **Logit-Gap $d^*$** + 4 新鲜轨 | `Causal-Self`（主干 OPD） | **核心增量**：Logit-Gap 指导分叉相对随机树的净增益（`M2 − M1`） |
| **Stage 0/2 关键扩展** | **`C1`** | 同 `M2`，但教师换为冻结 **`Ext-14B`**（无摘要） | `Ext-14B` 同上下文 OPD | 外部强教师前向 Logits vs 因果自蒸馏直接对照 |
| | **`A1`** | 同 `M2` 选点，但 $\lambda_{\text{OPD}}=0$ | 仅选点、不蒸馏 | 与 `B1 / M1 / M2` 构成 **2×2 协同差中差检验**（仅 Stage 2） |
| | **`A2`** | 同 `M2` 选点改 Action 熵、无 OPD | 无 | 仅当 `M2 > M1` 成立时在 Stage 2 补测以排除简单熵基线 |

### 3. 预算、显存与 `:32186` 磁盘工程约束
- **预算口径**：统一记录真实唯一 `train_gen_tokens`（共享前缀不重复计），另单列教师前向 tokens/时间、学生评分与反向时间、PDDL 步数与端到端 wall-clock（`teacher_decode_tokens ≡ 0`）。默认采用**完整森林 + 共享硬 cap**（最后不足 `C_max = 24,000` 停机，不伪造尾部、不填垃圾 token；报告精确差额）。
- **单张 A800-80GB 显存规划**（`:32186` GPU 0）：
  - `B0–M2`（仅 `Qwen3-8B` LoRA `r=16`）：基座 `15.26 GiB` + LoRA/Adam `0.12 GiB` + 8K KV `1.13 GiB` + 激活/工作区，规划峰值约 `28.5–40.6 GiB`，单卡充裕；
  - `C1`（`8B` LoRA + 冻结 `14B` `27.51 GiB`）：规划峰值约 `56.0–68.1 GiB`，须在 **Stage 0** 以最长 8K 序列实测 `reserved ≤ min(0.85·total, total−8 GiB)` 后方放行（绝不碰 GPU 1 外部进程）。
- **`:32186` `6.234 GiB` 磁盘门禁**：绝不落盘 `gradients.npz` 或全词表 logits！仅保留 latest + final LoRA adapter（每份 `29.25 MiB`）+ 紧凑统计 JSONL，**单臂持久 ≤ `140 MiB`（峰值 `< 210 MiB`）**。**Stage 0（`~150 MiB`）+ Stage 1 六臂（`~0.84 GiB`）合计仅 `~1.0 GiB`**，落盘后仍余 **`> 5.2 GiB`（远高于 `≥ 3.0 GiB` 硬底线）**；Stage 2 多 seed 确认将按剩余磁盘或新机空闲情况分批准入。

### 4. 低成本三阶段验证路径（先快速验真，绝不盲跑）
1. **Stage 0 — 工程、数值与信号快速验真（目标 `≤ 2–4 小时`，仅在 `:32186` GPU 0，预算 `262,144` Actor tokens）**：
   - 预注册 6 类 × 2 题 = 12 道 `train` 任务（不看官方集），跑通短/最长 8K 序列、replay、四新鲜叶、完整 `collect → teacher → score → backward → AdamW step` 与 `C1` 显存实测。
   - **硬性 Go/No-Go 门禁**：① 因果不变性（修改未来轨迹 $M_d$ 逐字节不变、人工反例零泄漏）；② `K ≥ 0`、`p0=q ⇒ K=0/grad=0`、共享前缀梯度归零、BF16 logprob 误差 `≤ 0.05`；③ **关键科学探针**：对比 `Causal-Self` 与 `Ext-14B` 的真实 `s_d` 分布、非零比例与吞吐（实测 `v_actor / v_teacher`），据实测吞吐锁定 Stage 1 总预算 $B$ 与准确北京时间预估！若 `Causal-Self` 分布差异接近全零，立即停下审视而不盲跑 Stage 1。
2. **Stage 1 — 全量训练集 6 核心臂单 seed 筛查（固定预算 $B$，初/终官方集评测）**：
   - 若 `M2 ≈ M1`，撤回选点主张简化为 `Tree + OPD`；若 `M1 ≈ B2`，撤回树结构简化为线性 OPD；若 `Causal-Self` 弱而 `Ext-14B` 强，转向外部前向教师主线。
3. **Stage 2 — 确认性多种子（`≥ 3` 新配对 seed）+ `A1` 2×2 协同检验 + `C1 / A2`（Holm 校正，`valid_unseen` 95% CI 下界 `> 0` 方声明成功）**。

---

## 四、待用户快速拍板的 3 项关键取舍

1. **自蒸馏路线确认**：接受红队建议将零特权主线锁定为 **`Causal-Self`（严格因果前缀摘要，$I(S_{\text{hidden}}; M_d \mid c_d)=0$）**，并在 **Stage 0 同步探针实测 `Causal-Self` 与 `Ext-14B` 的真实 Logit-Gap 信号强度**（若 `Causal-Self` 信号偏弱而 `Ext-14B` 强，立刻切换主线，绝不盲目硬扛）？
2. **树结构与预算口径确认**：接受 **“1 侦察主干 + 4 新鲜续写（仅主干做 1 次教师前向 OPD）”** 以及 **“完整森林 + 硬 cap（不截断叶子、不填垃圾 token）”**？
3. **立即进入 Stage 0 实施与占位衔接授权**：是否批准按本草案立刻派 **GPT High（`effort=high`）** 实现 `w2s/agentic_v4_opd/` + 本地/远端 Linux CPU 验收，完成后自动创建 `RELEASE` 释放 `:32186` GPU 0 占位并立刻启动 **Stage 0（2–4 小时快速验真）**？（注：当前 GPU 0 占位 watchdog 截止北京时间 **`00:54:53`**，若实现验收预计超 40 分钟，是否允许在到期前安全续期一次占位以确保 GPU 0 不被抢占？）
