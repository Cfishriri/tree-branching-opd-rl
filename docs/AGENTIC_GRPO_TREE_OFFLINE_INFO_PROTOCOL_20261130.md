# Agentic ALFWorld GRPO 树状采样离线信息量对比实验协议（联合定稿）

- **日期**：2026-11-30（Asia/Shanghai）
- **Task 2 协调者裁定补充（2026-11-30）**：正式接受官方冻结 ALFWorld PDDL 的 `raw_env_done == won` 作为本实验及未来 ALFWorld GRPO 训练的唯一基准奖励语义，不修改或过滤官方基准题。三个已暴露异常任务的源文件证明，部分初态对同一对象同时保留来源与目标容器的 `inReceptacle`，PickupObject 仅删除所选来源关系，因而热状态更新后可能无需放置即满足官方目标；这是上游编译特性，不是本项目解析或终局投影错误。首次原生 done 即终止，未声称底层 API 拒绝 post-done 调用。选中 Pilot/Main 题的同类现象仅作静态描述脚注，不参与筛选或奖励修改。
- **匹配目标序裁定**：保持六类配额、零 task_id 重叠，按 `maximize_Main_K → maximize_Pilot_K → minimize_scene_intersection → seeded_task_priority` 精确词典 MILP；先保住 Main 场景数，再保证 Pilot 校准多样性，最后最小化场景交集。v1–v3 历史取证保持原样，修订结果另存 v4。
- **当前状态（Task 2 授权覆盖历史状态）**：`PILOT_IMPLEMENTATION_AND_QUEUE_AUTHORIZED / MAIN_REQUIRES_SEPARATE_APPROVAL`；原推理期 P1 方案继续暂停。下文第7节保留设计定稿时的历史提问，实际 Task 2 执行采用协调者已批准的默认规模、E0、零填充预算及上述语义/匹配裁定。
- **协同依据**：
  - 协调者初始提案与 Round 2 反向审查：[grpo_tree_info_brief.md](../runs/agentic_grpo_info_20261130/grpo_tree_info_brief.md)、[coordinator_round2_pushback.md](../runs/agentic_grpo_info_20261130/coordinator_round2_pushback.md)
  - GPT Ultra（`effort=ultra`）两轮红队推导与收敛裁决：[gpt_ultra_grpo_info_design.md](../runs/agentic_grpo_info_20261130/gpt_ultra_grpo_info_design.md)、[gpt_ultra_grpo_info_round2.md](../runs/agentic_grpo_info_20261130/gpt_ultra_grpo_info_round2.md)

---

## 1. 核心研究问题（RQ）与设计原则

> **在冻结 `Qwen3-8B` Actor 与相同的训练生成 Token 预算硬上限（`B_cap`）下，树状采样能否降低预先指定 GRPO 梯度估计器（`E0`）的真实参数梯度均方误差（`Risk_m`），而不是靠条件选择偏差、伪造混合率或漏计探索成本制造表面信号？**

本协议严格落地四项反刷分与数学底线：
1. **严格 On-Policy 完整叶子展开**：所有启动的叶子均由冻结 `Qwen3-8B` 以完全相同的 prompt、温度与全词表采样自然运行至原生终态 `raw_env_done` 或绝对根深度 `L = 50`（分叉深度 $d$ 后仅剩 $50 - d$ 步，不重置 $L$）；**彻底禁用成功即停、禁用 `h=12` 半截挂起、禁用受控排除 `O`、禁用动作去重、禁用 `abandon_branch`、禁用军师向 Actor 注入任何建议**。
2. **正视 Two-Pass 选点偏差**：GPT Ultra 显式反例证明，即便叶子全自然续写，按主干终局筛选分叉点也会改变节点占用分布并使真实根梯度坍塌（如 `.9/.1` 两前缀例中真实梯度 `0.2` 跌为 `0`）。因此：核心臂直接以真实梯度 `Risk_m` 检验实际总误差（偏差² + 方差），另在机制诊断中单设正概率选点 + 全新 `k=4` 续写 + Horvitz-Thompson（HT）逆概率校正的无偏 Tree-PG 估计器。
3. **共享前缀精确抵消**：在等权中心化优势 `E0`（$A_i = Y_i - \bar{Y}$）下，共享前缀生成事件 $e$ 的总系数 $c_e = \sum_{i: e \in \tau_i} w_i A_i \equiv 0$，其奖励梯度精确抵消；无需拍脑袋按前缀长度打 ESS 折扣，直接由真实梯度误差 `Risk_m` 自动捕捉共享前缀与兄弟协方差。
4. **拒绝把 `mixed_rate` 当主目标**：全对/全错组仅使中心化奖励项为零；`mixed_rate`、叶子数、奖励方差和梯度范数均易被偏差/噪声刷高，一律退居次要诊断指标。

---

## 2. 精确预算口径：相同训练生成 Token 硬上限（零假填充）

- **主预算定义**：`B_actual ≡ train_gen_tokens = Σ 全部 Actor 实际 decode Token`（覆盖主干、侧枝续写、废弃/无效/重复提案、动作熵 `m=4` probe、失败调用已生成部分、EOS 与 Thought 文本，按真实 Token ID 计数）。
- **零假填充共同硬上限（默认推荐）**：
  - 固定单步解码上限 `M = 96`，一个 `G = 4` forest 含至多 4 个候选节点各 4 条 probe 的保守上界为 **`C_max = 4 × 50 × 96 + 4 × 4 × 96 = 20,736` tokens**；
  - 全部 6 个核心臂共享**完全相同的每 repeat 预算硬上限 `B_cap`** 与**完全相同的停机阈值 `B_remaining < C_max`**（按冻结题目轮转顺序在完整 forest 边界停机，绝不产生无标签残叶，也不烧 GPU 生成注定丢弃的 `tail_pad`）；
  - 正常停机必满足 `B_cap - C_max < B_actual ≤ B_cap` 且任意两臂差额 `< C_max`（主阶段 `B_cap = 24 × 16,384 = 393,216`，边界粒度 `C_max / B_cap = 5.2734%`；超界视为协议异常立即停机不重试）；
  - 另做预注册前缀重放敏感性（统一截断在 `B_cap - C_max` 检查排序稳定性）。
- **六类独立透明账本**：`B_actual`（细分为 `buffer_unique / probe_discard / error_discard`）、展开后 loss Token、Actor prefill/cached、14B Controller prefill/decode、LoRA 反向 FLOPs/秒、PDDL replay/reset 与实测 GPU/墙钟时间全额分列，严禁隐匿任何开销。

---

## 3. 对照臂设计（先锁 `G=4` 树形，再比选点策略）

所有核心树臂统一采用单层 `G = 4` 结构（`1` 条完整主干 + 在选定的 `1` 个动作前精确历史节点展开 `3` 条全新独立续写），候选节点固定为主干存活深度 **`{0, 8, 16, 32}`**（短主干按预定规则回根补足，绝不复制终局叶子）。

| 臂 | 选择规则与可见信息 | 核心对照作用 |
|---|---|---|
| **`I4` (`Ind_GRPO`)** | 每 forest 从根独立采 `G = 4` 条完整轨迹 | 标准 GRPO 强基线 |
| **`I8` (衍生强基线)** | 在 `I4` 同一原始根轨迹上按序每 8 条不重叠成组，以 `6/7` 校准尺度对齐 `E0` 目标（零新增 decode） | 检验树优势是否仅来自更大有效组规模 |
| **`F` (`Tree_Fixed`)** | 固定选深度 `d = 16`（不存在则 `d = 0`） | 纯几何对照，检验不挑点只共享前缀的效应 |
| **`R` (`Tree_Random`)** | 在存活候选中等概率随机选 1 点 | 与智能选点同树形/候选池的随机基线 |
| **`T` (`Tree_TokenEntropy`)** | 按候选步生成 Action Token 的**平均精确全词表条件熵**选最大点（零额外 Actor decode，回溯选点） | 零额外生成成本的不确定性基线 |
| **`A` (`Tree_ActionEntropy`)** | 每候选另采 `m = 4` 自然提案算规范化动作经验熵选点；**全部 probe decode 全额计入 `B_actual`** | 诚实计费版 `H4`，检验多提案税是否划算 |
| **`P` (`Tree_LLM_Pivot`)** | 冻结 `Qwen3-14B` 读取公开主干（遮盖显式终局奖励字段）一次为全部候选打分选点；零 Actor 提示注入，控制开销单列 | 检验 14B 能否识别高价值分叉点 |

**Pilot 12 题专属机制诊断臂（单列成本，探索性）**：
- **`P+Y`**：相对 `P` 仅额外开放显式训练终局奖励字段 `y_trunk`，检验未经校正的 Outcome-Aware 选点是否推高 `mixed` 却恶化梯度偏差；
- **`HT+Y` / `HT-blind`**：在全部存活时刻按严格正概率 $q_t(\tau) > 0$（`0.2` 均匀 + `0.8` 分数 softmax）抽点 + 采 `k = 4` 全新独立续写（不含原主干后缀），以 Horvitz-Thompson 逆概率权重与 LOO 基线构造无偏 Tree-PG 估计器（单列五路径上界 `24,000`）；
- **`T_online`**：仅看动作前首 Token 熵的真正在线 hazard 触发对照。

---

## 4. 主指标与反 Goodhart 诊断体系

### 4.1 冻结 LoRA 第 0 步精确梯度与双参考 `Risk_m`（唯一主指标）
- **梯度估计器 `E0`**：`G = 4`，中心化优势 $A_i = Y_i - \bar{Y}$（无组标准差与长度归一化，固定常数 $C$），仅奖励 surrogate 项，**零 `optimizer.step()`**；另在同一原始数据上做标准差归一化 GRPO（`A_i / (sd(Y)+ε)`）敏感性复算。
- **LoRA 参数空间（锁 `B = 0` 保证原策略零漂移）**：全部 transformer 层 `q_proj / v_proj`、`rank = 8`、`α = 8 (s=1)`、`adapter bias = none`、`dropout = 0`；**`A` 为固定 seed Kaiming-uniform、`B` 严格全零**。由此 $\Delta W \equiv 0$（原 8B 策略零扰动）、$\nabla_A \mathcal{L} \equiv 0$，**`g_mxr` 精确定义为全部 `B` 参数上的 FP32 拼接上升梯度**（对应真实 LoRA-GRPO 训练第 0 步奖励 surrogate 精确梯度；另在 Pilot 上用第二组 `A` seed 做切空间敏感性核查）。
- **独立双参考无偏 MSE（`Risk_m`）**：对每道题独立采集两份同规模参考梯度 $\hat{\mu}_{x, A}, \hat{\mu}_{x, B}$（默认每份 `M = 8` 个独立根 `G = 4` 组，不进任何臂缓存）：
  $$\text{Risk}_m = \text{mean}_{x, r}\big[\langle g_{m,x,r} - \hat{\mu}_{x,A},\; g_{m,x,r} - \hat{\mu}_{x,B}\rangle\big]$$
  - 同步利用跨重复内积 $\langle g_{m,x,r} - \hat{\mu}_{x,A},\; g_{m,x,s} - \hat{\mu}_{x,B}\rangle$ 分解 **Squared Bias** 与 **Variance**；
  - **`Risk_m` 绝不除以 `B_cap` 或 `B_actual`**；以共享参考下的配对差 $\Delta \text{Risk} = \|g_m\|^2 - \|g_I\|^2 - \langle g_m - g_I, \hat{\mu}_A + \hat{\mu}_B\rangle$（自动消去 `<μ̂_A, μ̂_B>` 参考噪底）为主比较量。

### 4.2 次要诊断与反 Goodhart 护栏（均不冒充主梯度信息量）
- 每 `1k` 实际 decode Token 产量：完整终局叶子数、完整 `G=4` 组数、非零优势组数、$\sum \hat{p}(1-\hat{p})$、原生终局 vs `L=50` 占比；
- 按生成事件 ID 去重的唯一非零系数 Token 占比 `Σ 1[c_e ≠ 0] / B_actual` 及按“共同前缀 / 分叉首动作 / 后续后缀”拆解；
- 配对 9 格 `Ind(全错/混合/全对) × Tree(全错/混合/全对)`（含 `Hard-Rescue` 与 `Easy-Split`）；
- 成功率、非法/空转比例、截断/解析失败、跨臂 log-prob 一致性与行为温度一致审计。

---

## 5. 数据划分、两阶段规模与统计检验

- **数据卫生红线**：严格保护 `train_sealed` 剩余未使用场景组留作未来真实 GRPO 训练终测（本实验完全不打开 `train_sealed`）；本轮仅在 `train_dev`（60 题）内通过纯元数据（`task_type / scene_group / task_id`）分层选样，优先最大化互异 `scene_group` 数并冻结真实簇数 $K$。
- **阶段 1（Pilot 门控与参考校准，先跑先验）**：
  - `12` 题（六类各 2）× `2` repeats × `16,384` 平均档（6 核心臂上限 `2.36M` decode + 双参考 `768` 条根叶 + 机制增补臂）。
  - 仅用于验证：`raw_env_done` / 吸收态语义、LoRA `B=0` 零漂移与反向梯度链路、`A` 第二 seed 敏感性、`I8` 覆盖率、双参考投影 SE 是否足以分辨有意义差异，以及实测全套吞吐（含反向与 14B 控制器）。**不按 Pilot 显著性挑赢家，绝不边看双参考边追加样本直到过线。**
- **阶段 2（主离线筛查，待 Pilot 全成本与门控报告通过后再启动）**：
  - `24` 题（六类各 4，尽量与 Pilot 场景隔离并最大化互异场景簇）× `4` repeats × `16,384` 平均档 × `6` 核心臂 = **`9.44M` decode 上限**，**100% 题目全部算 `Risk_m`**；
  - 另含重新独立采集的双参考 `24 × 2 × 8 × 4 = 1,536` 条根叶（约 `2.8–3.1M` decode）。
  - **容量参考（仅按 V2 历史 `32.4 tok/s` 粗估，非承诺，不含反向/prefill/控制/重放）**：主采样约 `80.8 GPU 小时` + 双参考约 `24–26 GPU 小时`（四卡并行纯采样约 `26+ 小时`，完整总工期须在 Pilot 实测后按北京时间修订）。
- **统计推断**：
  - 按 `scene_group` 整簇重采样 `10,000` 次（同步重采样参考组），零假设中心化得双侧近似 `p` 值；
  - 预注册 **12 项主要比较**：`F/R/T/A/P` 分别对比 `I4` 与 `I8`（10 项），加 `P` 对比 `R` 与 `T`（2 项），Holm 控制 familywise $\alpha = 0.05$；机制增补臂单独标探索性。

---

## 6. 结果对应的下一步决策规则

- **`F / R` 降 `Risk` 且 `T / A / P` 无额外增益** → 保留廉价共享前缀树采样，不训练军师；
- **`T` 或 `P` 显著降 `Risk`、无明显偏差恶化且端到端成本划算** → 申请进入小规模真实 `8B-LoRA GRPO` 训练对照（与 `I4` 及最优廉价树同 `train_gen_tokens` 对比，在独立隔离 `sealed` 终测）；
- **`P+Y` 只升 `mixed` 却恶化 `Risk / Bias²`，而 `HT+Y` 改善** → 否决未校正的 Outcome-Aware GRPO，转向带 HT 选择校正的 Tree-PG 创新路线；
- **全部树臂均不降 `Risk` 且置信区间足以排除有意义收益** → 止损当前冻结策略/树结构路线，不盲目上 RL 训练；区间跨零或参考噪声过大则诚实报不确定。

---

## 7. 待你拍板的 3 个最终选项（拍板后交 GPT `high` 实施与预检）

1. **规模与复用策略**：
   - **推荐默认**：`12 题 × 2 repeats` 独立 Pilot（验收语义/吞吐/参考噪声）→ 通过后启动场景尽量隔离的 `24 题 × 4 repeats` 主筛查（全量算 `Risk_m`，`16,384` 平均档）；
   - **省算力备选**：若 Pilot 事前完全冻结且未因结果修改任何方案，可在主筛查复用 Pilot 的 12 题轨迹（但主双参考 `A/B` 仍须重新独立采集，不复用门控参考）。
2. **主估计目标**：
   - **推荐默认**：`E0` 中心化奖励 surrogate（Dr.GRPO 风格）+ 冻结 `Qwen3-8B` 原策略 `B=0 / rank=8 / qv / Kaiming-A` 初始 `B` 梯度 + 独立双参考；原版标准差归一化 GRPO 作敏感性复算，`HT` 作机制诊断。
3. **预算封装口径**：
   - **推荐默认**：**相同训练生成 Token 硬上限（`B_cap` + 共享 `C_max=20,736`，零假填充）**，承认主阶段至多 `5.27%` 边界粒度并附 `B_cap - C_max` 前缀重放敏感性；若你坚持字面一 Token 不差，则启用尾部零信息填充（须额外承担对应 GPU 耗时）。
4. **顺带确认**：是否同时批准在 Pilot 启动前先让 GPT `high` 用几分钟做完 **零 GPU 元数据核查**（核实 `train_dev` 60 题的实际最大互异 `scene_group` 匹配数 + 核实 `raw_env_done` 吸收态与那 3 个无 `put` 任务的冻结 PDDL 语义，为本协议实施前置验收扫清障碍）？
