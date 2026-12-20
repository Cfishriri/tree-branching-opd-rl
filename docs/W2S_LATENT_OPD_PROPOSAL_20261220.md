# 从弱教师的内部变化学习推理：隐空间弱到强在线蒸馏

**Latent-Space Weak-to-Strong On-Policy Distillation: Transferring How Reasoning States Relate**  
研究提案 · 2026 年 12 月 20 日 · 计划周期 30 天 · 4 × A800 / A100 80 GB

**核心问题：** 弱教师经过强化学习（RL）后，Direct-OPD 已经能将其在输出层“哪些词更可能出现”的变化迁移给强学生。我们进一步追问：**同一训练过程如何改变了当前推理步骤与题干、前文之间的隐状态联系？把这种内部关系变化也迁移给更强的学生，能否带来超越输出蒸馏的解题收益？**

**立项建议：** 主实验采用 `JustRL-1.5B → Qwen3-4B` 全量微调（Full-FT），与同条件重训的 Direct-OPD 严格对照。训练固定 300 步，以 AIME 2024、2025、2026 三年等权平均的 `avg@32` 为主评价指标。该方法仅在训练阶段引入额外监督，推理部署不增加任何额外模型或开销。

**Abstract.** Direct-OPD transfers how reinforcement learning changes a weak teacher’s next-token probabilities. We propose to transfer a second signal: how the same training changes the relationships between reasoning steps and earlier context. On the student’s own trajectories, we select positions where the teacher’s predictions shift most on the student’s candidate set and match layers by optimal transport. We derive a reference-anchored target for these relationships and test whether it improves accuracy beyond output-only transfer, matched noise, and drift regularization.

## 贡献一｜从“下一个词”到“这一步与前文的联系”

例如，题目要求两个整数互质。写到约分时，两个模型都可能给“因此”很高的概率，但当前状态与题干中“互质”这一条件的相似度，可能在教师训练后才明显上升。我们不要求学生复制教师的隐藏向量，而让它相对于**自己的起点**，重现这种联系的变化。相似度只是可测的表征关系，是否真的改善解题，由后面的干预实验判断。

[已有配对实验](../reports/W2S_阶段实验进展与AIME对标汇报_20261219.md)中，Qwen3-4B 用 LoRA 训练 100 步，每题采样 8 次。两种方法按题号与采样序号一一配对，960 条回答构成 480 对。下表的胜负按回答对计，只有一方答对才记胜；净胜为 CR 胜数减 D 胜数。

| AIME | Direct-OPD（D100） | + 隐空间关系 $\Delta$（CR100） | 正确率差 | 截断数 D → CR | 均未截断：净胜（CR 胜 / D 胜） | 仅一方截断：净胜（CR 胜 / D 胜） |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | 73.75%（177/240） | 72.92%（175/240） | −0.83 pp | 14 → 14 | −2（7 / 9，219 对） | 0（5 / 5，14 对） |
| 2025 | 66.67%（160/240） | 71.25%（171/240） | **+4.58 pp** | **24 → 14** | **+6（16 / 10，206 对）** | **+5（8 / 3，30 对）** |
| 两年合计 | 70.21%（337/480） | **72.08%（346/480）** | **+1.88 pp** | 38 → 28 | **+4（23 / 19，425 对）** | **+5（13 / 8，44 对）** |

另有 11 对双方都截断（2024 年 7 对、2025 年 4 对），均记错。差值按未舍入的正确数计算。**2025 年净多答对 11 次，其中 6 次来自双方均未截断的配对，5 次来自单边截断的配对。** 两年合计为 $4+5=9$ 次。这是按生成结果的描述性拆分，不能据此认定两种机制分别造成了多少收益。

2025 年平均长度从 17,245 变为 17,144 个 token，截断率从 10.0% 降至 5.8%（相对下降 41.7%）。在 D 截断而 CR 答对的 8 对中，CR 有 7 次在约 17K–21K 个 token 内完成。两年合计按题配对的 95% 区间为 [−2.08, +6.04] pp。旧实验用[严格 `boxed` 判分](../colab/W2S_AIME24_25_Avg32_Step100_Colab_A100_80G.ipynb)、温度 0.6，缺同口径的初始学生 $S_0$，不并入新主表。

**与已有工作的区别。** [Direct-OPD](https://arxiv.org/html/2607.05394v2) 和 [W2S-OPD](https://arxiv.org/html/2607.26246v2) 主要在输出分布上迁移策略变化；[RIDE](https://arxiv.org/html/2609.36484v2) 在共享初始化的条件下迁移隐藏向量残差；[CKD](https://aclanthology.org/2021.emnlp-main.30/) 蒸馏词间与层间关系。我们要检验的是：**不同初始化、宽度和深度的模型之间，能否迁移同一条学生推理轨迹上的关系变化，并在输出监督之外取得增益？**

## 贡献二｜只选哪些位置、怎样匹配层

让学生自己生成回答，冻结的教师训练前后模型 $W_0,W_+$ 和初始学生 $S_0$ 都读同一条轨迹。在各模型共同对齐的题干和回答正文位置上，将模型 $X$ 第 $l$ 层的隐藏向量逐行归一化为单位向量，组成 $U_X^l$。定义

$$
R_X^l=U_X^l(U_X^l)^\top,\qquad
\Delta R_W^l=R_{W_+}^l-R_{W_0}^l,\qquad
\Delta R_S^s=R_{S_\theta}^s-R_{S_0}^s.
$$

矩阵的行列都是文本位置，元素是余弦相似度。两个模型即使隐藏维度不同，也能比较同一对位置；各自旋转坐标轴，结果不变。全层、全位置的关系计算随长度平方增长。以下两个模块把成本限制在旧方法的层数和位置预算内。

### 模块一：按教师变化选 token（Selection Mask）

沿用 [S²D-OPD §4.2](https://arxiv.org/html/2609.29142v1#S4.SS2) 的打分方法：在预测第 $t$ 个词前，保留两份教师分布在学生 top-16 候选上的原始概率，各自把剩余概率合为第 17 项。用 $d_t=\mathrm{JSD}(\tilde\pi_{W_+},\tilde\pi_{W_0})$ 衡量教师在该前缀上的分布变化，不预设这种变化一定有益。**Direct-OPD 的输出监督仍覆盖所有有效位置；只在隐空间选点。**

对 $T$ 个回答正文 token，保留分数最高的 $m=\lceil T/32\rceil$ 个位置（按原文顺序排列），另保留最多 8 个题干公共文本边界。形式上，这等价于由单位阵抽取对应行构成选择矩阵 $M$（各模型、各层共用，选点过程本身停止梯度），实际只需计算小矩阵 $(MU)(MU)^\top=MRM^\top$。时间对齐上，JSD 分数在预测第 $t$ 个词前计算，隐状态关系取读完该词后的表示，控制符与 EOS 不作为锚点。每个回答锚点仅与题干及更早的回答锚点计算相似度，先在行内取均值，再对所有有效回答行等权平均（无有效行时隐项损失记零）。

2,048 个正文 token 对应 64 个锚点，每层最多 $64\times8+64\times63/2=2,528$ 对。**32 只决定预算，不决定位置。** 同预算比较固定间隔和[高熵推理词](https://arxiv.org/abs/2506.01939)选择，区分“教师改变了选择”和“学生本来就拿不准”。

### 模块二：按基座表征匹配层（Optimal Transport）

[OPRD-Bridge 式 11](https://arxiv.org/html/2606.06021v4#S3.SS3) 按相对深度配层；[BERT-EMD](https://aclanthology.org/2020.emnlp-main.242/) 允许多层对应多层。我们在独立留出的训练题上用初始学生生成 256 条无标签轨迹。比较两基座对应位置的中心化 Gram 矩阵，取其余弦相似度（[线性 CKA](https://proceedings.mlr.press/v97/kornblith19a.html)）在轨迹上的平均值，辅以相对深度差：

$$
\begin{aligned}
C_{ls}&=\gamma\big[1-\overline{\mathrm{CKA}}(U_{W_0}^l,U_{S_0}^s)\big]
+\tfrac14(l/L_W-s/L_S)^2,\\
P^*&=\arg\min_{P\ge0,\ P\mathbf{1}=a,\ P^\top\mathbf{1}=b}
\big\{\langle P,C\rangle+\varepsilon\,\mathrm{KL}(P\Vert ab^\top)\big\}.
\end{aligned}
$$

教师与学生的层数为 $L_W,L_S$，层权重 $a,b$ 各自和为 1。默认两端均匀分配，$\gamma=1$、$\varepsilon=0.05$，使用 [Sinkhorn](https://proceedings.neurips.cc/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html) 算法离线求解一次并冻结。训练时，将所有层对的权重 $P^*_{ls}$ 依次排布在 $[0,1)$ 区间上并等分为 3 段；每个微批从每段中各均匀采样 1 对层（允许重复并保留重数）。由此，每对层的期望出现次数为 $3P^*_{ls}$，在线计算量仍维持每批仅 3 对层，且三项均值在期望上严格无偏等于全传输计划加权和。

**为什么旧方法是特例？** 两侧仅保留 50%、75%、100% 处的三个不同层（层号向上取整），各占 $1/3$ 质量，设 $\gamma=\varepsilon=0$。深度平方差下，交叉配对互换等量质量后代价严格下降，故最优解按深度一一对应，每段固定抽中一对。再把 $M$ 换回每 32 个正文 token 取一个并保留末词，就得到[原隐空间监督](../w2s/w2s_delta/objective.py)。全层均匀先验本身并不产生这三对。

## 贡献三｜同一个迁移原则，作用于两种分布

**输出层。** [Direct-OPD §2，式 7–15](https://arxiv.org/html/2607.05394v2#S2) 将教师前后的序列对数概率比 $r=\log(\pi_{W_+}/\pi_{W_0})$ 视作隐式奖励。给定问题和 $\alpha>0$，在共同支持上最大化 $\mathbb E_\pi r-\alpha\,\mathrm{KL}(\pi\Vert\pi_{S_0})$ 得到 $\pi^*\propto\pi_{S_0}\exp(r/\alpha)$。实际训练用原文的逐词近似：把学生 top-16 内归一化概率与教师即时对数比的乘积停止求导，用它加权学生的负对数概率，再加对初始学生的 KL 约束，记作 $\mathcal L_D$。

**隐空间。** 固定轨迹、层对和掩码。对回答锚点 $i$，令 $H_i$ 是已选题干和更早的回答锚点，$z_X=(MR_XM^\top)_{i,H_i}$ 是这一行的有效相似度。只在非空的 $H_i$ 上，用同一温度 $\tau>0$ 定义 $q_X=\mathrm{softmax}(z_X/\tau)$。它描述“相对更像哪段前文”，不是注意力权重。

**命题。** 令 $r_h(j)=\log(q_{W_+}(j)/q_{W_0}(j))$。在 $H_i$ 上的所有概率分布中，以下目标有唯一最优解：

$$
q^*=\arg\max_q\{\mathbb E_q r_h-\mathrm{KL}(q\Vert q_{S_0})\}
=\mathrm{softmax}\big((z_{S_0}+z_{W_+}-z_{W_0})/\tau\big).
$$

**证明。** 令 $q^*(j)=q_{S_0}(j)\exp(r_h(j))/Z$，$Z$ 为归一化常数。目标等于 $\log Z-\mathrm{KL}(q\Vert q^*)$，故仅在 $q=q^*$ 时取最大值。代入三份 softmax，行内常数在归一化后消去，即得上式。

关系变化完全匹配足以实现该分布，但整行加同一常数也不改变分布。因此，关系均方误差（MSE）还约束行均值，要求更强。逐行最优分布未必能被同一组学生隐藏向量同时实现，所以我们把它作为拟合目标，比较 MSE 与 KL，而不把两者视为等价。

**训练目标。** 令 $\|A\|_{\rm row}^2$ 表示上述仅对有效历史位置计算的逐行均方，再对行取平均。每条轨迹增加

$$
\mathcal L=\mathcal L_D+\lambda\sum_{l,s}P^*_{ls}
\big\|M(\Delta R_S^s-\Delta R_W^l)M^\top\big\|_{\rm row}^2.
$$

**多层如何合成？** 记 $A_s=M\Delta R_S^sM^\top$，$B_l=M\Delta R_W^lM^\top$。对 $b_s>0$ 的学生层，取 $\bar B_s=\sum_l P^*_{ls}B_l/b_s$。将平方展开，交叉项为零：

$$
\sum_l P^*_{ls}\|A_s-B_l\|_{\rm row}^2=
b_s\|A_s-\bar B_s\|_{\rm row}^2+\sum_l P^*_{ls}\|B_l-\bar B_s\|_{\rm row}^2.
$$

因此学生拟合的是教师变化的加权平均。**给定轨迹、掩码和冻结配层时**，右侧的层间方差项不影响学生梯度，三次分层抽样对该隐项及其梯度无偏。高 JSD 选词则有意改变位置权重，并非无偏估计全位置损失。$M=I$ 恢复全部已对齐正文位置，$\lambda=0$ 恢复 Direct-OPD。上述命题只推导出关系目标，不把它等同于正确性奖励。

## 贡献四｜同条件比较、完整曲线与能推翻假设的实验

### 先统一口径：主表保留思考模式，训练回答最多 2,048 个 token

**原文明确写了什么？** [Direct-OPD v2 §3.1、图 2 和表 1](https://arxiv.org/html/2607.05394v2#S3.SS1)及[附录 A 表 2–3](https://arxiv.org/html/2607.05394v2#A1.T2)没有逐组注明 thinking 开关。2,048 是迁移训练的回答长度上限，31,744 是评测上限。[§3.2 和图 3 右图](https://arxiv.org/html/2607.05394v2#S3.F3)才明确使用 `nonthinking`：Qwen3-1.7B 先做 100 步 RL，再把变化迁给 Qwen3-4B，与直接训练 4B 比较。[表 4](https://arxiv.org/html/2607.05394v2#A1.T4)的两项 Qwen3 配置是这组 GRPO 实验，回答上限 16,384。该组检验另一种设置下的训练成本与效果；原文未解释为何关闭 thinking，也没有说表 1 或图 4 关闭了它。

**五组实验怎样判断？** 现有证据支持三组 Qwen3 按默认 thinking、两组 R1 按原生推理模板复现，但不能替代原始启动记录。我们用[作者发布的五份模型](https://huggingface.co/collections/BytedTsinghua-SIA/direct-opd)的模板逐一渲染了同一条单轮提示。三个 Qwen3 模板默认与 `enable_thinking=True` 一致，只有 `False` 才预填空思考段；两个 R1 模板均预填 `<think>`，不使用 Qwen3 的开关。

| 表 1 师生组合（链接为发布模板） | 训练与评测的复现选择 | 依据及判断边界 |
|---|---|---|
| [JustRL → Qwen3-1.7B](https://huggingface.co/BytedTsinghua-SIA/JustRL-Qwen3-1.7B/blob/main/chat_template.jinja) | 默认 thinking | 公开脚本的默认学生；两年起点 48.3 / 36.8 与 Qwen3 思考版一致 |
| [JustRL → Qwen3-4B](https://huggingface.co/BytedTsinghua-SIA/JustRL-Qwen3-4B/blob/main/chat_template.jinja) | 默认 thinking | 起点 72.5 / 65.6 接近思考版 73.8 / 65.6，远离非思考版 25.0 / 19.1 |
| [JustRL → R1-Distill-7B](https://huggingface.co/BytedTsinghua-SIA/JustRL-R1-7B/blob/main/chat_template.jinja) | R1 原生推理模板 | 生成提示已含思考起始符，不再手加 |
| [QuestA → Qwen3-1.7B](https://huggingface.co/BytedTsinghua-SIA/QuestA-Qwen3-1.7B/blob/main/chat_template.jinja) | 默认 thinking | 与 JustRL 组同起点、同模板；未公开该组启动参数 |
| [QuestA → R1-Distill-7B](https://huggingface.co/BytedTsinghua-SIA/QuestA-R1-7B/blob/main/chat_template.jinja) | R1 原生推理模板 | 与 JustRL 组同模板；未公开该组启动参数 |

[Qwen3 技术报告表 17–20](https://arxiv.org/html/2505.09388v1#S4.T17)中 1.7B 非思考版为 13.4 / 9.8。两篇论文采样设置不同，裸分只能旁证**评测**模式，不能反推训练开关。[官方 JustRL → Qwen 脚本](https://github.com/BytedTsinghua-SIA/Direct-OPD/blob/5205aba/scripts/train_justrl_qwen.sh#L32-L58)没有关闭 thinking；[训练和验证共用学生 tokenizer](https://github.com/BytedTsinghua-SIA/Direct-OPD/blob/5205aba/verl/verl/trainer/main_ppo.py#L279-L318)，[模板参数默认为空](https://github.com/BytedTsinghua-SIA/Direct-OPD/blob/5205aba/verl/verl/trainer/config/data/legacy_data.yaml#L131)。两份弱教师在该脚本中[直接读学生输入](https://github.com/BytedTsinghua-SIA/Direct-OPD/blob/5205aba/verl/verl/workers/fsdp_workers.py#L2654-L2666)，不是另起一段教师推理。

**还需统一的是答案格式。** [附录 A 正文](https://arxiv.org/html/2607.05394v2#A1)称训练和评测均用 DAPO `Answer:`；[公开预处理](https://github.com/BytedTsinghua-SIA/Direct-OPD/blob/5205aba/scripts/prepare_skywork_math.py)与之相符，但[随附验证题](https://github.com/BytedTsinghua-SIA/Direct-OPD/tree/5205aba/datasets/eval)两年 60 题全部要求 `boxed`，[判分器](https://github.com/BytedTsinghua-SIA/Direct-OPD/blob/5205aba/verl/verl/utils/reward_score/ttrl_math/__init__.py#L30-L33)也只提取框内答案。公开脚本默认 batch 128、验证长度 32,768。本次以论文为准，两法均按 `Answer:`、batch 64、验证长度 31,744 重训重评。

> **需请郑哥确认的口径细节**：Direct-OPD 表 1 的五组实验在当时训练与评测时，是否均沿用上述默认 thinking / R1 原生推理模板？另外，实际评测最终以附录 A 的 `Answer:` 为准，还是以开源仓库随附的 `boxed` 判分为准？确认后我们即刻锁死统一模板开训。

**训练。** [Skywork-OR1-RL-Data](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data) 数学子集原始 105,055 条，剔除三年 AIME 的精确和高相似重复题，另划校准集。各法共享题序，由各自当前学生每步对 64 题各采 4 条回答。提示与回答上限分别为 1,024、2,048，温度与 top-p 均为 1。300 步最多生成 157,286,400 个回答 token。全量 AdamW 学习率 $10^{-6}$，统一采用式 16 的自适应 KL，按公开脚本取初值 2.5、调整率 0.01、范围 [0.5, 2.5]。这是本次受控比较的共同设置，并非断言原表各行都使用这一 KL 配置。逐模型核对词元字节、控制动作和提示边界，两法共用相同映射。

**评测。** [2024、2025](https://github.com/BytedTsinghua-SIA/Direct-OPD/tree/5205aba/datasets/eval) 去掉旧格式指令后，与[本地来源](../w2s/w2s_delta/assets.py)逐题核对；[2026](https://huggingface.co/datasets/MathArena/aime_2026/tree/d61f486805306e6e6b5913504c07763a99e1b112) 用全部 30 题。三年各 30 题，每题独立生成 32 次，温度 0.7、top-p 0.95，上限 31,744。本文预定按最后一行 `Answer:` 后的唯一整数判分，允许前导零；缺答、冲突、截断计错，另报格式错误率。先求每题答对比例，再按题平均。2026 仅用于预先指定的比较终点（消融 100 步、主表 300 步、序列迁移 600 步），不参与调参或选点。

### 主表与图（按 Direct-OPD 预印本 v2 编排）

**表 1｜跨规模、跨教师迁移。** 第二列照录[原表 1](https://arxiv.org/html/2607.05394v2#S3.T1)的百分数，仅供参照，不视作第 300 步成绩。各年度格依次填 **初始学生 / 重训 Direct-OPD / 本方法**，末列填三年平均差（pp）及区间。两组教师的训练前后成绩各测一次。

| 教师变化 → 学生 | 原表 Direct 2024 / 25 | 2024 | 2025 | 2026 | 本方法 − Direct |
|---|---:|:---:|:---:|:---:|:---:|
| JustRL → Qwen3-1.7B | 58.3 / 43.2 | 待测 | 待测 | 待测 | 待测 |
| **JustRL → Qwen3-4B** | **77.6 / 68.8** | 待测 | 待测 | 待测 | 待测 |
| JustRL → R1-Distill-7B | 63.1 / 48.8 | 待测 | 待测 | 待测 | 待测 |
| QuestA → Qwen3-1.7B | 59.0 / 43.1 | 待测 | 待测 | 待测 | 待测 |
| QuestA → R1-Distill-7B | 61.2 / 44.0 | 待测 | 待测 | 待测 | 待测 |

JustRL 指 R1-Distill-1.5B → JustRL-1.5B，QuestA 指 Nemotron-1.5B → QuestA-Nemotron-1.5B。按原表，第一组的 4B 和 7B 学生起点高于训练后教师，是严格弱到强检验；第二组用于验证换教师后是否仍成立。

| 图 | 要回答的问题 | 设计 |
|---|---|---|
| 图 1：方法与机制 | 为什么可能多答对题？ | 同题画教师、学生的关系变化；分双方均未截断、仅一方截断和双方均截断三类报告胜负与长度分布 |
| 图 2：训练与规模 | 更快见效还是最终更强？ | JustRL → 1.7B / 4B 用首个配对种子在 0、100、200、300 步画 2024/25 的 `avg@32` 曲线；三种规模画固定终点相对 Direct 的差值 |
| 图 3：计算成本 | 增益是否值得？ | 横轴分别用实际生成 token、累计 GPU 小时，纵轴为准确率；列峰值显存、每步耗时、达到相同分数的成本。两法复用同一弱教师，另列评测开销 |
| 图 4：顺序迁移 | 第二位教师有用，还是多训了 300 步？ | Qwen3-1.7B 复用首段检查点。两法都跑 JustRL→QuestA 与 JustRL→JustRL；本方法再跑 QuestA→QuestA 和 QuestA→JustRL。每段 300 步。第二段统一以交接学生为新参考，重置优化器和 KL，隐项重算层匹配。全测 600 步终点；仅两法的 JustRL→QuestA 在 400、500 步加测 2024/25 |

### 消融：如果加一点噪声也能涨分，方法还成立吗？

全部使用 JustRL → Qwen3-4B，固定第 100 步、首个配对种子，三年均测 `avg@32`。复用主实验的 Direct 和完整方法，新增以下 14 组 Full-FT；其中原启发式从第 100 步续至 300 步，与主表直接比较。

| 问题 | 新增组数 | 具体改动，其余保持相同 |
|---|---:|---|
| 两个模块各有多少贡献？ | 3 | 固定三层 + 固定间隔；固定三层 + JSD；OT + 固定间隔。与 OT + JSD 组成 2×2，同时报告交互效应 |
| 是打分有效，还是换一批位置或层就行？ | 3 | 高熵替代 JSD；独立均匀配层 $P=ab^\top$ 替代 OT；仅在输出端保留最高 10% JSD 的 S²D-OPD |
| 是教师信息，还是随机扰动或防漂移？ | 3 | 在有效位置上以等均方根随机向量替代教师关系变化；在同题四条轨迹间循环错配目标，按相对位置对齐并恢复原幅度；零目标 Z 只惩罚学生偏离初始关系 |
| 只在一个权重上有效吗？ | 2 | $\lambda/4$、$4\lambda$，加上已有的 0 和 $\lambda$。在无标签校准批上按完整方法标定隐项与输出项梯度范数比为 1:1，固定该权重用于 2×2 比较 |
| 必须学关系变化吗？ | 3 | 将关系 MSE 换为逐行余弦距离（比较 $z_{S_\theta}$ 与 $z_{S_0}+z_{W_+}-z_{W_0}$，略过零范数行）或 $\mathrm{KL}(q^*\Vert q_{S_\theta})$（$\tau=1$）；CA 在相同选点、层对下用冻结的 256 维 PCA + 岭回归桥匹配向量变化，与关系方案 CR 比较 |

再用 LoRA 分别训练 Direct 和完整方法（秩 32、学习率 $10^{-5}$），比较两种训练配方下**增加隐监督各自带来的差值**。改变损失单位或训练配方时按相同规则重新标定；噪声、错配和 Z 沿用真实关系项权重。另在相同检查点和轨迹上，将隐项梯度换成等范数随机方向，记录单步实际参数变化及输出 KL。等梯度范数不保证 AdamW 更新幅度相同。

**如何判断。** 4B 主比较用 3 对独立训练种子，解码种子按题号和重复序号跨方法配对。每题先平均 3 对训练的差值，再按年份分层、整题配对 bootstrap 求 95% 区间。区间反映题目抽样不确定性，训练稳定性另列各种子结果。以固定 300 步三年均分高于 Direct 和初始学生、对 Direct 的区间下界高于零为主要支持；逐年、逐模型展示差值，不挑峰值。若真实目标与噪声、错配或 Z 无可辨别的差异，不将涨分归因于特定推理关系。若净胜集中在单边截断配对，优先报告长序列完成率变化。

### 30 天排期与资源

4B 每组用两卡 FSDP 全分片，另两卡同时跑对照；冻结教师前后模型和独立初始学生。采样与训练分时，BF16 计算、FP32 优化器，按层重算激活并分块计算输出。每卡训练峰值预算 58–71 GiB。1.7B 按双卡，7B 按四卡单组。下表是[容量与历史吞吐推算](W2S_PRINCIPLED_COMPRESSION_DESIGN_20261220.md)，不是 Full-FT 实测。

| 预算项 | 计算口径 | GPU 小时 |
|---|---|---:|
| 单模型估价（不另加） | 1.7B / 4B / 7B 训练 300 步分别约 36 / 60 / 116；三年评测约 10 / 16 / 24 | **46 / 76 / 140** |
| 主表与复现 | 五组两法 `4×46 + 2×76 + 4×140 = 896`；三个基座与四份教师 `50 + 40`；4B 增补两对种子 `4×76` | 1,290 |
| 消融 | `14 × (20 训练 + 16 评测)`；4B 两法第 100 步 `2×16`；LoRA 两法 `2 × (13 + 16)`；启发式续训与终评 `40 + 16` | 650 |
| 顺序迁移 | 复用首段，6 个第二段及终评 `6×46` | 276 |
| 曲线与诊断 | 复用已有终点评测与 4B 第 100 步；2024/25 增测 4B 两点、1.7B 八点（按三年费用的 2/3 计约 75）；校准与单步干预 40 | 115 |
| **全套** | **四卡满载 24.3 天，30 天可用 2,880 卡时，需约 81% 有效利用率** | **2,331** |

4B 按双卡每步 360 秒计，300 步约 30 小时；三年 2,880 条回答按历史均长 16.1K 约 4,640 万 token，按 805 token/s 约 16 卡时。首批正式训练按实测步时与生成速度更新预算。两组 4B 的断点、原子写入临时副本和评测权重预留 **180 GiB** 工作空间；7B 阶段至少 **220 GiB**。全月另留 **1 TiB** 归档终点权重、必要续训状态、轨迹和日志，不为每个中间点长期保存优化器。

**第 1 周**完成训练与判分口径核对，直接开跑 4B 主比较与首批重复；**第 2 周**完成三种子，推进跨规模训练；**第 3 周**补齐主表并做消融；**第 4 周及余下两天**完成顺序迁移、终评和按题复核，写作与实验并行。若实际卡时不足，先保 4B 三种子主比较、五组主表、2×2 和噪声反证，再保正序与等步续训，最后安排反序、替代距离和附加曲线。

### 备忘：主线稳定后再启动的两个 Multi-Agent 方向

1. Latent Communication：同等通信预算下，智能体间传递隐向量能否胜过文本？
2. KV Cache：比较共享、压缩和重算上下文的正确率与端到端延迟。
3. 数学抽象化 Skills：从多道题中抽取可复用的解题操作及适用条件。
4. 用换题面、换参数和跨题型迁移检验抽象能力，排除记忆原解。
5. 前两项合为方向一，后两项合为方向二；本月不占用主线算力。
