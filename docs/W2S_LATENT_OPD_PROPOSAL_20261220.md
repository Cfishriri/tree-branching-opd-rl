# 从弱教师的内部变化学习推理：隐空间弱到强在线蒸馏

**Latent-Space Weak-to-Strong On-Policy Distillation: Transferring How Reasoning States Relate**  
研究提案 · 2026 年 12 月 20 日 · 计划周期 30 天 · 4 × A800 / A100 80 GB

**核心问题：** 弱教师经过强化学习后，哪些词更可能出现，Direct-OPD 已经能告诉学生。我们进一步问：**当前推理与题干、先前步骤之间的联系发生了什么变化？把这种变化也教给更强的学生，能否让它多做对题？**

**建议立项。** 主实验用 JustRL-1.5B → Qwen3-4B 全量微调（Full-FT），与同条件重训的 Direct-OPD 比较。训练 300 步，固定终点，以 AIME 2024、2025、2026 三年等权平均的 `avg@32` 为主指标。方法只增加训练监督，部署仍用原学生模型。

**Abstract.** Direct-OPD transfers how reinforcement learning changes a weak teacher’s next-token probabilities. We propose to transfer a second signal: how the same training changes the relationships between reasoning steps and earlier context. On the student’s own trajectories, we select positions where the teacher changed most and match layers by optimal transport. We derive a reference-anchored target for these relationships and test whether it improves accuracy beyond output-only transfer, matched noise, and drift regularization.

## 贡献一｜从“下一个词”到“这一步与前文的联系”

例如，题目要求两个整数互质。写到约分时，两个模型都可能给“因此”很高的概率，但当前状态与题干中“互质”这一条件的相似度，可能在教师训练后才明显上升。我们不要求学生复制教师的隐藏向量，而让它相对于**自己的起点**，重现这种联系的变化。相似度只是可测的表征关系，是否真的改善解题，由后面的干预实验判断。

[已有配对结果](../reports/W2S_阶段实验进展与AIME对标汇报_20261219.md)给出了值得追查的信号。Qwen3-4B 用 LoRA 训练 100 步，每题采样 8 次：

| AIME | 仅输出层（D100） | 加隐空间关系变化（CR100） | 差值 | 达到生成上限的次数 | 双方均完成净胜（CR 胜/D 胜） | 单边截断净胜 |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | 73.75% | 72.92% | −0.83 pp | 14 → 14 | −2（7 / 9，共 219 对） | 0（+5 / −5） |
| 2025 | 66.67% | 71.25% | **+4.58 pp** | **24 → 14** | **+6（16 / 10，共 206 对）** | **+5（+8 / −3）** |
| 两年合计 | 70.21% | **72.08%** | **+1.88 pp** | 38 → 28 | **+4（23 / 19，共 425 对）** | **+5（+13 / −8）** |

对保存的全部 960 条原始轨迹进一步交叉核查表明，**增益并非单纯来自“少截断”**：AIME 2025 总净胜 +11 次中，**双方均正常完成（未触发 31,744 上限）即贡献了 +6 次（55%）**，单边少截断贡献 +5 次（45%）；两年合计 +9 次中，双完成占 +4 次、单边少截断占 +5 次。此外，AIME 2025 平均长度几乎不变（17,245 → 17,144），却将 31K 截断减少 42%；逐条核查 `D100` 截断而 `CR100` 答对的 8 条轨迹，前者末 2K 词种数 129–234、不重复 16-gram 占比 0.86–0.97（非乱码坍缩，而是长程兜圈子未能收束），而后者 7/8 在 17K–21K 即正常收敛答对（含同一道难题上多次跨种子复现）。两年合计按题配对 95% 区间为 [−2.08, +6.04] pp，且旧实验采用 LoRA 100 步、`boxed` 与温度 0.6、尚缺同口径 $S_0$，故仅作立项先导信号，不并入新主表。

**与已有工作的区别。** [Direct-OPD](https://arxiv.org/html/2607.05394v2) 和 [W2S-OPD](https://arxiv.org/html/2607.26246v2) 主要在输出分布上迁移策略变化；[RIDE](https://arxiv.org/html/2609.36484v2) 在共享初始化的条件下迁移隐藏向量残差；[CKD](https://aclanthology.org/2021.emnlp-main.30/) 蒸馏词间与层间关系。我们要检验的是：**不同初始化、宽度和深度的模型之间，能否迁移同一条学生推理轨迹上的关系变化，并在输出监督之外取得增益？**

## 贡献二｜只选哪些位置、怎样匹配层

让学生自己生成回答，冻结的教师训练前后模型 $W_0,W_+$ 和初始学生 $S_0$ 都读同一条轨迹。对模型 $X$ 第 $l$ 层，将每个位置的隐藏向量归一化为单位向量，逐行组成 $U_X^l$。定义

$$
R_X^l=U_X^l(U_X^l)^\top,\qquad
\Delta R_W^l=R_{W_+}^l-R_{W_0}^l,\qquad
\Delta R_S^s=R_{S_\theta}^s-R_{S_0}^s.
$$

矩阵的行列都是文本位置，元素是余弦相似度。两个模型即使隐藏维度不同，也能比较同一对位置；各自旋转坐标轴，结果不变。全层、全位置的关系计算随长度平方增长。以下两个模块把成本限制在旧方法的层数和位置预算内。

### 模块一：按教师变化选 token（Selection Mask）

沿用 [S²D-OPD §4.2](https://arxiv.org/html/2609.29142v1#S4.SS2) 的打分方法：在预测第 $t$ 个词前，取学生最可能的 16 个候选，把其他词的概率合为一项，计算两份教师分布的 Jensen–Shannon 散度（JSD）。分数高说明 RL 明显改变了这个选择。**Direct-OPD 的输出监督仍覆盖所有有效位置；只在隐空间选点。**

对 $T$ 个回答正文 token，选分数最高的 $m=\lceil T/32\rceil$ 个，按原顺序排列；另保留最多 8 个题干公共文本边界。用选择矩阵 $M$ 从单位阵抽取这些行，实际只算 $(MU)(MU)^\top=MRM^\top$。预测第 $t$ 个词用前缀 $<t$，关系取读完该词后的状态；控制符和 EOS 不作锚点。每个回答锚点只与题干及更早的锚点比较，先在行内平均，再对回答行等权平均。

2,048 个正文 token 对应 64 个锚点，每层最多 $64\times8+64\times63/2=2,528$ 对。**32 只决定预算，不决定位置。** 同预算比较固定间隔和[高熵推理词](https://arxiv.org/abs/2506.01939)选择，区分“教师改变了选择”和“学生本来就拿不准”。

### 模块二：按基座表征匹配层（Optimal Transport）

[OPRD-Bridge 式 11](https://arxiv.org/html/2606.06021v4#S3.SS3) 按相对深度配层；[BERT-EMD](https://aclanthology.org/2020.emnlp-main.242/) 允许多层对应多层。我们从训练池独立留出 256 条无标签学生轨迹，比较两基座在相同位置的关系几何。以中心化 Gram 矩阵的余弦相似度（[线性 CKA](https://proceedings.mlr.press/v97/kornblith19a.html)）衡量层功能的相近程度，辅以相对深度差：

$$
C_{ls}=1-\overline{\mathrm{CKA}}(U_{W_0}^l,U_{S_0}^s)
+\tfrac14(l/L_W-s/L_S)^2,\quad
P^*=\arg\min_{P\ge0,\ P\mathbf1=a,\ P^\top\mathbf1=b}
\langle P,C\rangle+\varepsilon\,\mathrm{KL}(P\Vert ab^\top).
$$

默认两侧各层等权，$\varepsilon=0.05$，用 [Sinkhorn](https://proceedings.neurips.cc/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html) 离线求解一次并冻结。$P^*_{ls}$ 是这一对层分得的监督权重。按教师层、学生层的顺序把权重排成累计区间，平分为三段，每段独立均匀抽一点，每个微批只取对应的三对层。三项均值的期望正好等于全计划加权和，且不增加在线取层数。

**为什么旧方法是特例？** 仅让双方 50%、75%、100% 处的三层各占 $1/3$ 质量（层号向上取整），只用深度平方差，令熵正则为零。交叉配对互换后代价严格下降，所以最优解按深度一一对应，三段各抽中固定的一对。再把 $M$ 换回每 32 个词取一个并保留末词，就得到[旧方法](../w2s/w2s_delta/objective.py)。仅让所有层等权，并不会自动得到这三对。

## 贡献三｜同一个迁移原则，作用于两种分布

**输出层。** [Direct-OPD §2，式 7–15](https://arxiv.org/html/2607.05394v2#S2) 将教师前后的对数概率比 $r=\log(\pi_{W_+}/\pi_{W_0})$ 视作隐式奖励。在给定问题上，最大化 $\mathbb E_\pi r-\alpha\,\mathrm{KL}(\pi\Vert\pi_{S_0})$ 的理想序列分布满足 $\pi^*\propto\pi_{S_0}\exp(r/\alpha)$。实际训练保留原文的逐词近似：在学生 top-16 上用停止梯度的学生归一化概率乘即时对数比，加上对初始学生的 KL 约束，记损失为 $\mathcal L_D$。

**隐空间。** 对选定的当前行 $i$，把它与各个历史位置 $j$ 的相似度转成分布 $q_X(j)=\mathrm{softmax}_j(R_X[i,j]/\tau)$。它描述“相对更像哪段前文”，不是注意力权重。借用同一条原则，以学生起点为参照，迁移教师前后**关系分布**的对数比。

**命题（固定轨迹、层对和可见位置）。** 令 $r_h(j)=\log(q_{W_+}(j)/q_{W_0}(j))$。则

$$
\arg\max_q\{\mathbb E_q r_h-\mathrm{KL}(q\Vert q_{S_0})\}
=q^*\propto q_{S_0}\frac{q_{W_+}}{q_{W_0}}
\quad\Longleftrightarrow\quad
q^*=\mathrm{softmax}\big((R_{S_0}+\Delta R_W)_{i,:}/\tau\big).
$$

证明只需两步：目标等于常数减 $\mathrm{KL}(q\Vert q^*)$；代入 softmax 后，教师的配分函数在同一行内抵消。若学生的关系变化等于教师变化，便实现了这个目标。反过来，整行加常数不改变分布。因此关系均方误差（MSE）比只匹配分布更强：还约束整行相似度的平均变化。这正是比较 MSE 与 KL 的理由。

**训练目标。** 令 $\|A\|_{\rm row}^2$ 表示上述仅对有效历史位置计算的逐行均方，再对行取平均。每条轨迹增加

$$
\mathcal L=\mathcal L_D+\lambda\sum_{l,s}P^*_{ls}
\big\|M(\Delta R_S^s-\Delta R_W^l)M^\top\big\|_{\rm row}^2.
$$

固定学生层 $s$ 后，展开平方可知，它要拟合的就是教师各层变化的加权平均 $\sum_l P^*_{ls}\Delta R_W^l/b_s$，其余为与学生参数无关的方差项。$M=I$ 恢复全位置监督，$\lambda=0$ 恢复 Direct-OPD。分层抽取层对在给定轨迹和掩码时无偏；高 JSD 选词则有意改变监督重点。命题给出的是关系目标，不假定它等于解题正确率的奖励。

## 贡献四｜同条件比较、完整曲线与能推翻假设的实验

### 先统一口径：2,048 是生成上限，不是关闭 thinking

| 核查项 | 原文和官方代码 | 本文采用 |
|---|---|---|
| Qwen3-1.7B / 4B | [论文图 3](https://arxiv.org/html/2607.05394v2#S3.F3)右图及附录表 4 明写 `nonthinking`，对应另一组直接 RL 与迁移比较。主表未逐行注明。[公开 JustRL 脚本](https://github.com/BytedTsinghua-SIA/Direct-OPD/blob/5205aba/scripts/train_justrl_qwen.sh)未关闭 thinking；[数据配置](https://github.com/BytedTsinghua-SIA/Direct-OPD/blob/5205aba/verl/verl/trainer/config/data/legacy_data.yaml#L131)传空参数。[1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) 和 [4B](https://huggingface.co/Qwen/Qwen3-4B) 原版模板默认开启 | 训练和评测均保留默认 thinking；不手工强插开头标签，不用 `/no_think` |
| R1-Distill-Qwen | [7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/raw/main/tokenizer_config.json) 与 [1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/raw/main/tokenizer_config.json) 原生生成模板直接以 `<think>` 开头，无同义的 Qwen3 开关 | 只保留一次原生前缀；拿同一道题核对渲染文本和首尾 token |
| 训练与判分 | [附录 A 表 2–3](https://arxiv.org/html/2607.05394v2#A1)规定训练、评测均用 DAPO `Answer:`。公开脚本默认 batch 128、验证上限 32,768；[随附两年题目](https://github.com/BytedTsinghua-SIA/Direct-OPD/tree/5205aba/datasets/eval)实查 60/60 要求 `boxed`，[判分器](https://github.com/BytedTsinghua-SIA/Direct-OPD/blob/5205aba/verl/verl/utils/reward_score/ttrl_math/__init__.py#L30-L33)只提取框内答案 | 按论文统一重建 `Answer:` 提示，显式设置 batch 64、评测上限 31,744；不混用两个判分器 |

公开脚本覆盖的是 JustRL → Qwen 示例，不能据此反推所有历史运行。主表比较双方**按上述同一设定重训**的结果。Full-FT 也与[公开模型配置](https://github.com/BytedTsinghua-SIA/Direct-OPD/blob/5205aba/verl/verl/trainer/config/model/hf_model.yaml#L43)的 `lora_rank: 0` 一致。

**训练。** [Skywork-OR1-RL-Data](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data) 数学子集原始 105,055 题；先剔除三年 AIME 的精确和高相似重复题，另划校准集。各方法共享题序，每步 64 题 × 4 条独立在策略回答，提示上限 1,024，回答上限 2,048；温度与 top-p 均为 1。300 步最多生成 1.573 亿个 token。AdamW 学习率 $10^{-6}$，自适应 KL 按式 16，初值 2.5、调整率 0.01、范围 [0.5, 2.5]。逐模型对核对词元字节与控制动作映射，不能直接假定同一编号含义相同。

**评测。** [2024、2025](https://github.com/BytedTsinghua-SIA/Direct-OPD/tree/5205aba/datasets/eval) 去掉旧格式指令后，与[本地来源](../w2s/w2s_delta/assets.py)逐题核对；[2026](https://huggingface.co/datasets/MathArena/aime_2026/tree/d61f486805306e6e6b5913504c07763a99e1b112) 用全部 30 题。三年各 30 题，每题独立生成 32 次，温度 0.7、top-p 0.95，上限 31,744。按最后一行 `Answer:` 后的唯一整数与金标比较，允许前导零；缺答、冲突、截断计错，另报格式错误率。先算每题答对比例，再按题平均，不是 32 次里答对一次就算对。2026 只在配置冻结后评终点，既往看过的结果不称作全新盲测。

### 主表与图（按 Direct-OPD 预印本 v2 编排）

**表 1｜跨规模、跨教师迁移。** 左列为原表的外部参照，不当作本次基线。右侧每格依次填 **初始学生 / 重训 Direct-OPD / 本方法**，另列三年平均差及区间。两组教师的训练前后成绩各测一次。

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
| 图 1：方法与机制 | 为什么可能多答对题？ | 同题画教师、学生的关系变化；把配对结果拆成截断转正确、正常完成转正确及相反方向，另报长度分布 |
| 图 2：训练与规模 | 更快见效还是最终更强？ | JustRL → 1.7B / 4B 在 0、100、200、300 步画两年 `avg@32` 曲线；三种规模画固定终点相对 Direct 的差值 |
| 图 3：计算成本 | 增益是否值得？ | 横轴分别用实际生成 token、累计 GPU 小时，纵轴为准确率；列峰值显存、每步耗时、达到相同分数的成本。两法复用同一弱教师，另列评测开销 |
| 图 4：顺序迁移 | 第二位教师有用，还是多训了 300 步？ | Qwen3-1.7B 复用首段检查点。两法都跑 JustRL→QuestA 与 JustRL→JustRL；本方法再跑 QuestA→QuestA 和反序。每段 300 步，第二段统一以交接学生为新参考，重置优化器和 KL 并重算层匹配；混合顺序在 400、500、600 步加测曲线 |

### 消融：如果加一点噪声也能涨分，方法还成立吗？

全部使用 JustRL → Qwen3-4B，预先固定第 100 步比较，三年均测 `avg@32`。复用主实验的 Direct 和完整方法，再加下列 14 组 Full-FT；原启发式另训至 300 步，与主表直接比较。

| 问题 | 新增组数 | 具体改动，其余保持相同 |
|---|---:|---|
| 两个模块各有多少贡献？ | 3 | 固定三层＋固定间隔；固定三层＋JSD；OT＋固定间隔。与 OT＋JSD 组成 2×2，同时报告交互效应 |
| 是打分有效，还是换一批位置或层就行？ | 3 | 高熵替代 JSD；独立均匀配层 $P=ab^\top$ 替代 OT；仅在输出端保留最高 10% JSD 的 S²D-OPD |
| 是教师信息，还是随机扰动或防漂移？ | 3 | 在有效位置上以等均方根随机向量替代教师关系变化；在同题四条轨迹间循环错配目标，按相对位置对齐并恢复原幅度；零目标 Z 只惩罚学生偏离初始关系 |
| 只在一个权重上有效吗？ | 2 | $\lambda/4$、$4\lambda$，加上已有的 0 和 $\lambda$。基准 $\lambda$ 在无标签校准批上令隐项与输出项梯度范数比为 1:1，随后固定 |
| 必须学关系变化吗？ | 3 | 将关系 MSE 换为逐行余弦距离（对比 $R_{S_\theta}$ 与 $R_{S_0}+\Delta R_W$，避免初始变化为零）或 $\mathrm{KL}(q^*\Vert q_{S_\theta})$（$\tau=1$）；CA 用冻结的 256 维 PCA＋岭回归桥匹配向量变化，与关系方案 CR 比较 |

再用 LoRA 分别训练 Direct 和完整方法（秩 32、学习率 $10^{-5}$），比较两种训练配方下**增加隐监督各自带来的差值**。损失单位改变时按相同规则重新标定；噪声、错配和 Z 沿用真实关系项权重。另在相同检查点、相同轨迹上，将隐项梯度换成等范数随机方向做单步对照，排除只匹配目标幅度却没有匹配更新幅度的问题。

**如何判断。** 4B 主比较用 3 对独立训练种子，解码种子按题号和重复序号跨方法配对。每题先平均 3 对训练的差值，再按年份分层、整题配对 bootstrap 求 95% 区间，另列各训练种子的结果。32 次生成不是 32 道独立题。以固定 300 步三年均分高于 Direct 和初始学生、对 Direct 的区间下界高于零为主要支持；逐年、逐模型展示差值，不挑峰值。若真实目标与等幅噪声、错配或 Z 无可辨别的差异，不能把涨分归因于特定推理关系。若主要收益来自减少截断，就把结论写为改善长序列完成率。

### 30 天排期与资源

4B 每组用两卡 FSDP 全分片，另两卡同时跑对照；冻结教师前后模型和独立初始学生。采样与训练分时，BF16 计算、FP32 优化器，按层重算激活并分块计算输出。每卡训练峰值预算 58–71 GiB。1.7B 按双卡，7B 按四卡单组。下表是[容量与历史吞吐推算](W2S_PRINCIPLED_COMPRESSION_DESIGN_20261220.md)，不是 Full-FT 实测。

| 预算项 | 计算口径 | GPU 小时 |
|---|---|---:|
| 单模型 | 1.7B / 4B / 7B 训练 300 步分别约 36 / 60 / 116；三年评测约 10 / 16 / 24 | **46 / 76 / 140** |
| 主表与复现 | 五组师生各训两法（896），三个学生基座及四份教师（90），4B 主比较增补两对种子（304） | 1,290 |
| 消融 | 14 组 ×（20 训练＋16 评测），两组主方法中途评测 32，两组 LoRA 58，启发式续至 300 步及终评 56 | 650 |
| 顺序迁移 | 复用首段，只计 6 个第二段及终评 | 276 |
| 曲线与诊断 | 4B 两个、1.7B 八个额外两年评测点约 75；校准与单步干预 40 | 115 |
| **全套** | **四卡满载 24.3 天，30 天可用 2,880 卡时，需约 81% 有效利用率** | **2,331** |

4B 按双卡每步 360 秒计，300 步约 30 小时；三年 2,880 条回答按历史均长 16.1K 约 4,640 万 token，按 805 token/s 约 16 卡时。首批正式训练按实测步时与生成速度更新预算。两组 4B 的断点、原子写入临时副本和评测权重预留 **180 GiB** 工作空间；7B 阶段至少 **220 GiB**。全月另留 **1 TiB** 归档终点权重、必要续训状态、轨迹和日志，不为每个中间点长期保存优化器。

**第 1 周**完成训练与判分口径核对，直接开跑 4B 主比较与首批重复；**第 2 周**完成三种子，推进跨规模训练；**第 3 周**补齐主表并做消融；**第 4 周及余下两天**完成顺序迁移、终评和按题复核，写作与实验并行。若实际卡时不足，先保 4B 三种子主比较、五组主表、2×2 和噪声反证，再保正序与等步续训，最后安排反序、替代距离和附加曲线。

### 备忘：主线稳定后再启动的两个 Multi-Agent 方向

1. Latent Communication：同等通信预算下，智能体间传递隐向量能否胜过文本？
2. KV Cache：比较共享、压缩和重算上下文的正确率与端到端延迟。
3. 数学抽象化 Skills：从多道题中抽取可复用的解题操作及适用条件。
4. 用换题面、换参数和跨题型迁移检验抽象能力，排除记忆原解。
5. 前两项合为方向一，后两项合为方向二；本月不占用主线算力。
