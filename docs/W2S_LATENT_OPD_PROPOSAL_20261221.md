# 从弱教师的内部变化学习推理：隐空间弱到强在线蒸馏

**Latent-Space Weak-to-Strong On-Policy Distillation: Transferring How Reasoning States Relate**  
研究提案（修订版） · 2026 年 12 月 21 日 · 4 × A800 / A100 80 GB（弹性最小规格启动）

**核心问题：** 弱教师经过强化学习（RL）后，Direct-OPD 已经能将其在输出层“哪些词更可能出现”的变化迁移给强学生。我们进一步追问：**同一训练过程如何改变了当前推理步骤与题干、前文之间的隐状态联系？把这种内部关系变化也迁移给更强的学生，能否带来超越输出蒸馏的解题收益？**

**立项与执行主旨：** 主实验采用 `JustRL-1.5B → Qwen3-4B` 全量微调（Full-FT），与同条件重训的 Direct-OPD 严格对照（固定 300 步，输出端 reward 与 KL **100% 保持稠密不变**，仅在训练期增加隐空间关系监督，推理零额外开销）。由于全层（$L_W\times L_S=1,008$ 对）× 全 token（$T\times T\approx 2.1\times 10^6$ 对）对齐在有限预算下不可行，本文将压缩设计形式化为**有严格误差界与期望保证的预算受限近似**，并以**“最快验证新设计下 4B 全量优势是否依旧成立”**为最高优先级分阶段推进。

**Abstract.** Direct-OPD transfers how reinforcement learning changes a weak teacher’s next-token probabilities. We propose to transfer a second signal: how the same training changes the relationships between reasoning steps and earlier context. While full-layer, full-token relational alignment is ideal in principle, its quadratic cost is prohibitive under realistic compute budgets. We formulate a principled budget-constrained approximation: (i) stratified optimal-transport layer sampling that is strictly unbiased in expectation for full-layer matching with reduced variance; (ii) top-$K$ truncated JSD scoring with a tight tail-mass bound and top-$\lceil T/32\rceil$ position selection that concentrates compute on high-shift reasoning steps while leaving output supervision completely dense; and (iii) scale-normalized 1:1 gradient calibration, which we show is the unique closed-form Pareto-descent weight under normalized MGDA. We combine offline full-budget fidelity diagnostics with stage-gated Full-FT experiments on AIME 2024–2026 and out-of-time HMMT benchmarks.

---

## 贡献一｜从“下一个词”到“这一步与前文的联系”

例如，题目要求两个整数互质。写到约分时，训练前后的教师都可能给“因此”很高的概率，但当前隐状态与题干中“互质”这一条件的相似度，可能在教师经过 RL 后才明显上升。我们不要求学生复制弱教师的隐藏向量，而是让它相对于**自己的初始状态 $S_0$**，重现这种内部联系的变化 $\Delta R$。相似度只是可测的表征关系，是否真的改善解题，由后续受控实验与反证消融裁定。

[已有先导配对实验](../reports/W2S_阶段实验进展与AIME对标汇报_20261219.md)中，Qwen3-4B 用 LoRA 训练 100 步，每题采样 8 次（960 条回答构成 480 对，按题号与采样序号一一配对）：

| AIME | Direct-OPD（D100） | + 隐空间关系 $\Delta$（CR100） | 正确率差 | 截断数 D → CR | 均未截断：净胜（CR / D） | 仅一方截断：净胜（CR / D） |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | 73.75%（177/240） | 72.92%（175/240） | −0.83 pp | 14 → 14 | −2（7 / 9，219 对） | 0（5 / 5，14 对） |
| 2025 | 66.67%（160/240） | 71.25%（171/240） | **+4.58 pp** | **24 → 14** | **+6（16 / 10，206 对）** | **+5（8 / 3，30 对）** |
| 两年合计 | 70.21%（337/480） | **72.08%（346/480）** | **+1.88 pp** | 38 → 28 | **+4（23 / 19，425 对）** | **+5（13 / 8，44 对）** |

另有 11 对双方均截断（2024 年 7 对、2025 年 4 对），均计错。2025 年平均长度基本持平（17,245 → 17,144 token），但截断率从 10.0% 降至 5.8%（相对下降 41.7%）。同时我们诚实看到先导信号的局限：两年合计按题配对的 95% 区间为 [−2.08, +6.04] pp（跨零），且仅为单种子 LoRA 100 步 `avg@8`，缺同口径初始学生 $S_0$。因此先导实验提供的是**值得进入 Full-FT 严格检验的正向先验**，而非已定论，新设计将直接跳至全量微调验证该优势是否成立并放大。

**与已有工作的清晰边界。** [Direct-OPD](https://arxiv.org/html/2607.05394v2) 和 [W2S-OPD](https://arxiv.org/html/2607.26246v2) 仅在输出概率分布上迁移策略变化；[S²D-OPD](https://arxiv.org/html/2609.29142v1) 在输出端按 JSD 稀疏掩码（同时改变了输出奖励与 KL 约束）；[RIDE](https://arxiv.org/html/2609.36484v2) 依赖共享初始化迁移隐藏向量残差；[CKD](https://aclanthology.org/2021.emnlp-main.30/) 蒸馏静态词间/层间关系。本文检验的是：**在异构初始化、宽度与深度的师生模型之间，保持输出端 Direct-OPD 100% 稠密不变的前提下，额外迁移同一条学生轨迹上的内部关系变化 $\Delta R$，能否稳定带来超越输出蒸馏的解题增益？**

---

## 贡献二｜核心思想：全量对齐的预算受限可证近似

### 整体骨架与理想全量目标

学生在线自采样（rollout）生成回答后，冻结的教师训练前后模型 $W_0, W_+$ 与独立冻结的初始学生 $S_0$ 同读这条轨迹。在各模型对齐的题干与回答位置上，将模型 $X$ 第 $l$ 层残差输出逐行单位归一化为 $U_X^l$，构造位置间余弦相似度矩阵及其训练变化：

$$
R_X^l = U_X^l(U_X^l)^\top,\qquad
\Delta R_W^l = R_{W_+}^l - R_{W_0}^l,\qquad
\Delta R_S^s = R_{S_\theta}^s - R_{S_0}^s.
$$

该构造对隐藏维度差异与任意正交坐标旋转 $O(d)$ 严格不变。**在算力无上限的理想情形（Full-Budget Oracle）下**，我们希望在**全部 $L_W\times L_S$ 对层**（4B 为 $28\times 36 = 1,008$ 对）与**全部 $T\times T$ 个因果位置对**（$T=2,048$ 时约 $2.10\times 10^6$ 对）上对齐 $\Delta R_S^s$ 与 $\Delta R_W^l$。但这在单步显存与计算量上完全不可行。

旧版原型（CR100）用“每隔 32 词硬切 + 硬绑 50/75/100% 三层”的启发式压低开销。**新版方法在不增加单步在线计算预算的前提下，将全量目标的压缩改造为四项有理论保证的近似，并一步切换至全量微调：**

| 设计维度 | 理想全量（Oracle） | 旧版启发式（CR100） | 新版设计（Latent W2S-OPD） | 压缩比与理论保证 |
|---|---|---|---|---|
| **跨层对应** | 全层 OT 匹配（$28\times 36=1,008$ 对） | 硬绑 50/75/100% 三层 | **离线 CKA-OT 计划 $P^*$ + 在线 3 段分层抽样** | 省 **$336\times$**；**期望偏差精确为 0**，严格低于 i.i.d. 抽样方差（命题 1–3） |
| **Token 打分** | 全词表（$151\text{K}$）精确 JSD | 无打分（等距硬切） | **学生 Top-16 + 尾类（17 维）截断 JSD** | 存储省 **$\sim 8,900\times$**；截断误差严格 $\le \delta_m\ln 2$（命题 4） |
| **Rollout 选点** | 全量因果关系（$T\times T$） | 每隔 32 词等距硬取 | **按 JSD 取 Top-$\lceil T/32\rceil$** + 8 个题干锚点 | 矩阵省 **$830\text{–}1,024\times$**；最大化偏移覆盖率 $\eta_m$，行偏差受 $1-\eta_m$ 控制（命题 5） |
| **双目标平衡** | 动态帕累托寻优（MGDA） | 经验权重 | **校准批 $\lambda_{1:1}=\|g_D\|/\|g_{\text{rel}}\|$** | 零步内双反传开销；**尺度归一化 MGDA 唯一闭式解**，保证同时下降（命题 7） |
| **参数范围** | 全量参数微调 | 单卡 LoRA（$r=32$） | **直接 Full-FT**（撤掉新设计 LoRA 省算力） | 与 Direct-OPD 官方协议完全拉齐 |

---

### 模块一：跨层对齐——离线 CKA-OT 匹配与 3 段分层无偏抽样

1. **离线构造全层软匹配 $P^*$**：在独立留出的 256 条无标签校准轨迹上，仅用基座 $W_0$ 与 $S_0$ 的残差输出计算逐轨迹平均线性 CKA，构造代价矩阵并由 log-domain Sinkhorn 离线求解一次并冻结（均匀边缘 $a_l=1/L_W,\ b_s=1/L_S$，默认 $\gamma=1,\ \varepsilon=0.05$）：
   $$
   C_{ls} = \gamma\big[1-\overline{\mathrm{CKA}}(U_{W_0}^l,U_{S_0}^s)\big] + \tfrac14(l/L_W - s/L_S)^2,\qquad
   P^* = \arg\min_{P\in U(a,b)}\big\{\langle P,C\rangle + \varepsilon\,\mathrm{KL}(P\Vert ab^\top)\big\}.
   $$
2. **在线 3 段分层加权抽样**：将全部层对按深度顺序展成 $[0,1)$ 上的区间（第 $e$ 对长度为 $p_e=P^*_{l(e),s(e)}$），把 $[0,1)$ 等分为 $K=3$ 段 $I_k=[\frac{k-1}{3},\frac{k}{3})$；每个逻辑微批在三段内各自独立均匀采样 $U_k\sim\mathrm{Unif}(I_k)$，经逆 CDF 取出 3 对层 $(l_k,s_k)$（允许跨段重复并保留重数），仅计算：
   $$
   \widehat{\mathcal{L}}_{\text{rel}}^{(3)}(\theta) = \frac{1}{3}\sum_{k=1}^{3} \ell_{l_k,s_k}(\theta),\qquad
   \ell_{ls}(\theta) = \big\|M(\Delta R_S^s(\theta)-\Delta R_W^l)M^\top\big\|_{\text{row}}^2.
   $$

**数学证明（为什么“每批 3 对层”在期望上精确等于全层 $1,008$ 对）：**
- **命题 1（严格零偏置）**：记层对 $e$ 与第 $k$ 段的重叠长度为 $a_{k,e}=|I_k\cap J_e|$，满足 $\sum_e a_{k,e}=\frac{1}{K}$ 且 $\sum_{k=1}^K a_{k,e}=p_e$。第 $k$ 段抽中 $e$ 的概率为 $K a_{k,e}$，故
  $$
  \mathbb{E}\big[\widehat{\mathcal{L}}_{\text{rel}}^{(K)}(\theta)\big]
  = \frac{1}{K}\sum_{k=1}^K\sum_e (K a_{k,e})\,\ell_e(\theta)
  = \sum_e p_e\,\ell_e(\theta) = \mathcal{L}_{\text{rel}}^{\text{full}}(\theta).
  $$
  因抽样分布与 $\theta$ 无关，求导与期望可交换，**损失与未裁剪梯度的期望与全层加权和精确相等（期望差距 $= 0$）**。
- **命题 2（分层降方差与步级收敛）**：令 $\mu_k=\mathbb{E}[g_{E_k}]$、$g^{\text{full}}=\frac{1}{K}\sum_k\mu_k$。由全方差分解，
  $$
  \mathbb{E}\big\|\widehat{g}_{\text{rel}}^{(K)} - g^{\text{full}}\big\|_2^2
  = \frac{1}{K}\mathbb{E}_{P^*}\|g_E - g^{\text{full}}\|_2^2 - \frac{1}{K^2}\sum_{k=1}^K \|\mu_k - g^{\text{full}}\|_2^2
  \le \mathbb{E}\big\|\widehat{g}_{\text{iid}}^{(K)} - g^{\text{full}}\big\|_2^2.
  $$
  按浅→中→深排列展开时，跨深度均值差越大，消去的方差越多。每个全局步聚合 $B_{\text{micro}}=64$ 个独立微批（单步采样 192 次层对），单步梯度二阶误差按 $O(1/(K B_{\text{micro}}))$ 压缩。（注：经全局裁剪与 AdamW 后参数轨迹非严格等价，下文离线实测单步梯度余弦以量化实际距离。）
- **命题 3（熵正则与深度偏置的理论依据）**：设无正则精确 OT 解为 $P_0$。由最优化条件及联合熵下界 $H(P_0)\ge\max(\log L_W,\log L_S)$，熵正则引入的额外传输代价严格受控于：
  $$
  0 \le \langle P^*_\varepsilon, C\rangle - \langle P_0, C\rangle
  \le \varepsilon\,\mathrm{KL}(P_0\Vert ab^\top)
  \le \varepsilon\min(\log L_W, \log L_S)
  $$
  （对 4B、$\varepsilon=0.05$ 最坏不超过 $0.167$，离线可精确核算）。而二次深度偏置 $\frac{1}{4}(l/L_W-s/L_S)^2$ 满足 Monge 次模性，用于在相邻层 CKA 接近时唯一打破平局并维持单调对应（相邻错层惩罚 $\le 0.01$，不压过强 CKA 信号）。旧版 50/75/100% 三层仅是 $a,b$ 坍缩至三点且 $\gamma=\varepsilon=0$ 时的退化特例。

---

### 模块二：Token 选点——带紧误差界的 17 维 JSD 与 Top-$\lceil T/32\rceil$ 信号浓缩

1. **17 维截断 JSD 打分**：对学生 rollout 出的 $T$ 个回答正文 token，在预测第 $t$ 词前，取学生当前分布 top-16 候选集 $K_t$，提取冻结弱教师 $W_0,W_+$ 在 $K_t$ 上的原始概率（不重归一）并将剩余词合并为第 17 项尾概率 $\delta_{W_0},\delta_{W_+}$，计算 $d_t=\mathrm{JSD}(\tilde\pi_{W_+},\tilde\pi_{W_0})$。
2. **Top-$\lceil T/32\rceil$ 预算分配（仅作用于隐空间）**：按 $d_t$ 降序选取前 $m=\lceil T/32\rceil$ 个正文位置（恢复原文时间序），拼上至多 8 个题干公共 UTF-8 边界锚点，构成选择矩阵 $M$（停止梯度；控制符与 EOS 不入隐项）。每个被选回答位置仅与题干及更早被选回答位置计算因果余弦相似度，先行内均值再对有效回答行等权平均。$T=2,048$ 时最多 $m=64$ 点、$2,528$ 对关系，较全量 $2.10\times 10^6$ 对压缩约 **$830\times$–$1,024\times$**。**Direct-OPD 的输出损失 $\mathcal{L}_D$ 仍在全部有效 token 上 100% 稠密计算，绝不与 S²D 掩码混杂。**

**数学证明（截断精度与全量信号覆盖）：**
- **命题 4（17 维截断 JSD 的精确紧上界）**：记 $p=\pi_{W_+},q=\pi_{W_0}$，尾概率 $\delta_p,\delta_q$，均值 $\delta_m=\frac{1}{2}(\delta_p+\delta_q)$，尾条件分布 $p_{\text{tail}},q_{\text{tail}}$ 与混合尾 $m_{\text{tail}}=\frac{\delta_p p_{\text{tail}}+\delta_q q_{\text{tail}}}{\delta_p+\delta_q}$。由 KL 链式法则直接展开：
  $$
  0 \le \mathrm{JSD}(p,q) - \mathrm{JSD}(\tilde{p},\tilde{q})
  = \frac{1}{2}\delta_p\mathrm{KL}(p_{\text{tail}}\Vert m_{\text{tail}}) + \frac{1}{2}\delta_q\mathrm{KL}(q_{\text{tail}}\Vert m_{\text{tail}})
  \le \delta_m\, H_b\!\left(\frac{\delta_p}{\delta_p+\delta_q}\right)
  \le \delta_m \ln 2.
  $$
  （以 bits 计即为 $\le \delta_m$，支撑集不相交时严格取等。）只要学生 top-16 覆盖绝大部分教师质量，17 维打分几乎无损还原全词表 JSD。
- **命题 5（Top-$m$ 相对教师变化加权全量目标的精确界）**：对按教师偏移加权的全量行目标 $\mathcal{L}_{\text{info}}^{\text{full}}=\frac{\sum_{t=1}^T d_t\ell_t}{\sum_{t=1}^T d_t}$，Top-$m$ 集合 $S^*$ 在所有大小为 $m$ 的子集中严格最大化偏移质量覆盖率 $\eta_m = \frac{\sum_{t\in S^*} d_t}{\sum_{t=1}^T d_t}$，且截断误差精确满足：
  $$
  \big|\mathcal{L}_{\text{info}}^{\text{full}} - \mathcal{L}_{\text{info}}^{S^*}\big|
  = (1-\eta_m)\big|\mathcal{L}_{\text{info}}^{S^c} - \mathcal{L}_{\text{info}}^{S^*}\big|,\qquad
  \big\|\nabla\mathcal{L}_{\text{info}}^{\text{full}} - \nabla\mathcal{L}_{\text{info}}^{S^*}\big\|_2
  = (1-\eta_m)\big\|\nabla\mathcal{L}_{\text{info}}^{S^c} - \nabla\mathcal{L}_{\text{info}}^{S^*}\big\|_2.
  $$
  同时我们明确区分：**Top-$m$ 并非等权全量（$M=I$）的无偏估计，而是信噪比导向的有偏浓缩**——因为在低偏移补集 $S^c$ 上 $\Delta R_W\approx 0$，等权全量会把大量梯度耗费在拉回 $S_0$ 的零漂移约束上。实际 $MRM^\top$ 同时做了行筛选与列筛选，两级压缩与真实 $M=I$ 全量的梯度距离将通过短序列离线对照直接量化，并由 2×2 消融对比“固定间隔（近似等权抽样）vs. JSD Top-$m$”验证收益。

---

## 贡献三｜统一迁移原则与尺度不变双目标权重证明

**输出层。** 沿用 [Direct-OPD §2](https://arxiv.org/html/2607.05394v2#S2) 将 $r=\log(\pi_{W_+}/\pi_{W_0})$ 视为隐式奖励，在共同支持上最大化 $\mathbb{E}_\pi r - \alpha\,\mathrm{KL}(\pi\Vert\pi_{S_0})$，采用官方脚本的 `token-mean` 逐词近似与 `low_var_kl` 约束，记作 $\mathcal{L}_D$。

**隐空间（命题 6｜参考锚定关系目标的闭式最优解）。** 固定轨迹、层对与掩码，对回答锚点 $i$ 及其有效历史集 $H_i$，记 $z_X=(MR_XM^\top)_{i,H_i}$ 并用同一温度 $\tau>0$ 定义 $q_X=\mathrm{softmax}(z_X/\tau)$，令 $r_h(j)=\log(q_{W_+}(j)/q_{W_0}(j))$。则在 $H_i$ 上所有分布中：
$$
q^* = \arg\max_q\big\{\mathbb{E}_q r_h - \mathrm{KL}(q\Vert q_{S_0})\big\}
= \mathrm{softmax}\big((z_{S_0} + z_{W_+} - z_{W_0})/\tau\big).
$$
*证明：* 令 $q^*(j)=q_{S_0}(j)\exp(r_h(j))/Z$，目标恒等于 $\log Z - \mathrm{KL}(q\Vert q^*)$，仅当 $q=q^*$ 时取唯一最大值；代入 softmax 消去行常数即得上式。关系 MSE 比分布 KL 更强（额外约束行均值），二者差异在消融中实测比较。

**总体目标与多层方差分解。** 单轨迹总目标为
$$
\mathcal{L} = \mathcal{L}_D + \lambda\sum_{l,s} P^*_{ls}\big\|M(\Delta R_S^s - \Delta R_W^l)M^\top\big\|_{\text{row}}^2,
$$
对任意学生层 $s$（$b_s>0$），令 $\bar{B}_s = \sum_l P^*_{ls} B_l / b_s$，展开平方有 $\sum_l P^*_{ls}\|A_s - B_l\|_{\text{row}}^2 = b_s\|A_s - \bar{B}_s\|_{\text{row}}^2 + \sum_l P^*_{ls}\|B_l - \bar{B}_s\|_{\text{row}}^2$，层间方差常数项不影响学生梯度。

**命题 7（$\lambda_{1:1}=\|g_D\|_2/\|g_{\text{rel}}\|_2$ 的理论证明｜尺度归一化 MGDA 唯一闭式解）。** 输出损失 $\mathcal{L}_D$（单位：nats）与隐空间损失 $\mathcal{L}_{\text{rel}}$（单位：平方余弦相似度）量纲不可比。记单位化梯度 $\hat{g}_D=g_D/\|g_D\|_2,\ \hat{g}_{\text{rel}}=g_{\text{rel}}/\|g_{\text{rel}}\|_2$ 及夹角余弦 $c=\hat{g}_D^\top\hat{g}_{\text{rel}}\in(-1,1)$：
1. 在尺度归一化双目标 $(\mathcal{L}_D/\|g_D\|_2,\ \mathcal{L}_{\text{rel}}/\|g_{\text{rel}}\|_2)$ 上求解 MGDA 最小范数帕累托下降方向：
   $$
   \tilde{\alpha}^* = \arg\min_{\alpha\in[0,1]}\big\|(1-\alpha)\hat{g}_D + \alpha\hat{g}_{\text{rel}}\big\|_2^2
   = \frac{1-c}{2(1-c)} = \frac{1}{2} \quad (\forall\,c\in[-1,1)),
   $$
   还原至原目标 $\mathcal{L}_D + \lambda\mathcal{L}_{\text{rel}}$，**唯一对应 $\lambda = \lambda_{1:1} = \|g_D\|_2/\|g_{\text{rel}}\|_2$**；
2. 对任意 $\lambda>0$，令 $g_{\text{tot}}(\lambda)=g_D+\lambda g_{\text{rel}}$。$\cos(g_{\text{tot}}, g_{\text{rel}})$ 关于 $\lambda$ 严格递增、$\cos(g_{\text{tot}}, g_D)$ 关于 $\lambda$ 严格递减，二者在 $\lambda=\lambda_{1:1}$ 唯一相交。故
   $$
   \lambda_{1:1} = \arg\max_{\lambda>0}\min\Big\{\cos(g_{\text{tot}}(\lambda),g_D),\ \cos(g_{\text{tot}}(\lambda),g_{\text{rel}})\Big\},
   $$
   同时达到最大最差方向余弦 $\sqrt{(1+c)/2} > 0$：**只要两梯度不完全反向（$c>-1$），单步更新严格保证同时降低 $\mathcal{L}_D$ 与 $\mathcal{L}_{\text{rel}}$（不伤害输出蒸馏）**。我们仅在独立校准批上静态标定一次以省去步内双反传开销，并用 $\lambda\in\{0,\lambda/4,\lambda,4\lambda\}$ 检验平台稳健性。

---

## 贡献四｜统一口径、全量近似离线诊断与分阶段受控实验

### 4.1 统一口径与两项待确认参数

- **训练配置（与 Direct-OPD 官方对齐）**：数据取 [Skywork-OR1-RL-Data](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data) 数学子集（去重、去全部评测题精确与近重复污染；训练文件仅含 `{id, text}`，不含 gold），另划 256 题无标签校准集。每步 64 题 × 每题 4 条回答，提示/回答上限 1,024 / 2,048，采样 $T=1,\ \text{top-}p=1$；Full-FT 全量 AdamW `lr=1e-6`，`low_var_kl` 自适应系数（初值 2.5，步幅 0.01，范围 `[0.5, 2.5]`），训练固定 **300 步**。**步数换算依据**：S²D-OPD 使用 `batch=128` 报告 Direct-OPD 4B 在 140–180 步见顶，按样本量折算到我们 `batch=64` 恰好为 **280–360 步**，300 步正踩在基线最佳区间，不存在“拖崩基线”的偏置。
- **评测矩阵（90 主表题 + 63 时间外扩展题 = 153 独立题位）**：
  - **主评价集（90 题，`avg@32`）**：AIME 2024 / 2025 / 2026 各 30 题，温度 0.7、top-p 0.95、上限 31,744，唯一整数判分（允许前导零）。
  - **时间外扩展集（93 题，`avg@16`）**：对 4B 主比较额外评测 **HMMT Nov 2025（30 题）+ HMMT Feb 2026（33 题）**，复用 AIME 2026 前 16 次采样组成 93 题等权集合（逐赛另报）。因 HMMT 约 40% 为非整数符号/分式表达式，**配置独立符号等价判分器且提示不限制“仅输出整数”**。（诚实声明：旧先导报告已测过 AIME 26 与 HMMT Feb 26，故称“时间外扩展”而非“全盲”。）
- **统计标准**：4B 主比较跑 **3 对独立训练种子**（同对共享题序与解码种子）。一律报告**逐种子差值、种子间 SD、去一种子敏感性及双侧整题分层配对 bootstrap 95% 置信区间**，绝不使用单侧 $p$ 值。
- **已冻结口径（已拍板）**：
  1. `thinking` 开关：`model_default`（Qwen3 默认 thinking / R1 原生 `<think>` 模板）；
  2. 答案格式：**`boxed`（`\boxed{}`）**——以最高可信度为准（与 Direct-OPD 开源 `datasets/eval` 全部 60 题提示、仓库 `ttrl_math` 判分器、Qwen3/R1 原生推理后训练习惯及 HMMT LaTeX 符号表达解析可靠性完全一致；附录 A 文本遗留的 `Answer:` 不再作为主口径）。

---

### 4.2 预算压缩的离线保真度验证（< 2 卡时，零额外训练）

为直接回答“**全量对齐固然更好，但我们的压缩设计在数学期望与误差界上离全量到底有多近**”，我们在 Wave 0 校准与 Step 0 / Step 100 固定检查点上执行 5 项离线精确对照，产出论文核心分析表：

| 诊断维度 | 离线精确对照方式（不占正式训练步数） | 报告的核心量化数字 |
|---|---|---|
| **1. 层压缩保真度**（$336\times$） | 在 Step 0 & Step 100 固定 1 个全局 batch（64 题）上做精确全层 $1,008$ 对前/反向 | ① 重复抽样 $R=100$ 次均值偏差（验证命题 1 $=0$）；② 3 段分层相对 i.i.d. 3 对的单微批方差降幅（%）；③ **单步合成梯度 $\bar{g}_{\text{step}}$ 与精确全层梯度 $g_{\text{step}}^{\text{full}}$ 的余弦相似度与相对 $L_2$ 误差** |
| **2. OT 超参保真度** | 离线对 $28\times 36$ 代价矩阵解精确线性规划 $P_0$ 及无偏置 $\beta=0$ 计划 | 实测代价差 $\langle P^*_\varepsilon, C\rangle - \langle P_0, C\rangle$（对比命题 3 上界 $\varepsilon\ln 28$）与 $\|P^*_{\beta=0.25}-P^*_{\beta=0}\|_1$ |
| **3. JSD 截断保真度** | 在 256 条校准轨迹上分块计算全词表精确 JSD 真值 | 实测平均尾质量 $\bar{\delta}_m$、命题 4 上界 $\bar{\delta}_m\ln 2$、实际平均误差、**Top-3.1% 重合率（Overlap@3.1%）**与 Spearman 秩相关 |
| **4. Token 选点覆盖与短序列全量对照**（$\sim 1000\times$） | ① 全长校准集统计偏移与能量覆盖；<br>② **在 $T\le 512$ 短序列子集上离线计算精确全量 $T\times T$、仅行筛选 $m\times T$、行列双筛选 $m\times m$ 三档梯度** | ① 仅选 **3.1%** 位置捕获的全序列 JSD 总偏移覆盖率 $\eta_m$ 与隐关系变化总能量 $\rho_{\text{rel}}$（对比随机/等距 3.1% 的富集倍数）；<br>② **$T\times T \to m\times T \to m\times m$ 两级压缩的真实梯度余弦相似度与一步更新 KL 差异** |
| **5. 权重 $\lambda_{1:1}$ 帕累托保真度** | 校准批及 Step 100 顺手计算 $g_D$ 与 $g_{\text{rel}}$ 内积 | 双梯度余弦 $c=\cos(g_D, g_{\text{rel}})$ 及命题 7 帕累托共降对齐度 $\sqrt{(1+c)/2}$ |
| **6. 动态 OT 演化审计**（全程 **< 0.7 卡时**） | 在 Step `0, 50, 100, 150, 200, 300` 对 `D0` 与 `L0` 双臂做流式全层 CKA + Sinkhorn（主曲线用固定 256 条校准轨迹；对应步另复用本步 256 条 on-policy 轨迹对照，零额外 rollout） | ① **静态 $P^*_0$ 漂移保真度**：TV 漂移 $\frac{1}{2}\|P^*_t(W_0)-P^*_0\|_1$ 与冻结计划额外代价 $\langle P^*_0 - P^*_t(W_0), C_t(W_0)\rangle \ge 0$；<br>② **跨层迁移机制主线**：对比 `D0` vs. `L0` 在浅/中/深三区相对 $W_+$ 与 $W_0$ 的 CKA 演化与最小 OT 代价 $\langle P^*_t(W_+), C_t(W_+)\rangle$（检验 `Direct-OPD` 是否仅动末层而 `Latent-OPD` 精准拉动中深层推理核心区）；若实测漂移显著，在 Stage 1b 触发 `Dynamic Re-OT`（每 50 步在线刷新 $P^*_t$）对比消融 |

---

### 4.3 优先级重排：四阶段执行（先验 4B 全量优势，后拓基线与跨教师）

针对 LoRA → Full-FT 存在非平凡外推风险，实验按**“先以最小代价打穿最大悬念，再巩固反证、补教师基线与跨模型扩展”**排定四阶段（Stage-gated），**正式撤回一期 S²D-OPD 300 步复现与新设计 4B LoRA 100 步**，将省下的算力精准投入 HMMT 时间外扩展集与核心错配反证的双种子复现：

| 阶段 | 核心验证目标 | 包含实验（弹性最小规格启动） | 估算卡时（按 4B 单臂 `t=80` 压力值） |
|---|---|---|---|
| **Stage 1a（最高优先）** | **最快验证新设计下 4B 全量优势是否依旧成立** | • **1 卡**：4B Wave 0 校准 + 4.2 节全量保真度诊断 + 4B `S0` 评测（153 题）<br>• **2 卡即启 / 4 卡双臂并跑**：`JustRL→4B` **Pair 0（`D0` vs `L0` Full-FT 300 步）**——Step 100 立刻出早检（含 160/200 `@8` 曲线），Step 300 测满 153 题（AIME `@32` + HMMT `@16`） | **~261 卡时（260.8）**<br>*(4 卡满载约 1 天看 Step-100 趋势，~2.7 天出 300 步全卷结论)* |
| **Stage 1b（优势稳固与反证）** | 1a 见正向信号后把统计与因果证据打死 | • `4B` **Pair 1 & Pair 2**（凑齐 3 对独立种子，含 153 题全评）<br>• `4B` **100 步核心反证消融**（8 臂 Full-FT，AIME 三年 `avg@16`）：<br>　– **2×2 模块拆解**（3 臂：固定三层×等距 / 固定三层×JSD / OT×等距，与主线 OT×JSD 配齐）；<br>　– **因果与伪收益反证**（5 臂：**同题错配双种子** + 等幅随机噪声 + 零目标 Z + 绝对关系 $R_{W_+}$） | **+~692 卡时（691.7）**<br>*(Stage 1 合计 952.5 卡时；预算充裕可再加 $\lambda/4, 4\lambda$ 与 KL/余弦距离)* |
| **Stage 2（次优先）** | 补弱教师基线 + 同教师跨规模 | • `R1-Distill-1.5B` / `JustRL-1.5B` 教师基线评测（27 卡时）<br>• `JustRL → Qwen3-1.7B`（1 卡/臂，~118 卡时）→ `JustRL → R1-Distill-7B`（4 卡/臂，~334 卡时） | **27 / +118 / +334 卡时** |
| **Stage 3（最后扩展）** | 换不同教师 + 顺序迁移 | • `QuestA-1.5B` 词表契约核验通过后补教师基线 + `QuestA → 1.7B / 7B`<br>• `Qwen3-1.7B` 顺序迁移（301–600 步，`JustRL→QuestA` vs. 等步续训 `JustRL→JustRL`） | **~131 / ~302 / ~109 卡时** |

**主表结构与核心判据：**
- **表 1（跨规模、跨教师）**：覆盖 `JustRL → 1.7B / 4B / 7B` 与 `QuestA → 1.7B / 7B` 五组，各列填 `S0 / Direct-OPD / 本方法` 及差值区间，另附 4B 93 题时间外扩展表。
- **反证底线**：若真实关系目标与**同题错配（双种子）、等幅噪声或零目标 Z** 无可辨别差异，不将涨分归因于推理关系变化；若绝对关系与增量关系持平，不宣称“相对变化”不可替代；若净胜高度集中于单边截断，如实报告长序列完成率机制。

---

### 4.4 弹性硬件拓扑与三档算力排期（现实压力账本）

**按最小规格灵活启动，绝不空等整机：**
- **1 卡即启**：Wave 0 校准与离线保真度诊断、全规模 vLLM 独立评测、`1.7B Full-FT`（每卡估计峰值上沿 ~66 GiB）；
- **2 卡即启**：直接拉起一条 **`4B Full-FT`（2 卡 FSDP2**，估计峰值上沿 ~70 GiB）；同对 `D/L` 各自在线采样、共享题序与种子，**2 卡先后跑与 4 卡双臂并跑严格数学等价**；
- **3 卡即启**：`2 + 1`（一条 4B 训练 + 1 卡评测/校准/1.7B）；
- **4 卡满载**：优先 **`2 + 2` 双臂齐跑 4B**；跑 `7B Full-FT` 需 4 卡且对冻结 $S_0$ 主体做 FSDP 分片（估计峰值上沿 ~70 GiB）。训练与 vLLM 采样采用独立进程分时切换以隔离分布式进程组。

**算力压力预算（参考 S²D-OPD 实测吞吐，4B 单臂按 `t=80` A800 卡时估算，区间 60–100，首对前 5 步实测后精确校准）：**

| 算力档位 | 覆盖实验包 | 按 `t=80` 估算（`t=60 / 100`） | 可交付论文形态 |
|---|---|---|---|
| **先导验证档（~260 卡时）** | **Stage 1a**（4B 校准 + 全量保真度表 + `S0` + Pair 0 Full-FT 300 步 153 题全评与曲线） | **~261**（221 / 301） | 2.7 天内给出“新设计 Full-FT 优势是否成立”的硬结论与全量保真度表 |
| **核心发表档（~1,100–1,300 卡时，推荐）** | **Stage 1a + 1b + 教师基线 + `JustRL→1.7B`** | **~1,097**（924 / 1,270） | 4B 3 种子 + 153 题 + 全套反证消融（含错配双种子）+ 1.7B 跨规模，稳健投顶会 |
| **完整满配档（~2,000 卡时）** | 以上 + `JustRL→7B` + `QuestA` 跨教师 + `1.7B` 顺序迁移 | **~1,973**（1,800 / 2,146） | 对标 Direct-OPD 表 1 + 图 1–4 完整满配矩阵 |

*工程前提*：双 4B 并发需约 **262 GiB** 原子可恢复增量工作盘（单 4B 约 **141 GiB**），全月另预留约 **1 TiB** 归档空间；纯 CPU 预备包（代码、去重清单、HMMT 符号判分、微型单测与弹性调度入口）在等卡期间提前零 GPU 完备，拿到卡后即可一条命令启动 Stage 1a。
