# 弱模型 RL 后学到的变化，能否教给另一台更强的模型？

**W2S × RL 前后增量 × 隐空间在线蒸馏 | 专项调研 | 2026-12-15（北京时间）**

## 给导师的结论

**不建议把“弱教师前后隐藏态相减，接一个投影头，再在强学生轨迹上做 MSE”直接立为论文。建议先立一个更窄、可能被否证的问题：用普通文本校准的跨模型映射，究竟能否传递 RL 引起的、有行为效果的变化？这种变化在给足输出端强基线后，还有没有额外价值？**

最影响原判断的不是另一篇 logit 蒸馏，而是 **Li 等的 RIDE [2609.36484]**。它已经把教师 RL 前后的逐词、逐层表征差，变成学生自己生成的轨迹上的回归目标，还给出了沿方向外推和二次约束的解释。它的关键限制是**每一对里，学生从教师的 pre-RL 检查点初始化**。摘要写的多个规模、架构和预训练谱系，是不同实验对的覆盖范围，不是把一个小模型的残差送进另一个大模型。这个区别决定了还有没有研究空间。

同时，**W2S-OPD 和 Direct-OPD 已经做完弱模型 RL 增量的输出端在线迁移；OPRD-Bridge 已经跨宽度、层数和分词器；LRT、MATCHA、TransLatent 已经把别的模型的控制方向移过来。** 把这些组件连起来可以是必要基线，不自动构成新方法。此次查到的原文中，未确认有一篇同时完成“异初始化、严格弱到强、同一弱模型 RL 配对、逐前缀隐增量在线内化，并证明显著超越预算匹配的输出增量”。这是**有限检索下尚未确认被覆盖的组合**，不是首创证明。

**建议决策：先做零更新的反事实方向测试，再决定是否申请训练。** 如果同等扰动强度下，正确映射与乱配、反号、纯 logit 增量没有可重复差别，就不扩大到 14B/32B。若隐增量只在分词器不同、输出估计失真的条件下有效，就把“何时值得用隐藏态”作为结论；若只在有正确答案做筛选时有效，就如实定位为可验证奖励下的监督选择，而非无标签弱到强。

> 可直接转述：小模型学会解题后，我们不想让大模型模仿它的全部习惯，只想迁移它训练后真正学会的部分。已有论文能搬输出变化，也能从同一个初始检查点出发搬内部变化。项目要验证的是：两个不同模型的内部坐标不一样，能否证明搬过去的变化仍让大模型在正确的步骤做得更好，而且没有破坏它本来会的东西？

## 1. 先把三个概念说清

设冻结弱模型为同一条训练链上的 $W_0,W_+$，分别为 **紧邻目标 RL 阶段前后** 的两个检查点。冻结强初始模型为 $S_0$，可训练强学生为 $S_\theta$，上一次采样策略为 $S_{old}$。$s$ 是强学生自己生成的文本前缀。以下数学为统一记号；论文特有做法另标。

|导师可能指的 Δ|它回答什么|怎样验证|常见偷换|
|---|---|---|---|
|A. 外部迁移 $\Delta_W=f(W_+,s)-f(W_0,s)$|弱模型在 RL 中改变了什么？|同一前缀、同一接口比较，检查正确变化与错误变化|把不同底座、SFT、聊天模板或思考开关的差都叫 RL 收益|
|B. 内部保护 $\Delta_S=f(S_\theta,s)-f(S_0,s)$|强模型为了学它，允许偏离原能力多远？|固定参考的 KL、表征偏移、独立能力留存；另报相邻更新 KL|只限制每一步，却声称最终不会偏离；或用 LoRA 低秩代替能力约束|
|C. 学习位置与时间|在谁走出来的状态上，给什么监督？|每轮重新从当前强学生采样，冻结教师重读这些前缀|教师离线演示不是 OPD；使用隐状态选位置不等于蒸馏隐状态|

“弱”至少有两层含义。**参数少**是成本关系；**在本任务上确实不如学生**才是能力关系。若 4B 经过专门 RL 后数学好于 8B 起点，叫小到大专家迁移；另列 $W_+<S_0$ 的预先定义任务组，方能主张严格 W2S。组别用独立开发集定，切勿按同一批测试题谁做错来筛出“弱”。

## 2. 最接近的五组对手

|优先级|已完成的部分（原文）|对本项目的直接限制（研判）|
|---|---|---|
|1. RIDE，Li 等 [2609.36484]|学生轨迹上，RL 前后逐层残差外推，学生以教师的 pre-RL 检查点初始化|“第一次蒸馏 RL 隐增量”“方向而非终点”“用二次惩罚限制外推”均不能写；剩下异构可迁移性|
|2. W2S-OPD，Yu 等 [2607.26246]；Direct-OPD，Feng 等 [2607.05394]|弱教师的前后差作用在强学生当前状态；前者造代理教师，后者用隐式稠密奖励和强初始策略 KL|“不模仿弱模型，只学变化”“用强底座保护能力”早有正面实现；必须比二者|
|3. OPRD-Bridge，Yang 等 [2606.06021]；LastOPD，Yang 等 [2609.28845]|分别解决异构绝对态配准与持续隐监督可能崩溃的问题|跨维线性头、只用末层、退火到 token 监督都不是独立创新|
|4. OPMD [2610.14022]、SimOPD [2610.23306] 和跨模型映射 [2506.00653, 2610.09058, 2612.09098]|学生后半网络能否利用教师中间态、免投影关系蒸馏、多对多层映射、共享几何与跨模型 steering 都已有先例|“学生兼容”“换到关系空间”“跨模型方向可以搬”也不够。需具体证明 **RL 的条件残差** 比绝对态、关系或 logit 更有用|
|5. S²D-OPD [2609.29142]、Waypoint-OPD [2610.21601]、Reverse-OPRD [2609.08798]|分别按教师前后 JSD 筛位置、按中间检查点方向一致性加权、用教师变化放大有验证器支持的更新|高熵筛点、早晚一致才学、与奖励同向才学，都必须面对已有强对照|

### 2.1 输出端已经做到哪里

**W2S-OPD** 原文 §3.1 式 (2) 的代理教师与训练方向为

$$q_\beta(\cdot|s)=\operatorname{softmax}\{z_{S_0}(s)+\beta[z_{W_+}(s)-z_{W_0}(s)]\},\qquad
\min_\theta\;\mathbb E_{y\sim S_\theta}\sum_t D_{KL}(S_\theta(\cdot|s_t)\Vert q_\beta(\cdot|s_t)).$$

**基点是强初始模型，非每步变化的 detached 当前学生。** 正负小模型还可用大小底座、正确/错误提示，不止 post/pre-RL。式子要求动作事件可比，不能把不同分词器的词表索引硬减。共词表且温度一致时，把 logits 差换成对数概率差只差一个与动作无关的常数。

**Direct-OPD** 原文 §2.3–2.4 式 (8)–(9) 先给序列目标：最大化弱模型 post/pre 序列 log-ratio 的期望，减去到 $S_0$ 的 KL。实现采用局部即时奖励、学生 top-k 集上解析求期望的更新及自适应 KL 控制，不是只给采中的单个词打分。它还讨论了长度和漂移后奖励失真的问题。

**一个容易重复发明的等式（本文推导）：** 对固定前缀、同一完整动作集，设 $r=\log W_+-\log W_0$，有

$$D_{KL}(p\Vert q_\beta)=D_{KL}(p\Vert S_0)-\beta\mathbb E_p r+\log Z(s).$$

所以换用“稠密奖励 + 强模型 KL”在该局部问题上未必是不同贡献。但随策略改变的访问分布、逐前缀归一化与整序列归一化、截断、控制器和梯度估计不同，**不能把两篇实际训练程序宣称完全等价**。

**选择性输出监督也已经很强。** S²D-OPD 分析低概率区的大 log-ratio，按 JSD 保留每条回答前 10% 的状态；Waypoint-OPD 用同一次 RL 的中间检查点比较早晚变化，论文直接评了 Qwen3-4B 到 8B/14B/30B-A3B 数学和代码。Reverse-OPRD 依赖 verifier 更新，属于另一信息条件。2026 年 11 月的 IT-RFT [2611.35245] 已做冻结模型推理筛选和验证后再训练，因此“先零训练看信号”是合理诊断，不应自称方法首创。

### 2.2 隐空间已经做到哪里

**RIDE** 正文 §3、§4.1–4.4：$T=\mathrm{RL}(B),\ S_{\theta_0}=B$，在学生生成上下文上，目标是

$$\tau_{\ell,t}=h^B_{\ell,t}+\lambda(h^T_{\ell,t}-h^B_{\ell,t}).$$

$\lambda=1$ 回到匹配教师；$\lambda>1$ 沿方向超过教师。条件于采样轨迹，最小化到目标的平方距离可重写为方向奖励与以教师为中心的二次惩罚。这里**没有从弱坐标系翻译进强坐标系的步骤**。把 $B$ 替换成另一台大模型再加投影，就是审稿人会自己写出来的“投影版 RIDE”基线，应主动实现，而非当最大创新。

**OPRD-Representation**（浙江大学与蚂蚁集团等，v4 §3.3、§4.2.4）在相同学生轨迹上监督隐藏态。Vanilla 面向同架构；Bridge 先按相对深度配层，用教师中心化激活做 PCA，再拟合学生到教师主成分空间的线性映射，桥冻结后才更新学生。它不是随学生一起自由学习的投影器，也不是直接拟合跨模型 RL 残差。论文有 Qwen3-4B → Qwen3-1.7B-Base 和 Phi-4-mini-reasoning → Qwen3-1.7B-Base；后者论文所报 Avg@16 从 2.8% 到 5.0%，不能把 Best@16 当单次成功率，或说跨词表已普遍解决。

**LastOPD** 在 Qwen3-4B/8B → 1.7B-Base 上报告过隐损失改善而 MATH-500 从 25 到 46 又降到 11 的现象，用末层和前 10 步向 token OPD 过渡。它不是所有多层方法必崩的定理，更不是我们 ALFWorld 动态自教师崩盘的因果证明。Latent-MOPD [2610.02381] 还报告领域是否在一次更新内混合会改变稳定性。这里真正要监测的是留出行为，而不只是 cosine 或 loss。

**容易错认的同名工作。** LOPD [2608.13040] 学的是给自教师看的连续经验 token，学生仍接受逐词监督；PR-OPD [2609.36642] 在 GRPO 热身后写 hindsight skill，带技能的同策略以停梯度方式监督各层表征，同时保留奖励，不是两台模型的 RL 增量；OPLD [2607.28154] 是多模态特权 CoT 到潜在推理。**另一篇 OPRD** [2609.08798] 的 R 是 Reverse，并非 Representation。ConG [2510.07884] 更早，靠对齐前后小模型作对比解码生成数据，不等于 Reverse-OPRD。

### 2.3 名称与发表状态核查

本次在 arXiv 题名字段分别检索原样短语 “Laddered OPD”“Layered OPD”“Latent OPD”“LadderOPD”“Logit Grafting”，未定位这些精确短题名的记录；这不排除长题名、其他拼法或未索引版本。**隐空间在线蒸馏是已经存在的方法类别，不能从缩写没命中推出空白。** 用户已说明指 latent，不能擅自改成 Ladder。

- **LadderOPD: Logit-Free On-Policy Distillation from the Teacher’s Top-k Order**，OpenReview 论坛 **dI6BJscviP**，2026 年 9 月公开记录，页面显示 ICLR 2027 Conference Submission，匿名。靠教师 top-k 排名和候选集合，不读数值概率，也不需要教师隐藏态。不能写成已接收或猜作者。
- **Logit Grafting: The Post-Training Delta is Sparse, Portable, and Powerful**，OpenReview **yWJLnCEKBI** 为 CompLearn 2026 Poster，作者 Apurv Verma、Binh-Nguyen Nguyen、Hai Phan、Lingxiao Wang；同题的 **tzXBBz5tmq** 显示 ICLR 2027 匿名投稿，分别记录，不由同名推断匿名作者。署名版报告解码时变化集中于高熵位置，借词表桥将 Qwen 1.5B 的增量用于 LLaMA-3-8B。不要把文中 15% 擅改为 15 个百分点，也不要把发生 argmax 变化的位置占比理解为其余 logits 全为零。
- 未确定一个公认且同名的 **Delta-Constrained RL** 原论文，以下按约束类别讨论，不为这个词编编号。Xue 等的表征论文核到 ICML 2025 正式论文集 PMLR 267:70120–70159，其他未特别说明的论文按 arXiv 首发年标注，不推定录用。

## 3. 把“对齐”拆开：图像相似、方向可搬、行为可用不是一回事

### 3.1 从 W2S 经典到跨模型 activation transport

1. **输出和参数。** EFT [2310.12962]、Proxy-Tuning [2401.08565] 在推理时组合不同规模的训练前后预测；Weak-to-Strong Search [2405.19262] 则让冻结大模型出候选，小模型前后 log 概率差指导搜索。Delta Learning [2507.06187] 证明和验证的是两份弱数据的相对质量能支持偏好学习，不要求同一条 RL 链。Yuan 等 [2505.20072] 研究弱推理者激发强模型；W2SPO [2607.16205] 是把短辅助片段插入强模型轨迹并靠结果奖励更新这些片段，标题明确是 off-policy。Shadow-FT [2505.12716] 把配对 Base 上学到的权重改动嫁接到 Instruct，依赖参数坐标兼容；Trans-LoRA [2405.17258] 用合成数据重训迁移，不是把不同维度 LoRA 矩阵直接相加。
2. **内部保护。** TRPO [1502.05477] 和 TROLL [2510.03817] 提供局部信任域参照；RLAD [2602.22495] 的 TRRD 用教师与旧策略混合参考做优势相关的比率更新，不等于把训练终点锁在 $S_0$ 附近。CTR-LoRA [2510.15962] 采用曲率度量约束；Anchor [2605.25629] 在弱到强奖励建模中已直接约束强模型表征漂移并测偏好分布外留存。因此通用的“加锚”不是空白，且奖励模型证据不能直接外推到长程生成。
3. **能否搬方向。** RepE [2310.01405]、CAA [2312.06681] 用表征读写和对照例的激活差做行为控制。Bello 等 [2506.00653] 已学小到大隐藏态仿射映射并测 steering 的保真；仿射映射 $Ah+b$ 作用在差值上只剩 $A\Delta h$，不能重复加偏置。Agarwal [2608.05164] 用各模型 SAE、概念与 Procrustes 等研究跨架构 steering，存在条件差异，不能把论文观察的规模现象当普遍阈值。MATCHA [2610.09058] 学显式多对多层矩阵和跨层共享特征映射，验证探针和方向迁移。TransLatent [2612.09098] 用归一化 token/段落状态拟合共享正交坐标，覆盖 20 模型、10 家族，测读出、steering 和共享 SAE。**这些工作支持建桥可行，不保证每个前缀的 post/pre-RL 微小变化也可搬。**
4. **能否学到强模型自己的能力。** Xue 等 [2502.00620] 用两模型主成分诱导的核来预测 W2S 缺口；Awano 等 [2605.12908] 在两层奖励模型等特定假设下研究预训练潜在特征激发。它们不是异构生成模型逐层残差迁移算法。Yu 等 [2609.35210] 用稀疏 crosscoder 检查蒸馏前后特征重加权；这类工具适合解释，不必先训大型 SAE 才能试方向。
5. **异词表。** CAST [2610.13257] 已研究文本片段内的分词信用分配及未配位锚定，ESCD [2609.34738] 研究同一字节事件可由多个后续 token 完成。一个分词器把字符串切成两段，另一个切成三段，即使比较隐藏态也不能把第 2 个位置硬对齐。应按原始文本共同结束边界，对各自**实际可见**的同一前缀重算；整句分词再截断与前缀单独分词有时不同。记录 UTF-8 字节范围、可逆解码、特殊 token、模板差异、覆盖率、丢失位置和重算开销。绝不能让教师在学生中间位置偷看到后续字符。

### 3.2 五个否决性问题

**① 对齐绝对态会不会把大模型拉弱？** 不是必然，但它把任务有用变化和弱模型固有风格、错误、容量差一起当目标。设映射为 $P$，有

$$P h_{W_+}-h_{S_0}=\underbrace{(P h_{W_0}-h_{S_0})}_{\text{初始架构与拟合差}}+P\Delta h_W.$$

前项可能远大于后项。让学生去拟合前项，会改变它本来可用的特征。改用残差能消除这个加性误差，却**不能**保证 $P$ 对变化方向正确，也不能保证 RL 中学到的长度、格式和偏差是有益的。用同模板、同 thinking 模式；若 template 改变，按 Nakamura [2605.24583] 的思路做模型版本 × 模板的四格检查，单独估计模板效应。

**② 基态预测得准为什么还不够？** 令校准数据为列矩阵 $X_W$。任意满足 $N X_W=0$ 的矩阵都使 $P$ 与 $P+N$ 在校准集同样好，而在某个新残差 $d$ 上可能有 $Nd\ne0$。极端例：校准样本只有横轴，RL 沿纵轴移动，纵轴映射成正、负、零都不改变校准误差。即使 $X_W$ 满秩，低方差、病态性、非线性和分布外状态仍会让问题在数值或语义上失配。**这里欠缺的不是唯一的最小二乘解，而是真实强模型反事实变化的识别。** 没有 $S_{RL}$ 时，不得说已重建“强模型若训练就会出现的残差”。有独立强 RL 参照也只做隔离诊断，若用它选层或拟合即改变监督条件。

**③ 有哪些退化解？** 若联合最小化 $\|\Delta h_S-P\Delta h_W\|^2$，初始化 $\Delta h_S=0$ 时 $P=0$ 也是零损失；双边可训练投影可共同缩零。若双边固定投影降到 $r$ 维，正交补空间仍可任意漂移。对 $2048\to4096/5120$，矩形映射最多带来 2048 个独立方向，不能复原全部强空间。可在校准集先中心化、截断低信噪维度、加岭、冻结映射；等秩白化后才比较正交 Procrustes，避免把极小特征值放大。记录奇异值、有效秩、映射后范数和零残差对照。CKA [1905.00414] 适合筛层，**不是**定向传输算子；线性 CKA 对正交旋转和整体缩放不敏感，连整体反号都可能看不出来。线性探针可读也不等于干预有效。

**④ 隐空间一定比 logit 信息多？** 不成立。若 $z=Uh$ 且 $U$ 满列秩，完整 logits 足以恢复该层 $h$；softmax 忽略常数方向，只有映射进入常数子空间才会产生相应的不可辨识。固定读出、以最终归一化后状态为 $h$ 时，小扰动下

$$D_{KL}(p_h\Vert p_{h+\delta})\simeq\tfrac12\delta^\top U^\top[\operatorname{diag}(p)-pp^\top]U\delta.$$

若从归一化前或中间层干预，则用含后续层与归一化的 Jacobian 替换 $U$。因此“精确丢失”“某方向被压低”“只读 top-k 或采样噪声”是三件事。隐藏态回归可能只是换了度量。必须比温度校准、密集或足够大 top-k、同等 KL 的输出对照；若优势只对低 k 成立，应写压缩/估计效率而非新知识。若两检查点的 LM head 也更新，$\Delta z=U_0\Delta h+\Delta U\,h_+$（无偏置简化），仅搬 $\Delta h$ 还可能遗漏重要贡献。

**⑤ 证实隐增量有效，最小证据是什么？** 同一强学生前缀、相同评测器和解码预算下，看真实方向相对反号、错题置换、等范数随机方向、单独输出增量的**最终任务收益**。仅仅提高与弱教师一致性、重建 $R^2$、预测下一个弱 token 或让 $\|\Delta h\|$ 变大，都不能证明迁移成功。需要继续验证学生在去掉教师与桥后也能独立执行，以及强项的损失是否可接受。弱教师对某个动作变得更自信，不等于该动作更正确。

## 4. 建议立项顺序与强对照（以下均为提案，不是运行结果）

### Top 1｜以可观测行为检验“变化的翻译”，而非拟合“状态的翻译”

**核心命题：** 能对齐两台模型平时处理文本时的表示，不代表能对齐它们改变决策时的表示。用成对、可控的文本变动构造跨模型的共同变化样本，能否在未见的 RL 变化上，比静态桥可靠？对比普通状态桥、差分桥和输出桥。如果前两者没有区别，就没有必要包装新投影器。

**实现草案。** 从无答案校准集构造语义保持型改写（格式、措辞）和明确改变决策条件的配对（交换约束、改变局部事实或可见操作结果），不注入标准解或强模型 RL 标签。对两台冻结底座分别计算同一对输入的状态差 $D_W,D_S$。在一个或少数经留出选定的中后层，用固定白化/岭回归拟合 $P D_W\approx D_S$；对比只拟合基态的桥、相同样本规模的随机配对差分、仅除模板效应的桥。**随机无结构差分在充分样本下可能退化为中心化状态回归**，因此需按操作种类留出并测语义条件变化，而非把相减本身当创新。若语义改写依赖额外标注或生成器，成本和样例须共享给对照。

对当前强学生每条前缀求同一弱模型的 $d_W=h_{W_+}-h_{W_0}$，对强基座做一次性、限幅的 $\pm Pd_W$ 激活干预，用相同续答预算测结果。零更新阶段先只测试冻结 $S_0$；有益后才在新学生轨迹上内化。例如对经验证的低秩输出子空间 $Q$ 使用

$$L_{\rm trial}=\mathbb E_s\|Q^\top(\Delta h_S-\eta P d_W)\|^2+\lambda\mathbb E_{s\sim\mathcal R}D_{KL}(S_0\Vert S_\theta),$$

其中 $Q$ 列正交，映射、尺度和参考全部预先固定，$\mathcal R$ 是独立能力保留样本。先独立比较隐增量与输出增量，再比“输出 + 隐”是否有增益，用同 KL、同资源的“输出 + 通用锚”排除额外正则效应。**这条式子本身不新**；有价值的结果是预先定义且可复现的行为迁移判据，以及它能否预测何时一般配准会把 RL 方向传错。校准时不使用测试奖励；若用验证器逐题挑有利干预，必须移到有验证器组。

**必须打的对手：** 冻结强底座、弱前后各自、直接弱 post-OPD、W2S-OPD、Direct-OPD、S²D-OPD；有中点再加 Waypoint。隐端至少做投影版 RIDE、OPRD-Bridge 绝对态、LastOPD 风格的短暂末层监督，以及 LRT/Procrustes 或 MATCHA 类校准；若主张后续网络兼容，必须比 OPMD。原 RIDE 的同起点场景只作实现阳性对照，异构扩展要写明是我们的适配，不能冒充原论文结果。

**否证：** 若同强度下真实残差不胜乱配/反号，说明定位或传输失败；若定点干预好但去桥后无收益，是内化失败；若仅胜绝对态而不胜优化过的输出差，不能立“隐空间更强”。若冻结干预无效，只否定本方案的短程干预假说，不宣判一切表征学习无效。

### Top 2｜跨分词器的事件级残差：只在输出映射确实困难时主张优势

将同一段可逆文本的共同边界当作决策事件，在两台模型各自的 token 序列上计算局部变化。一个可比较的免跨维投影候选：以同一组冻结文本锚点，形成每个模型内部的响应相似度向量，匹配 post/pre **相似度的变化**，而不是绝对相似度。参考库固定在各自基座，按事件、任务族和长度配平，避免把输出长度当解题能力。若用两套不同参考库，观察到的变化可能来自锚点漂移。

**最近对手：** SimOPD 已有响应关系监督，OPRD-Bridge 已跨 tokenizer，CAST/ESCD 已有事件和信用分配，Logit Grafting 已有词表桥。必须加 **片段 log-ratio**：对同一可见文本片段在弱前后模型各自计算条件对数概率差，在强模型相应片段上分配信用；规范化方式与有效字节覆盖要匹配。不是简单把一个教师 token 均分给所有学生 token。规范分词路径概率不一定等于该字符串所有生成路径的总概率，需说明近似或用事件求和。再比纯关系、关系差、校准输出差、词表交集和跨词表强方法。**仅同族 Qwen 大小模型不能验证异词表卖点。**

优先沿用 Top 1 的弱配对，把强模型换成另一家族的 7–8B；同时保留同词表控制。跨模型家族改变的不止分词器，不能把家族差异都归因于分词。若优势只来自人工删掉了未对齐的困难位置，或片段 log-ratio 已持平，撤销该主张。此路线工程量较大，排第二。

### Top 3｜只在有可靠验证器时考虑：保护强模型独有能力的定向约束

以冻结 $S_0$ 在独立保留集上的局部输出敏感方向估计保护子空间，对候选 $P d_W$ 的高风险分量施加软约束。可用低秩 Jacobian 或梯度协方差近似；不要将“弱模型方差小的方向”直接等同于“强模型的宝贵能力”。对比同总 KL、同目标收益下的独立能力损失和强答对→错、强答错→对的配对转移。若启用 verifier，所有 RL 对照必须同等可见奖励、同等预算。

**必须打：** 原生强模型 RL/GRPO、Reverse-OPRD、RLAD、固定强基座 KL、TROLL 类局部限制、Anchor 类表征约束、同秩随机保护、输出 Δ 加相同约束；若按步骤挑选，还要比 CD-OPD [2612.08461] 的修复信用思路。仅优于无约束版本、而被普通 KL 达到同等留存时，作为工程稳定项，不作为论文主贡献。**不建议三条路线首轮一起训练。**

## 5. 一张 80G 卡上最小、值得做的验证

**先让导师确认三句话：**（1）要搬的是弱模型 RL 所得，还是仅限制强模型自己的漂移，抑或两者都做？（2）手上是否有真正连续的 $W_0,W_{mid},W_+$，能否追溯底座、模板、奖励和训练数据？（3）训练时允许验证器奖励吗？如果没有纯 RL 配对，就先明确叫“后训练变化”，不把任意 Base/Instruct 差冒充 RL。没有中点时公开标记无法等信息复现 Waypoint，不要伪造中点。

|阶段|建议最小配置（不是已执行实验）|要交付的证据与决策|
|---|---|---|
|0. 无训练检查|优先同词表 1.7B 或 4B 连续 RL 配对 → 8B；先核 tokenizer、词表顺序、特殊符、head、模板和实际能力排序。用 256–512 条独立校准文本，另取 128–256 道可程序判分、非饱和的留出题；数学短推理为主，结构化逻辑或代码作第二类。|同文本逐前缀检查、基础模型能力表、桥接拟合误差、范数和稳定性。先确认输出 Δ 在此配对上提供有用信号；若连输出阳性对照也失败，不能据此否定隐空间。|
|1. 冻结干预|每题从固定强模型的轨迹中预选 1–2 个可复查的决策边界，选择规则不看答案；比较不干预、输出增量、基态桥残差、差分桥残差、反号与跨题置换。首轮可在小开发集筛层和强度，留出题不再调。|在同前缀、同采样预算、相同随机数计划下比较后续判分；同时记录即时 KL、长度、熵、格式和原正确题损失。报等范数与匹配开发集 KL 的曲线。一次干预和全程解码不能混比。|
|2. 有条件的小训练|同一强模型 LoRA 初值、采样与 token 预算，先筛最强输出方案、投影版 RIDE、候选差分桥；再补齐本路线决定性基线，至少 3 个独立训练种子。可从每轮 8–16 条短回答、64–128 次更新的可行性筛查起步，实际按显存及吞吐校准。|至少测起点、中期、末期和去桥后的独立推理；按任务族留出，另测保留能力；不因隐损失下降就宣布成功。短跑只用于筛选，不能替代足量终评。|
|3. 外推|先换未见题族，再换第二个弱模型检查点对或强底座，最后才换分词器。|主效应若只存在一个配对或一种模板，限缩为该条件下的发现；两者都换时不要声称拆出了 tokenizer 的独立因果效应。|

**资源与公平。** 8B 冻结基础权重按 BF16 约 16 GB，两个 4B 快照合计约 16 GB，仅为十进制参数量粗估；可复用禁用 LoRA 的强基座算参考。真正瓶颈还包括 KV、反向激活、词表张量、优化器、框架开销和中间检查点。按阶段串行前向、只采决策边界和少量层、分块计算输出损失，避免所有模型所有层全缓存；32B 的一份 BF16 权重本身约 64 GB，不是首测配置。这里没有实测吞吐，不承诺若干小时内跑完。若无现成弱 RL 配对，获取成本另计。

**统计和预算。** 预先锁一个主比较：去掉教师后候选对最强同信息输出 Δ 的独立测试 pass@1 差；预先定最小有用幅度和保留能力容忍度，例如主任务 +2 pp、独立保留集不降超过 1 pp，均为待协商的科研目标，不是自动停机阈值。用开发集配对不一致率做功效规划：假设不一致率 20%，独立题对差的标准误近似 $\sqrt{0.2/n}$，200 题的 95% 半宽约 6.2 pp，检出 2 pp 的双侧 5%、80% 功效粗需约 3,920 道独立题，聚类会进一步影响。**小样本适合发现方向完全失灵，不足以证明 1–2 pp 的优势或无效。** 以原题/模板簇为重抽样单位，逐训练种子报效果和配对 McNemar，综合报告题簇区间及种子离散度；不能把同题续答、前缀和种子当全独立样本。多路线和多层探索与最终确认分开。

同时列训练与校准的全部教师前向、学生生成 token、原始字节数、验证器调用和 GPU 时间。并列“等学生数据”“等总成本”结果；中点教师、反馈和人工改写不是免费信息。有反馈组与无反馈组分表，不允许给候选看验证器结果、却令对照盲跑。训练用各自当前策略的新轨迹，**不能强迫训练后分化的模型共享整条轨迹再称 on-policy**；可共享题序、预算、评测题及单独的固定前缀诊断。

## 6. 最终取舍

- **可以立的科学问题：** 在没有强模型 RL 标签的条件下，如何判断弱模型的变化中哪些可以被不同强模型利用？更强的要求是，该判断能在未见任务和模型对上预测实际的训练后收益。
- **不宜立的卖点：** 首次在线学隐藏态、首次利用 RL 前后方向、首次跨宽度、首次支持异词表、首次加 KL 防崩盘、第一次把两条已有方法写进一个损失。
- **最便宜的反证：** 同一前缀下，真实方向与跨题打乱在同强度下没有区别；或简单输出 Δ 在同等留存和成本下已占优。此时不建议重投入。反之若出现“基态拟合更好、行为传递反而更差”的稳定反例，且有方法能预判和纠正它，才有机制型论文的起点。
- **与原项目的关系：** 既有 ALFWorld 长训失效提醒我们把后期部署能力与代理损失分开；V_cap 的失败提醒我们先击败同信息强对照。这两点是实验原则，不是本路线有效的先验证据。选题不要求立刻回到树分叉，也不应该用既有实验替代新因果验证。

---

## 附录 A｜逐条原始来源核验表

以下条目直接读取 arXiv 摘要页的编号、标题、全体作者、首发年份及摘要字段并核对对应关系。中文是摘要要点的转述，非逐字翻译；作者按原页面次序呈现，姓名采用原元数据“姓, 名”，首发年不等于会议年。早于 2024 的论文仅为追溯源头。正文包含进一步阅读的公式和本报告独立推导，不能把建议方案倒引给原作者。检索截至 2026-12-15，限公开可检索版本，非穷尽性系统综述。

### A.1 输出端、弱到强与策略增量

- **[2312.09390](https://arxiv.org/abs/2312.09390) · 2023 · Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision**  
  Burns, Collin；Izmailov, Pavel；Kirchner, Jan Hendrik；Baker, Bowen；Gao, Leo；Aschenbrenner, Leopold；Chen, Yining；Ecoffet, Adrien；Joglekar, Manas；Leike, Jan；Sutskever, Ilya；Wu, Jeff。  
  以弱标签训练强模型并衡量超越弱监督与仍未恢复的能力。

- **[2310.12962](https://arxiv.org/abs/2310.12962) · 2023 · An Emulator for Fine-Tuning Large Language Models using Small Language Models**  
  Mitchell, Eric；Rafailov, Rafael；Sharma, Archit；Finn, Chelsea；Manning, Christopher D.。  
  EFT 将大规模预训练与小规模微调的行为在推理分布中组合。

- **[2401.08565](https://arxiv.org/abs/2401.08565) · 2024 · Tuning Language Models by Proxy**  
  Liu, Alisa；Han, Xiaochuang；Wang, Yizhong；Tsvetkov, Yulia；Choi, Yejin；Smith, Noah A.。  
  小模型调优前后的预测变化，在解码时调整大模型。

- **[2405.19262](https://arxiv.org/abs/2405.19262) · 2024 · Weak-to-Strong Search: Align Large Language Models via Searching over Small Language Models**  
  Zhou, Zhanhui；Liu, Zhixuan；Liu, Jie；Dong, Zhichen；Yang, Chao；Qiao, Yu。  
  从冻结的大模型采样，用微调前后的小模型对数概率差引导搜索。

- **[2505.20072](https://arxiv.org/abs/2505.20072) · 2025 · Incentivizing Strong Reasoning from Weak Supervision**  
  Yuan, Yige；Xiao, Teng；Tao, Shuchang；Wang, Xue；Gao, Jinyang；Ding, Bolin；Xu, Bingbing。  
  弱推理模型的监督也可激发强模型推理，不要求复现强 RL。

- **[2507.06187](https://arxiv.org/abs/2507.06187) · 2025 · The Delta Learning Hypothesis: Preference Tuning on Weak Data can Yield Strong Gains**  
  Geng, Scott；Ivison, Hamish；Li, Chun-Liang；Sap, Maarten；Li, Jerry；Krishna, Ranjay；Koh, Pang Wei。  
  弱偏好对中相对质量差可有效，并有逻辑回归设定下的分析。

- **[2510.07884](https://arxiv.org/abs/2510.07884) · 2025 · Contrastive Weak-to-strong Generalization**  
  Jiang, Houcheng；Fang, Junfeng；Wu, Jiaxin；Zhang, Tianyu；Gao, Chen；Wang, Xiang；He, Xiangnan；Deng, Yang。  
  ConG 用弱模型对齐前后对比解码改善训练样本。

- **[2607.05394](https://arxiv.org/abs/2607.05394) · 2026 · Weak-to-Strong Generalization via Direct On-Policy Distillation**  
  Feng, Shiyuan；Gao, Huan-ang；Chi, Haohan；Wu, Hanlin；Zhang, Zhilong；Jiang, Zheng；He, Bingxiang；Ma, Wei-Ying；Zhang, Ya-Qin；Zhou, Hao。  
  Direct-OPD：弱 RL 前后的 log-ratio 作为强学生轨迹上的稠密隐式奖励。

- **[2607.16205](https://arxiv.org/abs/2607.16205) · 2026 · It Takes 8 Tokens: Weak-to-Strong Off-Policy RL via Auxiliary Branches**  
  Wang, Dayu；Yang, Jiaye；Li, Weikang；Liang, Jiahui；Qian, Liwei；Pei, Xin；Huang, Jizhou。  
  W2SPO：小模型提供短辅助分支，结果奖励更新被插入的片段。

- **[2607.26246](https://arxiv.org/abs/2607.26246) · 2026 · Weak-to-Strong On-Policy Distillation**  
  Yu, Fangxu；Xu, Weijia；Xu, Michael；Zhou, Tianyi；Lin, Zinan。  
  小模型对比方向加入强模型基座 logits，再在学生轨迹做反向 KL。

- **[2609.08798](https://arxiv.org/abs/2609.08798) · 2026 · Eliciting Weak-to-Strong Generalization with On-Policy Reverse Distillation**  
  Park, Youngrok；Bae, Sangmin；Jung, Hojung；Ko, Jongwoo；Choi, Yunseon；Kim, Young Jin；Cameron, Pashmina；Courville, Aaron；Yun, Se-Young。  
  Reverse-OPRD：以教师相对参考的变化，放大有验证器支持的梯度分量。

- **[2609.29142](https://arxiv.org/abs/2609.29142) · 2026 · Not Every Token Is Worth Distilling: Selective Supervision for Direct-OPD**  
  Zhao, Yibo；Yang, Zixuan；Lan, Yunshi；Li, Xiang。  
  S²D-OPD：按 RL 前后教师分布的 JSD 选择状态，降低低质量比率监督。

- **[2610.21601](https://arxiv.org/abs/2610.21601) · 2026 · Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation**  
  Hou, Bingxi；Jiang, Guochao；Quan, Guofeng；Li, Weiqing；Feng, Wenfeng；Liu, Guohua；Zhang, Yuewei。  
  Waypoint-OPD：加入中间检查点，按分段方向一致性门控端点差。

- **[2611.35245](https://arxiv.org/abs/2611.35245) · 2026 · Inference-Time Weak-to-Strong Transfer for Efficient Distillation**  
  Yang, Yuxiao；Li, Shangzhe；Yu, Tianrun；Zhao, Kaixiang；Killian, Taylor W.；Zhang, Weitong。  
  先用冻结推理弱到强策略筛监督，再用验证后样本做 IT-RFT。

### A.2 隐藏态在线蒸馏、相邻方法及不同词表

- **[2606.06021](https://arxiv.org/abs/2606.06021) · 2026 · OPRD: On-Policy Representation Distillation**  
  Yang, Shenzhi；Zhu, Guangcheng；Song, Bowen；Wang, Haobo；Xia, Mingxuan；Zheng, Xing；Ma, Yingfan；Chen, Zhongqi；Wang, Weiqiang；Zhao, Junbo；Chen, Gang。  
  OPRD：学生轨迹上的分层表征监督，以及异构冻结低秩桥。

- **[2607.28154](https://arxiv.org/abs/2607.28154) · 2026 · OPLD: On-Policy Latent Distillation for Multimodal Reasoning**  
  Zhu, Shoutai；Xu, Tianyang；Sun, Bin；Xu, Mingyuan；Liu, Yu；Guo, Qinzhen。  
  OPLD：多模态特权思维链所诱导的推理迁入潜在推理表示。

- **[2608.13040](https://arxiv.org/abs/2608.13040) · 2026 · Latent On-Policy Self-Distillation**  
  Zhang, Guibin；Lyu, Jiayang；Sun, Ran；Yu, Xinlei；Zhao, Haoyu；Ren, Qibing；Yan, Shuicheng。  
  LOPD：从经验生成连续潜在上下文，供自教师逐词指导学生。

- **[2609.28845](https://arxiv.org/abs/2609.28845) · 2026 · LastOPD: Taming Collapse in Latent On-Policy Distillation**  
  Yang, Jie；Fang, Zhengyu；Xu, Zelin；Sun, Jiarui；Fan, Xiran；Wang, Junpeng；Wang, Liang；Liu, Qinghua；Cai, Yiwei；Zheng, Yan。  
  LastOPD：记录隐对齐与行为背离，采用末层短时监督，再转逐词蒸馏。

- **[2609.34738](https://arxiv.org/abs/2609.34738) · 2026 · Beyond Token Alignment: Event Completion for Cross-Tokenizer On-Policy Distillation**  
  Liu, Jiacheng；Song, Jingwei；Zhang, Qituan；Chen, Siheng；Zhang, Linfeng。  
  ESCD：部分生成后的字节补全事件，以兼容候选集的概率质量监督。

- **[2609.35210](https://arxiv.org/abs/2609.35210) · 2026 · Understanding On-Policy Distillation: A Mechanistic Interpretability Perspective via Sparse Crosscoders**  
  Yu, Zichao；Ye, Qianshuo；Wang, Xu；Zou, Difan。  
  稀疏 crosscoder 和 swap readout 研究蒸馏前后共享特征的使用。

- **[2609.36484](https://arxiv.org/abs/2609.36484) · 2026 · The Teacher Is a Direction, Not a Destination: Extrapolating RL-Induced Representation Residuals in On-Policy Distillation**  
  Li, Hao；Chen, MeiJia；Ren, Weijie；Li, Donghan；Tian, Zijun；Huang, Jingchun；Wang, Naibo。  
  RIDE：同初始点，逐层逐词对 RL 引起的内部变化做外推。

- **[2609.36642](https://arxiv.org/abs/2609.36642) · 2026 · PR-OPD: Privileged Representation On-policy Self-Distillation for Agentic Reinforcement Learning**  
  Li, Muyang；Yang, Jie；Fang, Zhengyu；Zhu, Junchao；Xiao, Zhengkun；Deng, Ruining；Jiang, Zhe；Chen, Shigang。  
  PR-OPD：用后见技能作为同策略特权信息，结合表征对齐与奖励。

- **[2610.02381](https://arxiv.org/abs/2610.02381) · 2026 · Latent-MOPD: Latent Multi-Teacher On-Policy Distillation**  
  Fang, Zhengyu；Hong, Seoyeon；Yang, Jie；Li, Muyang；Shindo, Koyoshi；Lwowski, Brandon Joseph；Li, Jing。  
  Latent-MOPD：按领域路由、多位教师、后层表示到词概率的渐变监督。

- **[2610.13257](https://arxiv.org/abs/2610.13257) · 2026 · CAST: Credit Alignment for Cross-Tokenizer On-Policy Distillation**  
  Yang, Jingru；Wu, Jinhang；Shi, Minjing；He, Shengfeng；Li, Xuyan；Tan, Man；Li, Biye。  
  CAST：对已配准片段分配信用，未配准位置选择性锚定。

- **[2610.14022](https://arxiv.org/abs/2610.14022) · 2026 · OPMD: On-Policy Mechanism Distillation Beyond Output Supervision**  
  Shi, Yingdong；Li, Zhihong；Li, Changming；Yu, Jingyi；Li, Quan；Ren, Kan。  
  OPMD：先构造学生后续计算可用的中间态，再在线内化。

- **[2610.23306](https://arxiv.org/abs/2610.23306) · 2026 · SimOPD: Relational Knowledge Transfer for On-Policy Distillation**  
  Tang, Kai；Zheng, Xing；Wang, Haobo；Zhu, Guangcheng；Yang, Shenzhi；Zang, Zhengqing；Ma, Yingfan；Song, Bowen；Wang, Weiqiang。  
  SimOPD：响应记忆库的相似性分布替代异构绝对态拟合。

- **[2612.08461](https://arxiv.org/abs/2612.08461) · 2026 · Causally De-duplicated On-Policy Distillation**  
  Chen, Meijia；Zhao, Chen；Zhang, Meimei；Deng, Xiaoyu；Zhang, Haoliang；Liu, Yixue；Long, Nyutian；Lin, Yang；Zhang, Xander。  
  CD-OPD：修复分支估计因果效果，线性预测高价值步骤，原轨迹上蒸馏。

### A.3 表征理论、跨模型对齐与干预

- **[1905.00414](https://arxiv.org/abs/1905.00414) · 2019 · Similarity of Neural Network Representations Revisited**  
  Kornblith, Simon；Norouzi, Mohammad；Lee, Honglak；Hinton, Geoffrey。  
  CKA 及高维表征相似性度量的限制。

- **[2310.01405](https://arxiv.org/abs/2310.01405) · 2023 · Representation Engineering: A Top-Down Approach to AI Transparency**  
  Zou, Andy；Phan, Long；Chen, Sarah；Campbell, James；Guo, Phillip；Ren, Richard；Pan, Alexander；Yin, Xuwang；Mazeika, Mantas；Dombrowski, Ann-Kathrin；Goel, Shashwat；Li, Nathaniel；Byun, Michael J.；Wang, Zifan；Mallen, Alex；Basart, Steven；Koyejo, Sanmi；Song, Dawn；Fredrikson, Matt；Kolter, J. Zico；Hendrycks, Dan。  
  RepE：围绕群体表征监测与干预模型行为。

- **[2312.06681](https://arxiv.org/abs/2312.06681) · 2023 · Steering Llama 2 via Contrastive Activation Addition**  
  Panickssery, Nina；Gabrieli, Nick；Schulz, Julian；Tong, Meg；Hubinger, Evan；Turner, Alexander Matt。  
  CAA：正负样本平均激活差用于推理时 steering。

- **[2502.00620](https://arxiv.org/abs/2502.00620) · 2025 · Representations Shape Weak-to-Strong Generalization: Theoretical Insights and Empirical Predictions**  
  Xue, Yihao；Li, Jiping；Mirzasoleiman, Baharan。  
  弱强表征的主成分核预测 W2S 缺口；另核实为 ICML 2025。

- **[2506.00653](https://arxiv.org/abs/2506.00653) · 2025 · Linear Representation Transferability Hypothesis: Leveraging Small Models to Steer Large Models**  
  Bello, Femi；Das, Anubrata；Zeng, Fanzhi；Yin, Fangcong；Leqi, Liu。  
  LRT：从小模型到大模型的仿射映射可迁移部分控制向量。

- **[2605.12908](https://arxiv.org/abs/2605.12908) · 2026 · The Mechanism of Weak-to-Strong Generalization: Feature Elicitation from Latent Knowledge**  
  Awano, Ryoya；Suzuki, Taiji。  
  受限两层奖励模型中分析预训练特征激发与一般能力保留。

- **[2605.24583](https://arxiv.org/abs/2605.24583) · 2026 · Measuring Alignment-Induced Activation Shifts Correctly: A Template-Controlled Difference-in-Differences Protocol**  
  Nakamura, Yuki。  
  同一版本和模板的交叉对照，区分模板变化与训练变化。

- **[2608.05164](https://arxiv.org/abs/2608.05164) · 2026 · Cross-Architecture Steering Transfer in Language Models: A Systematic Empirical Study**  
  Agarwal, Ayushi。  
  用各模型 SAE、概念对齐与实际 steering 检验方向跨模型可用性。

- **[2610.09058](https://arxiv.org/abs/2610.09058) · 2026 · Learning Cross-Model Activation Alignments with Explicit Many-to-Many Layer Maps**  
  Sudakov, Alina；Bar-Shalom, Guy；Frasca, Fabrizio；Maron, Haggai。  
  MATCHA：显式多对多层关系、共享特征变换、探针和干预迁移。

- **[2612.09098](https://arxiv.org/abs/2612.09098) · 2026 · TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models**  
  Greenhalgh, Alexander D.；Phute, Mansi；Cho, Aeree；Hull, Matthew；Helbling, Alec；Peng, ShengYun；Chau, Duen Horng。  
  TransLatent：正交映射建共享坐标系，跨家族验证读出、特征、干预。

### A.4 参数迁移和强模型自身的约束

- **[1502.05477](https://arxiv.org/abs/1502.05477) · 2015 · Trust Region Policy Optimization**  
  Schulman, John；Levine, Sergey；Moritz, Philipp；Jordan, Michael I.；Abbeel, Pieter。  
  迭代策略改进与信任域优化的经典来源。

- **[2405.17258](https://arxiv.org/abs/2405.17258) · 2024 · Trans-LoRA: towards data-free Transferable Parameter Efficient Finetuning**  
  Wang, Runqian；Ghosh, Soumya；Cox, David；Antognini, Diego；Oliva, Aude；Feris, Rogerio；Karlinsky, Leonid。  
  Trans-LoRA：生成合成任务数据，在新模型上迁移适配。

- **[2505.12716](https://arxiv.org/abs/2505.12716) · 2025 · Shadow-FT: Tuning Instruct Model via Training on Paired Base Model**  
  Wu, Taiqiang；Yang, Runming；Li, Jiayi；Hu, Pengfei；Wu, Yik-Chung；Wong, Ngai；Yang, Yujiu。  
  Shadow-FT：配套 Base 的权重更新移植到对应 Instruct。

- **[2510.03817](https://arxiv.org/abs/2510.03817) · 2025 · TROLL: Trust Regions improve Reinforcement Learning for Large Language Models**  
  Becker, Philipp；Freymuth, Niklas；Thilges, Serge；Otto, Fabian；Neumann, Gerhard。  
  TROLL：以稀疏重要 logits 子集上的投影实现 token 层 KL 信任域。

- **[2510.15962](https://arxiv.org/abs/2510.15962) · 2025 · CTR-LoRA: Curvature-Aware and Trust-Region Guided Low-Rank Adaptation for Large Language Models**  
  Wang, Zhuxuanzi；Mo, Mingqiao；Xiao, Xi；Liu, Chen；Ma, Chenrui；Zhang, Yunbei；Wang, Xiao；Krishnaswamy, Smita；Wang, Tianyang。  
  CTR-LoRA：曲率相关的低秩更新信任域与秩调度。

- **[2602.22495](https://arxiv.org/abs/2602.22495) · 2026 · Reinforcement-aware Knowledge Distillation for LLM Reasoning**  
  Zhang, Zhaoyang；Jiang, Shuli；Shen, Yantao；Zhang, Yuting；Ram, Dhananjay；Yang, Shuo；Tu, Zhuowen；Xia, Wei；Soatto, Stefano。  
  RLAD：在 RL 中以教师和旧策略的混合参考做优势感知的选择性蒸馏。

- **[2605.25629](https://arxiv.org/abs/2605.25629) · 2026 · When In-Distribution Gains Fail: Evaluating Weak-to-Strong Reward Models under Preference Shift**  
  Le, Khoi；Cao, Tri；Nguyen, Phong；Nguyen, Cong-Duy；Luu, Anh Tuan；Chunyan, Miao；Ng, See-Kiong；Nguyen, Thong。  
  Anchor：在偏好迁移中评估并约束强模型预训练表示的漂移。

## 附录 B｜便于回读的原文段落和非 arXiv 页面

- [RIDE v2](https://arxiv.org/html/2609.36484v2) §3 Same-initialization setting、§4.1–4.4。
- [W2S-OPD v2](https://arxiv.org/html/2607.26246v2) §3.1–3.2；[Direct-OPD v2](https://arxiv.org/html/2607.05394v2) §2.3–2.4。
- [OPRD v4](https://arxiv.org/html/2606.06021v4) §3.3.2–3.3.3 及 §4.2.4。
- [ICML 2025 / PMLR 正式记录](https://proceedings.mlr.press/v267/xue25d.html)：Yihao Xue、Jiping Li、Baharan Mirzasoleiman。
- OpenReview 原始论坛：[LadderOPD 匿名投稿](https://openreview.net/forum?id=dI6BJscviP)、[Logit Grafting 署名海报](https://openreview.net/forum?id=yWJLnCEKBI)、[同题匿名投稿](https://openreview.net/forum?id=tzXBBz5tmq)。论坛信息按 OpenReview 官方公开记录核对，未配猜测的 arXiv 号。

**检索范围**：对交办编号直接核页；另按 weak-to-strong / policy shift / RL-induced representation residuals / on-policy distillation / cross-model steering / activation alignment / cross-tokenizer / representation anchoring 及近名词检索题名、摘要和 OpenReview 公开记录。阴性检索只代表未在该范围内确认。未尝试复现实验、访问训练服务器或更改仓库。
