# 更难数学题池与两轮协同演化 B：交付规格

日期：2026-11-25（北京时间）。状态：ANALYZED / 设计交付；未部署、未启动新 GPU 实验。机器可读配套文件：docs/HARD_MATH_COEVOLUTION_B_SPEC_20261125.json，含必须由探针填入的pending字段。512题完整统计来自Coordinator本轮提供，未在本轮重新下载全量输出；代码问题已本地复现。下述数值门槛是预先选定的工程标准，不是理论保证或现成行业标准。

## 决策摘要

保留 Qwen2.5-14B-Instruct。第一版使用 MATH 中可严格核验的标量数值答案子集，先跑 32 题排故与固定 128 题开发探针；通过后锁定题池、长度、预算与 scorer 尺寸。建议默认 scorer 为 Qwen2.5-3B-Instruct，7B 作开发侧能力参照，1.5B 作成本候选，不把尺寸比较混入首个主实验。

“两轮”锁定为 H 共同热身 + R2；R2 中点刷新一次，随后继续训练。若只在第二轮结束时刷新，Frozen/Refreshed 在观测期没有差异，不能检验刷新价值。主要对比是相同中点 actor 下 Refreshed 对 Frozen；与 Entropy/Random 的比较是另外的次要问题。

## 0. 对 512 题结果的解释修正

现有数据说明：该 GSM8K 子集上混合标签少、能比较多个节点的题少、尚未获得稳定的 scorer 收益证据。不能据此断言“静态 7B 无法学习”，也不能仅凭三个 epoch 的小验证集曲线认定确定过拟合。

test 的 p_test(1-p_test)=0.072934 是用 test 自身频率拟合出的事后最优常数，不是部署基线。使用 train prior 36/574=0.062718，在给定 test 基率 8/101 下的 Brier 为 0.073206；提供的 scorer Brier 0.0742 仍略差，但需要按题配对区间才能判断差异。Brier 衡量校准与整体概率误差，Top-1 衡量排序，二者不必同步改善。Random 的 3.0/53 是随机选点命中的期望，不是一条实际采样结果；不能把它当独立整数观测做普通二项检验。

## 1. 数据和 verifier：先保证奖励可信

### 1.1 已复现的阻断问题

现 w2s/core.py 的 extract_answer 用不支持嵌套括号的 boxed 正则，并直接去除逗号。本地调用得到：

~~~text
earlier \boxed{1}; final \boxed{\frac{1}{2}}  -> 1
#### 1,2                                      -> 12
\boxed{\frac{1}{2}}                           -> None
exact_reward('#### 1', 第一行)                  -> 1.0
~~~

因此，不仅可能将正确分数误判为错，还可能回退到错误的中间答案。现 w2s/data.py 也硬编码 GSM8K 字段与数值提示词。不能只替换 parquet 后启动 MATH。

若所有真实分支都正确，但每条被独立误判的概率是 e，则观测到伪混合的概率为 1-(1-e)^4-e^4；e=1% 时约 3.94%。独立性仅是示例假设；系统性错误还会直接改变 p 的估计。奖励正确性应先于追求更高 mixed 率。

### 1.2 首版固定题池契约

- 来源选一个固定 revision 的 MATH 标准分发；候选为 EleutherAI/hendrycks_math，不能把多份镜像直接拼接。题目字段为 problem/solution/level/type；实施者保存源文件 hash、revision 和许可证信息 [R1]。
- 从原 train split 构造 actor 训练、开发探针及 scorer 审计题；原 test split 仅用于锁定后的最终评测。用来源 ID + 原始题干 SHA256 去重与分割，不以 shuffled/i 作为跨版本身份。
- 首版优先 Level 3–5、按 level/topic 分层。Level 只是分层变量，不是 14B 的实测难度。
- gold 最终答案限定为一个整数、有限小数或明确的整数分数，包括 a/b、\frac{a}{b}、\dfrac{a}{b}，分母非零；规范成精确 Fraction。只接受经正确千位分组检查的逗号。不能全局删除逗号。
- gold 需用平衡括号找最后的最终 boxed 区域；不允许最后一个无法解析时回退到更早答案。若原题没有唯一可识别最终答案，排除并记录原因。
- 不纳入自由符号、根式/π、集合/区间、矩阵、多解、含单位/百分号的最终答案、仅近似相等的答案；不依赖图像/Asymptote。这个定义是“MATH scalar-rational literal answer subset”，不是完整 MATH。
- 不按本次 actor 对某道题是否答对选择训练题。只允许根据开发集对预先列出的 level/topic 组合进行整体选择；确认题序列另行保留。
- 提示统一要求推理后只输出一个最终 boxed 数值，分数写为整数比。actor/scorer 输入均不得包含 solution/gold 或未来分支结果。

这样首版只需修复最终区域提取和受限数值解析，不必为整个符号数学空间写一套新的 CAS。对格式外但数学等价的预测，记录 format_invalid，不能在报告中混称已证明数学错误；如果开发探针格式失败率超过门槛，先修提示/解析覆盖，再锁定主实验。

### 1.3 Math-Verify 的边界与扩展路线

Math-Verify 可处理 LaTeX、表达式及更多数学对象，但官方实现包含归一化、近似数值比较、异常与超时路径 [R2,R3]。strict=True 不能自动替代当前精确 Fraction 契约。

首版将它用作离线交叉审计，不把任意 SymPy 表达式立即接进二元奖励。若受限子集覆盖不足，再单独升级为 math_verify adapter：固定 math-verify、latex2sympy2_extended、ANTLR、SymPy 版本；先截取唯一最终答案区域再 parse；参数、精度及处理单位/百分比的策略写入 manifest；所有格式类别重新跑回归。禁止把整条推理中“任意一个中间式与 gold 相等”作为答对。

reward 返回结构化状态：correct / incorrect / format_invalid / verifier_error / timeout。前两者给 1/0；format_invalid 按预定义协议给 0 并单列。verifier_error/timeout 不静默给 0：暂停该批训练、保存原始文本与账本，修复后只重算奖励，不自动重新生成分支。由于截断而没有最终答案仍按事先约定给 0，但保留 truncated 标志，不事后删除。

最低回归覆盖：最后标记优先、嵌套分数、负分数/负分母、等价有限小数、正确/错误千位分组、多个 boxed、最后标记畸形、空输出、近似不相等、字符串列表不转整数、根式/集合拒绝、错误中间式碰巧命中 gold、异常/超时。回归集与全部入池 gold 必须 100% 按契约通过。另审计开发输出中的全部解析异常及至少 300 条分层随机最终答案，核对伪阳性/伪阴性；这是审计覆盖目标，不是对未知总体的零错误保证。

## 2. 难度与开发探针

主链正确率 35%–75% 为期望区间，属于诊断，不是充分或必要条件。反例：一半题永远答对、一半永远答错，平均 50%，每个节点仍可能没有 mixed。放行要直接看随机节点 mixed、候选覆盖和截断。

流程锁定：32 题排故 → 128 题固定独立开发探针。仅当置信区间跨过预定门槛时，沿预先固定的同一分层题序列扩至 256，不继续抽到通过。预先限定最多两个 level/topic 混合配方；最终确认样本不能与用于挑配方的样本重合。32 题用于排错，不与 128 题合并做确认统计。

探针 actor 冻结、不更新；每题一主链，算完整候选池，再均匀无放回抽 min(2,|C|) 节点，各做四条新鲜续采。无节点题保留在覆盖分母。mixed 率同时报节点加权与按题等权；主放行量使用有节点题内平均、再按题等权的随机选点 mixed 率，不把至多两点的抽样池说成全部节点的均匀总体。区间按题聚类 bootstrap（10000 次，固定 seed），覆盖率用题级 Wilson 区间。

| 项目 | 开发放行条件 |
|---|---|
| 纳入 gold、回归奖励 | 全部可按同一契约复算；0 个未解决 verifier_error/timeout |
| ≥2 候选的题 | 点估计 ≥70%，95% Wilson 下界 ≥60% |
| 无候选题 | ≤10% |
| 随机节点 mixed | 点估计 ≥15%，按题 bootstrap 95% 下界 ≥10% |
| mixed 跨题覆盖 | 至少 20 个不同题出现 mixed |
| 主链和分支截断 | 分别点估计 ≤2%，按题处理相关性的单侧 95% 上界 ≤5% |
| 最终答案格式失败 | ≤2%，并复查是否为解析遗漏 |
| 反向路径 | 独立、随后丢弃的工程副本上，不同题至少2个fresh mixed组产生有限、非零更新；不改变探针actor |

数值均为预算可行性门槛，不证明最终准确率会提高。若 2048 上限下截断不合格，只在开发阶段使用同一预留题序列重测 4096；调整后的结果独立标识。正式所有组共用一个锁定长度，不能 Ours 单独更长。

## 3. 统一候选切点

共用唯一函数与 hash，标注、H、Entropy、Random、Frozen、Refreshed 都调用它：

~~~yaml
candidate_version: step_gap32_v1
first_node_token: 64
minimum_gap_tokens: 32
main_tail_reserve_tokens: 64
max_candidates: 16
past_entropy_window: 32
response_cap: 2048  # 仅允许在开发门槛失败后全局锁为 4096
~~~

- L 为主链原始 token 数去掉终止 token；合法 n 满足 64≤n≤L−64。main_tail_reserve 相对于已生成主链长度；新分支生成上限为 response_cap−n。不能混为同一种“剩余长度”。
- 优先取原始 token 边界上的换行/空行结束位置；解码前缀必须确实停在边界。不能切半个 token，不能重编码后悄悄改掉前缀 token ID。
- 按位置顺序、间距 32 去重；不足覆盖时，用从 64 开始步长 32 的固定网格补点，仅补与已保留点距离≥32 的位置。网格补点只作为公共 fallback，日志区分 boundary/grid。
- 超过 16 时按排序位置的均匀分位索引保留，确定性取整和去重。候选生成阶段不参考任何 arm 的分数。
- H 取 N=min(4,|C|)，R2 取一个节点，各节点永远四条 sibling。无节点则统一采四条独立链；已花主链照样记账。不得复制同一个节点凑四点。
- 原主链只用于提议节点，不计入新鲜四兄弟；组 ID 至少包含 question_id、actor_version、main_id、prefix_length。每组内部算优势，聚合各组损失后一次更新。
- 输入特征限题干、完整前缀、过去窗口熵/最大概率、绝对 n 和 response_cap−n。不把参考答案、未来续采、主链结尾正确性输入 scorer。真实主链长度可用于所有组共同候选构造；relative-to-final-length 只做离线深度统计，不作 scorer 特征。
- H 的共同轨迹完全一致；actor 分化后，只能保证同一候选规则，不能保证生成的候选文本一致。离线审计可以固定候选池做配对；在线实验不强行共用其他 actor 生成的主链来冒充 on-policy。

## 4. H 的 Portfolio 与 R2 的探索/审计

H 顺序固定：先从 C 均匀抽一个随机点；再从剩余点取最高过去窗口平均熵；再取最高 ΔH（最近32 token平均熵−前32 token平均熵）；最后取与已选点最小距离最大的点。平分取较早位置。C 不足时按顺序停止。

这个顺序保证短候选池仍有随机覆盖。四点齐全时即 1 random + 1 entropy + 1 entropy-rise + 1 depth-complement。随机选择只有第一步，可枚举至多 16 条随机路径准确计算每个点的边际纳入概率；不能把 1/4 直接当节点 inclusion probability。

R2 的 Entropy/Frozen/Refreshed 共用 ε=0.20 的探索混合：

~~~text
P(n | C, rule) = 0.8 * 1[n = rule(C)] + 0.2 / |C|.
~~~

Random 全程均匀。Entropy 因此命名为 H→Entropy+ε，不称全程纯熵。随机探索产生的正常训练分支可以同时用于 actor/scorer，其生成只计一次。

探索不等于独立审计。另保留题目不交叉的随机审计流：同一 actor checkpoint、同一候选池上比较各 scorer；审计题不进 actor 梯度或 scorer 拟合，费用单列。不能将额外审计采样免费计作主算法收益。

固定actor与解码条件下，p(s)为从前缀做对的概率，g4(s)=1-p(s)^4-(1-p(s))^4。监督标签为四条新鲜兄弟中既有0又有1，采用BCE；它表示非零奖励相对优势的机会，不保证有效梯度或泛化。

主scorer分数固定为预测g4，成本头用于独立报告；不在首个主对比中再加入g/c。这样先回答“是否识别结果分歧”。已有g/(L_main+c)选择作为明确命名的次要效率消融，不能和主对比混用。即使按生成预算比较，更多mixed也只是机制指标，最终以准确率为准。

## 5. 两轮预算和可识别日程

只在新题池探针完成后确定绝对预算，正式运行开始前写入不可变 manifest。比例锁定为 B0:B1=1:1。

建议预算规则：以 H Portfolio 的预估每组含主链分摊成本 c_H、mixed 率置信下界 g_L（来自开发，单位清楚）规划约 100 个 train 正节点：

~~~text
B0 = 262144 * ceil(max(524288, 100*c_H/(0.75*g_L)) / 262144)
B1 = B0
Btotal_per_arm = 2*B0
upper_limit_B0 = 2097152
~~~

开发探针仅抽两个节点时，不能直接把其较高主链分摊成本当成H四节点成本；c_H应使用实际候选数分布和一次小规模H风格计时估计，并报告不确定性。H题目按75%/25%划分scorer拟合/验证，公式中的0.75明确扣除验证标签；独立审计题仍与H题不交叉。100正例是模型拟合规模目标，不是功效证明，随机节点的g_L也不保证Portfolio或更新后actor有相同混合率。若规则要求B0超过上限，先报告现资源/题池不能满足目标，重新决定预算或题池，不暗中降低标准。正式H结束后也不因mixed变少而延长某一组预算。

| 阶段 | 累计训练生成预算 | 动作 |
|---|---:|---|
| H | B0 | 所有算法共有 Portfolio 与 actor 更新；最近标签拟合初始 S0 |
| R2a | 1.5B0 | Entropy/Random 各自继续；Frozen/Refreshed 都用 S0，允许物理共享这段 actor 运行 |
| 中点 | 1.5B0 | scorer 路线保存完整 actor/optimizer/scheduler/RNG/数据游标，复制为两个分支；用 R2a 新鲜标签训练 S1 |
| R2b | 2B0 | Frozen 用 S0，Refreshed 用 S1，各自再训练 0.5B0 |

主要估计量：给定共同 H 和共同 scorer-R2a 中点，Refreshed−Frozen 的终点准确率差。次要估计量：整段 R2 中 scorer 相对 Entropy/Random 的收益。此实验只检验一次刷新，不单独证明非线性协同演化。

每条算法曲线完整计B0及共享R2a；不能将共享费用各记一半。物理总成本另报，四条路线共享时训练生成约为4.5B0，而不是四条完整算法费用之和8B0。scorer初始化、刷新、审计、评测及checkpoint I/O分项报告。以上四路线回答条件性的选点/刷新问题；要完成最初“优于纯GRPO”的研究声明，还必须另跑从同一0-token权重出发、总预算2B0的纯GRPO，不应把H→GRPO冒称从零GRPO。

S0训练数据按题固定划分，旧策略标签记录精确actor_version与年龄；来自多个actor的标签是策略混合分布，不能不经新鲜审计就称为对最终actor校准。H/R2a结束时用独立审计题检查实际漂移。S1默认使用R2a新鲜数据并混入20%按题/深度分层的历史训练样本（仅是固定起点）。验证题跨时间仍不进入拟合。3B LoRA rank8、mixed BCE+独立cost头、最多3 epochs、每epoch验证并保存最佳；不增加ranking主损失。S1从S0接续，候选checkpoint含未更新的S0，由验证集预定Brier规则选取；若保留S0，也如实报告一次无效刷新及已消耗成本，不删除该seed。

同一个共享 H 的延续不是多个独立 seed。正式至少3个配对 H seed 用于暴露训练变异；3 seed 也不足以声称很精确。测试题按题配对、训练 seed 单独呈现，不能把 n题×seed 当独立题量。

## 6. 放行门槛：正确性、可行性、效果分开

### 硬性正确性

除 verifier、组内优势及账本外，采样分布固定为 temperature=1、无 top-k/top-p 截断；存实际行为 log-prob。不要为让 ratio=1 把旧概率覆盖成新值。actor 更新前固定至少32题/10000个 loss token、覆盖短长前缀的同权重审计：

- 所有概率有限，因果 shift/mask/位置、原 token 对齐正确。
- 相同执行路径重放差异在声明的确定性容差内；真实 cached sampling 对训练重算目标：abs(logp_delta) p99≤0.02、max≤0.10、初始 ratio 超 clip 区间和 active-clipping 均为0。
- 0.02 只对应约2.02%的逐 token ratio 偏差；不证明梯度方向一致。至少若干 fresh mixed 组还应做高精度/一致执行路径的更新敏感性对照，解释残差来源。
- 上述为本实验暂定工程目标，若实现无法达到，提交原因、分位数和梯度影响复核；不得偷偷放宽后当成通过。现已知 p99≈0.16、max≈0.48 尚未达到。
- 80GB 共驻长样本压力检查：进程最坏峰值下仍至少保留12 GiB可用显存，无 CPU/offload 意外替代；真实 actor 更新和 scorer 最大前缀打分均完成。不要只凭参数大小放行。

### scorer 离线增量不是正确性门槛

不要求 Refreshed 在开发审计上显著胜出后才允许纳入正式比较，否则会筛掉负结果。固定报告：相对 train-prior 常数的 Brier skill、相对深度/成本/熵的 Top-1 mixed 差、相同深度内差异，以及每千生成 token mixed。Frozen/Refreshed 必须用同一中点 actor 的独立节点结果配对评估。

用于是否继续扩大预算的预声明目标可以是：S0 对最强廉价基线 Top-1 mixed 点估计 +3百分点（同时报区间）；刷新 S1 对 S0 +2百分点为研发目标，均不是统计显著性承诺或硬性通过证据。若置信区间很宽，只能说不确定。S1 选择保留 S0 的规则属于算法一部分，所有失败/无增量 seed 仍保留。

256题、节点差异率 q=.2 时，80%功效正态近似 MDE≈2.802*sqrt(.2/256)=7.8百分点，远大于 +2pp。因此不能以小审计集未显著否定微小收益，也不能凭 +2pp 点估计宣称提升。主实验最终使用全部锁定的 eligible MATH test 题；若目标为检出3pp、q=.1，粗略需要872题，实际按配对不一致数和训练变异复核。

检查点固定在 0、B0、1.5B0、2B0：中间曲线只使用固定 development 评测；正式 test 只在预定基线/终点调用，不依据 test 选择参数、长度、题池或最佳 epoch。评测协议固定单次 greedy、共同长度上限和 verifier，评测 token 单列。测试子集数量不足以支持预期差异时明确报告功效限制。

### 严格训练生成预算的尾部

只有完整四兄弟组参与优势。可采用保守剩余预算检查：无法容纳下一完整组的上限时，将剩余额度按统一训练 prompt 调度作明确标记的 tail-fill（不用于更新）。每个 arm 的计数恰好等于锁定预算，同时单列用于完整训练组的 token 与 tail-fill；不得悄悄混用不完整组。阶段尾部浪费若超过5%，先重做分配器/缩小统一 microchunk，并重新验证，不能靠大量填充伪装等有效预算。

## 7. 3B / 1.5B / 7B 的显存和成本

官方参数总量约1.54B、3.09B、7.61B；actor的Hugging Face safetensors元数据为14,770,033,664个参数 [R4–R7]。以每参数2字节计算，以下是按参数量估算的BF16权重占用，不含CUDA、LoRA/优化器、KV cache、激活与logits，并非运行峰值：

| scorer | 自身权重 GiB | 加14B actor权重 GiB | 建议 |
|---|---:|---:|---|
| 1.5B | 2.87 | 30.38 | 成本候选；需检验是否能区分前缀语义 |
| 3B | 5.76 | 33.27 | 首版默认；再按实测速率决定是否降档 |
| 7B | 14.17 | 41.69 | 开发能力参照；不能仅凭共驻就认定不可行 |

14B 配置为48层、8个KV头、head_dim128 [R8]。四条4096-token BF16 KV cache 约3.0 GiB（尚未计 prompt）；这同样不是总显存。现有短样本 actor 28.42 GiB、7B scorer训练16.50 GiB也不能直接外推到4096长前缀。

“14B+7B一定装不下80GB”没有参数层面的依据；是否可用取决于代码和峰值。建议生成/打分/反向分阶段执行：同一GPU常驻可行时，scorer eval+no_grad+use_cache=False，只取最后hidden而不投影全词表；actor四兄弟并行，不把四个父节点一次堆成16条长序列；scorer microbatch 从1测到4。刷新时先保存完整actor状态并释放其缓存/必要时卸载，训练S1后原样恢复，不同时训练两套反向图。

使用与 actor 兼容的 tokenizer，若直接复用 token ID 必须验证整个词表和special-token映射；否则显式按原前缀文本重编码并单列 scorer token 成本。不能假设换个Qwen尺寸就无条件兼容。

尺寸选择在开发侧固定：同一新题池标签、同样划分、rank与训练规则，比较按题排序/校准和实际总时间。若1.5B相对3B的Top-1 mixed差区间下界不低于−2pp且端到端更快，才把它作为后续低成本配置；小样本无法证明这项非劣时保留3B，不宣称等效。7B旧GSM8K适配器不直接作新MATH scorer。现提供的7B拟合只花202.5秒，相对3小时标注不足2%；迄今的主要耗时是采样。缩小模型未必大幅缩短全程，真正需要测的是在线候选打分时间占比及峰值显存，不能按参数倍数直接许诺加速。

## 8. 直接交给实施者的改动与验收顺序

1. w2s/core.py：新增独立任务verifier，修最终区域提取、数值语法、结构化失败；GSM8K旧契约保留独立测试，不混改其历史结果。
2. w2s/data.py：数据adapter、稳定ID/hash、固定split与MATH提示；题池过滤报告。
3. 统一candidate模块：boundary+gap+grid；actor原始前缀不改；候选不足与无节点fallback一致。
4. w2s/rollout.py：显式 parent group 列表，每父节点4条新鲜分支。当前 group_size=4/top_k=1 不能直接改 top_k=4 代替。
5. w2s/train.py：当前 update 对整个 samples 一次算优势，需改为每parent内计算再按题/节点固定权重聚合；存完整checkpoint和阶段预算。actor学习率/clip等沿用经审计配置并写入manifest，不借迁移同时调参。
6. w2s/node_scorer.py：主选点仅g4，cost独立；轮间checkpoint/验证；输出S0/S1版本与选择理由。
7. 新stage调度：H、R2a、共享checkpoint分叉、刷新、R2b；预算及各类耗时独立。运行时路径全部在新机 /root/data2/w2s_mvp，旧机用 /root/blockdata，不触碰其他任务。
8. CPU先验收 verifier对抗样例、各parent独立优势、前缀mask、预算尾部、共享恢复和no-future-leak；再跑已授权的真实小探针与共驻检查。失败任务不自动重试。

正式启动前，实施者生成 lock.json：数据/模型/代码hash、尺寸、response_cap、B0/B1、候选规则、verifier版本、seed、score目标、学习率和评测ID全部有值。缺实测预算/共驻验收时标记 pending，不伪装成已经锁定完成。每次实际启动另给北京时间耗时范围及预计完成时间，依据新题池探针吞吐，不能复用旧GSM8K速度承诺。

## 9. 证据、来源与学习记录

本轮未重新运行512题或部署新模块。代码阅读定位 core.extract_answer、data.make_prompt、rollout.Collector.collect、train.update、node_scorer.predict/evaluate；本地仅复现解析器反例与Brier/显存算术。数学推导依赖明确假设；工程阈值需要开发实测，不标为研究结论。

原始来源（读取日期2026-11-25；部署须锁revision而非main）：

    R1 https://huggingface.co/datasets/EleutherAI/hendrycks_math
    R2 https://github.com/huggingface/Math-Verify
    R3 https://raw.githubusercontent.com/huggingface/Math-Verify/main/src/math_verify/grader.py
    R4 https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/README.md
    R5 https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/README.md
    R6 https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/README.md
    R7 https://huggingface.co/api/models/Qwen/Qwen2.5-14B-Instruct
    R8 https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/blob/main/config.json

来源快照及SHA256在runs/analysis_20261125/hard_math_primary_sources/manifest.json；旧14B README下载失败后改用官方模型API核对参数量。计算与解析器反例在runs/analysis_20261125/hard_math_spec_checks.json。128→256的查看规则只用于开发可行性筛查，不把反复查看后的普通95%区间解释成严格的确认性置信保证。

统计审查11/11覆盖：难度/深度分层反转、节点推断到总体的生态问题、选题/选点偏差、条件筛选的碰撞风险、正类基率、历史混合重测的均值回归、无节点/截断幸存偏差、多指标比较、调参路径、offline关联冒充在线因果、actor-scorer反馈方向。已对应给出分层/保留分母/独立审计/预锁定/配对设计，不表示这些偏差均已实测发生。

学习概念：奖励器出错会改变我们试图学习的“可教性”，不是简单增加一点测量噪声。练习入口 core.extract_answer：在副本中验证“最后boxed含嵌套分数、前面boxed错误”的例子，先预测返回值再运行。仅记录接触到，尚无用户独立实操反馈。
