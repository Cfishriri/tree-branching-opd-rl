# 节点信息离线分析：统计前口径

工作日：2026-11-30（Asia/Shanghai）。来源：academic-research-suite/experiment-agent；mode=validate；状态=ANALYZED（离线记录分析，不等于模型或环境重现）。

## 数据与审计

主分析仅用 confirm_v2/episodes.jsonl 的 900 条记录：90 题 × 2 seeds × 5 臂，每臂 180 条，每 task-seed 均有五臂。7220 条保存分支包含 132393 个动作、139613 个步骤；这些原始数量重复包含共享前缀，不能解释为新增节点或交互预算。steps=actions+1、admissible 已排序与 digest 非空通过先期核查。正式脚本还要检验源文件哈希、prefix 一致性及 digest 重算。

记录没有全局事件账本，不能可靠还原第一次访问顺序、每个 E 时刻的树覆盖或某条路径来自哪次控制决策。禁止用 branch 顺序或局部 t 伪造 E=40/80 的覆盖曲线。

step_digest 的源码定义包含 obs_raw、sorted admissible、raw_env_done、local_step_limit_reached 与 moves。它用于回放一致性，不能用作不受步数影响的信息状态：同样公开观察可能只因 moves 或终止上限不同而有新 digest。

## 两层去重与无效动作

1. **精确动作前缀树**：在每条 episode 内，以 tuple(actions[:t]) 为节点 key；所有分支相同前缀只计一次，root 单列一次。边为 (prefix_before, action)，孩子为 prefix_after。跨 task、seed、arm 不合并。若相同 prefix 的记录不一致，明确报错，不静默择一。
2. **公开视图签名**：key=(obs 原文, sorted admissible)，去掉 t、moves、done、raw_env_done 与 local_limit。称“公开视图等价”，不称真实环境 state；部分可观测历史/持物/隐藏事实可被合并，文本改写也可能制造新签名。含 raw_env_done/local_limit 的敏感性另列，不替代主口径。
3. **无效边**：action 不在父步骤 admissible，或子观察 strip 后为 Nothing happens.。单列其计数；“有效”只表示没有这两类记录证据，不保证完成子目标或带来新信息。INVALID 仅是无效输出占位符，不作为多条原始建议。
4. **覆盖**：分别报告非根 prefix 数、有效 prefix 边数、所有公开视图数、root 加有效边后继公开视图数（root 单列）、有效公开视图转移三元组 (parent signature, action, child signature)。共享前缀去重与公开签名合并是不同统计，不能混用。
5. **续路多样性**：同一精确 prefix 观测到至少两种动作的点数、至少两种有效动作的点数、有效动作导致至少两种不同子公开视图的点数；并报告扇出。另按公开签名合并后的多动作点作辅助，明确它可能合并不同历史。
   科研审阅补充（正式摘要解释前）：合法动作版与合法且非空反馈版均拆 root、非 root、深度至少 3、至少 6 的点数；深度为动作前缀长度。它区分根节点反复重试与更深续路反馈，不把前缀长度视作信息质量标准。

## 分母、比较与解释

E 严格采用保存账本 live_steps+spec_steps；replay=P 单列。共享路径总长度、prefix 数和 E 不应被强制设为相等；重复尝试同一路径仍可消耗实际预算。unique/E 仅为本次终点覆盖的描述性效率，不是固定预算处理效果。

全体每臂 180 条的终点统计保留成功早停，其 E 不等；不得称等预算因果比较。主要补充子集为五臂均失败的 task-seed（预计 80 个，正式复算核实），在现有记录均 E=160；这是根据结果后验条件化的困难子集，不能外推总体，也不能消除选择偏差。双方 E=160 的成对条件化比较可补充。

两 seed 属于同题，同 scene_group 下题目相关；统计不把分支或节点当独立样本。成对效果先在 task-seed 对齐，再在题目内对两 seeds 平均；若子集缺某 seed，保留实际子集样本权重并注明。区间若计算，按 scene_group 整簇重抽样，并仅作描述性不确定性，不能把节点覆盖与成功的相关性解释为因果。

## 辅助发现与待锁定项

辅助实体/位置发现只从 observation 的明确内容/到达语句提取；初始全场景 go to admissible 列表不算发现。初始场景清单也不能当作容器内容或实际到访。实体、位置与处理里程碑不混为一个分数。WorldMemory 的 new_facts 不直接作为本分析的信息增益：它含可变位置/开关切换，且现实现 put 与 move 的解析不对称。

2026-11-30 科研分析 Agent 锁定：主表为 E、有效去重公开即时响应视图、同前缀至少两种合法且非空反馈动作的点数、账本 invalid/E、历史重走率 1-unique_history_edges/E 与墙钟。公开即时响应视图不是 belief 或真实 state。有效边额外明确排除字面 INVALID，Nothing happens. 使用 strip+casefold 比较。终点有保存记录但没有后续动作的节点不称已观测决策边界。

D3_1B 与 N_X/H4/T_rule/D_no_fork 的点差均报告；仅对公开视图数、有效公开转移数与多有效动作前缀点数给 2000 次场景簇 bootstrap 描述区间（固定 RNG seed=20261130，不计算 p 值）。全体、五臂共同失败 E160、双方 E160 分开；任务类型保留分层均值。辅助采用原有 branch_features 的最佳同一路径里程碑等级及目标观察/拿取/处理/放置代理；复核 move、对象精确匹配、分支内先后与反馈证据，不跨分支拼成完整链。称“日志可确认的任务里程碑覆盖”，不称严格新事实数。事实抽取尚待标准化，不完整度量第三层信息。

任何追加定义在正式运行前更新本文件，不反复试指标挑显著结果。本任务不修改生产解析器，不启动新实验。

## 2026-11-30 训练信号追加口径（计算前锁定）

本追加响应用户澄清：研究重点是**同一节点多条续路的成败差异，供后续训练**。它是查看前一轮覆盖结果后新增的后验分析，不是旧 confirm 协议的预注册终点，也不表示获准训练或补采。计算前由科研分析代理锁定，工程代理独立实现。

**分组与去重。**主分组为 `(task_id, seed, arm, exact action prefix)`；公开 observation 相同不能代替精确历史相同。先在每个 episode 内对完整 actions 路径去重，再移除作为另一已存路径严格祖先的端点，得到 maximal observed paths。报告 raw branch records → unique exact endpoint paths → maximal observed paths 的数量；重复路径与被移除祖先按停止原因另表保留，不能把 `fork_prefix` 祖先 y=0 与成功后裔配为独立失败续路。此去重不恢复真实 rollout 次数或具体 fork 调用。跨 arm 的 pooled observed groups 另列，先核验同前缀公开视图一致，不与 within-arm 组混计，也不称原 controller 动作反事实。

**三个层次分别计数。**

1. **真实终局结果组**：成功要求端点 `raw_env_done=true && y=1`，原生终局未成功要求 `raw_env_done=true && y=0`。同节点出现两种结果才称“真实终局 mixed”。普通 `done` 可能来自 L=50；`y=0` 仅是封存端点未 won，均不能替代原生终局失败。
2. **固定 h=12 的观察续路组（主有限视界口径）**：h=12 依据旧局部视界选定，不扫描多 h 挑结果。对 maximal path 在每个非叶前缀之后的已存动作裁取至多12步，12步内真实成功为1；实际观察满12动作仍未成功为“12步预算内未成功”（budgeted 0）；如有原生吸收失败则也记0；未满12动作且未成功、未原生终局的续路为 censored，并按停止原因分列。局部 L=50、cycle、abandon、E 截断和 suspended 等未跑满12的情况不强填0。每组相同截断 suffix 去重；复制共享祖先不能增加采样量。至少有一条1与一条可判定0才称 h12 observed mixed，同时报告该组是否还存在 censored 续路。
3. **宽口径后裔观察对照**：同前缀有一条 maximal 后裔最终成功、另一条不同 maximal 后裔在最终存档未成功，称“成功/存档未成功对照”。未成功端点按原生终局、local limit、public cycle、abandon、exhausted、horizon 等分列。这可作描述性候选对照，不能统一称真实失败或无偏奖励 mixed。

**续路与首动作分开。**每层分别报告不同 next action 的组、相同 first action 但后续 suffix 不同的组，以及 first-action 内结果模式。后者可能提供同动作后的 rollout 差异，但缺 RNG 与事件时序，不能宣称独立 IID 重复；前者也不能仅凭后裔成败把净因果优势归给第一动作。若一条首动作本身已有 mixed，不得只用“任一后裔成功”把它压成确定的好动作。

**支持量与解释。**分 arm 列 root、非 root、depth≥6 的组数，并报 distinct episode、task-seed、task 与 scene 支持量。多个祖先可共享同一成功叶，组间嵌套，不能把组数当独立训练样本量或计算新显著性。h12 的0是合法、明确有限视界下的观察标签，不等于未来不可能成功；完整12步样本的可获得性及动作选择仍受自适应控制和全局成功早停影响。冻结 `_fork` 依序展开，first child 成功即不运行 second，整题 success 也停止，故现有数据不是完整固定 K、IID、等剩余预算的采样设计。

**训练合法性。**confirm90 已被逐题/结果审阅，后续若用于训练须明确转为训练资料，不能再作新的独立 holdout；未来评测任务/场景与调参流程需隔离。当前缺原始生成 token、行为 log-prob、采样概率及完整 controller 事件，不能直接冒充 on-policy GRPO 数据；可研究带来源与删失标记的离线候选监督。新训练收益、标签校准或因果优势需要独立协议与验证。

新增产物：`TRAINING_SIGNAL_SUMMARY.json`、`TRAINING_SIGNAL_GROUPS.jsonl`、`TRAINING_SIGNAL_VERIFICATION.json`，科研审查为 `TRAINING_SIGNAL_REVIEW.md`。保留源文件 SHA、去重审计、rawdone/y/stop 分布、h12 判定一致性与跨 arm 前缀一致性检查。

### 原任务固定 L=50 的完整结果层（追加计算前锁定）

协调者审阅首轮真实终局/h12摘要后指出：用户最终任务成功目标对应原协议**绝对根深度 L=50**，而非只看 h12 或原生吸收失败。为避免把 rawdone failure=0 误解为没有有效任务负例，追加以下主任务结果层；h12 降为短程辅助，不扫描其他 h。追加时机与原因显式保留，不追认预注册。

在相同 maximal paths、exactprefix 分组下，端点 `raw_env_done=true && y=1` 为任务成功1；实际执行到根深度50，端点 `local_step_limit_reached=true && y=0` 为**原 L=50 任务预算内未成功0**；其余未成功端点均 censored。成功可以少于50步，负例必须实际到50步，不以子树深度50或封存 `done` 替代；不可把相同前缀的另一条成功路径拼进该端点。若出现原生吸收失败可直接记0，本轮预期不存在，单列核查。

同组有1和可判定0称“L50 complete-outcome observed mixed”，并分别报不同nextaction、合法nextaction、nonroot/depth≥6与episode/taskseed/task/scene支持，以及samefirstaction内部mixed。该结果是原任务视界内的有效观察标签，不等同于原生失败；删失、maximal选择、O行为策略、自适应搜索和成功早停问题仍然存在，不能直接作为自然Actor完整固定G的GRPO组。

## 首轮数量结果后追加的内容互补敏感性

此项由科研协调者在查看首轮 count 后追加，不作为预先锁定主指标。对每个 task-seed 的 D3_1B 与四臂，分别比较有效精确历史边集合与有效公开转移集合的 D3-only、baseline-only、交集、并集和 Jaccard。精确历史边用完整子前缀表达，等价于 (prefix_before,action)；公开转移为 (父公开签名,action,子公开签名)。跨臂同前缀先核验公开即时视图一致；冲突不静默合并。空并集 Jaccard 约定为 1，同时报告空并数量。全体与共同失败子集分别汇总逐 task-seed 均值及计数总和；跨 episode 总和不是全局去重。无新增 bootstrap、p 值或训练效果推断。
