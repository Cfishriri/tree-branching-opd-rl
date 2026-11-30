# P0 取证 + P1 能力与控制矩阵冻结协议（2026-11-30）

## 0. 状态、权限与证据

- Material Passport：`academic-research-suite / experiment-agent / plan`；日期 `2026-11-30 Asia/Shanghai`；状态 `DESIGN_FROZEN / EXECUTION_UNVERIFIED`。
- 此为设计定稿，待协调者科研验收；不是工程验收通过或已排队的凭据。
- 本文件定稿只使用本地文件；没有连接远端、运行模型/环境或启动 GPU；本轮唯一交付是本协议。
- 执行授权依据任务书：P0 + P1 经实现、工程验收后可接续新服务器队列；本次派单仍只准设计，不能据此立即部署或启动。
- 实施交给 GPT `high`；设计/分析用 `ultra`；协调者负责科研验收。后续救援探针、训练、V3 确认均不由本协议自动启动。
- 主要输入：`runs/agentic_p1_20261130/p1_protocol_brief.md`、`AGENTS.md`、V2 冻结协议及本地控制/采样/记忆实现。
- 数值来源：`runs/agentic_v2_20261129/analysis_20261130/metrics_digest.json`，SHA256 `eb5e12435854a95cb16b5c3603f73fc54e64d1ff8ad3b4378da75d3039874d44`。
- 纠偏：旧 V2 缺完整事件账本，不能补称已验证候选、O 来源或弃枝因果；旧确认集已查阅，不能再次充当未见确认集。

## 1. 研究问题与最小可识别结论

- P0：异常官方成功来自目标编译/初态、环境终止投影，还是文字代理误判？剩余严格场景互斥确认池有多大？
- P1 主问题：在统一搜索协议、同环境交互上限下，模型规格与公开事实记忆分别怎样改变成功及互补任务分布？
- P1 控制问题：统一自然候选核后，14B 控制策略是否优于熵/随机；禁用执行弃枝会怎样改变完整策略表现？
- C−A 是“8B 换成 14B 的整套 H4 策略”效应，包含候选分布及熵触发变化；不等同纯参数量或同状态救援能力。
- B−A 是公开事实表示、历史发现共享与额外上下文的组合效应；不能单独归因于记忆容量或证明规划能力提升。
- F−E 是执行弃枝屏蔽对后续整条策略的总效应，包含其诱发的状态/预算变化；不是固定状态下单次弃枝的因果效应。

## 2. P0：CPU 只读取证，分成两条隔离通道

- 将来仅在身份核验后的 `:34591 /root/data2/w2s_mvp` 执行；冻结业务文件只读，证据写独立 run；零 GPU、零训练、零新 rollout。
- 输出根目录 `runs/agentic_p1_20261130/`；主报告 `p0_forensics_report.json`，附来源清单/哈希、证据片段与三层归因表。
- 通道 S 可读下面三个已暴露任务的目标、冻结 `.tw-pddl`、对应 domain/problem、别名绑定、PddlEnv/包装器源文件及已有轨迹：
  1. `train/pick_cool_then_place_in_recep-Mug-None-CoffeeMachine-30/trial_T20190907_153111_234827`；
  2. `train/pick_heat_then_place_in_recep-Mug-None-CoffeeMachine-30/trial_T20190907_220045_510017`；
  3. `train/pick_cool_then_place_in_recep-Pan-None-StoveBurner-16/trial_T20190907_164753_746972`。
- 以 digest 的 `success_milestone_discrepancies` 精确关联 16 条 `unit_id`，校验去重、task/seed/arm；不是 16 个独立任务。
- 每任务记录自然语言 goal、绑定后的完整目标公式、相关初始谓词、类型/别名、加工/移动算子的实际效果、终止条件和外部 time limit。
- 三层分别报告：①原始官方 `Y/raw_env_done`；②PDDL 初态及已有动作后的目标真值；③公开文字代理里程碑；保留不一致。
- 只有完整算子与绑定支持的静态推导才填 `true/false` 并给推导链；否则填 `unknown`，不能把静态推断冒充环境重放。
- 不调用 `reset/step`，不凭“没有显式 put 命令”断言放置未发生；尤其核查 heat/cool 高层动作是否隐含位置变化。
- 归因采用 `supported / contradicted / unresolved`，允许多因并存；静态材料不能裁决的 terminal 投影保留待实测。
- V2 官方 Y、原 summary、旧审计结论及原产物一律不回写；新语义标签只存在 P0 旁路证据。
- 通道 M 仅可读 `task_id, task_type, scene_group, partition, asset_hash` 及使用/查阅登记，不打开剩余密封题的目标、题面、PDDL 内容或轨迹。
- 固定已有规范化 `scene_group`（不拼 task_type 降低隔离强度）；缺组、歧义或别名未解的项隔离，不能当干净题。
- 在本次清点前冻结历史暴露登记：`G_seen` 包含 smoke/dev/valid_seen/valid_unseen、V2 preflight/dev/diag/confirm 及其他历史已运行或查阅内容的场景组；停止/失败运行也计入。
- 旧 manifest 全部列入来源，避免只统计成功结果；无法覆盖的历史来源列为缺口，不能声称“全历史精确干净”。纯元数据清点本身不将整个剩余池变为内容暴露。
- `U_remaining = train_sealed − 已使用/已查阅 task_id`；`U_clean = {t ∈ U_remaining : scene_group(t) ∉ G_seen}`。
- 报告原池/剩余/排除/未知/干净的题数、独立组数、六类各自题数/组数及逐组元数据；同组跨类别的组数不可直接相加。
- 补报严格组互斥、每组至多取一题时的最大平衡规模 `6q`：以组→类别容量匹配求最大整数 q；单列能否满足每类15题的90题方案。
- 报告 schema 至少含 `source_hashes, exposure_coverage, anomalies[16], task_attributions[3], grouping_rule, counts, by_type, balanced_capacity, unknowns, gate`。
- P0 验收看证据完整和边界诚实，不要求异常一定被解释；密封池未知只阻止未来 V3 规模承诺，不阻止已暴露 dev 摸底。
- 若发现原生公开终态成功契约失效/包装器新增失败终态，P1 GPU 前先停住并复核；自然语言/PDDL 差异本身不授权篡改官方 Y。

## 3. 数据、七臂与冻结资产

- 主阶段 `p1_matrix`：固定 V2 manifest 的 `dev_v2_24` 全24题、seed=`20261129`，七臂各24，共168 ep；不增删难题、不挑胜例。
- D2 本次明确纳入完整矩阵，不在看到结果后决定是否运行；A 在 P1 release 重跑，全部七臂同实现/日志版本。
- 预检与主阶段分开记账；旧 confirm 只用于已冻结的随机概率，不用来选 M1 字段、调阈值或选下一确认题。

| ID | 臂名 | Actor / 记忆 | 控制 |
|---|---|---|---|
| A | `H4_8B_M0` | Qwen3-8B / M0 | 四自然候选动作熵 H≥0.6，禁弃枝 |
| B | `H4_8B_M1` | Qwen3-8B / M1 | 同 A |
| C | `H4_14B_M0` | Qwen3-14B / M0 | 同 A |
| D | `H4_14B_M1` | Qwen3-14B / M1 | 同 A |
| E | `D3_4` | Qwen3-8B / M0 | Qwen3-14B 三动作 |
| F | `D2_exec_4` | Qwen3-8B / M0 | 同 E 提示/可行集，执行弃枝→continue |
| G | `R4_matched` | Qwen3-8B / M0 | 固定概率随机 fork，禁弃枝 |

- 全臂 BF16、无训练、无模型权重变化；冻结模型 revision/所有权重与 tokenizer、环境包、数据 manifest、源码、prompt、解析器、调度器和配置 SHA256。
- Actor 保留 V2 单路径目标/当前观测/合法动作/完整本分支历史及原系统提示；M0 不带兄弟事实，M1 仅增加下一节白名单块。
- Actor 解码固定 `enable_thinking=False, temperature=0.8, max_new_tokens=96`，沿用 V2 全词表采样，不引入 top-p/top-k 或依臂调整。
- Controller 固定 `temperature=0, max_new_tokens=64, enable_thinking=False`；模型角色通过显式 model/tokenizer 引用绑定，不能靠臂名临时猜测。
- 发布前生成 `p1_frozen_manifest.json`，纳入本协议哈希、168个 unit_id、预检单位、种子键定义、固定概率、M1 schema/预算与全部资产哈希。
- 新机P1发布根为 `/root/data2/w2s_mvp/releases/agentic_p1_20261130_v1`，运行根为 `/root/data2/w2s_mvp/runs/agentic_p1_20261130_v1`；已有同名产物即停，禁止覆盖/清空或复用旧run。
- 实施入口/命令由 `high` 实际实现后写入 release receipt；本设计不杜撰现成可运行的脚本。

## 4. 重点细则一：M1 只提供带来源的公开事实

- 顶层唯一新增字段 `public_fact_memory`；白名单为 `schema_version, branch_id, current_facts, historical_observations`，不增加“建议”自由文本。
- 每条事实严格结构为 `predicate, subject, value, source_branch_id, source_prefix_hash, source_step, source_event_id, scope`；实体名字必须原样回指付费公开证据。
- `current_facts` 仅含当前可重放前缀支持的 `agent_location, held, object_location, container_open, cleaned, heated, cooled`；不确定即 unknown，不补常识。
- `historical_observations` 仅含曾见实体/容器及 `observed_in, observed_empty, observed_open_or_closed`，值表示“来源分支当时观察到”，绝不宣称当前仍如此。
- 每次根重试可保留本 ep 已付费的历史发现；跨根/兄弟绝不继承手持、已加工、已放置、当前开关/位置或“现在为空”。当前态从该前缀重建。
- 历史事实保留分支/步来源及历史标记；恢复祖先时丢弃后缀当前态；没有观察到不等于不存在；不得合并兄弟里程碑。
- M1 禁止目标分解、动作顺序、热/冷/清洗器具规则、路径规划、最优动作、失败黑名单、tried_actions、frontier、控制器输出/解释、隐藏 state/reward/plan。
- 解析器只匹配通用公开反馈，不根据 task_type/goal 给事实排序或生成事实；不能把“heat 先去 microwave”编码成字段、规则或模板。
- 原 ActorView 字段/历史不因开启 M1 而删除或改写；白名单外字段拒收；原始自然语言证据不夹带军师建议。
- M1 块上限512个实际 Actor tokenizer token，含字段/JSON结构；不按字符估算。两模型 tokenizer 即使相同也分别核验。
- 固定裁剪：当前态在前、历史在后；各组按本ep来源事件seq逆序、同事件按 `(predicate,subject,value)` 排序；相同 `(scope,predicate,subject,value)` 去重保留最新来源；逐条放入，超限跳过整条，不切碎事实/来源。
- 序列化键序/空值固定；保存裁剪前后条数/内容哈希、被舍弃事实 ID。基础 prompt 保持原历史，不为腾出 M1 空间偷偷截断 M0。
- 若基础 prompt+M1+输出预留超过冻结模型上下文限制，记工程失败并停止；不得临时缩预算或改窗口后混入同一 release。
- 每次 Actor 调用记录基础/实际完整 chat-template token 数及差值 `delta_prompt_tokens`（含模板边界变化），并按四候选/单候选的实际 prefill/cache 使用记录成本。
- 事实表只在本 task×seed×arm×ep 内共享；跨题、跨臂、预检到主阶段全部清空，不能共享另一个方法付费得到的发现。

## 5. 重点细则二：统一候选、审阅与执行契约

- 共享审阅门：调度中的当前根/分支尚无动作，或全 ep 新探索步 E 为3的倍数，或 V2 公开信号要求审阅；该门不依赖候选文本。
- 保留 V2 四类信号：连续2次无效、1/2/3步循环重复2次告警/3次局部结束、信息动作的新事实、W=12零新事实窗口；h后缀不递归审阅。
- 每个审阅点全部臂先采恰好4条自然候选；非审阅点及 lookahead 后缀采1条；完整原文全部记账，无论以后是否弃枝。
- 规范化沿用同一 ActionNormalizer/合法动作集；保留原顺序。`draft=candidate[0]`，非法时执行 INVALID；不暗中用另一候选替换。
- H 为合法规范化动作频数上的自然对数 Shannon 熵；非法样本不计频数，合法总数0则H=0；不除以log4。H4 使用 H≥0.6。
- 统一 feasibility：continue始终可行；fork需 E_remaining≥2 且draft合法；abandon需恢复后至少执行1个新步。E/F向模型提供相同三动作掩码。
- E/F 军师仅看冻结 V2 `ControlView`：当前分支、原结构化世界/搜索记忆、资源/规范化draft及可行集、公开信号；不加4候选列表、原文Thought、熵或唯一数。
- E/F 系统提示、payload schema、协议标签及采样完全相同，不暴露 arm_id/屏蔽开关；H4/G的公共调度器照常使用同源公开记忆。
- 可见branch/node ID使用不含arm的稳定不透明编号；首个执行差异发生前E/F同条件提示应逐字一致，不能由追踪字段泄漏消融身份。
- F 在原输出解析与合法性校验后，仅将合法 `abandon_branch` 映射成 `continue`，立即执行已采candidate[0]；不生成新草案、不恢复、不改模型提示。
- 记录原文本、parsed/raw/executed decision、feasible集合及映射原因；其他合法动作原样执行。解析失败固定continue并计数，禁止补问/重采；这是显式策略回退，不是重试。
- fork在全臂复用四候选内前两个不同合法动作，顺序固定且首个必须是合法draft；只有不足2个合法唯一动作时才启用共享 O。
- O：最多额外2条原prompt自然补采，再在合法动作差集中作1次受约束选择；记录每次来源、集合与成本；差集空才退化continue；约束结果非法/重复属于工程失败。
- k=2、h=12；首子分支需给第二子分支预留至少1个E，除非公开成功；h到期挂起可续跑；共享调度器/选择器/前沿上限及平局规则不随臂改变。
- 无全局stop；局部弃枝后不重激活刚关闭叶子；恢复/重试后至少1新步才可再次弃枝；共享后缀、恢复、末步成功优先契约沿用V2。
- G固定 `p_fork=551/3786=0.1455361859482303`；来源为旧confirm H4：fork=551，continue=3235，审阅=3786，无弃枝；禁止用四舍五入的均值比值。
- G在每个审阅点用独立随机流取u∈[0,1)，u<p则请求fork；不可行时执行continue并记录原因；不会消耗Actor/Controller随机流。
- “matched”只指历史全审阅点请求概率，不能保证当前可行点条件概率、分叉次数、分叉深度或spec用量匹配；这些差异必须报告。
- A/E/F/G同前缀、同Actor输入及同采样键时，四候选必须一致；轨迹分叉之后不要求候选或审阅时间一致，不跨臂复用环境结果。

## 6. 预算、终态、指标与统计

- `E_limit=160=live+spec`、`L=50`实际动作调用、`k=2,h=12`；无效/空反馈/信息动作与未提交的spec全扣E；共享前缀不重复扣，replay另记P。
- 除原生公开成功或明确工程失败外，失败ep必须E=160；剩1步仍continue。reset护栏沿用 `R_guard=161+audit_resets`，需 `resets<R_guard`。
- 公开成功以冻结CPU终态语义验收为前提；在第50步成功也先锁定。隐藏 won/reward/score 只由提交后密封评测层读取。
- 主指标：官方成功率Y及七臂逐题配对表；每类成功、首次公开成功E、E=40/80/120/160的成功率，未成功保持失败而非删失剔除。
- 次指标：模型互补集合、M1净增益/交互、弃枝/分叉次数与首叉E、可行审阅数、K_eff、O来源、无效/循环、恢复与信息获取负担。
- 六类成本分别报探索E、恢复P/reset、Actor、Controller、系统、预检/校准/评测；prompt/decode/cached、O约束打分后缀前向全计，禁止重复折算。
- 主对比为等环境步上限，绝非等token/FLOPs/GPU秒；成功提前结束故实际E也可不同。14B与M1额外成本必须明列。
- 输出实测GPU/墙钟的成功-成本曲线及每成功成本，按统一时钟包括恢复/控制；不以旧速率投影替代P1实测，不宣称等计算优势。
- 预注册对比：B−A、C−A、D−C、D−B、交互 `(D−C)−(B−A)`、E−A、F−E、G−A、E−G、F−G；均报净题数、胜/负/平及成本差。
- 统计单位是task，按scene_group配对聚类；给原始计数与描述性95%区间（组重采样10000次，seed=20261130，整组保持各臂配对）。
- 24题单seed且是已调试dev，区间不支持显著性/泛化结论；不做“p<.05获胜”、不挑子类或多比较最优者冒充确认。组数太少时如实标区间不稳。

## 7. 重点细则三：双模型常驻与多卡安全

- 可采用每GPU一个串行worker，8B/14B各加载一份，在C/D让14B作Actor、E/F让14B作Controller；同worker不并发生成、不重复加载14B。
- `48.5 GiB`只是旧6题预检reserved峰值48.4766的参考，不是P1上界；旧confirm H4逐ep reserved的q90已达59.7734 GiB，不能据此承诺新峰值。
- 显存包含权重、4候选批量KV、14B Actor长历史/M1、约束选择临时张量及分配器缓存；预检实测allocated/reserved与NVML占用/最小free，禁止只加权重估算。
- key至少绑定task、seed、公开精确前缀hash、用途、draw_index；模型/角色/输入hash绑定请求身份。Actor/controller/supplement/root_retry/random_fork流独立。
- 同条件跨臂用共同随机数，arm不扰动Actor键；计数器按每ep重建；同一role调用不能改变另一role的generator，不能使用进程全局RNG推进采样。
- KV、临时logits、request缓存逐调用释放；跨角色/臂/ep不复用可变KV；只允许只读权重/tokenizer共享。14B角色切换后无残留历史、停止符或generation配置。
- CPU/PDDL池每worker同时至多1活跃解释器；不手工dlclose；归还前密封 branch_id+prefix_hash 绑定评测记录，复用池不改旧封存结果。
- 通过“同请求单独运行 vs 插入另一角色调用后”比对token/动作/键/事实；CPU证明请求隔离，GPU预检用固定公开输入验证角色顺序不污染。
- 多卡按task稳定分片，每片包含该task全部七臂，最多4张已空闲GPU；manifest列唯一unit归属，调度次序冻结且不依结果。
- 每GPU独立UUID锁/进程/日志与事件seq；合并验unit并集、无交叉、总数168；不得两机/两监督器同时领取同一阶段。
- 启动前核验新机身份/绝对路径、零计算进程、利用率空闲、free≥65536MiB；UUID加锁后等3秒二次复查，通过才加载。
- 全部项目环境/缓存/临时/输出在 `/root/data2`；已有共享模型仅只读；禁止向旧机 `/root/blockdata` 部署本轮。
- 保留所有历史STOP；不为续接清除STOP或重启忙worker。旧阶段自然结束/验收、监督器退出且队列锁释放后才交接；免600秒不免资源复查。

## 8. 重点细则四：阶段、预检和耗时

- 顺序：本地CPU验收 → 新机Linux CPU验收/P0报告 → `preflight_p1` → 工程门禁 → `p1_matrix` → 本地配对分析；不自动进入新确认集。
- CPU定向验收覆盖六任务类公开反馈、M1跨根/兄弟/恢复、512token裁剪、未知事实、非干扰、E守恒/末步成功、O各来源、D2映射、随机边界、角色路由、事件恢复与封存。
- 特别强制制造raw abandon以验证E执行弃枝、F执行continue且提示逐字一致；不可依赖少量自然ep恰巧触发；另测非法JSON回退与不可行fork。
- 采用 `preflight_v2_6` 内固定heat与pick_two各1题（按task_id排序取对应类首题，选择前不看结果）×全部7臂=14 ep，seed同主阶段；缺类则停止而非临时换题。
- 启动前再次校验预检与dev的task/scene_group无交集；分片数/worker映射在见结果前冻结，不能因某臂慢或分数差更换配置。
- 选14ep覆盖全部模型×记忆/控制接口；其余四类解析/分支行为由CPU定向测试覆盖；不选24ep四臂方案，因其漏测D3、14B-M1和随机路径。
- 预检另含各角色固定公开prompt的GPU隔离/长度压力微基准；记录forward/token/耗时，不算额外环境ep，也不混入成功率。
- 所有14ep账本、同release哈希、角色隔离及压力检查通过才自动接168ep；预检只校准吞吐/内存，不能据成功率调方法或选主阶段。
- 主阶段每臂24ep，环境E总上限26880；预检2240；合计182ep、E≤29120；微基准、CPU、加载及评测成本另列。
- 时间初估依据旧dev H4约127.5s/ep、D3约160.0s/ep，14B Actor与4候选军师开销尚未实测：单卡预检含加载/微基准约35–90分钟，矩阵约8–16小时。
- 双卡按完整task分片，矩阵暂估4–8小时外加加载/合并；这是规划范围，不承诺15–30分钟预检，也不将旧V2吞吐当本轮实测。
- 预检后按各臂实测均值与最大耗时修正 `T≈各worker分配ep耗时之和的最大值+加载/校准/评测`；启动时说明卡UUID、预算、等待未知/已知、北京时间绝对预计完成时段。

## 9. 重点细则五：events.jsonl与门禁

- 每个shard保存完整 `events.jsonl`，不能只在内存累积；伴随 `episodes.jsonl, manifest.json, status.json, acceptance_receipt.json`；阶段合并保留shard身份。
- 每事件公共字段：schema_version、release/config/assets哈希、stage/shard/worker/GPU_UUID、unit/task/type/scene_group/seed/arm、seq/event_id、prev_event_hash/event_hash、事件类型、单调时钟。
- 树身份：root_attempt_id、branch_id、parent_id（根为null）、depth、精确prefix_hash、生成/恢复/关闭原因、frontier状态/选择评分/平局依据。
- 输入证据：原始public obs/admissible、动作前后digest、实际Actor/Controller消息或可解析内容寻址文件及hash、ControlView、M1事实来源/裁剪/hash/token差。
- 采样：模型/角色、用途/key/draw_index、prompt/output token IDs或可核验引用、解码配置；审阅点四条候选逐条原文、normalized_action、valid/error、唯一数/频数/H。
- 决策：review_gate原因、signals、feasible集合、Controller原输出、parsed/raw/executed_decision、解析/映射/退化原因、随机u/p、请求fork及实际展开。
- O与树执行：候选来源 `natural[i]/supplement[i]/constrained`、受约束差集、实际孩子/parent、K_eff、后缀步、升格/丢弃草案计数；不能仅凭动作文本反推来源。
- 环境：live/spec/replay分类、实际step调用、规范化失败/空反馈/信息动作标签、raw_env_done与local_limit分列、reset/restore校验、提交选择及密封评测record_id。
- 成本：每事件delta及累计E/P/reset、各角色prefill/cache/decode/约束forward、Actor/Controller GPU秒、总GPU秒、墙钟秒、环境CPU/恢复/摘要/日志IO秒、allocated/reserved/NVML/free。
- GPU秒用同步CUDA events实测设备区间，墙钟用monotonic包含CPU/恢复/日志；串行调用才可相加，加载/校准单列；不能用time.time或token投影伪装GPU时钟。
- 动作/模型调用前写intent，完成后写结果；关键环境/提交边界flush，正常结束写footer哈希/计数并关闭；崩溃保留partial与未完成intent，不补造结果。
- 隐藏官方Y/评测字段只能在commit之后独立评测事件写入；前面的模型prompt、记忆、选路不得读它。篡改隐藏字段的固定公开轨迹重放须逐项不变。
- 门禁：预检14、矩阵168 manifest单位精确一一对应；缺/重/多unit、源码/资产hash变化、事件断链、账本不守恒、未来/跨臂事实、replay不一致或评测身份串线均失败。
- 成功须有合法公开终态契约/锁定提交，失败须E=160；正常完成worker exit=0、汇总可从事件独立重算、六类成本齐全；效果好坏不作启动/验收阈值。
- OOM、句柄/文件写入/模型/环境异常及安全准入失败：该stage标FAILED并阻止后继，不重试/补题/换卡续跑同unit；保留STOP、错误栈与已产物。
- 监督器须检查进程存活和心跳；固定模型调用超时300秒、单次环境/reset/replay调用60秒、单ep1800秒、主阶段24小时（均不含排队），超时标工程失败，不暗改阈值后续跑。
- STOP只阻止后续派发，不向正在运行的历史worker发信号；失败后停止新unit领取，其他已运行unit可自然收尾；修复必须新release及明确恢复决定。

## 10. 重点细则六：事前决策树、边界与未解分歧

- 先过语义/工程门禁；不完整/失败时只报失败证据与修复方向，不能把剩余成功ep当完整矩阵筛方法；已完成正常失败题仍保留。
- 定义nX为臂X成功题数，`X_only_Y={t:Y_X=1,Y_Y=0}`；模型信号S=`max(nC−nA,nD−nB)>0`，弱模型记忆信号M=`nB−nA>0`；D−C单独解释强模型记忆/交互，不能代替8B增益。
- 所有正差只是开发优先级，连同对应胜负/成本/六类分布呈现；不增加最小增益门槛，不将这些分支解释为显著性。

| S / M | 精确下一步（仅形成待实施协议） |
|---|---|
| 真 / 假 | 路线I：在显示正模型差距的对应M0/M1条件下，取弱模型实际到达且失败的前缀做同状态14B救援；仅D−B为正时不能宣称14B超过A |
| 假 / 真 | 路线II：优先8B公开事实记忆；下一轮再拆本分支结构化/跨根发现贡献，14B的记忆差用于解释交互 |
| 真 / 真 | 并列保留两路线，先以M1作为弱模型基线设计同状态救援，比较B到达状态上的8B/14B，避免把可由记忆弥补的差距当模型必需性 |
| 假 / 假 | 若C_only_A或D_only_B非空，做定向同状态互补诊断、不优先全程14B；若两者均空，先调查执行/接口/目标语义与可见性瓶颈 |

- 路线I的下一协议须固定弱前缀选择、相同环境状态/合法动作/剩余预算、独立随机流和swap对照；完整轨迹C成功不能直接证明该探针有效。
- 控制支线独立判读：nF>nE提示本协议下执行弃枝可能有害；nE>nF支持保留其策略权限；相等则报告互补与成本，不称等效。
- 控制支线三分支穷尽：若 `max(nE,nF)>max(nA,nG)`，仅晋级同状态控制决策反事实探针；若只超过A/G之一，报告混合证据并保留两基线；若均未超过，停止军师优势主张、不直接训练。
- 若A相对旧V2明显变化，先用新事件核查候选/采样/共享O/日志影响；跨release差异只是回归线索，不能与新B–G混算。
- 科研分支前置覆盖条件：七臂成功并集为空，或全部成功只来自P0已标记语义异常任务时，优先执行/接口与目标契约调查；不以未定义的“成功率太低”另设门槛，也不以文字里程碑替代官方Y。
- 未解分歧①：M1的事实表示、共享发现与上下文长度贡献尚未分离；P1只测组合，不暗加额外消融。
- 未解分歧②：模型规格比较改变候选熵/成本，G只历史概率匹配；等计算比较、同状态决策信息价值需要后续独立协议。
- 未解分歧③：P0静态证据未必能证明终态真实PDDL真值；未知项保持未知，只有后续经授权CPU动态验证才能补证。
- 未解分歧④：新干净池的可用组/配额、14B四候选长上下文显存峰值及实际吞吐均待执行；本文件不伪填完成结果。
- 未解分歧⑤：单seed、24题已暴露dev没有独立确认力；未来确认集须按P0容量重新预注册场景互斥清单、样本/seed/比较与多重性，不能复用旧90题作未见证据。
- 学习入口：`controllers.py::proposal_entropy`、`tree_runner.py::_actor_messages/run`、`world_memory.py::actor_view/control_view`；核心概念是信息与执行权限的分离。
- 可选小练习：在副本里让F的提示提前删掉abandon，预测会破坏哪个配对条件；解释前只记“接触到”，不记录用户已独立掌握。
