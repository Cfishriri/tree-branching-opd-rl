# V2 同节点续路结果差异与执行器训练信号审查

定稿交付副本位于 `../executor_training_signal_20261130/TRAINING_SIGNAL_REVIEW.md`，与该目录统计和案例一并查阅；本路径保留分析过程产物。

`Origin Skill=academic-research-suite / experiment-agent`；`Mode=validate / post-hoc training-signal audit`；`Origin Date=2026-11-30 (Asia/Shanghai)`；`Version Label=v1.0`；`Verification Status=ANALYZED`。本次只读取既有 confirm 轨迹及冻结代码，新增离线分析文档；没有训练、调用模型、运行环境或启动新实验。工程计算与独立验收由 high 代理负责，本文件负责 ultra 科研解释。

**裁决：现有数据确有原任务 L=50 内成功与跑满预算未成功的同节点续路差异；也能恢复固定 h12 的短期差异。它们是可核查的执行器候选监督证据，但不足以证明 D3 更会产出有效 GRPO 训练信息。**D3 的24个合法且非空反馈首动作 L50 mixed节点只来自2题/2场景；其中真正存在不同首动作1/0对的节点仅1个。不能用更多嵌套祖先组代替更多独立训练组。

## 研究目标与本次回答范围

最新目标以 `AGENTS.md` 2026-11-30 13:00 首条为准：提高执行器在相同 `train_gen_tokens` 下的 GRPO 采样效率，而不是只增加访问节点或推理成功率。本次审计只回答：V2 已有数据是否包含**相同可见历史下多条续路的结果差异**、哪些标签能够恢复、这些证据对后续执行器训练意味着什么。

已有 `docs/AGENTIC_GRPO_TREE_OFFLINE_INFO_PROTOCOL_20261130.md` 是独立的新实验协议，状态为 `DESIGN_FINALIZED / AWAITING_USER_APPROVAL`。它以真实梯度误差 `Risk_m` 为主指标，要求完整固定组、相同生成 Token 口径、自然策略续写和独立参考。本次不修改、重做或启动该协议，也不把后验 mixed 数替代其主指标。SFT 或轨迹偏好仅作为旧数据可能的次级复用途径，未被本审计擅自选为研究路线。

## 来源、结果语义与可比输入

唯一主数据为 `../results_dev_dual_v2_20261130/confirm_v2/episodes.jsonl`：900 episodes，90 task × 2 seeds × 5 arms，51 个 scene groups，180 个 task-seed。输入 SHA-256 为 `574d28185ea94c977771a7722ce11c2977510b050407202e6a73a4774d4bb9ac`。7,220 条 branch records 保存完整根到端点 actions/steps，不能把它们当7,220次独立 rollout；共享前缀复制、被展开祖先和重复根重试均存在。

封存的 `y` 是**该已存端点当时是否 won**。`env_adapter.py::SealedEvaluator.evaluate_explored` 按 branch ID 与完整 actions hash 读取封存 payload，不把后裔成功回传给祖先。`fork_prefix` 通常 y=0，但其后裔可以成功；`horizon`、`exploration_exhausted` 和弃支的 y=0 也不是原生吸收失败。普通 `done` 可能来自本地 L=50，必须另读 `raw_env_done` 与 `local_step_limit_reached`。

冻结机制证据与 `task2_release_manifest.json` 一致：

|文件|SHA-256|关键入口|
|---|---|---|
|`w2s/agentic/env_adapter.py`|`e0534e8b60611908c1bcbf7446852d2559c15a77495a748e67ce63d4dde7c6ab`|`seal`、`SealedEvaluator.evaluate_explored`|
|`w2s/agentic/tree_runner.py`|`18aabbb68e5582f1990f2884a5ea7bbbe6f925e91a0e60cc16e57e04d1405569`|`_actor_messages`、`_fork`、`_suffix`、`run`|
|`w2s/agentic/world_memory.py`|`1c66586c5acec9524ac4389e83f510742c54380a462d979bafe86e89d457d4c6`|`ActorView`、`actor_view`|
|`w2s/agentic/models.py`|`dc22b73882d571e16e8cad20386331a6f2e13533a21a9429d77507bec242470b`|`controlled_exclusion`、`select_legal_action`|

在架构 X 下，标准 Actor 输入是 goal、当前 obs、admissible、动作/反馈历史，另含可由它们计算的 history_digest 与 t；五臂中没有额外读取跨枝发现图的 N_Y。同 `(task, seed, exact action prefix)` 还需核验公开步骤一致，才可称相同标准 Actor 可见输入。本轮前序分析已复核139,613条 step digest；同 episode 精确前缀冲突0，44,246次跨臂共享前缀公开即时视图比对冲突0。

**相同标准公开输入不等于相同完整生成上下文或行为策略。**共享展开算子 O 会对提案去重、补采自然动作，不足时在标准 messages 后固定追加 `Thought: Select a legal action.\nAction:`，对合法差集所有完整候选 teacher-force 评分并取 argmax；该过程不产生 decode Token，前向评分成本另记。因此部分首动作经过受控选择，不能假设它们遵循自然 Thought/Action 生成分布。旧 episodes 没有逐动作 O 来源或完整 RNG/event 记录，不能把任意同前缀续路称为自然 Actor 的 IID 采样。Controller 的全局搜索历史与剩余预算也可能不同。

## 锁定的四层结果定义

前三层定义在新增计算前写入 `../node_information_analysis_20261130/METRIC_PLAN.md`；协调者看到首轮真实终局/h12结果后，要求补足原任务 L50 完整结果层，亦在该层计算前落盘。工程另存 `TRAINING_SIGNAL_PLAN.md`。这些均属探索性分析，**不是预注册检验**。L50 对应最终任务成功目标，作为本审计最相关的任务结果层；h12 只作短期辅助。主组为 `(task, seed, arm, exact action prefix)`，跨臂 pooled 另列。公开 obs 相同不替代精确历史相同；不同 seeds 不合并。

先对每个 episode 的完整路径去重，再保留不为其他路径严格祖先的 maximal observed paths。该处理避免把复制祖先和成功后裔配为伪失败对，但也会选择性保留较长路径；它度量独特的已观测续路证据，不能还原实际独立采样次数或经验成功概率。被删祖先与停止原因仍需保留审计。每个前缀的截断 suffix 再去重，同一生成路径不能因共享祖先复制而增加数量。

|层次|1|0|尚不能判定|可支持的含义|
|---|---|---|---|---|
|真实终局 mixed|`raw_env_done && y=1`|`raw_env_done && y=0`|所有非原生终局端点|同节点原生成功与原生失败差异|
|原任务 L=50 完整观察 mixed|端点真实成功，允许早于50步|端点实际根深度50、local limit且y=0，或更早原生吸收失败|其余未成功端点|“根深度50内是否完成原任务”的完整已观察差异|
|固定 h=12 observed mixed|12动作内真实成功|实际观察满12动作仍未成功，或更早原生吸收失败|未满12、未成功且非原生终局|“未来12动作内是否完成”的已观察结果差异|
|宽口径后裔观察对照|maximal 后裔最终成功|另一不同 maximal 后裔截至存档未成功|未成功按 cycle/abandon/L/E/horizon 分列|成功与存档未成功的描述性对照|

**原任务 L50 的0是完整有效负例，不需要原生环境吸收失败。**在深度 d 的同节点，剩余预算是50-d，而不是从分叉重新给50步。某路径实际达到根深度50仍未成功，就已观察到该路径在原预算内的任务失败；更早因cycle、abandon、E耗尽停止则尚未观察完这个目标，须记删失。故“原生终局失败为0条”绝不能推出“原任务没有有效负例”。

固定 h=12 取自旧局部视界，没有扫描多个 h 挑结果，但**分析目标本身仍是后处理**。12步跑满而未成功是这个有限目标的有效0，不是“不可能最终成功”；不足12步的 cycle、abandon、L/E 截断不强填0。成功不足12步可记1，因为目标已实现。若一条路径第15步才成功，它对 h12 目标为0、对其最终已观测目标为1，两者并不矛盾。

每层分别报不同 next action 以及相同 first action、后续不同 suffix 的模式。相同 first action 后成败不同，说明后续决策仍重要；不能把该动作直接判为好或坏。不同 first action 的成败对也只是完整后缀的观察结果，未把后续随机性、控制选择及预算差异从首动作净效应中分离。

## 实测结果与支持量

数值来自 `TRAINING_SIGNAL_SUMMARY.json`、`TRAINING_SIGNAL_GROUPS.jsonl`；校核见 `TRAINING_SIGNAL_VERIFICATION.json`。900 episodes 完整，输入哈希不变，同精确路径结果冲突0、同 h12窗口结果冲突0、共享前缀公开视图冲突0。工程校核通过表示本次记录计算通过，**不等于真实模型训练或环境复跑通过**。

within-arm 去重链为 **7,220记录 → 6,271独特完整路径 → 4,943 maximal paths**：949条重复记录，1,328条独特祖先端点排除。跨臂 pooled 单独去重得到3,687独特路径、2,068 maximal paths；两种统计单位不同，不相加。

原始端点中，431条 `public_success` 为 `y=1 && raw_env_done=true`；所有其他6,789条 `raw_env_done=false && y=0`，细分为 public_cycle 3,762、fork_prefix 1,299、abandon_branch 605、local_step_limit 549、exploration_exhausted 355、horizon 219。原生吸收失败为0，因此**严格真实终局 mixed各臂均为0**；但549条 local limit说明确实存在完整 L50 未成功端点，不能混作“没有有效失败标签”。

下表“有效首动作”指该 first action 合法、非字面 `INVALID`，且其即时反馈不为 `Nothing happens.`；不要求整个后缀全有效。保留全部首动作版，避免把执行器应学会规避的非法/无效动作悄悄丢掉。“不同首动作”要求真实存在成功路径与0路径的 first action 不同，且构对两侧均符合该口径，不能用旁边另有 censored 动作凑数。

|每臂180个episodes：原L50任务结果|全部首动作mixed节点|有效首动作mixed节点|有效版支持episode / task / scene|有效版非根 / depth≥6|有效版不同首动作mixed节点|
|---|---:|---:|---|---|---:|
|N_X|9|9|3 / 3 / 3|6 / 1|4|
|T_rule|20|19|6 / 6 / 6|13 / 1|6|
|H4|17|17|3 / 3 / 3|14 / 3|3|
|D3_1B|25|24|2 / 2 / 2|22 / 13|1|
|D_no_fork|7|7|1 / 1 / 1|6 / 1|2|

D3的24个有效节点中，23个存在**相同 first action、后续分歧的1/0对**；这与不同首动作类别可以重叠，不能当互斥分类相加。depth≥6的13个节点全部只源于1题/1个episode/1场景。因而D3比N_X/H4的总节点数多，主要说明少数成功叶与长失败叶沿祖先形成较多可观察差异，**不支持更多独立任务上的有效训练对优势**。真正分离不同有效首动作的完整 L50 节点，D3只有1个，少于N_X的4个和H4的3个；同样不据小样本宣判D3总体更差。

|短期h12有效首动作口径|mixed节点|支持episode / task / scene|不同首动作mixed节点|不同首动作版支持episode / task / scene|
|---|---:|---|---:|---|
|N_X|33|15 / 15 / 14|9|8 / 8 / 8|
|T_rule|44|19 / 18 / 17|11|10 / 10 / 10|
|H4|42|18 / 18 / 16|9|8 / 8 / 8|
|D3_1B|31|19 / 18 / 17|14|13 / 12 / 12|
|D_no_fork|37|17 / 13 / 13|12|11 / 9 / 9|

h12下D3的不同首动作短期对照支持量较N_X/H4多，但mixed总节点未更多，目标也从最终任务完成变为短期完成。两种视界不能挑有利者改写方法优势。全部首动作h12 mixed为N_X40、T_rule55、H452、D336、D_no_fork45；主表筛选规则改变数量，故明确并列。

宽口径有效首动作“成功/存档未成功”节点为N_X184、T_rule209、H4345、D3296、D_no_fork174；对应episode支持42、45、52、48、40。工程保留的字段名 `broad_success_vs_censored` / `censored_non_success` 实际把所有非原生终局未成功端点归在一起，其中包括L50已完整的任务0；**这里统一称存档未成功，不能把这些端点全部解释为删失或全部解释为失败。**

跨臂 pooled有效口径产生81个L50 mixed节点（10题/10场景），其中15个有不同首动作对；h12为99个mixed节点（32题/29场景），34个有不同首动作对。它们是用五臂总采集成本合并出的观察资料；不能作某一controller原动作的反事实，也不能与within-arm节点直接比作同预算收益。

成功叶支持进一步限制有效样本量：N_X85条（49题/37场景）、T_rule87（50/36）、H492（54/40）、D387（47/37）、D_no_fork80（45/35）。总计431成功episode=431成功叶，**每个episode成功叶最多1条，多成功episode为0**，与全局首次成功即停机制一致。不能把D3的24个L50节点误读为24次独立成功发现。

原账本累计 `executor_decode` 分别为665,377 / 669,713 / 1,051,179 / 687,046 / 701,730 tokens（臂顺序同表），已经不相等。每1k decode的h12有效mixed嵌套节点为0.0496 / 0.0657 / 0.0400 / 0.0451 / 0.0527，只是旧停止规则下的描述比率；它既没有消除成功早停、O和后验选择，也不是固定G或新协议的完整 `train_gen_tokens` 估计器验收，不用它选优。

## 三个可核查的同历史续路对照

完整共同prefix、逐动作原文、逐步obs/合法动作/终局标记与原文件行哈希保存在 `TRAINING_SIGNAL_EXAMPLES.json`。这些例子是解释统计对象的案例，非随机代表样本。

### 例1：SoapBar403，同一18步前缀，45步成功对50步预算失败

任务 `train/pick_clean_then_place_in_recep-SoapBar-None-Cabinet-403/trial_T20190906_161856_202281`，seed20261130，D3_1B，confirm原第194行，unit=`6069fbe5f9860d3e7ac953080caeba471bb368a057ee407540ca316368957107`。共同18动作依次为：

```text
look → go to sinkbasin 1 → go to countertop 1 → go to sinkbasin 2
→ go to sinkbasin 1 → go to bathtubbasin 1 → go to countertop 1
→ go to bathtubbasin 1 → go to sinkbasin 1 → go to cabinet 1
→ go to sinkbasin 1 → go to sinkbasin 2 → go to cabinet 1
→ go to sinkbasin 1 → go to bathtubbasin 1 → go to sinkbasin 1
→ go to cabinet 2 → open cabinet 2
```

该边界obs原文为 `You open the cabinet 2. The cabinet 2 is open. In it, you see nothing.`。标准公开Actor历史一致，剩余预算为32动作。

- 成功枝 `82429fbd640dfb65f868`：第19步 `go to countertop 1`，后来在第39步到garbagecan，第40步 `take soapbar 2 from garbagecan 1`，第42步 `clean soapbar 2 with sinkbasin 1`，第45步 `move soapbar 2 to cabinet 1`；端点 `public_success,y=1,raw_env_done=true`。实际后缀27动作。
- 预算失败枝 `220b803221ce17be7193`：第19步 `go to bathtubbasin 1`，之后在柜子、水槽、浴盆之间继续走动，最后第50步 `go to sinkbasin 1`；端点 `local_step_limit,y=0,raw_env_done=false,local_step_limit_reached=true`。实际后缀32动作，已观察完原L50预算。

这是**真实观察到的原任务完整1/0差异**，而非成功与被弃的祖先配对；两首动作都合法且产生反馈。它允许定位候选动作/续路差异，尤其是成功枝后半段的寻找、拿取、清洗、放置链。但27/32步内还发生许多不同决策，不能据此断言 `go to countertop 1` 本身的净因果价值高于去浴盆；成功枝前段同样存在大量空走，不宜将整条成功路线当最优示范。此节点未来12步内两路都未成功，因此它提供L50差异，不提供此节点的h12 mixed。

### 例2：同SoapBar403，另一个seed的h12差异，负枝仍可能以后成功

seed20261129，D3_1B，confirm第188行，unit=`68ea202ac17a4973fe2c58a6d655bd2aec363461638ec1345e9fbcf29241c117`。共同前缀为 `go to sinkbasin 1 → go to countertop 1 → go to bathtubbasin 1 → go to sinkbasin 2 → go to cabinet 1 → open cabinet 1`（深度6）。

- 成功枝 `f99e966575c8272f35d7` 首动作 `go to sinkbasin 1`，未来12步内经garbagecan取soapbar2、清洗、放cabinet1，第18步真实成功。
- 另一枝 `1b1aa1a8a4f49e5faa91` 首动作 `go to countertop 1`，实跑未来12动作至第18步，期间打开cabinet2为空并在水槽间移动，末端 `horizon,y=0,raw_env_done=false`。

这是合法的“12步内完成”1/0对；负枝尚未到原L50且未原生终局，所以对最终任务目标仍删失。不能将其提升为最终失败标签。两seed同题不能当两个独立场景支持，也不能拿h12例子补强L50证据数量。

### 例3：N_X也有不同续路；短循环未跑完不应伪作失败

任务 `train/pick_two_obj_and_place-HandTowel-None-Toilet-409/trial_T20190909_081043_762420`，seed20261130，N_X，confirm第55行，unit=`2ae9e14a4bbe2ec24cf8bfb65ec6b58a814d5fd333b17990bc41a78f2a85f6fa`。共同7步前缀已经拿到handtowel1，最后为 `go to drawer 2 → open drawer 2`。

- 成功枝 `4361ee1939213d288414` 下一步 `go to drawer 3`，后续虽有空走/INVALID，但最终第34步放第一条、35–38步拿第二条并放入toilet，真实成功。
- 枝 `88a6c42aa55475e40f95` 下一步 `go to handtowelholder 2`，之后连续3次 `INVALID`，第11步 `public_cycle,y=0,raw_env_done=false` 停止，仅观察4步后缀。

这是不同合法首动作后的宽观察对照，能说明根重试基线也会生成同历史不同续路。负枝未跑满h12或原L50，均应删失；不得将“success vs 4步cycle”伪造成完整最终成败组。它仍可提供局部非法动作反馈，但不能把去handtowelholder这个合法首动作直接标为最终坏动作。

## GRPO 解释：标签与估计器必须分开

有限 h12 标签可以完全正确，而基于它们拼出的梯度估计仍有偏差。这不是同一个问题：标签描述已观察路径的有限视界结果；估计器还要求与既定策略、组结构、采样概率、停止规则和 Token 账本一致。

冻结旧 runner 在第一个 child 成功后跳过第二个 child，在整题首次成功后停止；有些 child 还因 E 不足未跑满 h12。它系统性缺少“已经成功后，固定组中剩余成员本来会得到什么”的结果。因此不能从这些存档恢复固定 G 的全对/混合/全错分布。没有第二条成功叶，不表示原策略无法在同节点再次成功。

多个前缀可共享同一成功叶；一条成功路径可制造许多祖先 mixed 组。它们不能累加为相同数量的独立训练样本、独立成功发现或独立有效梯度。在新协议定义的等权中心化 E0 中，共享生成前缀的优势系数会抵消，后缀间协方差与选点偏差仍影响真实梯度误差。mixed 只说明某个已定义组的中心化奖励不全为0；不证明梯度更准确、更有泛化价值或每 Token 更有效。

这里还要区分**相同动作文本历史**与**同一个被共享的生成事件**：独立根重试可能生成相同规范化 actions，却具有不同 Thought/Token 和生成事件；真正fork也会复制已有前缀。当前去重是为了避免重复计算语义证据，不是已恢复梯度事件ID，不能凭精确动作前缀就计算新协议的 `c_e` 或非零系数 Token 比例。

旧数据缺原始 Thought/Action 生成 Token IDs、逐 Token 行为 log-prob、逐动作采样/O 来源和完整事件时序。即使账本存在某些汇总模型成本，也不能从规范化 actions 重建所有生成事件、被丢弃提案和各叶的损失 Token。由此既不能诚实复算新协议的 E0 精确 Token 梯度与 `Risk_m`，也不能把旧 E=live+spec 的结果称为等 `train_gen_tokens` 对照。

## 后续训练的数据边界

当前轨迹可用于核查：是否确有相同历史下的不同动作与不同结果、哪些短期可辨对照值得新协议继续采集。成功路径也可成为带来源的动作/轨迹示例；候选偏好对必须标注“h12 内完成”或“最终存档观察对照”的目标，不能静默把被弃支、短循环和资源截断改成最终失败。SFT 或偏好训练是否有收益，需要独立验证，不由本轮候选对数量决定。

成功长轨迹同样可能包含 `INVALID` 和大量空转，成功标签不证明每一步都是优质动作，不能把整段成功轨迹SFT当作已验收方案。`INVALID` 是动作归一化后的占位符，原始无效输出文本未保存，不能把字面 `INVALID` 当自然Actor输出的拒绝样本。现有日志可在重建、筛选与来源核查后构造动作级监督候选，但这不等于恢复原 Thought/Token GRPO 批。

confirm90 已经被逐题审阅并用于提出后续想法；若后续用其轨迹训练，应明确改作已暴露训练材料。它不能继续承担新方法的独立 holdout。未来真实训练终测须使用未暴露且按 scene_group 隔离的资料；不能只换 task ID 后复用已暴露场景。当前审计没有打开任何额外 sealed 任务。

最小补采方向已由联合 GRPO 协议覆盖：在训练侧预先锁定节点/树形与完整 G，自然 Actor 独立续写至原生终局或根深度 L=50；禁止成功即停、O、弃支与中途挂起，记录原始 Token/行为概率/生成事件/完整成本，另用真实梯度误差检验 mixed 是否有用。本审计不重复起草或启动另一套补采实验。

## ARS 标准11类统计谬误检查

按已读 `ars/experiment-agent/references/statistical_interpretation_guide.md` 的标准类型逐项检查（11/11 checked）。下表说明适用性与已采用的解释限制，不表示偏差已经消除；本次不新增 p 值、置信区间或训练效果推断。

|类型|本次适用性与限制|
|---|---|
|Simpson's Paradox|臂总体候选数可能受题型组成影响；不据总量声称每类任务均更优。|
|Ecological Fallacy|组数或臂均值不能推出每个动作、节点或训练样本都更有价值。|
|Berkson's Paradox|按有成功/mixed/完整h12选组属于结果与存活条件化，不外推自然节点总体。|
|Collider Bias|成功与策略共同决定停止和后续可见性；完整续路子集不是随机公平子试验。|
|Base Rate Neglect|同时给episode/task/scene支持与删失分母，不只展示成功对。|
|Regression to the Mean|没有旧新方法干预比较，不将挑出的失败例子作为改善证据。|
|Survivorship Bias|未满12与提前弃支保留删失，maximal路径选择明确披露。|
|Look-Elsewhere Effect|任务视界取原L50，短程h只取旧12，四个层次完整报告，不用最有利结果取代目标。|
|Garden of Forking Paths|定义在新增计算前落盘，但整个追加仍为后验分析，不称预注册。|
|Correlation != Causation|续路成败差异不等于首动作因果优势，更不等于训练收益。|
|Reverse Causality|成功会停止搜索并改变可观测叶子及mixed数量，不能把结果产生的少采样反向解释为机制效果。|

## 学习入口

核心概念是**删失不等于任务预算内失败；深度d处剩余步数是L-d；同一成功叶在多个祖先重复配对不等于独立GRPO组**。代码入口为冻结 `tree_runner.py::_suffix/_fork/_local_reason` 与 `env_adapter.py::SealedEvaluator.evaluate_explored`。一个小练习：在根深度30的同前缀，A未来8步成功，B未来20步均未成功且触发local limit，C未来4步被弃；分别预测原L50与h12标签，计算各自剩余预算，并解释为何不能把A向十个祖先复制后称十个独立GRPO成功组。用户尚未完成该练习或复述，本轮只能记为接触到的知识。
