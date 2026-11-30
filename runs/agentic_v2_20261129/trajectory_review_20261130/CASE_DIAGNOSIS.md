# Agentic ALFWorld V2：五道题的逐分支轨迹诊断

## 材料与证据边界

- Material Passport：`artifact_type=case_diagnosis`；`Origin Skill=academic-research-suite / experiment-agent`；`Mode=validate（案例诊断）`；`Origin Date=2026-11-30 (Asia/Shanghai)`；`Version Label=v1.0`；`work_date=2026-11-30 (Asia/Shanghai)`；`Verification Status=ANALYZED`；`scope=5 个有目的选取的 confirm_v2 task-seed 案例`；`execution=只读分析，未重跑模型、环境或实验，未修改生产代码`。
- 唯一逐步证据源：`runs/agentic_v2_20261129/results_dev_dual_v2_20261130/confirm_v2/episodes.jsonl`。下文行号为从 1 开始的物理行号。已有分析仅用于候选检索，列出的关键动作、观察、分支停止原因均回查原始 JSONL。
- 表内“步”是所列 **branch 的根到叶完整路径中的动作序号**，`actions[t-1]` 对应 `steps[t].obs`；它不是 episode 全局交互序号。不同分支包含重复共享前缀，不能直接相加成实际开销，也不能跨分支拼成连续经历。
- `E=live_steps+spec_steps` 是实际计费交互；本批 `E_limit=160`、路径步长上限 `L=50`。恢复重放 `P` 另记。成功路径长 18 不等于整题只花 18；失败 E=160 也不表示单一路径走了 160 步。
- `INVALID` 是日志已记录的动作，观察为 `Nothing happens.`。本材料不包含原始未解析输出，不能将它进一步还原为“想把什么放进什么”“某个具体命令写错”等意图。未读取 `events.jsonl`，也无逐步 controller 理由或算子 O 精确来源，因此不编造控制器内心理由、fork 精确时刻或全局分支调度先后。
- 本文的“事实”可由上述日志直接复核；“解释”是现象层面的诊断。成功对照展示存在一条实际成功续路，**不保证把失败臂的弃枝动作改成 continue 就会生成相同续路**，也不据此证明某个机制的因果贡献。

配套材料：[案例索引](CASES.md)、[完整选中原始记录](selected_traces.json)、[可切换题目/五臂/分支的轨迹浏览器](trace_browser.html)。本报告提供关键动作与反馈原文，浏览器保留每条分支的完整路径。

## 配对结果索引

五例均为 `seed=20261130`。单元格为 `Y_commit / 实际 E（来源行）`；各臂名按原始记录保留。

|案例|N_X|H4|D3_1B（主臂）|D_no_fork（消融）|T_rule|
|---|---|---|---|---|---|
|1 灯下看铅笔|1 / 62（389）|1 / 112（159）|0 / 160（385）|0 / 160（611）|1 / 154（615）|
|2 两条手巾放马桶|1 / 55（55）|1 / 59（59）|1 / 67（285）|0 / 160（728）|1 / 55（732）|
|3 加热马克杯放咖啡机|0 / 160（835）|1 / 135（388）|0 / 160（614）|0 / 160（609）|0 / 160（162）|
|4 冷却马克杯放架子|0 / 160（807）|0 / 160（360）|0 / 160（803）|0 / 160（130）|0 / 160（134）|
|5 信用卡放书桌|0 / 160（743）|0 / 160（747）|1 / 111（74）|0 / 160（300）|0 / 160（70）|

## 1．灯下看铅笔：取得目标物后，三步前缀被反复放弃

原题：`look at pencil under the desklamp.`（拿着铅笔到台灯下观察。）

`task_id=train/look_at_obj_in_light-Pencil-None-DeskLamp-302/trial_T20190909_231416_306847`。

- 聚焦失败消融：D_no_fork，行 611，unit `8b9f60c0c7531c788ebd7c384b1eb71b3e90d4307dcb7a00829edbb2fac2c2a1`；E=160（live=160，spec=0，P=0），整题 `exploration_exhausted`。
- 对照：N_X，行 389，unit `2d736fc5f7d36fccaf38f128dc95dde80d427b0833f2665c41bb511d9697df31`；E=62（live=62，spec=0，P=0），整题成功。
- 两臂都有 branch `edcd996b8e9962c1fc7c`：D_no_fork 路径长 3、`abandon_branch`；N_X 路径长 12、`public_success`。

|臂 / 局部步|动作原文|动作后观察原文|
|---|---|---|
|两臂 1|`go to desk 1`|`You arrive at desk 1. On the desk 1, you see a alarmclock 1, a book 3, a laptop 1, a pen 2, a pen 1, and a pencil 3.`|
|两臂 2|`take pencil 3 from desk 1`|`You pick up the pencil 3 from the desk 1.`|
|两臂 3|`examine pencil 3`|`There's nothing special about pencil 3.`|
|N_X 10|`go to sidetable 2`|`You arrive at sidetable 2. On the sidetable 2, you see a desklamp 1, and a pencil 1.`|
|N_X 12|`use desklamp 1`|`You turn on the desklamp 1.`|

**事实：**D_no_fork 的 38 个分支记录中，26 个 `actions` 恰好完全等于上表前 3 步，且这 26 条记录均以 `abandon_branch` 结束；整题 abandon 计数为 37。这里的 26 是分支记录数，不是从其他分支累计出来的相同状态访问次数。N_X 的对应分支从相同三步前缀继续，最后 `raw_env_done=true`、成功。

**解释：**`There's nothing special...` 是普通检查反馈，目标物已经拿到；本题的明显断点是尚未完成“寻找/使用灯”的阶段，分支就被反复截断。该前缀存在日志中实际观察到的成功续路，可作为“弃枝可能过早”的具体证据。不能推断控制器把该句理解成了失败，也不能声称不弃枝必胜。

**主臂对照：**这不是 D3 的 26 次弃枝统计。主臂 D3_1B 行 385、unit `3efd1c7d979461f33240728edffa650cde6ab6c51d00b524740be213aacbb741` 也失败（E=160，live=113、spec=47，abandon=15、fork=3）；只有 3 条记录恰为这三步且弃枝，另有更长探索。H4 行 159 成功，不能把 D_no_fork 的具体分支频次移到 D3。

## 2．两条手巾放马桶：第一条刚放好，分支结束

原题：`find two handtowel and put them in toilet.`（找到两条手巾，均放到马桶。）

`task_id=train/pick_two_obj_and_place-HandTowel-None-Toilet-409/trial_T20190909_081043_762420`。

- 聚焦失败消融：D_no_fork，行 728，unit `42f49c2a18e0d73ab06490375bd459c174516103bb626124aca6df9403c411eb`；E=160（live=160，spec=0，P=0），整题 `exploration_exhausted`。
- 成功对照：N_X，行 55，unit `2ae9e14a4bbe2ec24cf8bfb65ec6b58a814d5fd333b17990bc41a78f2a85f6fa`；E=55（live=55，spec=0，P=0）。
- 共同 branch `4361ee1939213d288414`：D_no_fork 长 34、`abandon_branch`；N_X 长 38、`public_success`。两条记录的前 34 个 actions 和前 35 个 steps（含初始观测）完全相等。

|臂 / 局部步|动作原文|动作后观察原文|
|---|---|---|
|两臂 2|`take handtowel 1 from handtowelholder 1`|`You pick up the handtowel 1 from the handtowelholder 1.`|
|两臂 34|`move handtowel 1 to toilet 1`|`You move the handtowel 1 to the toilet 1.`|
|N_X 35|`go to handtowelholder 2`|`You arrive at handtowelholder 2. On the handtowelholder 2, you see a handtowel 2.`|
|N_X 36|`take handtowel 2 from handtowelholder 2`|`You pick up the handtowel 2 from the handtowelholder 2.`|
|N_X 37|`go to toilet 1`|`You arrive at toilet 1. On the toilet 1, you see a handtowel 1.`|
|N_X 38|`move handtowel 2 to toilet 1`|`You move the handtowel 2 to the toilet 1.`|

**事实：**两臂此前路径并不高效：手持第一条手巾时，多次往返 holder 2 / drawer 3、出现 `INVALID`，直到第 34 步才放好第一条。失败消融恰好在这个有进展的状态弃枝。N_X 的同一前缀再走 4 步完成第二条，最后 `raw_env_done=true`。

**解释：**这是多物体任务中“前面长时间停滞”与“刚完成一个子目标”需要区分的具体例子；可怀疑弃枝信号没有及时反映刚发生的有效进展。没有 controller 事件，不能断言它依据了哪个停滞特征。

**主臂对照：**D3_1B 行 285、unit `c7cc8122ebee9a9c7d01beba28e53ed80119b655f80e8d244d03b23d66403f9d` 成功，E=67（live=39、spec=28），abandon=0、fork=2，成功 branch `682bcd3cc5f682d685eb` 长 38。H4 也成功。这一例是 D_no_fork 消融的失败，不能概括成“D3 把放好第一条后的轨迹剪掉了”。

## 3．加热马克杯放咖啡机：已经加热成功，仍反复加热

原题：`heat some mug and put it in coffeemachine.`（将马克杯加热，再放到咖啡机。）

`task_id=train/pick_heat_then_place_in_recep-Mug-None-CoffeeMachine-7/trial_T20190908_134328_888805`。

- 主臂失败：D3_1B，行 614，unit `7f3f041fdbf72a066b257876b9e8e5c33bf9ba17d1cd2f9785cd2a9d11e043bc`；E=160（live=93、spec=67，P=103），abandon=0、fork=4；整题 `exploration_exhausted`。
- 展示失败 branch `1001ac6bf08bf1ad7467`：路径长 50、`local_step_limit`，分支 y=0；它不是最终 committed branch。
- 成功对照：H4，行 388，unit `6fac63026972dd9573e7c13df23c23e7e51b4a41e05fe9e9e1a552ec3ea60c9e`；E=135（live=59、spec=76，P=241），成功 branch `d116e559bad3a2892220` 长 35。

|臂 / 局部步|动作原文|动作后观察原文|
|---|---|---|
|D3 26|`take mug 1 from coffeemachine 1`|`You pick up the mug 1 from the coffeemachine 1.`|
|D3 30|`heat mug 1 with microwave 1`|`You heat the mug 1 using the microwave 1.`|
|D3 45|`heat mug 1 with microwave 1`|`You heat the mug 1 using the microwave 1.`|
|D3 48|`move mug 1 to microwave 1`|`You move the mug 1 to the microwave 1.`|
|H4 32|`go to coffeemachine 1`|`You arrive at coffeemachine 1. On the coffeemachine 1, you see nothing.`|
|H4 35|`move mug 1 to coffeemachine 1`|`You move the mug 1 to the coffeemachine 1.`|

**事实：**D3 展示路径在第 30、33、35、37、39、41、43、45 步均记录了成功加热观察，中间夹着 `INVALID`。第 48 步又把杯子放进微波炉，第 49–50 步均 `INVALID`。终点 `done=true`，但 `raw_env_done=false`、`local_step_limit_reached=true`，是达到 L=50，不是完成任务。另一条 D3 branch `2fe2dac7134bd13289f0` 长 42，虽第 39 步已回咖啡机，第 40–42 步仍连续 `INVALID`，以 `public_cycle` 结束。

H4 的成功路径也不流畅：第 16、18、21、23、26、28、31 步反复成功加热，第 32 步才离开去咖啡机，随后两个 `INVALID`，第 35 步正确放置后 `raw_env_done=true`。

**解释：**本题不是“模型无法执行加热”，加热动作与反馈都已存在；可见瓶颈是加热子目标完成后，没有稳定转入最终放置，并伴随重复动作/无效动作。主臂此题 abandon=0，不能用“过早弃枝”解释这一次失败。H4 只是在本次路径中最终越过了这个断点；不能据单例断言其整体规划能力更强。

## 4．冷却马克杯放架子：丢失目标物持有状态，并出现错物体续路

原题：`cool some mug and put it in shelf.`（冷却马克杯，再放到架子。）

`task_id=train/pick_cool_then_place_in_recep-Mug-None-Shelf-7/trial_T20190908_193015_839594`。

- 主臂：D3_1B，行 803，unit `af840e578cedb7cc8d434989f6fdc35b53e5e0eeca9b6664532255422f218512`；E=160（live=97、spec=63，P=158），整题 `exploration_exhausted`。
- 主展示 branch `22f630329676c89f9992`，长 21、`public_cycle`。附看另一独立 branch `521683cf066d17f1793e`，长 49、`abandon_branch`。
- 五臂全败且均 E=160；对照 N_X 行 807，unit `350a029a9870730e68602457beff937bc876207b036f7be1add0473ba7fd01f0`；H4 行 360，unit `8748edd3d54a3c059b77662222eec5d31080ef0b9c2c2c1249359dd7a3c851b9`。

|D3 branch / 局部步|动作原文|动作后观察原文|
|---|---|---|
|`22f630...` 13|`take mug 1 from cabinet 2`|`You pick up the mug 1 from the cabinet 2.`|
|`22f630...` 15|`move mug 1 to sinkbasin 1`|`You move the mug 1 to the sinkbasin 1.`|
|`22f630...` 19–21（每一步）|`INVALID`|`Nothing happens.`|
|`521683...` 45|`take cup 1 from shelf 2`|`You pick up the cup 1 from the shelf 2.`|
|`521683...` 47|`cool cup 1 with fridge 1`|`You cool the cup 1 using the fridge 1.`|
|`521683...` 49|`move cup 1 to shelf 1`|`You move the cup 1 to the shelf 1.`|

**事实：**主展示分支第 15 步把目标 mug 留在水槽；第 17 步到冰箱、第 18 步开冰箱，此后连续 3 步 `INVALID`。第 15 步 admissible 有 `take mug 1 from sinkbasin 1`；第 18 步 admissible 不含任何 `cool mug...`，与没有拿回 mug 的动作历史一致。N_X branch `bd1fb34bde3eb3583b9a`、H4 branch `6d3596d79a5beb1eebb3`、T_rule branch `bd1fb34bde3eb3583b9a` 也记录相同的第 13 步拿 mug、第 15 步放水槽、第 18 步开冰箱、第 19–21 步无效动作（各分支长 21、`public_cycle`）；D_no_fork 相同前缀在第 20 步弃枝。

另一条 D3 分支确实完成了“拿起→冷却→放架子”，但对象是 `cup 1` 而不是题目指定的 `mug`，第 49 步 `raw_env_done=false`。这两条分支是不同路径，不能讲成“一条轨迹把 mug 变成 cup”，也不能把 cup 的正确操作当作任务接近完成。

**解释：**这道题展示了跨臂共同出现的目标物持有状态维护与目标对象约束问题。日志可证明“放下后未取回”和“另一条路对 cup 操作”，不能直接证明是遗忘、词义混淆还是模型原本采用了错误计划。五臂都失败，不能把整题仅归因于 D3 控制器。

## 5．信用卡放书桌：基线拿到卡后卡住，主臂有一路最终完成

原题：`put some creditcard on desk.`（将信用卡放到书桌。）

`task_id=train/pick_and_place_simple-CreditCard-None-Desk-307/trial_T20190907_143724_810881`。

- 主臂成功：D3_1B，行 74，unit `231542f8326ec8884a12a39bd41ece0d53261008e06f7086d37bc74c0e769bbd`；E=111（live=32、spec=79，P=40），abandon=1、fork=4；成功 branch `8ed2671df29404e14d72` 长 18、`public_success`。
- N_X 失败：行 743，unit `39d18c1bf90d662e162d94841e0fe810f223b6426a3ac04294daccee58d7fda3`；E=160（live=160、spec=0，P=0），展示 branch `4bfa2dafcae9302c63ca` 长 14、`public_cycle`，整题 `exploration_exhausted`。
- H4 行 747、unit `a3aeaba1d817fdfc89321f76d78f8f443c2ce3b4242fe5becc9f7ed0258d0b96` 也失败，E=160；D_no_fork、T_rule 均失败。

|臂 / 局部步|动作原文|动作后观察原文|
|---|---|---|
|N_X 11|`take creditcard 1 from sidetable 1`|`You pick up the creditcard 1 from the sidetable 1.`|
|N_X 12–14（每一步）|`INVALID`|`Nothing happens.`|
|D3 15|`go to sidetable 1`|`You arrive at sidetable 1. On the sidetable 1, you see a cd 3, a creditcard 1, a desklamp 1, a keychain 3, and a keychain 2.`|
|D3 16|`take creditcard 1 from sidetable 1`|`You pick up the creditcard 1 from the sidetable 1.`|
|D3 17|`go to desk 1`|`You arrive at desk 1. On the desk 1, you see a bowl 2, a bowl 1, a cd 2, a cellphone 1, a pen 2, a remotecontrol 3, a remotecontrol 2, and a remotecontrol 1.`|
|D3 18|`move creditcard 1 to desk 1`|`You move the creditcard 1 to the desk 1.`|

**事实：**N_X 多条分支已找到并拿起信用卡，但之后连续无效动作、结束于 `public_cycle`。H4 branch `2e6ea9275c2483ec06dc` 长 13，在第 10 步拿起卡后，第 11–13 步也均 `INVALID`。D3 展示的成功路径此前还在第 11–13 步拿起 `cd 2` 并放到 desk 1，这不满足信用卡目标；同一路径随后取卡并正确放置，第 18 步 `raw_env_done=true`。

**解释：**这是保留反向案例所必需的证据：D3 在本题确实找到并提交了成功替代路径，其他四臂在本次 task-seed 中均未成功。成功路径自身也先做过目标无关操作；不能把最终成功改写成模型从一开始就理解正确。没有事件与候选来源记录，不能断言哪个 fork 或算子 O 导致了救回，也不能由此证明 controller 净因果收益。

## 本次诊断能够说明什么

这五例把断点落到了具体状态：取得物体后早弃、完成第一个子目标后弃枝、已加热却不转入放置、把目标物放下后未取回、对错误对象执行正确操作，以及偶尔出现一条最终完成的替代路径。它们足以支持逐题排查，不代表各类问题在全体确认集中的占比或方法总体优劣；本文不重新进行总体统计或实验设计。

11 项案例级风险检查，未替代总体报告的统计谬误扫描：①目的抽样已说明，不能外推频率；②task-seed 配对明确；③主臂与消融未混称；④事实与因果推断分开；⑤保留 D3 成功反例，避免只挑失败；⑥多路径共享前缀未当独立样本或累计预算；⑦Y_commit 与单分支结果区分；⑧局部 done 与 raw_env_done/步长上限区分；⑨E 与恢复 P 分列；⑩未知 controller 理由、O 来源及原始 INVALID 意图明确留空；⑪未做新增显著性检验、未由单例宣称普遍效应。所有结论状态均为 ANALYZED，未重新运行实验进行反事实验证。
