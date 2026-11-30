# 实验状态

## 最新：GRPO 树状采样离线信息量 Pilot 单阶段验收通过并挂入新机队列（2026-11-30 16:06，北京时间）

- **用户询问 V3 后的实时只读复查（2026-11-30 17:41，北京时间）**：新机监督器38644命令绑定本轮Pilot计划，真实存活且持有队列锁，状态仍为 `waiting`、`jobs=[]`，未派发worker或持有GPU UUID锁；四卡均存在外部计算进程，空闲显存约45,019–48,971MiB，未达到65,536MiB准入。发布源码/权限与历史STOP复核未变。旧机未发现 `agentic_grpo_info*` run目录或对应runner进程，两卡均忙。本轮只检查状态，未启动/停止实验；新证据 `runs/agentic_grpo_info_20261130/v3_status_user_check_20261130_b.json` 与 `v3_old_status_user_check_20261130_b.json`。
- **代码审查、修复与全量验收（GPT High `effort=high`）**：完成独立包 `w2s/agentic_grpo_info/` 与 `scripts/agentic_grpo_info_queue.py` 实现及协调者审查后的 4 项修订（`ActionNormalizer` 纯格式规范化、`HFController` 贪心解码+`HT` 精简候选+确定性解析回退、`GradientEvaluator` `logits_to_keep`+非重入 `gradient_checkpointing`、`protocol.py` MILP 目标序改为 `maximize_Main_K → maximize_Pilot_K → minimize_scene_intersection`）。本地 UTF-8 全仓 **`767 passed, 12 platform-skipped, 0 failed`**（新增 50 项）；新机 `:34591` Linux CPU **`351 passed, 0 failed, 0 skipped`**；真实 `train_smoke` 1,388 次池映射恒为 `1`、50 步完整无早停；远端微型 CPU Qwen3 `gradient_checkpointing` 最大梯度误差 `0.0`，`B=0` 零策略漂移。
- **前置取证结论（`prereq_forensics_v4.json`, `gate_passed=true`）**：
  - 精确 MILP 在 `train_dev`（共 16 场景组）上锁定 **`K_main = 16`（24 题）、`K_pilot = 12`（12 题，零 `task_id` 重叠）**，零接触剩余 `train_sealed`；
  - 彻底查明 V2 三个无 `put` 成功任务属官方冻结 `.tw-pddl` 初态重复 `inReceptacle` 编译与 `PickupObject` 仅删所选来源关系的组合（官方 walkthrough 亦无 `put`），六类 `train_smoke` 实测首次 `raw_env_done` 即终局吸收态；正式接受官方冻结 PDDL `raw_env_done == won` 为唯一基准奖励语义，选入 36 题中 12 题附注初态重复包含描述性脚注。
- **不可变发布与 Pilot 队列挂载（`2026-11-30 16:05:44` 北京时间复核）**：
  - 不可变发布：`/root/data2/w2s_mvp/releases/agentic_grpo_info_20261130_v1`（135 文件 `0444/0555`）；冻结子集 `/root/data2/w2s_mvp/data/alfworld/manifests_grpo_info_20261130/{pilot_12.json,main_24.json}`；
  - 独立 Run：`/root/data2/w2s_mvp/runs/agentic_grpo_info_pilot_20261130_v1`（固定 224 项 SHA-256 资产；`stage=pilot_grpo_info`, **`auto_main=false`**, `iteration_no_idle_wait=true`, `max_parallel_gpus=4`, `min_free_mib=65536`, `confirm_delay_seconds=3`）；
  - 守护监督器 **`PID 38644`** 存活并持有队列锁，状态 `waiting / jobs=[]`，21 份历史 `STOP` 全保留，未向外部进程发信号。当前 4 卡均被他人外部 `ray::WorkerDict`（`PID 58844–58847`）占用，排队等待时长未知；4 卡并发暂估纯运行 **`11.9–23.9 小时`**（基于历史 `32.4 tok/s`，未含排队及未标定反向/控制开销，少于 4 卡则相应拉长），Pilot 结束后停在 `awaiting_review`，**绝不自动启动主 24 题**。证据：`runs/agentic_grpo_info_20261130/{gpt_task2_receipt_final.md,launch_receipt.json,prereq_forensics_v4.json,linux_cpu_validation.json}`。

## 最新：同节点续路成败差异审计，明确用于执行器训练（2026-11-30，北京时间）

- 用户将“更多节点信息”明确为同一节点多条续路的成败差异，目标为执行器学习更好的动作与续路。按当前 GRPO 采样效率研究方向，对既有 confirm 900 条记录做后验探索性分析；未运行模型或环境、未补采、未训练、未改生产代码或队列。覆盖量与多动作反馈数不能代替本次结果差异指标。
- 先按 task×seed×arm×精确动作前缀分组，核对公共历史；7,220 条存档分支去重为 6,271 条动作路径，再排除 1,328 条严格祖先，保留 4,943 条最大已观察路径。原 y=0 只表示封存端点尚未成功，不统一作最终失败。主层使用原根深度 L=50：真实成功为1，实际到达50步且 local limit 仍未成功为0，其余提前停止为删失；深度 d 的剩余预算为50-d。h12仅辅助，原生终局与宽口径存档对照另列，全部定义均非预注册。
- 原任务 L50 同节点成败对照节点数（全部首动作，含根）及任务支持：N_X=9/3题，T_rule=20/6题，H4=17/3题，D3_1B=25/2题，D_no_fork=7/1题。合法且非空反馈首动作版分别9/19/17/24/7；D3非根22组仍仅2题/2场景，不同合法首动作的L50成败组仅1组。D3宽口径339个成功/存档未成功节点不能当339个最终失败对；h12有效首动作mixed为D3=31、H4=42、N_X=33。节点多重嵌套、共用成功叶，组数不是独立样本数，不能由25>17裁定D3更优。
- 完整例证：SoapBar→Cabinet403、seed20261130，D3共同前18步后，一路27步续路在根深度45成功，另一路32步续路走满根深度50未成功（同源行194，两个完整branch可追溯）。这是原预算内的真实观察结果差异，不证明首动作净因果优势。另保留h12与成功/提前弃支的完整原文对照，共4例。
- 训练边界：431个成功episode均只存1条成功叶；首次成功即停、O受控选择、弃支及中途挂起使固定G完整自然采样组无法恢复。日志缺原始Thought/Token、逐Token行为概率、生成事件及O来源，不能直接重建规范on-policy GRPO批、共享Token系数或新协议Risk_m。已有轨迹可作为候选监督与诊断证据，不能证明训练收益；confirm90已暴露，若未来用于训练须重划独立且场景隔离的终测。既有GRPO离线信息量协议仍待用户授权，本审计未启动该协议。
- 产物统一在 `runs/agentic_v2_20261129/executor_training_signal_20261130/`：计划、分析/独立核验脚本、SUMMARY/GROUPS/EXCLUDED_ANCESTORS/EXAMPLES与验证收据。独立核对27,455组、66,726个h12窗口、88,946个最大端点引用、4例完整动作/观察，并从原始记录重算有效首动作及两层mixed/不同首动作标记；源SHA未变。真实Edge离线通过16个筛选状态的五臂数值、中文与案例折叠；内嵌页 `v2-training-signals-20261130-1189a253.html`（182,184字节）。这是ANALYZED记录审计，不等于真实训练验收。
- 接触到的知识：删失与预算内失败不同，多个祖先对照可共用一条成功续路，mixed不等于更准确的梯度。关键入口为冻结 `tree_runner.py::_fork/_suffix/_local_reason`；小练习见科研审查。用户尚无实际练习或复述，不记为独立掌握；普通任务完成不触发Word收工归档。

## 最新：研究目标转向 GRPO 树状采样效率，离线信息量对比协议定稿待审（2026-11-30 13:40，北京时间）

- **目标纠偏与 P1 暂停**：用户明确指示核心目标回归**提高 Agentic ALFWorld 上 GRPO 的采样效率**（以训练生成 Token 对齐，通过树状采样在相同预算下获得更高训练信息量与有效梯度信号，正确率不再是唯一判据），并优先推进**不训练的离线信息量对比**。原推理期 P1 方案（`docs/AGENTIC_P1_CAPABILITY_AND_D2_PROTOCOL_20261130.md`）已暂停（未实现、未部署、未排队）。
- **两轮 Coordinator ↔ GPT Ultra（`effort=ultra`）设计攻防定稿**：最终联合协议写入 `docs/AGENTIC_GRPO_TREE_OFFLINE_INFO_PROTOCOL_20261130.md`（过程记录见 `runs/agentic_grpo_info_20261130/`）：
  - **主指标**：摒弃易刷分的 `mixed_rate` 与梯度范数，采用冻结 `Qwen3-8B` + LoRA（`rank=8, q/v, Kaiming-A, B=0` 零策略漂移，仅测全部 `B` 参数 FP32 精确上升梯度）相对**独立双参考 `μ̂_A, μ̂_B`** 的无偏真实梯度 MSE（`Risk_m`）及偏差²/方差分解，兼报标准差归一化 GRPO 敏感性与完整产量/唯一 Token 诊断；
  - **核心臂（6+1）**：`I4 (Ind_GRPO)`、`I8`（同源无新增 decode 重组校准）、`F (Tree_Fixed d=16)`、`R (Tree_Random)`、`T (Tree_TokenEntropy, 零额外 decode)`、`A (Tree_ActionEntropy, probe 全计费)`、`P (Tree_LLM_Pivot)`；Pilot 另含 `P+Y`、`HT+Y / HT-blind`（正概率选点 + 全新 `k=4` 续写 + Horvitz-Thompson 无偏 Tree-PG 诊断）与在线首 Token 熵对照；
  - **预算与规模**：全部叶子严格 on-policy 跑至原生终态或绝对 `L=50`（禁用 `O`、早停、`abandon_branch`）；默认共同 `train_gen_tokens` 硬上限 `B_cap` + 共享 `C_max=20,736`（零假填充，主阶段边界 `5.27%`）；仅用 `train_dev` 保护剩余未触碰 `train_sealed`，分 **12 题 × 2 Pilot → 24 题 × 4 全量 `Risk_m`**（`16,384` 平均档）。
- **当前状态**：严格 `DESIGN_ONLY`，尚未修改业务代码、未连接服务器或启动任何 GPU 实验，待用户拍板 3 个默认选项并授权后转交 GPT `high` 实施与验收。

## 最新：以节点信息采集为目标重新分析 V2（2026-11-30，北京时间）

- 用户纠正研究目标为获取更多节点信息。此前主计划及 V2 的预注册主终点是推理期 Y_commit，不能用其结果直接否定节点采集价值。本轮按新目标对全部 confirm 900 条（90 题×2 seeds×5 臂）作后验探索性离线分析；不改旧协议、不启动新模型/模拟器/实验。按 GPT ultra 科研定义、high 工程实现与验收分工完成。
- 指标区分精确历史前缀节点、公开即时响应视图 `(obs, sorted admissible)`、有效公开转移、同前缀至少两种有效动作反馈点和同路径任务里程碑；共享前缀去重，INVALID/空反馈单列，根观测不计新增有效视图。公开视图不是真实环境状态，里程碑不是完整新事实数；冻结 step_digest 含 moves/局部上限，不能直接作信息状态 ID，内部 new_facts 也未当信息增益。
- 原停止规则下每臂180条的均值：有效视图 D3/N_X/H4=`24.01/23.20/23.29`，有效公开转移=`37.99/36.02/37.19`，同前缀多动作反馈点=`3.69/2.12/3.44`，墙钟=`170.1/133.5/148.4 秒`。成功早停使实际E不同；80个全五臂失败且E160的后验困难task-seed中，多动作点为`5.88/3.05/5.65`，转移为`57.86/54.75/56.80`；该结果筛选子集不外推总体。探索性场景簇区间支持继续核查D3相对独立重试的节点反馈增量，但未建立相对H4的稳定数量优势，也未证明任务相关新知识或训练收益。
- 查看首轮数量后单列集合互补敏感性：同task-seed平均D3相对H4独有有效公开转移12.14，H4相对D3独有11.33，共同25.86、并集49.33。数量接近不代表内容相同；两份集合合并消耗两份run预算，不能称固定预算组合收益。原始短后缀无成功不能直接标为失败，无法从本地缺失的事件时序还原同E覆盖曲线或无偏控制价值标签。
- 产物：`runs/agentic_v2_20261129/node_information_analysis_20261130/{METRIC_PLAN.md,SCIENTIFIC_REVIEW.md,analyze_node_information.py,episode_metrics.jsonl,episode_metrics.csv,summary.json,content_overlap.json,node_information.html,verify_outputs.py}`及验证清单。139,613条step摘要复算、900条四核心指标独立重算及源行SHA一致；同臂前缀与44,246次跨臂共同前缀公开视图核验无冲突；真实Edge离线14种筛选状态/精确数值/中文通过。最终内嵌页`v2-node-information-20261130-17af55bd.html`（185,506字节）。状态ANALYZED，不等于训练效果或反事实验证。
- 接触到的知识：历史节点覆盖、公开响应覆盖、任务事实和可训练价值是不同对象；下一步若讨论采集方案，应将去重反馈覆盖与实际资源成本作为采集终点，训练用途另验。用户尚无实操/复述反馈，不记为独立掌握；未触发收工Word归档。

## 最新：五道确认题的具体轨迹抽取与对照诊断（2026-11-30，北京时间）

- 按用户要求，从本地 `confirm_v2/episodes.jsonl` 目的选取 5 个 task-seed 案例，每题保留五臂，共 25 条完整 episode 的全部原始分支、动作、观察与结束标记。抽取逐字段匹配源行并核验原始行 SHA、actions/steps 对齐与源文件未变；产物位于 `runs/agentic_v2_20261129/trajectory_review_20261130/`，含 `CASE_DIAGNOSIS.md`、`CASES.md`、`selected_traces.json`、离线 `trace_browser.html` 和验证清单。
- 离线页面含 282 条完整分支，可切换题目、方法与分支并跳到关键步。真实 Edge 无头浏览器通过 5,215 步动作/观察逐字比对、52 次跳转与中文按钮精确匹配；曾发现新增按钮中文编码异常，已修复并重验。最终内嵌页为 `v2-traces-20261130-9adb2e77.html`（354,321 字节），最终 HTML SHA 及检查结果见 `manifest.json`、`browser_verification.json`。
- 具体断点：Pencil302 的 D_no_fork 将同一三步前缀弃掉 26 条分支记录，而 N_X 从该前缀继续成功；HandTowel409 的 D_no_fork 刚放好第一条即弃枝，N_X 相同前 34 步后再走 4 步成功，主臂 D3 本题成功。两例属于无分叉消融，未将其频次混记到主臂。
- 主臂 Heat Mug→CoffeeMachine7 在 abandon=0 时已多次收到加热成功观察，却未稳定切换到最终放置，并触及局部 50 步上限；Cool Mug→Shelf7 五臂全败，多个臂将 mug 留在水槽后未取回，D3 另一独立分支实际冷却并放置 cup；CreditCard→Desk307 则仅 D3 成功（E=111），保留该反向案例。
- 证据边界：本次为记录分析（ANALYZED），未启动或重跑任何实验、未修改生产代码。分支内步数不是全局探索 E，共享前缀不重复累加；本地缺 events.jsonl 与 INVALID 前的原始生成文本，不能还原控制器理由、精确分叉时序或具体无效指令意图。目的选例不外推问题占比，也不证明强制 continue 必然成功或控制器净因果收益。
- 接触到的知识：局部路径上限 L、实际探索预算 E 与恢复重放 P 是不同口径；成功续路证明前缀可延续，不证明失败臂继续就会生成同一路径。尚无用户练习或复述反馈，不记为已独立掌握；普通任务完成不触发收工 Word 归档。

## 最新：Agentic ALFWorld V2 全量完成（1,098 ep）、复算分析与 GPT Ultra 战略评审定稿（2026-11-30 12:15，北京时间）

- **全量运行完结与协议验收**：新机 `:34591` 独立运行 `/root/data2/w2s_mvp/runs/agentic_v2_20261129_dev_dual_v2` 三阶段全部完结并通过协议门控（`preflight_v2 30/30`、`dev_v2 168/168` 双卡、`confirm_v2 900/900` 四卡并行，合计 `1,098 ep`，`error=null`，配置 SHA `f9d9b70f...`）。全部 `575` 条失败精确耗尽 `E=160`，`523` 条成功均为 `raw_env_done=true` 且 `selector_regret=0.00%`（注：本地拉取快照未含逐事件 `events.jsonl` 与分片原始 manifest）。
- **核心确认结果（`confirm_v2`：90 题零污染 `train_sealed` × 2 seeds × 5 主臂 = 900 ep）**：
  - `H4` **`51.11%` (`92/180`, wall `148.4s/ep`)** > `D3_1B` `48.33%` (`87/180`, `170.1s/ep`) == `T_rule` `48.33%` (`87/180`, `142.0s/ep`) > `N_X` `47.22%` (`85/180`, `133.5s/ep`) > `D_no_fork` `44.44%` (`80/180`, `169.3s/ep`)；五臂并集 `100/180 (55.56%)`，`80/180` 五臂全败。
  - 51 场景簇 Bootstrap 100k 次 + 精确场景翻转检验：`D3_1B` 相对 `N_X (+1.11 pp)`、`T_rule (0.00 pp)`、`H4 (-2.78 pp, 95% CI [-6.33, +0.61])` 均无显著优势；`H4 − N_X = +3.89 pp` 在聚类 bootstrap 校正区间为正（`[+0.55, +8.52 pp]`），但精确场景翻转 Holm10 `p=0.1406`；`H4 − D_no_fork = +6.67 pp` 双检验均过校正（Holm10 `p=0.0317`）。
- **机制诊断与 GPT Ultra 红队共识**：
  - 过早 `abandon_branch` 确有实锤误伤（`N_X=1, D_no_fork=0` 全部 `6/6` 条存在与成功路径一致的严格前缀被剪，最典型 `Pencil/scene302` 同一 3 步前缀被连续剪 26 次），但 `H4-only` 9 例中有 5 例零弃枝，不能解释全部差距；`H4` 优势来自早分叉（首次中位 `E=8.0 vs 18.5`）、广 `spec` 覆盖（`55.5% vs 43.1%`）、天然多候选与无弃枝的组合。
  - 失败漏斗暴露显著任务阶段断点（`heat` 72/120 拿物后 57 未加热；`pick_two` 122/122 拿首件后 102 未拿次件；`cool` 50/88 未见目标），同时发现 3 个任务共 16 条官方成功缺最终 `put`（敏感性翻转不改排序，但需 P0 静态 PDDL 核查）。
  - **下一步路线（暂未启动，待授权）**：停止直接投入控制器 RL，保留 `H4` 为强基线；优先执行 P0 只读取证（3 任务 PDDL 语义核查 + 剩余 `train_sealed` 严格场景互斥清点），随后在已暴露 `dev_v2_24` 上以紧凑 2×2 能力矩阵（`8B/14B × M0/M1` 确定性公开事实记忆，复用 `8B-H4` 新增 `72 ep`）及可选 `D3-4/D2-exec-4`（`+48 ep`）决定转向路线 II（结构化记忆+`H4`）或路线 I（同 All-In 预算下稀疏强模型接管）。
- **分析产物**：`runs/agentic_v2_20261129/analysis_20261130/{V2_JOINT_ANALYSIS_REPORT_20261130.md,gpt_v2_data_analysis.md,gpt_ultra_strategic_review.md,metrics_digest.json,anytime_curves.png}`。

## 最新：已授权实验迭代免十分钟等待（2026-11-29，北京时间；本地完成，远端未生效）

- 用户明确要求实验迭代期间取消十分钟空等。已将长期规则写入 AGENTS.md，并修订 docs/AGENTIC_V2_OPTIMIZATION_PLAN_20261129.md 及历史队列说明的覆盖关系：已获授权同轮阶段切换/迭代接续可豁免 600 秒时长，保留忙卡/显存检查、UUID 锁、原启动前复查、冻结资产、阶段完整账本和协议验收、全部 STOP 与失败不自动重试；无可运行的已授权任务则让出 GPU。
- GPT（gpt-6.1-sol，high）实现 V2 显式 iteration_no_idle_wait（默认 false），仅影响空闲时长准入，state/admission 留存政策；新增 scripts/agentic_v2_confirm_continuation.py，只承接当前双卡 Dev 完成后的原定 Confirm。接续入口继承源 run 全部 STOP，核验源监督器 PID/启动时刻/命令身份，等待其正常完成 Dev、退出并释放继承队列锁，再按原配置审计全部 Dev 记录。异常失败即停止，不重试。
- 本地相关测试 34 passed（169.64 秒）；含原 V2 管线、双卡 Dev 接续、新 Confirm-only 接续，覆盖免时长、锁占用、忙卡最终检查、STOP、源进程仍在运行/正常退出、配置与账本篡改、源失败及队列竞争异常。此为工程测试，不是实验效果结论。
- 远端连接存在间歇握手、认证与传输超时。已在新机 /root/data2/w2s_mvp 下创建独立 release agentic_v2_20261129_iteration_v1 与 run agentic_v2_20261129_confirm_iteration_v1，部分文件上传后保留。本轮结束远端写入尝试；20:35:39 只读快照显示新 plan/deployment_receipt/acceptance/launch_receipt/switch_receipt 均不存在，未完成远端 CPU 验收、未启动接续器，从未调用启动/切换脚本，未向原监督器或 Dev worker 发信号。当前 Confirm 仍沿用原 600 秒等待，不能声称本次规则已在线生效。
- 该快照原监督器 60251 仍 running/dev_v2，worker 61245/61246 的 PID/启动时刻/命令身份均未变，分别完成 9/84 与 10/84，error=null，共 19/168。源 state 的 gpus 字段是准入时快照，不作为当前显存使用证据。接续待网络恢复后补齐独立部署、通过远端 34 项 CPU 验收，再先启动 waiting_for_dev 接续器，确认其无 GPU 子任务后仅向核验身份的原监督器请求当前阶段后停止；不重启 Dev，不恢复任何旧 STOP。本地证据 runs/agentic_v2_20261129/iteration_remote_final_snapshot.json。
- 接触到的知识：空闲持续时长与实时资源准入是两项独立条件；修改源码不能自动改变已载入代码的监督器。用户未做练习，不标记为已独立掌握。普通任务完成不触发收工 Word 归档。

## 最新：用户人工审核后将V2 Dev改为双卡（2026-11-29 20:11，北京时间）

- 原preflight已于19:41:25完成并通过全部协议门控：30/30、均值149.04秒/episode、峰值reserved48.48GiB。原监督器19:52:33先以GPU3启动单分片Dev；用户随后明确要求利用两卡。19:57左右仅停止身份核验后的原监督器1838与Dev worker52846，原run保留STOP、单卡1条完整episode及所有日志，该条不混入新Dev结果。精确停止时间见原run/user_dual_dev_supersession_20261129.json。
- 新增窄接续入口scripts/agentic_v2_resume.py，复用原不可变release与已通过preflight，仅本次Dev按用户人工审核豁免600秒观察；保留两次实时资源核验、UUID锁与继承FD、冻结资产校验、原协议和失败不自动重试。Dev必须两分片；Confirm保持正常空闲门控与原最多4卡规则。原release与研究方案未改。
- 本地接续+原V2管线21项通过；远端Linux CPU接续5项通过。首次独立接续run agentic_v2_20261129_dev_dual_v1因误继承原run STOP在启动任何worker前正常stopped，产物保留；纠正新run的停止路径绑定后部署agentic_v2_20261129_dev_dual_v2，未删除任何STOP、未自动重试工程失败。
- 正式双卡Dev于20:09:48提交，监督器60251，GPU0 worker61245、GPU3 worker61246。20:11实查两个worker均status=running、target=84、error=null，分别真实占用约44GiB显存；两份manifest各84单元、交集0、并集严格等于原168单元、config_sha256与原Dev和preflight一致。此为启动与分片工程证据，尚无阶段通过或科研效果结论。
- 独立运行路径/root/data2/w2s_mvp/runs/agentic_v2_20261129_dev_dual_v2。按实测preflight与双卡均摊暂估Dev约2.6–5.3小时，预计11月29日22:47至11月30日01:24完成（北京时间），任务差异和双卡吞吐可能超出范围。本地证据runs/agentic_v2_20261129/{dual_dev_latest.json,dual_dev_partition_verification.json,dual_dev_deployment_receipt.json}。
- 接触到的知识：分片数在启动时决定任务分配，不能仅改计划给运行中的单分片加卡；并行验收检查的是unit_id集合不重不漏和配置哈希一致。用户未练习，不记为已独立掌握。普通任务完成不触发收工Word归档。

## 最新：空闲GPU适配与V2队列实时核查（2026-11-29 19:13，北京时间）

- 双机只读核查：新机34591 GPU0为0MiB/0%/无计算进程，空闲81153MiB，满足V2至少65536MiB及当前预检峰值48.34GiB的显存余量；GPU1/2仍有外部Ray进程。旧机32186两卡均被外部任务占用，无V2部署或worker。本轮未操作外部任务。
- V2已在新机GPU3运行preflight_v2：监督器PID1838、worker43899，18/30 episodes，均值150.07秒/episode，峰值reserved48.34GiB，error=null，尚未完成最终协议验收。不能把运行中默认false的汇总gate字段当作已失败；完成后仍须检查exit0、逐题账本与protocol gate。
- 现有不可变release与独立run已部署。无需另开重复队列；当前预检以shard_count=1覆盖全部30单元，运行中不能加卡拆分。必须等待预检通过，现有队列会在Dev/Confirm阶段重新按UUID锁与600秒空闲窗口选取最多4张可用卡；阶段结束重置IdleGate，因此GPU0目前的空闲时长不会直接抵扣下一阶段等待。未提前启动Dev/Confirm、未重试失败V1或奖励实验、未修改生产计划。
- 预检剩12ep按已测均值暂估约30分钟；以0.75–1.5倍取23–45分钟，约19:36–19:58完成，任务类型、回放与最终审计可能使其超出范围。Dev最早还需阶段结束后的10分钟空闲核验与资产校验；是否获得GPU0取决于届时是否仍空闲。完整两机证据runs/agentic_v2_20261129/free_gpu_check_{34591,32186}.json。

## 最新：Agentic ALFWorld V2（Stage 1.5，90 题 × 2 seeds）验收通过并挂入新机独立队列（2026-11-29 14:18，北京时间）

- **分工与定稿**：按新增协同规则（协调者主科研与协议验收，GPT `codex / gpt-6.1-sol` `effort=high` 全权负责代码、测试与工程验收）完成 `docs/AGENTIC_V2_OPTIMIZATION_PLAN_20261129.md` 实施与独立协议审查（修复 `D3_1A` 非法草案防崩溃、算子 `O` 共享 prefix KV-cache 加速且数值最大误差 `0.0`、开放台面 `opened_partial` 与 JSON 围栏解析）。
- **本地与远端 Linux CPU 验收**：本地 UTF-8 全库 `681 passed, 12 skipped, 0 failed`；新机 `:34591` Linux CPU（`CUDA_VISIBLE_DEVICES=""`）agentic/队列/锁专项 **`271 passed, 0 skipped, 0 failed`**。实测六类 `train_smoke` 均在第 `50` 步恰好触发 `raw_env_done == (won and not lost)` 且与冻结 `PddlEnv/AlfredInfos` 源码 SHA 一致；12 次跨游戏重载复用单解释器，`libdownward.so` 映射恒为 `1`，全部 12 份密封评测结果未受复用污染，POSIX 继承 FD 锁验收通过。
- **不可变发布与冻结清单（`/root/data2/w2s_mvp`）**：
  - 不可变发布：`/root/data2/w2s_mvp/releases/agentic_v2_20261129_v1`（`0444/0555`，123 项文件 SHA 核验一致）；
  - 冻结 V2 清单：`/root/data2/w2s_mvp/data/alfworld/manifests_v2_20261129/`（`SHA256=a311833a...`，含 `preflight_v2_6=6`、`dev_v2_24=24`、`dev_v2_diag12=12`、`confirm_v2_90=90`，确认集六类各 15 题类内 100% 互异 `scene_group`、全局 51 簇，`seeds=[20261129, 20261130]`，未读取 `train_sealed` 题面）；
  - 独立生产计划：`/root/data2/w2s_mvp/runs/agentic_v2_20261129_v1/plan.json`（`SHA256=16b27c10...`，固定 165 项资产；`Qwen3-8B` Actor + `Qwen3-14B` Controller BF16，`E=160, L=50, k=2, h=12`，`max_parallel_gpus=4`, `auto_confirm=true`, `idle_seconds=600`, `min_free_mib=65536`, `confirm_delay_seconds=3`）。
- **队列运行与预计时间（`14:17:48` 北京时间复核）**：独立监督器 **`PID 1838`** 存活并持有 `agentic_v2_queue.lock`，状态 `waiting / preflight_v2 / jobs=[]`；全部 10 份历史 `STOP` 原样保留，未向外部进程发信号。当前 4 张 A800 均被外部 `VLLM::EngineCore` 占用（`PID 11733/12298/10820/7914`），排队等待时长未知；按未实测 `4–8 分钟/ep` 暂估纯运行耗时：4 卡并行约 `preflight 36–72 分钟`、`dev 3–6 小时`、`confirm 15–30 小时`（若仅单卡并行则 `preflight` 约 `2–4 小时`），`preflight_v2` 完成后监督器将按实测吞吐自动修订北京时间预计完成区间。证据：`runs/agentic_v2_20261129/{gpt_task1_report.md,gpt_task2_receipt.md,launch_receipt.json,remote_raw_done_policy_probe_v2.json}`。

## 最新：V2设计核对后按用户意愿停止V1 actor-only终测（2026-11-29 12:40，北京时间）

- 已阅读docs/AGENTIC_V2_OPTIMIZATION_PLAN_20261129.md。V2仍为待实现设计：以E=live_steps+spec_steps=160、局部路径结束后的共同调度和三动作控制器检验搜索组织优势；在跑V1为旧actor_only协议，无法直接充当V2的等探索预算对照。继续V1具有历史归档价值，但对当前V2的边际价值低；停止理由为协议重设计与保留确认池，并非将中途负结果宣称为完整终测结论。
- 用户明确表示无继续价值则希望停掉。核验新机cs-c58a3-afbe0-server、绝对run/release、worker PID1308启动标识及父队列PID34944后，12:40:02为该run写入STOP并仅向该worker发送SIGTERM；12:40:05确认worker与队列退出、GPU0显存0MiB/无计算进程，其他GPU任务未操作。队列原生记录failed/returncode=-15，属于本次主动中止，不是新增配额故障；原始stage status保留为最后运行快照，实际中止状态由user_stop_20261129.json及独立审计回执说明。
- 保留298条完整episode（JSON无损坏），其中99题三方法完整配对、另1题仅完成一个方法；配对快照llm_dynamic 28/99、independent_retry 51/99、single_react 31/99。全部来自valid_unseen；尚无train_sealed episode，不将未配对题混入比较，不称434题终测完成。保留全部原产物和代码、claim/旧STOP；不启动V2、不恢复两项EDQUOT失败任务。
- 本地执行与校验依据runs/agentic_quota_20261129/v1_stop_receipt.json；远端独立审计/root/data2/w2s_mvp/runs/agentic_v1_user_stop_20261129_124002。进一步解释见runs/agentic_quota_20261129/V1_STOP_DECISION.md。

## 最新：Agentic 配额异常排查与PDDL解释器复用修复验收（2026-11-29 11:57，北京时间）

- 本轮确认TextWorld 1.7.0 PddlEnv.close实际为空，Fast Downward每次创建环境复制约30.75MiB动态库，文件名删除后进程仍保留映射；actor-only进程检查时累计524份，按库大小约15.74GiB。共享Lustre盘检查时有约127–130GiB余量、inode使用约14%，六次同目录复制/同步/哈希探针通过。无历史配额明细且无lfs/quota工具，不能认定泄漏是凌晨超限唯一原因，未声称修改服务端配额。
- 原始失败阶段保留：cluster_v2 seen_lock 399/700、8b_selfctrl 304/700，均于11月29日02:12因复制libdownward.so返回EDQUOT退出。未自动重试、未新增实验、未删claim/STOP或原始产物。
- 修复位于w2s/agentic/env_adapter.py：关闭后移交空闲PDDL解释器，下一游戏重新load/seed/reset，活跃分支仍独立，库数量受最大同时活跃环境数限制。显式卸载库的v1候选在CPU重载测试中SIGSEGV，已拒绝并保留；最终v2复用解释器，未修改共享依赖或运行发布。
- Windows与Linux相关测试均134 passed。六类真实ALFWorld、24个环境实例的CPU验收：旧实现库映射0→24持续增加，v2稳定为2；测试动作、观察/回放摘要及活跃同伴继续行动摘要一致。候选/root/data2/w2s_mvp/releases/agentic_planner_cleanup_20261129_v2；本地证据runs/agentic_quota_20261129/REPORT.md与final_validation.json。
- 11:57 actor-only原发布仍running/sealed_test 252/1302，未受干预且未采用候选修复。两失败任务仍failed；恢复仍需独立输出、完整episode去重及资产/配置hash记录，当前未实现续跑或启动。学习仅接触到删除文件名与释放映射空间的区别，无用户独立实操反馈。

## 最新：Agentic ALFWorld 三组通道结果拉取、多模型复盘与实验报告交付（2026-11-29 11:32，北京时间）

- **远程实时状态与数据拉取（`:34591` `/root/data2/w2s_mvp`，快照 `2026-11-29 11:18:04+08:00`）**：已只读拉取全部三组运行共 **2,575 条实测 Episode** 账本，未中断正在运行的进程：
  1. **7 个完整完结阶段（均 `returncode=0, gate_passed=true`）**：三组 `preflight`（各 `36/36`）、三组 `dev_calibrate`（各 `420/420`，60 题 × 7 组完整配对），以及 `actor_only` 通道的 `seen_lock`（`700/700`，140 题 × 5 基线唯一锁定 **`selected_b_star = independent_retry`**，`43/140 = 30.71%` vs `single_react` `25/140 = 17.86%`，双侧精确 McNemar $p = 7.63\times 10^{-6}$；`fixed_branch / invalid_backtrack / entropy_branch` 同为 `34/140 = 24.29%`）。
  2. **1 个正在运行阶段（保持只读不干预）**：`actor_only` 通道正在 GPU 0（`PID 1308`，显存 `51,913 MiB`，利用率 `89%`）运行 `sealed_test`，快照进度 `210/1302`（即 `valid_unseen` 字典序前 `70/134` 题三组配对：`independent_retry 34/70 = 48.6%`、`single_react 23/70 = 32.9%`、`llm_dynamic 21/70 = 30.0%`，动态组相对 `B*` 描述性差值 `-18.57 pp`, $p = 0.00235$；仅作中途快照，不冒充 434 题终测完结）。GPU 1/2/3 当前空闲。
  3. **2 个共享存储配额异常停止阶段（按规未重试）**：`cluster_v2`（`seen_lock 399/700`，完成 79 题五基线）与 `8b_selfctrl`（`seen_lock 304/700`，完成 60 题五基线）因 `fast_downward` 复制 `libdownward.so` 至 `tmp/` 时遭遇共享盘 `OSError: [Errno 122] Disk quota exceeded`（`EDQUOT`）退出（`rc=1`），前序完整阶段产物独立保留。
- **科学裁决与机制根因（Orca `run_eb70c2f63782` 整合 `Codex` 39 组统计复算与 `Claude` 源码审计）**：
  - **H1 与成本倒挂假设均未获支持**：60 题完整开发集上，`llm_dynamic` 在 `14B all_in`（`10/60 = 16.7%` vs `independent_retry 20/60 = 33.3%`，`-16.67 pp`, $p=0.0020$）、`14B actor_only`（`13/60 = 21.7%` vs `19/60 = 31.7%`，`-10.00 pp`）及 `8B selfctrl all_in`（`14/60 = 23.3%` vs `19/60 = 31.7%`，`-8.33 pp`，且与 `live_only` 逐题 100% 重合）中均未建立优于竞争基线的证据；控制器开销仅占已花全包成本 `10.0%–12.2%`（占 `C_max` `<3.3%`），证伪“因控制费过贵导致倒挂”的解释；但 `8B` 共用基座将峰值保留显存从 `48.5–50.0 GiB` 降至 `20.7 GiB` 获实测确认。
  - **核心机制瓶颈**：`tree_runner.py` 中非 `independent_retry` 方法在主干 `no_progress`（占 `43%–53%`）或 `controller_stop`（占 `8%–12%`）后直接终止整题提交，仅使用 `29%–44%` 的 Reset 预算（`1.17–1.75 / 4`），而 `independent_retry` 100% 用满 4 次 Reset；加之触发点预采 4 个执行器提案造成 2 倍隐性提案税及 `NonOracleSelector` 裸动作计数偏差。因此当前不扩大零样本评测、也不直接启动控制器 RL；如需继续，须先获准实施“局部路径结束回退保底 + 按需提案 + 公开选择器修正 + 非活跃环境即时释放”协议消融。
- **报告与归档产物**：主报告 `runs/agentic_mve_report_20261129/AGENTIC_MVE_EXPERIMENT_REPORT_20261129.md`，独立分项分析 `runs/agentic_mve_report_20261129/{gpt_results_analysis.md,claude_mechanistic_review.md}`，复算数据 `runs/agentic_mve_report_20261129/{computed_metrics_digest.json,deep_mechanistic_audit.json}`。

## 最新：新机三张 A800（GPU 0 / GPU 2 / GPU 3）三通道并行运行已启动（2026-11-28 16:08，北京时间）

- **用户启动指令与双机实查**：用户指示利用空闲显卡启动实验。实查旧机 `:32186` 两卡仍被外部 `loopopd` 占用；新机 `:34591`（`/root/data2/w2s_mvp`）上主实验 `agentic_alfworld_mve_20261128_cluster_v2`（监督器 `PID 64963`）已自动完成 Stage 1 `preflight`（`36/36` 通过，`returncode=0`，实测 `peak_cuda_gib=44.52 GiB`、`peak_reserved_cuda_gib=48.49 GiB`、`mean_episode_seconds=24.58s`），并在 **GPU 0** 上运行 Stage 2 `dev_calibrate`（`PID 30730`，已推进至 `56+/420`）；GPU 1 被外部 `VLLM` 占用；**GPU 2 与 GPU 3 均完全空闲（各 `81,153 MiB` 可用）**。
- **新增两条零重复互补实验通道（不可变发布 `agentic_alfworld_mve_20261128_parallel_v3`，Linux CPU `160 passed, 1 skipped`）**：
  1. **GPU 0（在跑主通道 `cluster_v2`，不中断）**：`Qwen3-8B` BF16 执行器 + **`Qwen3-14B` BF16 控制器，`--budget-mode all_in`**（检验第一阶段主假设 H1 全包总预算净收益）。
  2. **GPU 2（新启动通道 `agentic_alfworld_mve_actor_only_20261128_v1`，监督器 `PID 34944` → 子进程 `PID 34972`）**：`Qwen3-8B` BF16 执行器 + **`Qwen3-14B` BF16 控制器，`--budget-mode actor_only`**（计划 SHA-256 `4ab8687d...`；检验主方案第 3.3 / 4 节预先注册的“控制成本倒挂与理想压缩上界”）。
  3. **GPU 3（新启动通道 `agentic_alfworld_mve_8b_selfctrl_20261128_v1`，监督器 `PID 34955` → 子进程 `PID 35042`）**：共享单份 **`Qwen3-8B` BF16 执行器 + 未特化 `Qwen3-8B` 自控制器，`--budget-mode all_in`**（计划 SHA-256 `65a3f170...`；检验控制器参数规模贡献，并同步建立第二阶段 RL 特化必需的“原始未训练 8B 控制器”完整四阶段基线）。
- **互斥与预计完成时间（北京时间 `Asia/Shanghai`）**：三通道各自持有独立 `agentic_mve_queue*.lock`，并共用 `/root/data2/w2s_mvp/deployment/locks/<gpu_uuid>.lock` 严格硬件互斥（保留 5 秒 `t0→t1` 双时刻确认、`free >= 64 GiB` 与 `max(20%, 8 GiB)` 峰值余量，异常绝不重试，旧 `STOP` 全部保留）。基于实测吞吐：
  - **GPU 0（`all_in` 14B 控制器）**：当前 `dev_calibrate` 预计今日 **`19:30–20:30`** 完成；若后续无外部抢卡，`seen_lock (700 ep)` + `sealed_test (1302–1736 ep)` 预计于 **11 月 29 日 `12:00–19:00`** 全部完成。
  - **GPU 2（`actor_only` 14B 控制器，`16:07:08` 启动）**：`preflight (36 ep)` 预计今日 **`16:20–16:34`** 完成；全套四阶段纯运行约 **`17–31 小时`**（无外部抢卡条件下预计 **11 月 29 日 `09:30–23:30`** 完成，`preflight` 后自动按实测均值修订）。
  - **GPU 3（`all_in` 8B 自控制器，`16:07:11` 启动）**：`preflight (36 ep)` 预计今日 **`16:17–16:29`** 完成；全套四阶段纯运行约 **`13–27 小时`**（无外部抢卡条件下预计 **11 月 29 日 `05:30–19:30`** 完成，`preflight` 后自动按实测均值修订）。启动收据见 `runs/agentic_mve_20261128/parallel_gpu2_gpu3_launch_receipt.json`。

## 最新：Agentic 双机部署排队完成，整轮永久认领防重（2026-11-28 14:48，北京时间）

- 用户明确授权旧机也部署并排队同一套 Agentic ALFWorld 实验，两机避免重复阶段。两机独立 release/run 均为 `agentic_alfworld_mve_20261128_cluster_v2`，旧机严格在 `/root/blockdata/w2s_mvp`，新机在 `/root/data2/w2s_mvp`。冻结模型 Qwen3-8B executor + Qwen3-14B controller、seed、七 arm、all-in 预算、数据场景隔离及实验门槛均未改。旧机数据仅改绝对路径，逐行其余字段/顺序及游戏原始 SHA-256 与新机冻结包一致；两机模型锚点相同，各 pin 22 项资产。
- **启动只需一张合格 A800，无需等四卡全空**：连续空闲严格 >600 秒，无计算进程、used≤256 MiB、util≤2%、free≥65536 MiB，保留 UUID 锁、5 秒最终复查和峰值余量。每阶段重新观察空闲。新机原 PID30345 已通过新增该 run 的 STOP 正常退出；退出后再次核查，仅 queue_started/queue_stopped，四阶段 pending、零 admission/零输出，未中断 GPU worker。全部历史 STOP 保留。
- 新机认领服务 PID34350，内网 `10.238.128.84:19586`，两机认证 status 已验证、截至排队启动 owner=null。第一台最终准入通过者永久拥有整轮四阶段，保留同硬件成本率；另一台在入场时记录 claimed_on_peer 并退出、零 child。文件/目录持久化后才返回认证授权；网络失败停止队列，无超时租约、无自动接管或失败重试，不依赖本地电脑持续在线。
- 新机队列 PID64963 于14:47:34排队，旧机 PID160776 于14:47:47排队。14:48快照两机均 waiting、0/4、active_job=null。旧机两卡为外部任务占用；新机 GPU2/3 为0MiB、0%，正在累计全新空闲窗口，GPU0/1仍忙。这是时点状态，不保证后续资源持续空闲。
- Windows相关测试109 passed；新旧机Linux各169 passed、1 skipped（44.16s/16.36s）。含真实socket双队列仅一边运行四CPU阶段、独立进程重启/锁排他、丢失授权回复及fsync失败验收。两机CUDA隐藏，真实训练侧tw-pddl四摘要回放一致，TreeRunner两次replay与账本通过；尚无GPU加载/方法效果结论。独立只读审查的目录持久化问题已修复，原队列退出后复查已落实。
- 环境实测：两机torch2.8.0+cu128、transformers4.57.6、tokenizers0.22.2、alfworld0.4.2、textworld1.7.0。历史条目中的transformers4.51.3不是本次实测值，原文保留；新机共享基环境未改。旧机新建独立.venv-agentic（Python3.11.17），首次构建因PATH缺python失败，修正专用PATH后安装成功，原环境未改；新机沿用Python3.12.16。
- 原计划按未测4–12秒/episode初值估计约3.3–9.8小时运行，另至少约30分钟阶段间空闲复查，排队未知；此初值尚无真实GPU吞吐支撑，预检后自动修订，实际启动收据记录北京时间窗口。说明见 `docs/AGENTIC_TWO_SERVER_QUEUE_20261128.md`，证据 `runs/agentic_cluster_20261128/`。学习仅接触到“同机GPU锁与跨机永久所有权”的区别，尚无用户实操反馈；可选CPU小练习在交接说明中。普通任务完成不触发Word收工记录。

## 最新：Agentic ALFWorld 动态分叉 MVE 代码完成并挂入新机空闲 GPU 队列（2026-11-28 11:03，北京时间）

- **协同开发与交叉审查完结（按用户要求停用 Hermes，仅调度 GPT/Codex 与 Claude）**：在 Orca `run_8cf2d38b4627` 中完成 `w2s/agentic/{__init__,ledger,env_adapter,models,controllers,tree_runner,mve_runner,data_manifest}.py`、`scripts/agentic_mve_queue.py`、`monitor/remote_probe.py` 及测试套件开发，经独立跨模块只读审查（`runs/agentic_redesign_20261127/integration_review_20261128.md`）修复全部 `R1–R11` 项（含阶段原始账本逐条覆盖验收、21 项生产资产哈希固定、跨分区防泄漏与 `lock_sha256` 绑定、零子分叉预算边界、回溯基线连续停滞触发及生产 `--start-now` 禁用）。本地 Windows 全套相关测试 `157 passed`（全库 `600 passed`），新机 `:34591` Linux CPU 验收 `156 passed, 1 skipped`（`52.61s`）且真实 `.tw-pddl` 游戏 `TreeRunner` 多分支回放摘要链 100% 一致（`replay_checks=3, k_eff=[2]`）。
- **不可变发布与数据资产固定（新机 `:34591` `/root/data2/w2s_mvp`）**：
  1. 独立虚拟环境 `/root/data2/w2s_mvp/.venv-agentic`（`Python 3.12.16`, `torch 2.8.0`, `transformers 4.51.3`, `alfworld 0.4.2`, `textworld 1.7.0`）；全部缓存/临时目录与 `ALFWORLD_DATA` 严格约束在 `/root/data2/w2s_mvp` 内。
  2. 官方 ALFWorld 文本环境包（`json_2.1.2_tw-pddl.zip`, SHA-256 `eea90499...`, 4,027 个 `game.tw-pddl`）校验解压至 `/root/data2/w2s_mvp/data/alfworld`，冻结五分区清单 `/root/data2/w2s_mvp/data/alfworld/manifests_20261128_v1/alfworld_manifest.json`（SHA-256 `ffe95af5...`：`train_smoke=12, train_dev=60, valid_seen=140, valid_unseen=134, train_sealed=300`，`scene_group` 严格互斥）。
  3. 不可变代码发布 `/root/data2/w2s_mvp/releases/agentic_alfworld_mve_20261128_v1`；生产计划 `/root/data2/w2s_mvp/runs/agentic_alfworld_mve_20261128_v1/plan.json`（SHA-256 `e3efe833...`，固定 21 项代码/数据/模型配置摘要）。采用单张 A800-80GB 同卡共驻 **`Qwen3-8B` BF16 执行模型 + `Qwen3-14B` BF16 控制器**（均 `>=5B` 稠密模型，`enable_thinking=False`，预估峰值 ~46 GiB，要求空闲 `>=64 GiB` 且满足 `max(20%, 8 GiB)` 实测余量）。
- **队列挂载状态与预计时间（北京时间 `Asia/Shanghai`）**：
  - 独立守护进程 **`PID 30345`** 已启动并实查存活（持有 `agentic_mve_queue.lock`，单卡共用 `<gpu_uuid>.lock`，`status=waiting`，`idle_seconds_required=600`）；新旧服务器全部既有 `STOP` 文件原样保留，未恢复任何旧数学任务，任何非零退出/门控失败均不自动重试。
  - **排队等待时间**：当前 `:34591` 四张 A800 均被他人外部 Ray 训练任务占用（每卡约 `72.7 GiB`，利用率 ~70%），外部任务释放时间未知，故排队等待时长暂无法确定；任一 A800 释放并连续严格空闲 `>10` 分钟（双时刻 `t0/t1` 无外部进程、`free >= 64 GiB`）后自动按序接续 `preflight (36 ep) -> dev_calibrate (420 ep) -> seen_lock (700 ep) -> sealed_test (1302–1736 ep)`。
  - **纯运行耗时预估（不含排队等待及阶段间各 10 分钟空闲确认窗口）**：按单卡 BF16 每 episode 约 `4–12s` 加每次加载标定 `45–110s` 初估，`preflight` 约 `4–9 分钟`、`dev_calibrate` 约 `0.5–1.4 小时`、`seen_lock` 约 `0.8–2.4 小时`、`sealed_test` 约 `1.5–5.8 小时`，四阶段纯运行合计约 **`2.8–9.8 小时`**（如某卡于北京时间 `T0` 获准启动，预计约 `T0 + 3.3h` 至 `T0 + 10.3h` 完成全部四阶段；`preflight` 完成后队列将按实测 `mean_episode_seconds` 自动覆写修订后续三阶段北京时间预计完成区间）。本地挂载回执见 `runs/agentic_mve_20261128/queue_mount_receipt.json`。

## 最新：双机完结状态实查与 Agentic 多轮动态分叉方向重设计（2026-11-27 21:25，北京时间）

- **用户接手与方向调整指令**：研究重点正式转向**需要连续决策、环境交互和多步反馈的 Agentic 多轮任务（优先考察 ALFWorld）**；第一阶段先用大模型验证相同全包预算下节点判断与动态分叉能否提高最终任务成功率，验证有效后再通过消融与 RL 强化 `>=5B` 较小模型关键能力（不使用 `<5B` 或过旧模型）。本轮仅完成实时只读核查与方案设计，未恢复任何旧队列，未中断或启动任何 GPU 任务。
- **双服务器实时只读核查（截至 2026-11-27 21:00 北京时间，本项目当前 0 运行 / 0 排队）**：
  1. 旧机 `:32186` 原运行中的 `hard_math_rl_utility_20261126_v2` 两组正式任务今日已正常完成（`returncode=0`，完整 524,288 训练生成 Token、数值概率审计通过及 2,706 题封存终测）：`GRPO` 于 `12:35:19` 完成，终测 **`2,115/2,706 = 78.1596%`**（38 次更新，墙钟 20.58h）；`utility` 于 `13:59:49` 完成，终测 **`2,121/2,706 = 78.3814%`**（45 次更新，弱前向 366,738 Token / 23.60s，墙钟 21.99h）。逐题配对统计：双对 `2,086`、仅 GRPO 对 `29`、仅 utility 对 `35`、双错 `556`（不一致 `64` 题，双侧精确 McNemar $p = 0.5323$），净差仅 `+6` 题（`+0.22 pp`），不构成特化评分器优于 GRPO 的有效证据。两 lane 随后均按既有 `STOP` 正常停止，未派发已取消的 `entropy`/`random`。
  2. 旧机原 `waiting_dependency` 的五组奖励校准队列 `reward_ablation_20261126_v1`（PID 535209）于今日 `14:00:23` 自动通过双依赖验收并启动子进程 `781027`（GPU 0），但在加载阶段第 `26.70s` 因他人非项目锁外部 Ray 进程（PID 782017）并发分配 `46.19 GiB` 显存，触发 `CUDA OutOfMemoryError`（`blocks_completed=0, returncode=1`），按规停止且未自动重试。
  3. 当前旧机 2 张 A800 与新机 `:34591` 4 张 A800 均被他人外部 Ray 任务占用；所有历史 `STOP` 文件完整保留。实盘确认 `/public/huggingface-models/Qwen/` 已具备 `Qwen3-8B`、`Qwen3.5-9B`、`Qwen3-14B`、`Qwen3.8-27B`、`Qwen3-32B`（含 FP8/AWQ）及 `Qwen2.5-7B/14B/32B/72B-Instruct` 等 `>=5B` 现成只读模型权重；`alfworld`/`textworld` 环境与数据资产尚待获准后在项目独立虚拟环境安装校验。
- **Orca Orchestration 多模型协同设计（`run_34343ba26871`）**：由当前会话（`Gemini 4 Carbon`）主导，分工调用 `GPT (gpt-6.1-sol)`（`ctx_a3cdf0ad0bf2`，完成方法学与功效计算）、`Claude (claude-opus-5)`（`ctx_37b2667139a6`，完成独立红队与成本公平性审计）及 `Hermes (deepseek-flash)`（注：Orca structured 模式 `ctx_5af66387b3eb` 因 `agent_starting` 握手超时停止并已释放，改由受限只读文件工具集 `hermes -t file -z` 完成环境状态恢复与模块架构设计）。
- **新主方案与归档证据**：完整主方案见 `docs/AGENTIC_DYNAMIC_BRANCHING_MASTER_PLAN_20261127.md`；核查快照与三方分项设计见 `runs/agentic_redesign_20261127/{audit_facts_20261127.md,hermes_agentic_mechanism.md,gpt_methodology_design.md,claude_redteam_audit.md}`。待用户审阅确认并重新明确授权后，再在空闲独占 GPU 上按 fail-closed 显存余量规则启动 Phase 0 预检。

## 最新：奖励五组小对照已挂入依赖队列（2026-11-26 21:17，北京时间）

- 用户重新有限授权：代理收益、代理+混合项、代理+梯度项、代理+两项及静态随机对照，等待残留GRPO和utility完整结束拿到数据后直接接续。原暂停的entropy/random与历史G1/G2不会恢复。新旧机器全部旧STOP保留，补封旧机extension和新机历史machine_change队列。
- 新队列PID535209，已实查alive且state=waiting_dependency，没有GPU worker：旧机 /root/blockdata/w2s_mvp/runs/reward_ablation_20261126_v1，release同名。计划SHA256=9bb453cc547bdaa506b71f260a163d103c67a8b7b0761cbffc5e9d30f445bb99。必须等两组control真实exit0、完整524288训练账本、数值检查及2706条终测原始数据验收，再在空闲GPU0或1上按UUID互斥直接启动；异常不自动重试。
- 21:17快照：原GRPO PID419129，362842/524288训练Token、23次更新；utility PID419179，262144/524288、19次更新，中评248/256。两卡仍被原worker使用，未重启/终止。新服务器无本项目进程，他人GPU任务未触碰。
- 这是outcome-informed oracle奖励校准，不是已训练小模型控制器。8道训练参考题估计正确性目标的上升梯度，4道独立校准题固定尺度，4道训练验证题各自共享root+至多2前缀的四分支池；每块恢复相同14B初始LoRA/Adam状态真实更新，64道互不重复dev题/块，共覆盖256题/arm。候选池全部新生成含丢弃分支逐arm等额计费，参考/校准、反向、评分、真实更新和评测另记；主链计一次、前缀prefill计前向成本。长度惩罚0.1，混合方差项与梯度项叠加权重各0.25，为预先固定的筛查参数，不宣称理论最优。
- phi = 独立训练参考梯度 dot 实际AdamW更新位移，含裁剪和正式GRPO损失；正确性奖励仍0/1，全对全错保留。混合率与梯度范数不代替真实更新后的独立准确率。零参考信号、相同选择或准确率无可辨差别仅记证据不足，无人为混合率门槛。
- 本地和Linux CPU相关32项均通过（Linux6.93秒），含真实tiny模型、位移一致性、上升梯度符号、全对全错、共享前缀计数、子进程、双依赖、失效/缺失终测、GPU互斥与STOP；首次发布CPU检查缺monitor解析模块，已补齐重新通过，修复记录单列。独立审查代理在本运行时无法读取派发正文，没有伪称完成外部审查。
- 排队预计仍约17–20小时（两组各尚需2706题终测，既有256题约5100秒），即11月27日约14:00–17:00接续；新任务预计3–8小时、约11月27日17:00至28日01:00完成，都是依既有吞吐的宽估计。实际启动时队列自动记录北京时间起止估计。
- 证据：runs/reward_ablation_20261126/{plan.json,launch_receipt.json,linux_cpu_validation.json,final_32186.json,final_34591.json,packaging_fix.json}；规格docs/superpowers/plans/2026-11-26-reward-ablation-handoff.md。此次仅接触到“梯度方向与独立目标对齐不等于梯度大”；未收到用户练习反馈，不记为已掌握。普通完成不触发工作记录Word归档。

## 最新：用户暂停推进，后续队列已关闭（2026-11-26 19:35，北京时间）

- 本条覆盖历史启动授权：未经用户审阅及重新授权，不启动新实验/训练、不改训练目标、不部署新方案、不恢复队列。正在运行worker未终止。
- 旧机32186：v2 run根及lane0/1均有STOP，entropy/random的output和control均不存在，取消待运行项；历史v1未启动arm和旧G1/G2待办亦记录取消。监督器406496/406497只监护当前child并保留退出验收；实际发布代码在下一job前检查STOP。没有发送信号或删除产物。
- 新机34591：没有本项目活动进程，历史队列已有STOP；他人的四卡ray任务未动。可见cron/systemd文件中无本项目引用，云平台外部调度不在核查范围。
- 19:35:42快照：GPU0 GRPO/PID419129已262144/524288训练Token、102组/15次更新，中评80/256；GPU1 utility/PID419179已226857/524288、103组/17次更新，训练中。初评均202/256，尚无已完成训练后准确率结果；utility中的evaluation_processed=256是旧初评计数。
- 剩余：GRPO262144训练Token+中评余176+末评256+封存终测2706；utility297431训练Token+中评256+末评256+封存终测2706。继续最多形成GRPO与现utility代理的探索性比较，不能替代已取消的random/entropy或成功率转方差基线。
- 清理与核查证据：runs/research_audit_20261126/{queue_pause_old_receipt.json,queue_pause_new_receipt.json,pause_verification_old.json,pause_verification_new.json,pause_final_snapshot_old.json}。研究审核见同目录RESEARCH_AUDIT.md。

## 进程进度显示简化（2026-11-26）

- 按用户最新要求，活跃标题仅保留方法和一组计数，例如`W2S:utility 50/500`；评测显示题数，训练显示生成Token。去除百分比、更新次数及重复计数。本机监控同步简化。
- 本地原生适配器/RL回归33项通过、监控39项通过；修正新增集成测试读取UTF-8 manifest时的Windows默认编码问题。旧机独立CPU进程的NVML API和cmdline两次改名一致、原环境标记保留，证据`runs/rl_utility_20261126_v2/native_title_verification.json`。
- 当前运行的正式任务与其固定发布队列均未重启、未修改；本机探针下轮自动读取新格式。服务器原生标题只在采用本地新代码的下一次新发布任务中生效，CPU API验证不等于当前GPU进程已经改名。

## 最新：取消混合率门槛的正式双卡RL已启动（北京时间2026-11-26 16:00核验）

- v2完整实卡预检completed、真实returncode0：严格32768训练生成Token、8716评测Token、16组、3次optimizer更新；22092 loss位置的行为/训练log-prob审计全过，最大绝对差0.000180602、最大组p99差0.000067517、初始clip0、有限梯度。模型运行1396.88秒，评分1.609秒/23206 weak前向Token；actor+scorer+训练共驻PyTorch峰值分配64.3498GiB。工程8题7/8不能作为方法效果结论。
- 两lane自动接续正式任务，没有重新人工启动：GPU0 GRPO PID419129于15:59:21，GPU1 utility PID419179于15:59:27。16:00:10独立/proc核验alive、v2 cwd/PYTHONPATH、正确method/output/524288预算、所有缓存与临时路径均在/root/blockdata/w2s_mvp；各child的fd3分别持有对应UUID.lock，FLOCK持有PID匹配。16:00:58两worker仍存活，无错误，权重已加载，status暂为loading（初评首批完成才刷新）；正式梯度更新尚未观测。
- 四方法各524288训练生成Token，GPU0 grpo→entropy，GPU1 utility→random；同模型/初始seed/优化器/候选规则，dev256三次和固定最终sealed2706独立计费。成功率头无权；主组无权效用头预测u=4*p_hat*(1-p_hat)，加权w=1+u仅评分器消融，actor奖励保持0/1与组权重1。全对/全错监督保留，无混合比例/离线效果门槛。
- 根据实测预检，正式每组12–24小时（包含加载、训练、dev256三次、sealed2706终测）；首批预计北京时间11月27日约04:00–16:00，双卡两批四组整体预计11月27日16:00至28日16:00。16:00:07修订已写远端formal_estimate_revision.json并下载，旧不可变plan/启动日志6–18小时原文保留但已被修订取代。估计随长度与更新比例变化，不保证完成时间。
- 本地证据runs/rl_utility_20261126_v2/{review_formal_launch.json,preflight_final_status.json,preflight_final_metrics.csv,formal_estimate_revision.json}。所有输出位于旧机/root/blockdata/w2s_mvp/runs/hard_math_rl_utility_20261126_v2；没有覆盖旧失败发布，没有新机重复队列，不自动重试失败任务。目前只有工程成功证据，尚无等预算最终评测结论。
- 16:01:53初评进度快照formal_initial_progress.json：GRPO已完成8/256题、4358评测Token，utility仍为loading/初评首批尚未刷新；二者正式训练Token/更新均0。预检3次更新与正式arm更新明确区分，不能把初评当成正式训练结果。

## 最新：v2实卡首次真实RL更新已核实，正式两卡仍待预检交接（北京时间2026-11-26 15:47）

- 原后台队列继续运行，未重复部署或启动。15:45:16独立只读确认GPU0工程预检第8组真实optimizer更新：累计13454训练生成Token，四兄弟奖励[0,1,1,1]，梯度范数0.10280047有限且非零；真实行为与训练log-prob最大差0.000180602、p99差0.000067517，初始越界/active clip均0。评分器已前向11790 Token。该证据验证实际更新路径，不证明方法效果。
- 15:47:35轻量复查：预检仍running/training，1次更新；GPU1 lane处于waiting_dependency。尚不能声称四组正式arm已启动。预检32768训练Token完整退出与预算/数值验收后，自动接续GPU0 grpo→entropy、GPU1 utility→random；没有混合比例或离线效果门槛。
- 实测前段训练吞吐约28.53生成Token/秒；8题工程评测4358 Token/93.25秒。运行估计修订为预检北京时间15:55–16:10、正式每组12–24小时、双卡两批24–48小时（含加载、3次dev256与完整sealed2706终测，不含已进行的预检）。初段样本小、长度与更新比例可变，不是保证；远端estimate_revision_first_samples.json保留修订且未改不可变plan。
- 证据runs/rl_utility_20261126_v2/review_snapshot.json及review_progress_154516.json；v2发布/run均在旧机/root/blockdata/w2s_mvp内。39,879MiB是15:34加载时快照，不能作为actor+scorer+梯度共驻稳态峰值。

## 最新：reward接口修正版v2通过Linux114项验收，准备实卡预检（2026-11-26）

- 显式序列化Verification.reward，保留status/reason/prediction/gold；未决验证仍阻断。新增真实SymbolicVerifier非smoke全流程测试，覆盖正确/错误/格式无效，验证训练与评测均导出0/1。独立只读复核通过。
- v1失败开销核清：4358评测生成Token、8176强模型前向Token、训练生成0、更新0、墙钟144.31秒。原结果与原发布完整保留，GPU1依赖停止，没有正式arm被启动。
- 独立v2发布/root/blockdata/w2s_mvp/releases/hard_math_rl_utility_20261126_v2；run同名位于runs/下；132项资产固定，包括旧失败证据与原模型/数据/头。四组方法及预算、0/1奖励、无权效用主头、全部节点监督保持一致，无混合率门槛。v2启动收据后续核验，不把本条CPU验收当作实卡成功。

## 最新：v1真实预检发现验证器序列化缺陷并停止（北京时间2026-11-26 15:27）

- 15:27:41实查GPU0预检已failed、returncode1，GPU1 stopped_by_dependency；两卡均已释放，无正式arm启动。失败是evaluate_pool读取result['reward']时KeyError：Verification.reward是property，dataclasses.asdict不包含它。并非混合率、数值概率或显存门槛失败。
- 训练生成0、optimizer更新0；首批工程评测原始完整输出已在pending_eval_batch.json保留，额外评测Token及墙钟见原status.ledger，单列为失败工程成本。旧release/run不覆盖。正在修复显式reward导出并增加真实契约A/B验证器集成回归；修复后使用独立v2发布与输出路径重新预检，不盲目重试原失败命令。

## 最新：取消混合率门槛，RL双队列已提交（北京时间2026-11-26 15:23）

- 本段覆盖历史“15%混合率未过不能RL”的决定；保留原G2产物不改写。混合率仅为诊断，不是研究成立或启动必要条件。实际数值、验证器、互斥和预算检查继续保留。
- 全部511节点用于评分器监督，含全对/全错。冻结3B前缀表示的成功率头用无权软标签BCE；独立效用头目标u=4*p_hat*(1-p_hat)，m=0/1/2/3/4时为0/.75/1/.75/0。主实验无权，离线消融w=1+u；端点仍有完整监督，效用不是校准成功概率或实际学习收益。四次采样有噪声，E[u|p]=3p(1-p)。
- CPU重用已有标签873576生成Token和212960特征前向Token，不新增采样；拟合/评估墙钟12.55秒。开发留出52题：无权效用选中7题mixed、加权6题、随机期望5题；只作消融诊断，不作方法优越性结论，也不据此切换预先固定的主头。独立成功率头保留Brier与分箱校准报告。
- 新模块w2s/hard_math_rl.py使用新鲜FP32采样及真实行为log-prob，保持actor正确性0/1与组权重1；四兄弟同父、仅后缀GRPO、主链沉没Token计入预算。每次更新前审计p99绝对logp差<=.02、最大<=.10、初始clip=0、有限梯度；异常保留原始训练/评测批并停止，无自动重试。
- 新发布/root/blockdata/w2s_mvp/releases/hard_math_rl_utility_20261126_v1；Linux111项验收通过，86项资产固定。grpo/random/entropy/utility各524288训练生成Token，同seed/模型/优化器/候选规则，独立dev256三次，最后固定sealed_test2706完整评测；评测、标签、拟合、评分成本单列。
- 15:23:06双后台supervisor已提交，PID401641/401642。15:23:46实查均存活、cwd与所有缓存/临时路径在旧机/root/blockdata/w2s_mvp内；GPU仍0MiB，预检在资产复核阶段，不能声称实际梯度训练已开始。GPU0将做utility共驻14B FP32+3B、32768训练Token、dev8工程评测；至少一次有限更新用于验证路径，无混合比例门槛。通过后GPU0 grpo→entropy、GPU1 utility→random。
- 初始预检估计15–50分钟，预计北京时间15:38–16:13完成（含加载/工程评测），正式每组暂估6–18小时含完整2706题终测，须用实际FP32吞吐修正。启动收据和不可变plan在runs/rl_utility_20261126_v1/；plan SHA256 0bea92f30844474726b7206c75998cf1250e92a5cea7ce8baf38c5d7f86cf722。
- 自动曲线入口w2s/hard_math_rl_plot.py：开发准确率对训练生成Token、含评测生成Token、墙钟三图；封存测试独立摘要。普通任务不触发Word归档。学习仅记录接触到“效用目标与概率校准分开”“全对/全错也是监督”，尚无用户实操反馈。

## 最新：冻结3B评分器已完成并通过产物验收（北京时间2026-11-26 14:56）

- 新的不可变发布/root/blockdata/w2s_mvp/releases/frozen_math_scorer_20261126_v1；run=/root/blockdata/w2s_mvp/runs/frozen_math_scorer_20261126_v1。只新增独立评分器模块和监督器，不改旧运行发布或core/data/train/verifier。Linux29项测试通过，真实256题/511节点/74正例、212960前向输入Token、最长1689Token，actor/scorer分词器token ID映射完全相同。已固定源代码、数据、输入来源、3B权重及分词器SHA256，保持G2 gate=false。
- 固定问题哈希seed20261126：train153题/305节点/42正例，validation51题/102节点/22正例，开发留出52题/104节点/10正例。冻结3B表示+L2线性头与depth-only/train-prior/random/latest比较，所有测试题曾属已查看的开发探针，不作正式确认性效果证据；没有LoRA/actor更新或新增生成。
- 14:55:05在旧GPU0(UUID463c9e8f...)派发，supervisor391195/child391308；14:55:13确认真实父子进程及UUID锁held，处于加载/输入校验，尚未在该快照观测GPU分配。GPU1数值诊断已结束，未搬迁GPU0任务。监督只依赖已完成BF16控制，失败即停、拒绝覆盖已有输出、不自动重试，锁由child独立取得，无父子重复flock。
- 启动日志预计运行5–20分钟、北京时间15:00:05–15:15:05完成（含加载/前向/拟合评估）；初始估计无匹配吞吐，需首批修正。部署与验收本地证据runs/g2_extension_20261126_v1/scorer_{deploy,verified}.txt、scorer_{plan,launch,cpu_report}.json。正式RL仍阻断，不用评分器结果覆盖原门槛。
- 14:56:17复核已completed/returncode0：监督墙钟46.42秒（子运行40.48秒，包含退出后hash/覆盖验收），模型内部24.50秒；完整511节点/212960实Token、221415含padding slots，峰值CUDA6.526GiB，零actor更新/零新增生成。原估计显著偏保守，实际提前结束；两GPU均0MiB/0%，workers已退出且UUID锁均free。完整证据scorer_latest.txt与scorer_exit_receipt.json；逐节点预测、manifest、metrics/status已下载同目录。
- 开发留出52题/104节点/10正例：前缀头选中6/52（11.54%），随机期望5/52（9.62%），depth/latest各4/52（7.69%）；Brier前缀0.088611、depth0.088385、train-prior0.088635，未显示可靠优势。前缀L2由验证集选为10；只差1题且复用开发数据，不能宣称有效或放行RL。本轮三项实验均完成，不保留占位负载或自动重试，不声称仍在GPU运行。

## 最新：G2固定扩样裁定完成，双卡数值桥接诊断已退出（北京时间2026-11-26 14:51）

- G2原128题+事前固定reserve128题全部完成并统一裁定：256题、511采样节点、2044分支、873576生成Token，主链201/256正确；题宏混合率14.453125%，节点混合74/511，题聚类95%区间[11.1328125%,17.96875%]。唯一失败仍为原15%混合率门槛，gate_passed=false/formal_training_ready=false；不再追加第三批抽到通过。最终证据runs/g2_extension_20261126_v1/final_{status,manifest}.json及final_questions.jsonl。
- 用户授权空卡部署下一阶段诊断。旧机身份cs-d225a-8d1f2-server核验；所有新增写入在/root/blockdata/w2s_mvp，14B共享权重只读，保留原采样发布与结果。不可变新release=logprob_bridge_20261126_v1，run=logprob_bridge_pair_20261126_v1；Linux26项CPU验收通过。14:47:35/36分别在GPU0/1启动BF16/FP32桥接，真实child PID388294/388312、UUID锁与显存/计算均已核验。原先6–20/10–25分钟估计偏保守。
- 14:51:10核查两项均completed/returncode0，4组/16后缀/3267固定loss Token、3个混合组梯度控制；监督墙钟102.03/194.04秒，峰值CUDA allocation28.37/56.57GiB。零新生成、零optimizer更新；两卡已释放、无残留workers且锁free。证据bridge_deploy.json与bridge_verified.txt。FP32算术内部一致性不是原BF16行为概率验收，且个别梯度余弦>1需复核统计精度，正式训练仍阻断。
- 下一项冻结3B前缀表示+正则化线性头已完成实现与独立10项CPU测试，模型本地可用，准备真实256题证据/分词器ID/源代码/模型hash验收及独立退出回执。仅使用已有511个已采节点的开发标签，固定按题train/val/test，不读未来或答案特征，比较depth/train-prior/random/latest；不增加actor采样/更新，不声称正式效果。当前此项尚未部署，待后续启动回执覆盖。
- 学习接触点：相同精度重放一致与对原行为概率一致是两项不同检查；关键入口w2s/logprob_bridge.py及logprob_audit.gradient_comparison。用户尚未实操反馈，不记为掌握。

## 最新：已有结果复算与阶段汇总报告（北京时间2026-11-26，状态截止13:21）

- 完整报告与两组PNG/SVG图保存在runs/summary_report_20261126/REPORT.md；原始下载、节点/题/分层CSV、SHA256和CPU复算脚本同目录。复核是保存输出的再分析，不是独立重训；本轮未启动或中断GPU任务。
- 必须覆盖旧汇总的两项纠错：14B GSM8K512题严格最终答案重验后493/512正确、35/758混合（训练/验证/测试23/6/6）；旧54混合含19伪混合。72867主链Token属于284题快照，完整512题主链131798Token、平均257.42，不是142。旧scorer未保存逐节点预测，无法恢复纠错后的排序/Brier，不能沿用4/53对3/53作优势结论。
- MATH原G2仍38/256=14.84%、题聚类95%CI[10.16%,19.92%]、原门槛失败保留。Level3/4/5混合率4.76%/18.60%/20.93%，探索性分层不改变本批题池。两个已采点内观测oracle24.22%仅为带噪声/选择乐观偏差的诊断；没有hard-MATH特化评分器或正式14B RL效果证据。
- BF16 eager完整四组下载复核：full/cache最大差0.487/1.056/0.229/0.223，未解决不一致。FP32内部约1e-4，但原BF16行为分母差仍约0.630；无FP32梯度实卡结果，formal_training_ready仍false。
- 13:21:49只读快照：reserve双片15/64、16/64，共31/128题、91502新增生成Token，workers与CPU裁定watcher存活。保持既有固定256题裁定链路，预计13:58–14:38完成，未因分析而等待/重启。证据runs/summary_report_20261126/progress_snapshot.json。
- 学习接触点：混合机会、分叉成本与最终评测增益是不同量；代码入口relative_advantages/probe_summary，早晚节点成本口径练习见报告，尚无用户实操反馈。

## 最新：预声明G2边界扩样双卡运行，自动CPU合并裁定已核验（北京时间2026-11-26 13:13）

- 13:13:29最终核查：两片均7/64题，GPU0/1分别31269/30467MiB、util68/67%，原监督及两worker均真实存活。自动CPU裁定watcher PID362038已进入waiting_for_reserve_workers且进程cwd绑定独立release g2_extension_adjudicator_20261126_v3；两片退出0后自动运行一次256题裁定，不续第三批或正式RL。证据runs/dual_g2_20261126_v1/extension_verified.json。
- CPU裁定修正已在独立v3完成：Linux75项通过，并用真实原128题manifest/questions/ledger复算boundary_eligible通过。strong_forward_tokens保留为严格非负整数并累加原批与两扩样片，eval/weak/train_forward/train_loss继续严格0；回归新增真实tiny Backend生成而非仅零前向手工fixture。模块SHA256 105537b8917482eac7552eecbbcbeaeee50e38e76934fb950425617895bc0255；报告/root/blockdata/w2s_mvp/runs/g2_extension_adjudicator_cpu_20261126_v3/report.json。失败v1/v2均保留，采样release未改。

- 用户确认空卡并要求立即推进。13:00只读核查确认两卡0MiB/0%、无计算进程且UUID锁均free。原G1于09:29完成200题，gate_passed=true、主链156/200正确、99.5%至少2候选、0截断、1.5%格式无效，126512生成Token。原G2按计划真实双卡完成128题/256节点/1024分支，于10:34:08统一裁定后stopped_by_gate；不是未自动启动。
- 原G2结果：38/256混合节点=14.84375%，按题bootstrap95%区间[10.15625%,19.921875%]，31题至少一节点mixed，主链98/128正确，128题全部至少2候选；分支截断0.390625%、格式无效0.5859375%，无未解决verifier异常。共446252生成Token，G1放行至双片完成/合并约64分48秒。只因点估计未达到事前15%而失败；原status/manifest/questions均保留，未下调门槛。
- docs/HARD_MATH_COEVOLUTION_B_SPEC_20261125.md:61及PREDESIGN_GATES_20261125.json:G2已事先声明CI跨门槛时沿固定预留序列一次扩至256。本次符合，使用既有g2_reserve128题（与原g2在source_id/problem_sha256上完全互斥），两卡各64；旧采样发布hard_math_dual_20261126_v1完全不变，仍BF16冻结14B、cap2048、seed20261125、question_sha256_v1、统一候选及每点4兄弟。没有重采原题，没有正式RL更新，也不会扩第三批抽到通过。
- 新run=/root/blockdata/w2s_mvp/runs/g2_boundary_extension_20261126_v1；supervisor PID359928；GPU0 PID360093、GPU1 PID360100，均于13:07:40派发。13:08确认两卡各约29GB/68%与73%；13:11:34两片各5/64、11302与11205生成Token，GPU0/1显存31269/30467MiB、util64/66%，UUID锁均held，进程cwd均为原不可变发布，监督心跳正常。证据runs/dual_g2_20261126_v1/extension_latest.json。
- 新监督scripts/g2_extension_run.py：CPU真实双子进程17项本地与Linux均通过；逐片复核旧模型资产与model/data/cap/seed参数、实际空闲及UUID admission，失败即停不重试，STOP只清理自己创建的进程。prepare和启动监督器各核验完整旧源码/权重/数据hash。监督SHA256 53937633a498605ad99cdd540d3d1b1459b5a666c9563d3442249262b45646be，plan SHA256 0194440d457e707435ea89aa233b0564e14dcdb54f166857f2a0df81e9e67f94。采样完成后只进入awaiting_extension_adjudication，不把片内gate=false当作合并失败或成功。
- 扩样预计加载及生成共50–90分钟，依据前一轮同配置各片约55/65分钟；日志启动估计13:57:40–14:37:40完成（北京时间）。等待已结束，第一批少量题仍不足以收窄长尾时长。
- 独立CPU裁定器w2s/hard_math_extension.py核验原/新真实退出0、启动收据与计划hash、源码/模型/题级覆盖/完整4兄弟/logprob/实际Token账本，再对全部256题统一调用原probe_summary门槛。CPU v1导入用系统Python缺torch、v2的67项CPU测试通过但真实原产物验收发现冻结生成strong_forward_tokens非零被误拒；v3修复并通过真实原产物检查，不影响正在运行的原采样源码。两次查看的开发区间不作为严格确认性统计保证。
- formal_training_ready仍false，探针可行性与log-prob工程验收独立。新增logprob_bridge独立模块只完成本地12项相关测试，尚未部署GPU；不会把匹配重放概率作为原始行为概率替代品。学习接触点：生成Token预算与模型前向计数不同；可查看Backend.sample与Ledger各字段并预测4兄弟共享prefill/finished-row前向开销，未收到用户练习反馈，不标为掌握。

## 最新：GPU0验证完成并已实卡预加载，双卡G2等待G1放行（北京时间2026-11-26 09:07）

- 09:06:39与09:07:31两次实卡核验：GPU0 worker PID293842存活，冻结14B已加载，waiting_for_g1/model_loaded=true、0生成Token，显存28743MiB、利用率0%为等待状态。GPU1仍为原G1 PID279363，已完成142/200题、89406生成Token；监督PID292974心跳推进，两张UUID锁均被持有，进程cwd均为各自不可变发布。证据runs/dual_g2_20261126_v1/warm_verified.json。
- BF16/eager固定动作诊断已completed/exit0：4组、416.01秒、peak28.38GiB；未通过正式训练数值门槛，formal_training_ready仍false。GPU0随后于09:05:44启动预加载，09:06:11观测到暖等待。G1暂估09:15–10:00结束；若原门槛通过，双卡G2再需约1–3小时，粗估10:15–13:00完成（北京时间，需用首批G2进度修正）。
- 本地另补UUID锁释放滞后时保持pending的回归保护，tests/test_g2_dual_handoff.py为16 passed（2.22秒），源supervisor SHA256 7550a98c0275520322ff8606d87aafe4dd6352d41577928d28d841dd7908b96a；该后续修正未覆盖已成功暖机的v1发布。v1 GPU1交接由只持probe_handoff.lock的旧父进程检测G1子进程退出后放行，UUID1随子进程退出释放，不存在GPU0此前父队列继承UUID锁的同一路径。

- 用户要求GPU0先占位或验证，G2改两卡并行。保留原G1 PID279363，给其旧supervisor写STOP，仅取消未来串行G2接续；旧G2仍pending且输出不存在。另在GPU0启动BF16/eager固定动作诊断（worker PID291457，08:58:33；6–15分钟参考预计09:04–09:14结束），核查09:02两卡均有独立计算进程：GPU0 29931MiB/60%，GPU1 29349MiB/70%。
- 新增G2按题分片、题ID独立种子、预加载等待门控、双卡监督和严格合并。128题按原顺序[0::2]/[1::2]各64，仍cap2048、最多2节点×4兄弟，总上限2359296生成Token；G2启动前预先登记question_sha256_v1，G1原顺序RNG不变。小模型/正式训练不在本次变更范围。
- 新文件w2s/hard_math_merge.py、scripts/g2_dual_handoff.py及3个测试文件；仅改w2s/hard_math_probe.py。core/train/data/verifier/candidates/admission保持原发布逐文件哈希一致。独立审查修复G1恰在query期间通过时缓存ready误阻断的竞态。
- 本地相关85 passed；旧服完整CPU294 passed/2 skipped（24.61秒pytest），seccomp自检通过；真实CLI两片tiny各2题共288生成Token合并正确且synthetic gate严格false。测试通过只证明工程和账本，不作14B研究效果结论。
- 不可变新release=/root/blockdata/w2s_mvp/releases/hard_math_dual_20261126_v1；package SHA256 8724b9323741f12eafb42d400faae56de9a02f61cc5fed9bac2b4e276b00563e，release manifest ceda9627fbd4bb3948bf1244e05e8c6d46bf531228fffbf88fc0cc42a0bb789b。旧运行发布未修改。
- 新run=/root/blockdata/w2s_mvp/runs/g2_dual_20261126_v1；监督PID292974，plan SHA256 4102b133015235fec50bc49adc4dbd050fc5c90b41f33648403ddd6a2b9e6564，supervisor SHA256 54a91370ec8d88dac50c3c1c83288a1330c1d55a4f066d8b04547fbeb6e59299。已用实际进程、显存、状态、UUID锁及两次心跳完成暖机核验；G2正式生成尚未开始。
- GPU0待诊断释放后加载冻结14B并持UUID锁，状态waiting_for_g1，0采样Token；G1 completed/exit0/gate严格true、旧supervisor stopped且旧G2未claim后才生成，GPU1同时接另一片。双片完成且账本/配置/哈希/互斥覆盖全部一致才在merged/按原128题门槛验收。独立dual_g2.lock；STOP/失败只清理本监督器的worker进程组，不打断G1、不自动重试、不加10分钟等待。
- 双卡G2暂估放行后1–3小时（参考当前G1约28Token/s，分叉吞吐待首批实测）；预加载/等待时间与实际生成phase、CPU merge时间分列。G1截至09:02:49为131/200、0截断、0无候选、131题均>=2候选、3格式无效，仍为未完成部分进度，最终门槛不变。
- FP32/SDPA固定动作诊断已completed/exit0，417.14秒、peak56.57GiB；四组full-vs-cached最大差约0.000087/0.000079/0.000094/0.000122。只说明这组固定动作在提升算术精度后路径更一致，未证明原生权重或更新后训练通过，formal_training_ready仍false。
- 设计计划docs/superpowers/plans/2026-11-26-dual-g2-handoff.md；本地证据runs/dual_g2_20261126_v1/（package、CPU验收、计划及启动收据），部署/核查脚本runs/queue_deploy/{accept_dual_release,start_dual_g2,check_dual_g2}.py。学习接触点：分片按题ID分配、种子与调度解耦；可在test_real_tiny_shards_match_unsharded_actions_and_budget中调换启动顺序，预测ID覆盖及总Token；尚无用户实操反馈。

## 最新：用户确认G1过关后立即接G2，后台链路已核验（北京时间2026-11-26 08:29）

- 用户要求将G2等后续任务排队并在G1完成后直接启动。现场确认既有GPU1 supervisor PID279206存活、G1 child PID279363真实父子关系及cwd正确，当前G1 41/200题、25693生成Token。运行脚本与plan SHA256均与启动收据一致，无STOP，G2仍pending且输出不存在；原队列仍STOP，未产生重复G1/G2。
- 现有监督器已满足直接接续：G1退出0、status completed、gate_passed严格true后直接Popen G2，退出检测周期5秒，不再等600秒；解释器启动/模型加载另计。保留原审计completed/exit0及UUID锁/实际空闲检查，失败即停止且不自动重试。此次未修改或重启正在运行的任务。
- G2为128题、每题最多2节点×4新鲜兄弟，cap2048，总生成上限2359296Token。依据当前G1单链速度作2–5小时粗估，尚无G2同配置分叉吞吐，须按首批修正；G1仍暂估09:15–10:00完成，因此G2粗估11:15–15:00完成（均北京时间）。
- G2之后尚无通过数值/实现验收的正式训练任务，formal_training_ready=false且G0为linux_server_frozen_probes_only；不可把本次直接接续授权解读为跳过未过关的数值检查。
- 服务器确认收据/root/blockdata/w2s_mvp/runs/gpu1_hard_math_20261126_v1/g2_immediate_handoff_verified_20261126T082917.json；本地runs/old_takeover_20261126/g2_handoff_verified.json。只读独立复核也确认直接Popen路径无IdleGate/600s等待。

## 最新：修正旧机双卡调度，GPU0独立FP32审计与GPU1 G1已实卡并行（北京时间2026-11-26 08:27）

- 用户指出GPU0空闲，核查确认原BF16审计结束后只剩GPU1运行G1，未实现持续并行。保留GPU1 PID279363及G1→G2门控，给GPU0安排已有固定动作的FP32/SDPA数值对照；不重复采样，不做optimizer更新，不解除正式训练阻断。
- 新run=/root/blockdata/w2s_mvp/runs/gpu0_fp32_audit_20261126_v1；复用已通过224项CPU测试的不可变old_v2发布，重新检查完整模型/数据/源码hash。4组、16后缀、3267固定后缀Token；无gradient-check。FP32是BF16权重提升后的算术精度对照，不是原生FP32权重。
- 使用既有gate_queue、UUID锁和子进程继承FD协议；用户此前亲自确认空闲并豁免初始10分钟等待，本次start_now仍保留实际空闲检查。新manifest SHA256 423e2f79db997d69592cf4a3d02fa84077e4cbfed4c4812e118009371b5db7e5，queue PID282784，worker PID282939，08:26:39派发GPU0。08:27:22实时nvidia-smi确认GPU0 72733MiB/98%、GPU1 29349MiB/73%，分别为282939与279363，双卡各有独立工作进程。audit status仍为loading（首组完成才更新），尚无FP32首组结果，不声称数值问题已解决。
- FP32预算预计15–40分钟，参照BF16全流程375秒并考虑FP32代价，按首组修正；queue记录预计完成08:41:39–09:06:39。GPU1在08:27:22已36/200题，22472生成Token，G1暂估09:15–10:00完成（北京时间）。G2仍须等G1 completed/exit0/gate_passed=true。
- BF16审计实测四组full-vs-cached最大logprob差分别0.243/0.614/0.302/0.240，三个有梯度对照的混合组余弦0.740/0.685/0.996；结果只用于数值定位，不作为可直接正式训练的证据。本地证据runs/old_takeover_20261126/bf16_results.json与bf16_manifest.json。最新并行核验runs/old_takeover_20261126/dual_latest.txt，GPU0配置与启动授权证据同目录gpu0_fp32_plan.json与gpu0_fp32_authorization.json。

## 最新：GPU1已接管冻结G1/G2，首题已落盘（北京时间2026-11-26 08:14）

- 用户要求旧机GPU1也立即用上。在原audit queue写STOP并确认stopping_after_job、原G1/G2仍pending且输出不存在后，建立独立GPU1 handoff；不重采原题集、不改cap/seed/candidates、不启动正式训练。
- 新监督脚本scripts/probe_handoff.py部署为/root/blockdata/w2s_mvp/deployment/probe_handoff_v1.py，SHA256 03afd4ee890fd11d0564551fe8fb75c673657caa07c66db9efb7e87aa6bcf4ce。独立handoff锁避免抢占GPU0全局queue锁；清空W2S_QUEUE_*，子进程自行取得既有同UUID锁及实时空闲复核。未改运行中的不可变old_v2源码。
- 本地相关62 passed/1 skipped；旧机相关63 passed，7.61秒，含真实CPU子进程、严格gate true、audit失败阻断、原probe已claim拒绝及继承环境清理。成功validate_stage返回dict，只有错误str才阻断；异常落盘failed。
- 新run=/root/blockdata/w2s_mvp/runs/gpu1_hard_math_20261126_v1，manifest SHA256 83e294bcd0551d0463a76877f4eb4c303593f21d455e6e685ba49719a5accc09。监督PID279206，G1工作PID279363，于08:13:24派发GPU1 UUID GPU-5df0b4d6-8e4f-8aa6-0d06-a3e52f3e4f62，无10分钟等待；08:14:13实卡28977MiB/72%，首题完成430Token、wall32.23秒（含加载）。runtime status中的peak_cuda_gib=0仍是未完成前占位值，不作真实显存证据。
- GPU0 audit已completed/returncode0，4组总375.01秒、峰值28.37GiB、formal_training_ready=false；原queue已stopped，其G1/G2仍pending，正式执行权已交接至GPU1新run，不能重新启动原pending任务。CPU通过/审计完成仍不是正式训练或研究效果验收。
- GPU1会在G1 completed/exit0/gate_passed严格true，并且原audit completed/exit0后自动立即续G2；否则stopped_by_gate且不自动重试。STOP只让当前child完成再停。G1暂按1–4小时粗预留（约北京时间09:15–12:15），依据仅首题速度/长度且含加载，非稳定吞吐或置信区间；G2耗时尚待实测。
- 本地证据runs/old_takeover_20261126/{gpu1_verified_start.txt,gpu1_latest.txt,gpu1_plan.json,gpu1_cpu_tests.log,gpu1_events.jsonl,audit_completed.json}。所有新增产物仍在旧机/root/blockdata/w2s_mvp；新机队列继续保持已停止。

## 最新：旧机立即启动审计/探针（北京时间2026-11-26 08:06:52）

- 用户确认旧机空闲并明确授权本次跳过10分钟等待。SSH32186身份cs-d225a-8d1f2-server已核实，两张80GB A800均0MiB/0%且无计算进程。所有新增代码/venv/缓存/临时/日志/输出均在/root/blockdata/w2s_mvp，未修改其他项目或共享模型。
- 新机原hard_math_gates_20261125_v3队列在全部任务pending时通过STOP正常停止，PID15125已确认status=stopped，避免迁移后重复运行。
- 旧机发布releases/gate_ready_20261126_old_v2：精确复用v3包，仅修复gpu_admission按真实源码路径识别new/old项目根并增5例测试，以及增加scripts/__init__.py解决旧环境同名包遮蔽。首次old_v1 CPU收集失败证据保留，未用于GPU启动。
- 旧机独立venv只读使用/root/blockdata/conda/envs/opd_env基础包，未安装或修改基础环境。torch2.8.0/transformers4.57.1/peft0.17.1/sympy1.14.0；CPU全量224 passed/2 skipped（Windows DPAPI及仅限新机的历史scorer_handoff测试），真实Linux queue/admission继承FD测试、seccomp和G1/G2零更新smoke通过。验收脚本原先硬编码期待225项通过导致记录生成断言失败，核明两项跳过后据已有成功日志单独完成报告，未把失败测试改成通过。
- 源码、全部14B权重/分词器、固定审计输入、MATH B清单与所有分区hash/题级互斥均核验；正式训练仍不获准。plan SHA256 a8e124ecacd91d1fb643cea742a1849236fd8f8437e3828ff61090e0b10f4227。
- 队列/root/blockdata/w2s_mvp/runs/hard_math_gates_20261126_old_v2，PID277126；首项logprob_bf16_sdpa于08:06:52在GPU0(UUID GPU-463c9e8f-323a-23c8-74ac-e3f5000396b1)实际派发，子PID277289。08:07核验status=running/error=null，子进程cwd绑定old_v2。start_now仅首项立即，后续仍按既有每阶段>600秒规则；失败或gate不通过停队列，不自动重试。
- 首审计预算为4组/16后缀/3267固定Token，不新增生成；保守预计08:15–08:34完成（旧机同配置吞吐未测）。之后G1独立200题、G2另128题/最多2点×4兄弟，cap2048；两探针暂按数小时预留，完成时间待实测。不是新正式RL训练或方法效果结论。
- 本地证据runs/old_takeover_20261126/{package_info_v2.json,cpu_results.json,linux_g0_report.json,plan.json}；部署脚本在runs/queue_deploy/，源v3与新旧所有失败/历史产物保留。
- 08:07:31实卡核验：GPU0显存29387MiB、利用率60%，审计8片权重已加载、子PID277289仍存活，无报错；GPU1仍空闲。verified_start.txt保存完整状态、日志、事件与实卡指标，不把队列state内派发前缓存的0MiB当作实时显存。

## 最新：队列进度核查，尚无新实验结果（北京时间2026-11-26 07:50–07:51）

- 只读核验新服务器与实际进程：队列PID15125存活、cwd为gate_ready_20261125_v3、共享queue.lock仍被持有、status=waiting、error=null、active_job=null、无STOP。audit/G1/G2均pending；events仅有01:28的queue_started，尚无新GPU子任务、生成Token或模型结果。已等待约6小时22分，不把CPU验收或旧实验结果当作本批完成。
- 三次短采样GPU0/1显存约8917/10977MiB，GPU utilization96–98%；后一核查显存变为7589/7117MiB、util96/95%。PID23760/23759 cwd为其他项目/root/data-y/zhangminyu/OPRD/jspace/g1；GPU2/3 PID20444/20445 cwd为其verl目录，显存随阶段快速变化。只读确认归属，不修改这些路径或进程；显存剩余不等于满足独占空闲门槛，也不把96%util当作96%峰值计算效率。
- 保持无进程/used<=256MiB/free>=24576MiB/util<=2%、连续严格>600秒、15秒轮询；没有为占卡改门槛。当前瓶颈是没有合格空闲卡，释放时间未知。
- 规模判断：200题单链/128题分叉是开发门控，不是正式方法比较。代码现为逐题G1、逐题逐节点G2且每点4兄弟；增加题量主要增加总时长/统计信息，不能直接填满显存。后续吞吐优化建议提高跨题/跨节点并发并单独验证RNG、EOS/padding、log-prob与计账；本次未改发布源码、计划或启动其他任务。
- 证据与局限：runs/queue_takeover_20261125_v3/progress_report_20261126.md、progress_20261126.txt、ownership_20261126.json。只反映核查时短样本与队列事件，不声称具有整夜GPU利用率轨迹或已测本批吞吐。

## 最新：接替 Coordinator，冻结审计/探针队列已上线（北京时间 2026-11-26 01:29 核验）

- 用户要求接替下线 Gemini 并保障后续排队；已读取最新交付与服务器实际状态，完成部署缺口修复并提交已授权的 audit → G1 → G2。当前队列 PID15125，状态 waiting，持有共享 queue.lock，尚无本项目 GPU 子任务运行；四张 A800 当时均有其他进程，不干预忙卡。
- 队列 /root/data2/w2s_mvp/runs/hard_math_gates_20261125_v3；代码独立快照 releases/gate_ready_20261125_v3。新增 code_dir 将源码哈希、cwd 和 PYTHONPATH 绑定同一发布目录；锁、缓存、临时目录和输出仍使用项目根目录，未覆盖旧 runs 或旧发布。
- 合并快照 Linux CPU 全量220 passed/1 skipped（pytest37.87秒），隔离自测和真实继承FD/flock检查通过；队列本地43项通过。v2打包漏带monitor/gpu_monitor.py，在CPU收集阶段停止，未用于生产；v3补齐后完整重验，失败证据保留。
- 完整核验14B八片权重、config/generation_config/分词器、实际审计快照/16分支3267后缀Token和B题池输入哈希。复用的12500 gold普查先核验验证器/数据/候选源码未变，再核对各分区hash、数量、原始split与题级互斥。原跨平台G0 blocked结论保留；新建仅适用Linux冻结探针的专项报告，Windows OS文件/网络隔离仍缺失。队列显式拒绝用该专项报告启动任何train任务。
- 任务依次为BF16/SDPA固定动作概率审计（含梯度诊断，生成0 Token）、MATH契约B G1独立200题单链、G2另128题且每题最多2节点×4新鲜兄弟；统一cap2048、seed20261125、step_gap32_v1。G1最多409600/G2最多2359296新生成Token是上限，不是训练预算或预计用量。G1正确率35%-75%仅警戒，允许冻结G2直接测混合机会；探针通过不代表正式训练通过。
- 每阶段均在任意合格A800连续空闲严格>600秒后启动，15秒轮询，未启用start-now。无进程/used<=256MiB/free>=24576MiB/util<=2%；任务结束重置计时。进程失败或probe gate未通过停止且不自动重试；audit即使completed仍可formal_training_ready=false，仅明确放行冻结探针，正式训练继续锁住。
- 时间：首审计根据不同配置的历史诊断保守估算约8-27分钟（对用户取整10-30分钟），从真正占到卡后计，启动事件写北京时间范围；G1/G2先按数小时级预留，缺同配置吞吐时明确pending_first_samples，不捏造完成时刻。排队时长未知。
- 本地证据 runs/queue_takeover_20261125_v3/{release_manifest.json,linux_g0_report.json,cpu_results.json,assets.json,plan.json,launch.json,verified_queue.json,state_snapshot.json}；服务器CPU证据 runs/queue_takeover_20261125_cpu_v3/。操作与停止方法见 docs/QUEUE_TAKEOVER_20261125.md，停止仅写queue/STOP后让当前任务完成。
- 本任务学习接触：源码manifest必须绑定实际import路径；未收到用户独立练习反馈，不标记掌握。普通任务完成不触发Word收工归档。

## 最新：G0 工程包与历史标签更正（委托工作日 2026-11-25；验证至北京时间 2026-11-26）

- 本次落实用户“确认”及 Coordinator 派单：双验证器、固定 revision MATH 适配与全量普查、统一候选、冻结 G1/G2、batched greedy eval、继承锁协议。当前 G0 为 blocked，不能挂载生产队列；未启动新 GPU 实验或生产队列。旧方案及下方旧状态保留为历史。
- 冻结 v2 快照的本地 CPU 全量 206 passed / 12 skipped（21.79 秒），Linux CPU 全量 217 passed / 1 skipped（35.68 秒）。独立审查发现的五项问题已修复并回归；另修复 G2 无候选题被排除分母的问题：总体 Gate 按所有独立题等权，无候选记零机会，条件混合率另报。测试通过不能替代真模型数值与泛化验证。快照完成后，其他协作者更新了四个自有队列文件；报告记录新旧哈希，上述通过数不为新队列文件背书，合并新快照后须重验集成。
- Linux seccomp 默认拒绝规则及 512 MiB 限制通过真实 libc 文件打开/建连与超限分配检查；真实子进程继承 GPU/queue FD，inode、父进程与 flock 冲突检查通过。Windows 只有 Job 内存/进程数限制及 Python audit 文件/网络拒绝，缺少 OS 级文件/网络隔离；不能声称跨平台沙箱契约已全部满足。
- MATH revision 21a5633873b6a120296cce3e2df9d5550074f4a3 的 14 个 parquet 哈希及 7500/5000 来源数量核验通过。12500 gold 自洽普查：A 接受 9542，B 接受 10306；其余按 invalid_gold 语法原因排除，未观察到未解决 worker 错误/超时。最终 A actor_train3053 / sealed_test2504，B actor_train3349 / sealed_test2706；两套均独立保留 debug32、G1 200、G2 128、reserve128、dev256，原始全部 test 哈希在资格筛选前预留。自洽不证明原解答数学正确。
- 只读下载并哈希核验完整 512 题/758 节点产物；严格最后标记重判发现 20 条 sibling 奖励由0改为正确，19 个伪混合消失：真实重判 mixed 为35/758（4.62%，旧54/758）；5 条主链改判后493/512正确（96.29%，旧488/512）。原产物未覆盖。旧评分器多节点 test4/26 对 Random期望3/26使用旧污染标签；缺逐节点预测，修正后的 scorer 排序/校准/配对区间尚不可恢复，不作优势结论。
- 同一批主链离线 step_gap32_v1 覆盖：至少2点84.57%、至少4点39.06%、无节点0.98%；候选排除最终答案标记后位置。这只是可用切点覆盖，不是新混合率或训练增益。
- 新服务器 SSH34591、hostname cs-c58a3-afbe0-server 已核实；代码独立部署 /root/data2/w2s_mvp/releases/g0_20261125_v2，CPU数据/日志在 runs/G0_20261125_cpu_v2，v1保留。CUDA_VISIBLE_DEVICES为空，缓存/临时/日志/产物均在项目内，未改旧任务快照或队列自有代码。tiny G1/G2 smoke生成64/288 Token、零更新，明确 gate_passed=false。
- 本地证据 runs/G0_20261125/report.json、math_v2/、linux_artifacts_v2/、teachability_analysis_v2/；交付说明与具体CLI见 docs/G0_HARD_MATH_DELIVERY_20261125.md。尚需 Windows OS 隔离（或明确修订跨平台要求）、完整模型资产哈希与复核的新队列清单，才能重新评估 G0/生产接入；数值 audit 仍保守 formal_training_ready=false。
- blocked报告、交付说明与源码哈希清单已独占写入并回读核验至服务端 runs/G0_20261125_cpu_v2/；本地 published_delivery.json 保留 SHA256。已通过 orca reply 向 Coordinator 回传（msg_03bdfc7b5203）；历史标签更正另已发送 msg_11259d449ae7。
- 学习状态仅为接触到“奖励解析会制造伪混合”“无候选题不能通过删除分母抬高机会率”。入口 answers.final_region → verify_rational → hard_math_probe.probe_summary；副本练习见交付说明，未收到用户实操/复述，未标记独立掌握。普通任务完成不触发收工 Word 归档。

## 方案交付：更难数学题池与两轮 B 规格（2026-11-25）

- 按 Coordinator 转发请求完成严谨性复核；本轮未 SSH 写入、未部署或启动任何新 GPU 实验，未更改现有训练代码。512题完整结果按本轮提供的数据解释，没有声称重新下载独立复算。
- CPU复现当前答案解析器两个问题：嵌套最终boxed可能漏识别并回退前面的答案；非法逗号表达式可能被转成整数。反例仅复现，尚未修复。正式MATH任务必须先更新数据/奖励契约并通过回归。
- 交付 docs/HARD_MATH_COEVOLUTION_B_SPEC_20261125.md 及同名.json：保留14B-Instruct、严格标量有理数答案子集、32题排故+128题独立探针、统一64/32/64切点、默认3B scorer；H和R2等预算，R2中点刷新后继续训练，才能比较Frozen/Refreshed。
- 绝对B0/B1、数据revision、最终长度与数值/显存门槛保留pending，须开发实测后按已给公式填入lock.json；这些是规格，不是运行完成或研究有效性结论。
- 已用官方Math-Verify代码核对近似/strict/timeout边界，官方模型card/API核对参数。来源快照和哈希在 runs/analysis_20261125/hard_math_primary_sources；反例与Brier/内存算术在 hard_math_spec_checks.json。机器规格JSON及Markdown结构检查通过。
- 学习接触：奖励器错误可以制造伪混合；第二轮结束才刷新不会在两轮内产生可识别的刷新效应。尚无用户独立练习反馈。

## 最新：GPU 2 审计准备完成，启动受资源占用阻挡（北京时间 2026-11-25 17:48）

- 用户在本聊天明确授权启动派单实验；实际核查新服务器 34591（cs-c58a3-afbe0-server）后，GPU 2 已被其他任务占用。17:47:57 GPU 2 为 74513/81920 MiB、利用率 91%；VLLM::EngineCore PID 57481 使用 74504 MiB。没有提交 GPU 任务，没有安装等待队列/监视器，也没有修改远程文件或现有进程；等待时间未知，不能给出 GPU 完成时间。
- 只读下载原 mixed_probe 的固定输入，本地核验 4 个不同 TRAIN 题、16 分支、3267 后缀 Token及缓存概率长度/有限性；既有 releases/mixed_probe_20261125_v1 的 32 项源文件哈希核验通过。此核验针对旧快照，新审计尚未部署，服务器 CPU 验证仍待执行。
- 新增 w2s/logprob_audit.py 和 tests/test_logprob_audit.py，保持训练/采样主路径原样。准备共享前缀/单条/批量前缀缓存、dummy token、全序列、logits_to_keep、BF16/FP32、SDPA/eager 和梯度敏感性对照；输出 p50/p95/p99/max、ratio 越界及 active clipping。保留原 behavior log-prob，ratio-one 仅作梯度诊断，不作修复。
- 本地相关 CPU 测试 21 passed，1 条既有 PEFT 提示；覆盖真实 tiny 模型前向/反向、参数未更新、缓存与因果对齐、已结束行 dummy、共享锁被占和 GPU 忙时拒绝启动。CPU 通过不代表 14B 数值验收通过，也未定位 BF16 差异来源。
- 说明 docs/GPU2_LOGPROB_AUDIT.md；证据 runs/gpu2_verify_20261125/preparation_summary.json、remote_readonly.json、cpu_tests.txt 和 source/。后续待空闲资源，先做服务器 CPU/新不可变快照校验和数值审计；development、共驻显存及 batched eval 测速尚未运行。
- 学习接触：有限精度执行路径的一致性与“能更新参数”是不同验收项。入口 forced_cached_logps/full_logps；副本练习为修改已结束行 dummy 并预测活跃行输出。尚无用户实操反馈，不记录为独立掌握。

## 最新：协同演化方案复核与诊断完成（北京时间 2026-11-25 17:05）

- 本轮仅做设计审查、现有日志只读核验和本地统计，未启动新 GPU 任务、未修改远程运行配置；现有 GPU 3 标注及 scorer 接续不受影响。
- GPU 2 独立诊断 completed：新鲜 on-policy 混合组触发一次非零更新，梯度范数 0.07459，192 个张量变化；3267 新生成 Token、137.76 秒。log-prob p99 差 0.1630、最大差 0.4838，formal_training_ready=false；诊断 adapter 不作为正式训练起点。17:05:23 GPU 2 为 0 MiB/0%。
- GPU 3 同时为 299/512 题、38 个混合节点，接续 watcher 仍等待；此次统计锁定较早的 284 题/422 节点快照，不混用实时分母。快照 37 混合节点（8.77%，按题 bootstrap 95% 区间 5.88%–11.89%），54 题无候选，仅 23 题有 4 个节点。不能据此认定 GSM8K 总体准确率天花板。
- 复核提案：共同热身后比较 Entropy/Frozen Scorer/Refreshed Scorer；保留 mixed BCE+cost，排序为辅助，持续随机审计；同题多个节点聚合更新并按题统计；严格训练生成预算，scorer/审计/评测成本单列。本方案尚未实施或采纳为新运行配置。
- 文档 docs/COEVOLUTION_REVIEW_20261125.md；可复算脚本及 JSON 在 runs/analysis_20261125/analyze_coevolution_review.py、coevolution_review_summary.json。唯一题/节点、前缀、奖励和总 Token 断言通过；这是日志分析，不是新训练复现。
- 学习接触：四分支经验方差有有限样本偏差，混合组只表示非零奖励优势机会；相关节点不能当独立题目。尚无用户练习反馈，不记为独立掌握。

## 最新：GPU 2 零更新原因与混合节点诊断（北京时间 2026-11-25 16:49）

- 用户报告 GPU 2 再次空闲。核查前一任务于 16:42:48 结束：工作进程退出码 0，32768 训练生成 Token、7606 评测 Token、总计 40374；但更新为 0，调度验收 failed，原始状态/日志保留。
- 31 组实际奖励：29 组全对、1 组全错、1 组预算尾部不完整；25 组发生选点分叉。没有混合组，因此标准相对优势为零，update 的有效反向路径未得到检验。起终点 development 都为 15/16，不构成学习效果证据。原任务约 21.5 分钟，不是 OOM 或 GPU 进程崩溃。
- 准备独立诊断而非原样重试：从已落盘标签的 train split 中取 4 个不同问题的历史混合节点，初始 14B 在固定前缀新采四分支，记录缓存采样/全序列重算 log-prob 差，并检查一次真实非零梯度与 LoRA 权重改变。选择偏差明确，仅用于工程。
- 若新采样仍全部同奖，仅用旧的真实混合分支和重新计算的参考 log-prob 检查反向路径。旧标签缺失原行为 log-prob，因此此备用路径不能宣称通过 on-policy 概率检验。所有概率核对来自新采样；诊断 adapter 禁止用于正式对照初始化。
- GPU 3 原始标注和 phase 2 接续保持不变。新诊断计划见 docs/MIXED_NODE_PROBE.md；只用 GPU 2，新输出/快照单独保存，不自动重试失败任务，不自动启动正式 RL。
- 16:51:45 实际启动独立混合节点诊断：调度 PID 43205、工作 PID 43216，GPU 2 UUID GPU-34c88f6b-c903-1130-23d0-91735daf479c。服务端 CPU 检查 89 passed / 1 skipped；所选训练题 ID 为 13、15、16、24，四个节点最多生成 31232 个新 Token。
- 代码快照 /root/data2/w2s_mvp/releases/mixed_probe_20261125_v1；产物 /root/data2/w2s_mvp/runs/mixed_probe_20261125/probe；队列日志 queue/14b_mixed_node_diagnostic.log。初估 5–15 分钟，预计北京时间 16:57–17:07 完成，加载/新采样/概率核对/一次反向与保存均包含在内。
- 16:53:41 核验新诊断已有首组真实输出：train/shuffled/13 的 node64，新采 992 Token、四分支奖励 [1,0,0,0]、均正常结束。GPU 2 使用 29623 MiB / 68%。首组缓存/重算 log-prob 最大绝对差 0.4838、99 百分位 0.1630、ratio 超界 0.71%、实际激活 clipping 0.50%；这是单组诊断，不代表整体数值验收通过。此时尚未执行最终反向更新。
- 同时 GPU 3 标注为 268/512 题、33 个混合节点，接续监控 31563 仍为 waiting_for_labels_and_boundary。其他卡的瞬间低利用率没有被当作可占用授权或稳定空闲证据。
- 学习接触：组内奖励一致会使标准化相对优势为零；没有 optimizer 更新时，起终点评测不变并不证明训练有效或无效。代码入口 w2s/core.py 的 relative_advantages；小练习可比较 [1,1,1,1] 与 [1,0,1,1] 的输出。尚无用户练习反馈。

## 当前补充：GPU 2 的 14B actor 预检（北京时间 2026-11-25 16:21）

- 用户明确要求利用新空闲的 GPU 2。启动前再次确认 GPU 2 无计算进程、显存 0 MiB / 利用率 0%；现有调度 16585 与接续 31563 只分配 GPU 3，无 GPU 2 排队任务。
- 启动随机节点四分支 GRPO development 预检：Qwen2.5-14B-Instruct、LoRA rank16、seed42、32768 训练生成 Token，最大回答 2048。预留 train/shuffled/512:752 的 240 题用于预检拟合，752:768 的 16 题用于起终点检查；正式 test 不参加。不是方法效果实验。
- 为已授权并行增加 concurrent_admission：仅绕过全局串行锁，仍复用根目录 deployment/locks 下同一 GPU UUID 排他锁及空闲复核。默认串行行为不变；GPU 3 的原进程、源码快照、锁和后续 phase 2 计划不变。
- 新快照 /root/data2/w2s_mvp/releases/actor_preflight_20261125_v1；产物 /root/data2/w2s_mvp/runs/actor_preflight_20261125；plan.json 为命令，queue/ 为调度日志，random_development/ 为模型和指标。所有缓存/临时路径仍在 /root/data2 下。
- 服务端完整 CPU 测试 85 passed / 1 skipped，包含 development 隔离、并行准入与 GPU 锁排他；启动时间 16:21:04，调度 PID 35389。预计运行 15–40 分钟，约 16:36–17:01 完成，含加载、训练采样和起终点 development 检查，依据当前 14B 采样吞吐外推且尚未实测 actor 反向耗时。
- 16:21:52 核验工作进程 PID 35405 正在加载，GPU 2 已使用 14841 MiB；GPU 3 标注继续到 177/512 题，原接续任务保留。此时尚未宣称模型已完成第一次更新。
- 16:22:44：14B 加载后 manifest 已生成，实际核验 240 个拟合 ID 与 16 个 development ID 互不重叠、且全部避开 512 题标注池；没有评测 test 题。GPU 2 为 29041 MiB / 59%，正在起始检查。GPU 3 继续到 179/512 题。
- 任务达到预算后验证真实有限更新与账本，失败不自动重试；概率漂移、截断等仍需审阅，不能把通过该工程预检当作正式四组研究结论。
- 学习接触：开发集用于调试配置，正式测试集用于最终泛化评估。代码入口 w2s/data.py 的 development_eval；可在 tests/test_local_data.py 的小样本中改变 train_offset，预测训练/检查 ID，验证互不重叠。无用户练习反馈，不标记掌握。

## 当前：phase 2 批量版接续已登记（北京时间 2026-11-25 16:06）

- 用户要求增大 phase 2 batch、提高利用率。实现真正的带 mask 批量前向、最后真实 token 池化、批量验证；保留完整前缀、原始随机分组、每次更新 8 个样本、学习率及 3 epochs。尾部不足一批时按样本数加权。
- 新版预检固定比较 microbatch 1/4/8，先检查最长训练前缀，再用相同样本同步计时；按通过显存检查的实测速率选择。预检无 optimizer 更新，容量候选失败只淘汰该档，训练失败不自动重试。GPU 实测尚未开始，不声称加速倍数。
- 本地 75 passed / 10 skipped；服务端 84 passed / 1 skipped，含 logits/梯度/补齐/尾批/保存重载及隔离锁下的真实 CPU 子进程交接测试。代码快照 /root/data2/w2s_mvp/releases/scorer_batch_20261125_v2。
- 接续监控 PID 31563 于 16:06:17 启动，状态 waiting_for_labels_and_boundary。当前标注 PID 16598 保持运行；134/512 题、195 节点、780 分支、189840 生成 Token、13 混合组，无截断。标签仍由原始 v1 产生。
- 16:07:06 复核：138/512 题、199 节点、796 分支、192835 生成 Token，无截断；监控仍在等待，原工作进程存活。原 v1 与新 v2 源码哈希均与各自快照一致。GPU 3 为 29761 MiB / 78%；GPU 2 此时刚显示空闲，本次没有提交额外任务。
- 原始进程提前 import 了单样本 scorer，不能通过修改磁盘配置热更新。已在原 scorer/ 下登记 BATCH_HANDOFF.json，利用其已有目录保护，在标注完成后、旧 scorer 加载前触发明确的 FileExistsError。旧 pipeline/queue 届时显示 failed 是有意的阶段替换，日志原样保留；任何其他错误均阻止接续。
- 接续仅在上述预期边界、原锁释放且 GPU 3 空闲后运行新 scorer。计划 phase2_batch_handoff_plan.json；状态 phase2_batch_handoff/status.json；日志 phase2_batch_handoff/scorer.log；新输出 scorer_batched/。这些路径均位于 /root/data2/w2s_mvp/runs/teachability_20261125。不启动额外 RL，不占用其他 GPU。
- 标注剩余机械估计约 2.1 小时，约 18:10–18:20 完成；题目差异可能推迟。phase 2 暂估 1–4 小时（含加载、预检、拟合及评测），总准备预计约 19:10–22:20，均为 11月25日北京时间。接续开始时记录完成时间区间，preflight.json 记录实测吞吐，epochs.jsonl 记录实际训练耗时。
- 学习：接触到 microbatch 与有效 batch 的区别。入口 w2s/node_scorer.py 的 backward_batch；可在副本把 microbatch 从 8 改成 4，预测前向次数及 optimizer 更新次数，再运行 tests/test_scorer_batch.py 验证。尚无用户练习反馈，不标记掌握。

## 原始层次 B 流水线启动记录（2026-11-25，phase 2 以以上接续方案为准）

- 最新用户授权按四分支混合奖励概率与成本监督小模型，在空闲 GPU 开始。此前禁止启动、双侧置信硬筛和梯度投影方案均已被本次指令替代；不把本次称作 TA-OPD 复现。
- 两台机器只读检查：旧机两张 A800 忙，新机 GPU 0–2 忙、GPU 3 空闲。仅在新机 GPU 3 启动，未触碰其他任务。
- 北京时间 15:20:03 启动，监督进程 16585、工作进程 16598。源码快照 /root/data2/w2s_mvp/releases/teachability_20261125_v1；产物 /root/data2/w2s_mvp/runs/teachability_20261125。缓存/临时路径与全局/GPU 锁沿用项目根目录，位于 /root/data2 内。
- 自动阶段：冻结 Qwen2.5-14B-Instruct 标注 512 题、每题至多 4 节点、每节点 4 条后缀；完成后同进程释放 14B，训练 7B LoRA rank 8 双头（混合事件 BCE、归一化分支成本 MSE），3 epochs。题级 384/64/64 切分，主链奖励不进入标签。
- 初估标注 2–8 小时、特化 1–4 小时，整条准备流水线预计北京时间 11月25日18:20 至 11月26日03:20；尚无 14B 题目吞吐，待进度修正。这不是正式四组 RL 的完成时间。
- 已部署快照服务端测试 66 passed / 1 skipped；本地进一步接入 learned 选点、四兄弟分组、训练池 offset 和概率裁剪诊断后 62 passed / 9 skipped。进一步接口目前仅本地，未修改正在运行的快照。
- 本地随机分叉四兄弟 synthetic smoke：训练生成精确 256、评测 96、4 次更新；不是数学效果。正式 14B actor 预检和 GRPO/random/entropy/learned 对照尚未启动。
- 15:21:47 核验已完成首题：838 个生成 Token、1 节点、4 后缀，四条均正确，mixed_group=0；未截断。首题采样 21.8 秒，GPU 3 使用 29,253 MiB、利用率 78%，Torch 峰值 allocation 27.95 GiB。已有真实标签，尚未开始 7B 特化或 14B RL。单题速度不足以收窄时间估计。
- 15:23:14 后续核验：已完成 6/512 题、5 个节点、20 条后缀、4907 个生成 Token，无截断；目前 mixed=0，样本太少不判断可学性。GPU 3 29,487 MiB / 92%。当前速度机械外推标注约两小时，仍保留 2–8 小时范围以覆盖题目差异。
- 本地最后一轮针对新增 RL 接口/数据隔离/画图/队列的检查 35 passed / 5 skipped；已去除空预算尾组的空张量统计，四组接口仍待 14B GPU 预检。v1 同进程的 peak_cuda_gib 是累计峰值，不应直接解读为后一阶段的独立峰值。
- 新方案与边界见 docs/TEACHABILITY_RUN.md。学习状态：接触到 g4=1-p^4-(1-p)^4、有限全错不证明 p=0、非零相对优势不保证泛化收益；无用户独立练习反馈。

## 历史：重新设计与暂停（2026-11-25，已被本次启动授权替代）

- 用户纠正：候选节点应体现“大模型确定、小模型不确定”；研究目标包含特化 7B 判断节点价值，给 14B 提供有效训练信息。此前把概率差值直接当价值、排除评分器特化的设计已撤回。
- 暂停此前预检、训练、标签采集与排队启动计划；本轮仅设计和本地恢复。新方案见 docs/NODE_VALUE_REDESIGN.md，所有新增设置均为待审阅提案。
- 北京时间 15:10:36 只读核验 PROJECT_WORKERS=[]；未发现本项目训练、队列、并行调度或标签采集进程，没有提交新任务。该记录仅代表该时刻与可见进程范围。
- 撤销上轮尚未实现的 probability_audit 测试及导入；本地 tests/test_core.py 恢复后 12 passed。训练实现未修改，新设计尚无运行证据。
- 14B/7B 仍为当前模型配对。7B 初始分布用于固定候选筛选；特化后的价值分数与语言生成置信度分开定义，避免特化使候选规则自行改变。
- 下方为历史记录，历史“下一步”、启动授权与禁止价值头等表述均不得覆盖本段。

## 历史用户修订：14B 训练 + 7B 冻结评分（2026-11-25，已被最新指令替代）

- 用户要求当前只比较模型引导选点、随机分叉与纯 GRPO，不做蒸馏；模型改为 14B 训练策略 + 7B 冻结评估器。之前 7B+7B、探针替代、价值头/OPD 下一轮方案均已撤回或标记历史，不据其启动任务。
- 沿用 log-prob gap 路线；同参数量并非不能算分歧，完全相同权重/输入才使初始真实分歧为零。14B/7B 大小差异本身不保证分数有效。
- 14:59:56 只读核验 Qwen2.5-14B-Instruct 与 7B-Instruct 分片齐全、token→ID/模板/特殊 Token 配置一致；尚未做新配对 GPU 加载或训练预检。
- GPU 0–2 正忙，GPU 3 空闲（当时快照）；本轮未启动任何新模型任务。两模型权重文件合计 44.77 GB，显存峰值待真实验证。
- 新设计 docs/NEXT_14B_7B.md：拟完整 1319 题起始/终点评测；2048 生成上限由训练侧截断诊断决定是否统一改4096；7B读取完整前缀。旧 512 上限不再用作正式新实验默认。
- 下一步是修改配置/补预检与测吞吐；预检初估 30–60 分钟，正式整批耗时待 14B 测量后报告，不能复用旧 3B 时间承诺。

## 首批完成与分析（2026-11-25，北京时间约 14:28 起核验）

- 四任务正常完成，退出码均为 0；并行批次于 14:26:45 完成后处理。14:28 四张 GPU 均空闲，仅代表该检查时刻。
- 三组训练生成量均为 65536。起始 28/32，最终 GRPO 29/32、random 31/32、weak 29/32；更新 19/21/19 次，含加载评测耗时 28.3/39.1/38.4 分钟。weak 对 random 逐题净少 2 题，精确配对 p=0.50；只有单种子和 32 题，不支持优势或等效结论。
- 标签采集完成 64 题、242 节点、968 条分叉；48 个混合标签，生成 154279 Token，用时 24.9 分钟。已核验按题划分及与 pilot 训练池不重合。
- 下载原始证据 28 个文件，复算预算、奖励、源码/样本哈希及前缀；分析脚本断言通过。报告、下一轮方案和图在 runs/analysis_20261125/。这次属于日志分析，不是独立重训复现。
- 离线已采节点子集内：gap 混合组率 26.6%，随机 19.3%，但按题区间跨零且成本更高；不当成线上改善证据。训练前重算 log-prob 与缓存采样概率存在最大 0.42–0.88 的绝对差，尚待诊断其影响。
- 下一轮提案：冻结概率审计、四模型 256 题复评（合计约 1–1.5 小时）；价值头与扩标签；通过后四方法×三种子、每组 131072 Token（约 5–8 小时）。OPD 随后单独消融。仅完成方案，未启动这些新任务。
- 学习状态：接触到“混合奖励触发更新，但不等于泛化收益”、按题统计与等 Token/等算力区别；尚未收到独立练习反馈，不标记掌握。

## 时间预估约定与本批估计（北京时间 2026-11-25 13:54）

- 用户要求以后每次启动实验报告预计耗时与完成时间，已写入 AGENTS.md。
- 此次核验四任务均运行中；三组 pilot 已完成起始 32 题评测并进入训练，各目标为 65536 训练生成 Token。按预检训练耗时和本批约 5.2 分钟/次评测外推，暂估还需 30–60 分钟，约 14:25–14:55 完成，含余下训练与评测；有效更新频率与并发负载可能改变耗时。
- 节点标签已完成 15/64 题、57 节点，累计运行约 380 秒；按当前题目吞吐，暂估还需 20–35 分钟，约 14:15–14:30 完成。题目长度和分叉长度变化带来不确定性。
- 两项均为运行时间估计，不是完成验收或效果结论；后续检查根据实际进度修正。

## 最新：四卡并行批次（北京时间 2026-11-25 13:47）

- 用户明确授权四卡空闲时并行运行，覆盖本批次原先串行执行偏好；默认错峰规则不变。新服务器文件仍全部位于 /root/data2/w2s_mvp。
- 真模型 weak 预检已通过：8192 训练生成 Token、总生成 12260、2 次 optimizer 更新，峰值 CUDA allocation 7.74 GB。8 题评测不用于判断方法效果。
- 旧串行调度 PID 271 已正常停止，无活跃训练被终止。新增冻结模型标签采集与有限四任务并行调度，服务器完整测试 62 passed / 1 Windows 专用 skipped。
- 并行调度 PID 1299：GPU 0 / PID 1308 运行 GRPO，GPU 1 / PID 1316 运行 random，GPU 2 / PID 1324 运行 weak；均为 65536 训练 Token、seed 42，评测单列。
- GPU 3 / PID 1332 采集节点价值标签：64 道未进入 pilot 训练子集的 GSM8K train 题，按题分 48/16；至多 256 个节点、1024 条分支，生成上限 557056 Token，独立记账。此批仅准备评分器/OPD 后续实验的数据。
- 13:47:53 已核验四进程各占一张 GPU，权重分片加载日志已产生，缓存/临时路径全部在项目内；待确认首条真实生成输出。
- 当前配置 runs/queued_20261125/parallel_plan.json；当前状态/日志在 parallel_queue/，三组结果在 pilot/，标签在 node_labels/。本地监控新增并行状态及标签任务名称。
- 数据分析按用户要求后置；并行墙钟测量共享宿主资源，不能直接当作隔离条件下的速度比较。使用说明见 docs/PARALLEL_BATCH.md。以下旧 PID 和串行流程保留为历史。
- 13:49:50 标签已落盘 3 题/12 个节点/7560 个新增 Token；三组 pilot 已加载并正在起始评测。13:50:19 四卡均实际计算，显存约 6733/6733/7723/7975 MiB，利用率约 40/40/40/49%。各卡仅一个本项目进程，监控正确显示四个任务和并行批次。尚未声称三组 pilot 完成；完整运行验收与分析留待后续。

更新日期：2026-11-25（Asia/Shanghai）。项目：Weak-to-Strong 节点选点 + LoRA GRPO。

## 已确认

- 路径硬性规则：新服务器（34591）本项目文件统一在 `/root/data2`，旧服务器（32186）统一在 `/root/blockdata`，包括代码、环境、缓存、临时文件、日志及输出。详细约定见 `AGENTS.md`。

- 原服务器端口 32186 可见两张 GPU；新服务器端口 34591 实测可见四张 A800-SXM4-80GB。本次仅在新服务器部署单卡串行队列，不同时占多张卡。
- 主预算：训练探索生成 Token 严格对齐；评测生成单列，另报告包含评测的总量。
- 默认 3B + 0.5B，GSM8K；7B 为显式配置选择，实际适配待 GPU preflight。

## 已完成与已验证

- 编写评分、分叉、共享节点前缀、后缀 GRPO 更新、硬预算、评测、日志、绘图和双卡启动脚本。
- 本机固定依赖 CPU 环境：24 项 pytest 通过；依赖一致性检查通过；Bash 语法检查通过。
- 最终离线验证目录：runs/verified_smoke_v2。grpo/random/entropy/weak 四组各在 0、128、256 Token 评测，训练量均精确 256。
- 四组真实 tiny Qwen + LoRA 更新步数分别为 6、6、5、4；这是合成奇偶奖励，不是数学效果。
- 生成三组 PNG/SVG 曲线及汇总，人工查看总 Token 曲线布局，明确标注 synthetic。
- 独立代码审查修复了 adapter 未保存基础模型 revision 的问题，并增加回归测试。
- 2026-11-25 服务端部署到 `/root/data2/w2s_mvp`。独立 Python 3.12.16 环境，Torch 2.8.0 / Transformers 4.51.3 / PEFT 0.15.2；原有其他任务环境未修改。完整依赖快照、来源和 SHA256 保存在 `deployment/`。
- 新增队列及本地数据加载后，本机 52 passed / 3 Linux 专用 skipped；服务器 54 passed / 1 Windows 专用 skipped，依赖检查通过。Linux 检查包含严格 600 秒边界、最终复查、锁和真实子进程成功/失败派发。
- 服务器 `runs/queue_cpu_smoke` 四组合成闭环通过，训练 Token 各 256，含评测各 352；GRPO/random/entropy/weak 实际更新数 7/5/6/6。三类 PNG/SVG 曲线已生成，总 Token 图已查看。
- 已核验本地 Qwen2.5-3B/0.5B 权重文件哈希、tokenizer ID 一致性和离线 GSM8K 切分（1024 train / 32 eval）。真实权重的 GPU 加载/训练仍待门槛满足。
- 北京时间 2026-11-25 13:09:49 启动后台队列，PID 487674，PPID=1、独立会话。13:10:51 心跳为 waiting，GPU 3 连续观测空闲 61.9 秒，其余三卡忙碌，尚未启动真模型训练。
- 随后按用户明确的服务器路径规则，将 HF/CUDA/Torch/Triton/Matplotlib/pip 缓存及临时目录固定到 `/root/data2/w2s_mvp` 内，核验新进程环境中的全部路径。队列在尚无训练时重新启动，当前 PID 为 490132、状态 waiting，空闲计时重新开始；旧等待状态保留归档。
- 最后同步 STATE.md 和 QUEUE_DEPLOYMENT.md 时，新服务器 SSH 连续两次拒绝连接，故这两份最新说明暂仅在本地；AGENTS.md 和启动器此前已上传成功。PID 490132 / waiting 是断连前最后核验状态，断连后的状态待重新连接确认。

## 尚未验证

- 本机无可用 CUDA；服务器 A800 真模型预检已启动并完成权重/数据加载，见下方当前运行状态。完整预算、梯度更新验收及方法效果尚待核验。
- 真实显存、吞吐、BF16 采样与训练概率数值差、弱评分成本比例及效果均待实测。
- 无证据表明 weak 优于 random/GRPO；不把测试通过当研究结论。
- OPD 蒸馏项不在 MVP，后续在预算分配验证后单独消融。
- 无 optimizer/RNG 恢复；已保存 adapter 仅供推理/后续显式加载。

## 当前运行状态（北京时间 2026-11-25 13:26）

- 用户授权“没有其他排队进程就直接开始”。13:23 检查四张 A800 均为 0 MiB / 0%，无计算进程；可见进程为 SSH/Jupyter/系统壳程序，未发现训练队列。无 Slurm、at、systemd timers、tmux、screen；仅发现系统磁盘维护 cron 配置。该检查限当前可见容器，不能确认云平台之外的调度。
- GPU UUID 全部与先前不同，旧队列 PID 490132 已不存在；可能是运行环境重建/迁移，具体原因未确认。旧状态保存在 `runs/queued_20261125/queue_before_machine_change`。
- 重新核验依赖及两个模型的全部 SHA256，通过 18 项 Linux 队列测试（含立即启动仍等待忙卡）。为明确授权增加 `--start-now`，只跳过首个任务的十分钟时长，保留空闲检查、锁、启动前复查和后续任务的十分钟门槛。
- 13:25:38 启动 weak 8192 Token 真模型预检：调度 PID 271，训练 PID 280，GPU 0（UUID GPU-9e08ee9d-2b89-e226-f49a-f6bd96dd7cb7）。13:26:32 确认模型与 GSM8K 已加载、显存 7717 MiB、利用率 39%；正在初始评测，尚未取得完整预检通过证据。其余三卡未被本项目使用。
- 产物仍在 `/root/data2/w2s_mvp/runs/queued_20261125`，缓存与临时文件在同一项目根目录内。之前未同步的状态说明本次补同步。
- 13:27:58 初始 8 题评测完成（评测生成 2032 Token）；首个真实训练采样组完成 594 Token，在第 32 Token 处执行分叉。该组五个奖励均为 1，无相对优势，按设计跳过更新；尚不能据此认定预检通过。实测显存 7847 MiB，其他三卡空闲。

## 下一步

1. 队列每 15 秒观察；同一 GPU 连续空闲严格超过 600 秒且最终复查通过，启动 weak 8192 Token 真模型预检。
2. 预检须有非零 optimizer 更新、weak 前向/分叉、有限指标和正确账本；失败停止，不自动重试。
3. 通过后依次运行 grpo/random/weak，各 65536 训练 Token，seed 42，每 32768 Token 评测固定 32 题；任务间重新等待超过 10 分钟空闲。完成自动绘图。
4. 状态/日志：`runs/queued_20261125/queue/`；创建其中的 `STOP` 文件可停止后续派发，当前任务运行至结束。使用说明见 `docs/IDLE_QUEUE.md`。

## 学习证据

接触到：共享前缀的生成计数、前向条件和损失掩码不同；等 Token 不等于等 FLOPs；可教性代理不等于校准价值。

用户尚未实际练习或回答，不能记录为独立掌握。练习入口见 README 的 30 分钟章节，学习反馈可稍后补充。

新增接触到：单次低利用率不代表持续空闲；单调时钟按 GPU UUID 累计观测，异常和采样断档重置计时。本项目的文件锁不能阻止其他用户的调度器抢占。小练习入口见 `docs/IDLE_QUEUE.md`。
