# Agentic ALFWorld V2（Stage 1.5）实验优化联合方案

- **日期**：2026-11-29（Asia/Shanghai）
- **状态**：已获用户授权实施；Preflight 已通过，双卡 Dev 运行中。本次补充已授权迭代免十分钟等待规则，实时实施与验收状态见 STATE.md。
- **研讨记录**：
  - 讨论提纲：[discussion_brief_v2_20261129.md](../runs/agentic_mve_report_20261129/discussion_brief_v2_20261129.md)
  - Codex Ultra（`gpt-6.1-sol`, `ultra`）Round 1 批判与提案：[codex_ultra_v2_proposal.md](../runs/agentic_mve_report_20261129/codex_ultra_v2_proposal.md)
  - Codex Ultra Round 2 分歧裁决与精简定稿：[codex_ultra_v2_round2.md](../runs/agentic_mve_report_20261129/codex_ultra_v2_round2.md)
  - 前置实证与修复依据：[AGENTIC_MVE_EXPERIMENT_REPORT_20261129.md](../runs/agentic_mve_report_20261129/AGENTIC_MVE_EXPERIMENT_REPORT_20261129.md)、[REPORT.md](../runs/agentic_quota_20261129/REPORT.md)

---

## 2026-11-29 调度修订：已授权迭代直接接续

本修订覆盖下文与历史队列文档中的阶段间十分钟等待约定。V2 已按用户授权实施，确认规模锁定为 90 题 × 2 seeds × 5 臂 = 900 episodes；此前“待批准/尚未实施”的文字保留为设计时点记录，当前状态以 STATE.md 为准。

- 本项目已获授权的实验迭代，包括 Preflight → Dev → Confirm 的正常阶段切换及已授权的迭代接续，取消 GPU 连续空闲 600 秒的时长门槛。前阶段正常完成、账本与协议验收通过后，立即查询可用 GPU 并接续。
- 每次启动仍核验实时无计算进程、利用率、可用显存与峰值余量，持有 GPU UUID 锁，经过原启动前复查和冻结资产校验。V2 的至少 3 秒复查间隔保留；忙卡等待和实际验收/加载耗时不属于已取消的十分钟空等。
- 本轮研究问题、方法臂、任务与种子、数据隔离、E/L/k/h、统计判据及各阶段验收条件保持原协议。多卡只拆分互不重复的任务单元，合并时检查完整覆盖。
- 不新增实验、不恢复历史停止任务；全部 STOP 与异常停止、不自动重试规则继续生效。没有当前可运行的已授权任务时让出 GPU。正在运行的 Dev 不重启，政策通过后续阶段的独立接续入口生效。

---

## 1. 核心研究问题与定位

在 V1 实证暴露“预算严重欠用（动态组仅用 23–25 步 vs 独立重试 87–90 步）、先采 4 条提案再问军师的浪费、`no-progress` 误杀正常探索、以及军师信息贫乏”四大瓶颈后，**Stage 1.5（V2）暂不讨论省算力/省预算或训练控制器**，首先在**探索预算完全耗尽**的严格对齐条件下回答一个干净的核心问题：

> **在冻结单路径 ReAct 8B Actor、共同公开世界记忆设施与共同分支展开算子下，14B 三动作军师（`continue / fork / abandon_branch`）能否在相同新增环境探索步数 `E=160` 中显著胜过根重试与规则/熵树搜索，并相对具备相同局部止损能力的无分叉军师展现额外收益？**

- **边界声明**：本阶段检验的是**等新增探索机会下的搜索组织优势**，不冒充等 GPU 秒 / 等 All-In 算力净效率；All-In 成本在六类账本全额公开。只有在等 `E` 条件下证实存在清晰且可归因的搜索优势后，才进入 Stage 2（端到端 All-In 预算分配 / 控制器训练）。

---

## 2. 两轮研讨共识总览（含与 Codex Ultra 的关键修正）

| 议题 | 原始痛点 / 初始设想 | 经两轮辩论后的联合定稿 | 解决的隐患 |
|---|---|---|---|
| **1. 调用顺序与补采** | 先生成 4 条候选再问军师，浪费算力 | **1B（共享公开门控 + 1 条 Actor 草案 + 按需补采）**；分叉使用全树臂共享的**受控排除展开算子 `O`**（至多 2 次自然补采 + 1 次 `admissible \ {draft}` 约束差集保底） | 消除 `continue` 节点 3/4 提案浪费；解决 8B 高置信犯错时纯拒绝采样导致 `fork_degenerated` 扼杀 14B 纠偏的问题 |
| **2. 军师信息与架构归属** | 军师信息不足；若把跨尝试地图也塞给 Actor 会改变原基线定义 | **主线采用架构 X**：`ActorView` 与 `ControlView` 严格分离——8B Actor 保持标准单路径 ReAct 不变，结构化世界记忆 + 树前沿摘要由 **Controller / Scheduler / Selector 共享**；开发侧单列 12 题 `N_Y`（Actor 带跨尝试地图）与 `D3_ctrl_raw` 做对照 | 避免同时改强 Actor prompt 混淆归因，同时用开发对照检查是否“给 Actor 挂地图就够了” |
| **3. 行动空间与自由度** | 纯 `{continue, fork}` 无法提前止损；开放任意 `backtrack(node_id)` 又太难归因 | **三动作 `{continue, fork, abandon_branch}`**，首轮冻结 `k=2, h=12`，`abandon_branch` 仅触发局部 `end_path` 并交由全方法共享调度器恢复 frontier 或 `restart_root`；`D_no_fork` 保留 `abandon_branch` 并禁用隐式前缀分叉 | 允许军师及时止损死胡同，同时通过 `D3_1B vs D_no_fork` 干净分离“中间分叉”的增量贡献 |
| **4. 全预算对齐协议** | 希望各方法把预算完全用完再比较优势 | **Full-Budget Until Public Success**：主探索预算 **`E = live_steps + spec_steps = 160`**、单路径上限 **`L = 50` 动作调用**；**取消 `4/6 reset` 科学约束**（仅设不绑定的安全护栏 `R_guard = E + 1 + audit_resets`）；`reset/replay` 与控制器开销在六类账本全额单列 | 消除“固定 4 reset 导致短轨迹方法只拿到 12–36 步、长轨迹拿到 160 步”的假对齐 |
| **5. 公开终态（`done`）与防泄漏** | 成功是否应立即停止并锁定提交 | **有条件启用原生公开终态吸收**：拆出 `raw_env_done` 与 `local_step_limit_reached`（按 `len(actions)>=L` 而非 `moves`）；**动用 GPU 前必须先在冻结远端环境包上做 CPU 实测验收 `raw_env_done` 语义** | 拒绝直接放行当前 [env_adapter.py](../w2s/agentic/env_adapter.py#L244) 混入隐藏 `won/lost` 的混合 `done` 字段 |
| **6. 停滞判定、视界与资源池** | `no-progress` 误杀 `look/inventory/close` 并终结整题；`libdownward.so` 曾引发 EDQUOT | 废弃单一 `no_progress` 硬停，拆分为 **4 个解耦公开信号**，仅触发审阅或局部 `end_path`；`h=12` 改为可续跑调度量子；沿用 11:57 `_IDLE_PDDL_ENVS` 解释器复用池（**不手工 `dlclose`**），并发活跃句柄设上限（如 4），同时将 `evaluate_explored` 改为分支身份绑定的密封不可变记录 | 避免误杀探索；避免归还解释器句柄后跨游戏复用污染旧分支评测状态 |

---

## 3. 四大模块 V2 详细设计

### 3.1 议题一：1B 单草案审阅 + 共享受控排除展开算子 `O`

1. **共享公开触发门控**：所有控制基线与军师共享同一审阅机会集合（与 draft 内容无关，确保 `1A/1B` 触发点一致）：
   - `t = 0`（起点审阅）；
   - 每经过固定步数（如每 `3` 个新执行步）；
   - 或公开异常信号触发（连续 2 次无效反馈、公开循环告警、长期停滞窗口 `W=12` 到期）。
2. **1B 执行流程**：
   - 在每个动作边界先生成并规范化 1 条 Actor 草案 `a0`（**不执行环境动作**）。
   - 若不在审阅点，或军师返回 `continue`（含 JSON 解析失败回退），**直接执行原 `a0`**，零多余提案。
   - 若军师返回 `abandon_branch`，记 `a0` 为 `review_discarded`，关闭当前局部路径并交由公共调度器选择下一可续跑 frontier 或 `restart_root`。
   - 若军师或规则返回 `fork`（先核验剩余 `E` 与恢复可行性，默认 `k=2, h=12`），调用全树臂共享展开算子 **`O`**：
     1. 复用已规范化的合法草案 `a0`（若候选池已有第 2 个不同合法动作如 `H4`，直接复用）；
     2. 否则用原 Actor prompt 自然补采，最多额外 **2** 条，拿到第 2 个不同合法动作即停；
     3. 若仍重复/无效且 `admissible \ {a0}` 非空，最后 1 次在该差集内做**受约束动作选择/解码**生成 `a1`（**严禁向 Actor 注入军师自然语言建议或目标提示**，纯合法动作集差集；工程上必须在 Action 槽位做完整合法动作约束选择并校验规范化后 `a1 != a0`，而非仅删 prompt 文本）；
     4. 仅当 `admissible \ {a0}` 真为空集时才记录 `fork_degenerated` 并退化为 `continue`。
3. **`H4` 熵基线公平红线**：
   - `H4` 仍严格在相同公开审阅点生成 4 条**自然候选**计算原动作分歧熵 `proposal_entropy()`（禁止把 1B 单条草案的 token 熵伪装成动作熵）；触发 `fork` 时直接复用已付费的 2 条不同合法候选，全部 4 条采样开销如实计入六类账本。
4. **独立随机流与样本键**：
   - 分离 `actor / controller / supplement / root_retry` 独立 RNG 流，按 `(task, seed, public_prefix_hash, purpose, draw_index)` 绑定采样键，并记录 `draft_count / natural_supplement_count / constrained_supplement_count / K_eff / review_discarded`。

### 3.2 议题二：架构 X、`ControlView` 结构化摘要与三动作边界

1. **严格视图分离（架构 X）**：
   - **`ActorView`**：仅含当前分支目标、当前分支历史观察/动作、当前 `admissible`；**不注入**跨尝试地图、兄弟分支发现、军师解释或失败动作黑名单。
   - **`ControlView`**（供 `D3_1B`、`T_rule`、`H4` 调度器与 `NonOracleSelector` 共享，所有字段回指本 arm 自身已付费的公开观察，确定性规则解析、无法解析标 `unknown`）：
     - **当前分支块**：`goal` 原文、当前位置（若公开）、当前 `obs`、`admissible`、最近 `k` 步 `(action, obs)`、`depth`、`L_remaining`。
     - **世界记忆块（严分“分支物理态”与“世界发现知识”）**：
       - 跨分支可共享**历史发现事实**（例如“分支 B1 曾在 `cabinet 2` 见到 `mug`”，附 `source_node/step`）；
       - **严禁跨分支继承物理当前态**（兄弟分支已拿起/清洗 `mug`，不代表回溯后的当前分支手持或已清洗该物体）；
       - 容器探索态五分法：`unvisited` / `visited_unopened` / `opened_partial` / `observed_empty` / `stale`；`clean/heat/cool` 仅在公开反馈确认时更新。
     - **搜索记忆块**：当前精确可重放前缀的 `tried_actions` 及反馈结果（按精确前缀索引，不只按 `obs_digest`）、最多 4 个活跃/挂起 `frontier`（含不透明 ID、`status`、`depth`、最近证据、已试出边、`L_remaining`、恢复所需 `replay_steps`）、近期失败/循环原因。
     - **资源与草案块**：`E_remaining`、`L_remaining`、恢复可行性、当前 `draft` 及其合法性、当前允许的可行动作集合（`feasible_actions`）。
2. **三动作与防零步死循环护栏**：
   - 开放 `{continue, fork, abandon_branch}`，**禁用全局 `stop`**。
   - `abandon_branch` 只结束当前局部路径，严禁立刻重激活刚关闭叶子；**每次恢复 frontier 或 `restart_root` 后，必须至少执行 1 个新环境步才允许再次 `abandon_branch`**（由 `feasible_actions` 掩码硬保证，防止 `draft -> abandon -> reset` 的 `E=0` 空转）。
   - Lookahead 后缀（`h=12`）期间不递归调用军师，保持各树臂分叉层数与控制频率严格可比；分支 `fork` 时优先用当前现存句柄执行首条子分支，仅为其余子分支恢复前缀，减少无谓重置。
   - `D_no_fork` 拥有与 `D3_1B` 相同的 `ControlView` 与 `{continue, abandon_branch}` 权限，但关闭 `fork` 且禁止在 `abandon_branch` 后通过恢复祖先改动作来偷做中间分叉（只允许 `restart_root`）。

### 3.3 议题三：全预算耗尽（`E=160, L=50`）、公开终态与六类账本

1. **预算定义（Full-Budget Until Public Success）**：
   - 主探索预算：**`E = live_steps + spec_steps = 160`**；单路径硬上限：**`L = 50`**（按实际环境 `step()` 调用次数 `len(actions)` 计数，不依赖可能不计无效动作的 `moves`）。
   - 每次新探索动作调用均扣 `E`（含非法、`Nothing happens.`、`look/inventory` 及最终未被选中的 speculative 步）；共享前缀拷贝与提升不重复计费；`replay` 计入 `P` 并逐步校验公开摘要（不匹配即 fail closed 停止，不自动重试）。
   - **取消 `4/6 reset` 科学上限**：设非绑定程序护栏 `R_guard = E + 1 + audit_resets` 并逐题验收 `resets < R_guard`。除触达已验证的原生公开成功终态或工程异常外，所有失败题必须跑到 `E == 160`（剩 1 步也执行 `continue`，增量执行 `fork` 不因凑不够完整 `k×h` 而提前弃题）。
2. **原生公开终态契约（GPU 前必做 CPU 验收）**：
   - 将 [env_adapter.py](../w2s/agentic/env_adapter.py#L244) 中的 `raw_env_done` 与 `local_step_limit_reached`（`len(actions)>=L`）彻底剥离，在线绝不混入 `state["won"]` / `state["lost"]` / reward。
   - 在冻结的 `:34591` 远端 ALFWorld/TextWorld 环境包上执行专项 CPU 验收脚本，实测确认：(a) `raw_env_done` 是否仅对应任务成功（无失败终态）；(b) wrapper 是否注入外部 time limit；(c) 无效命令是否增加 `moves`；(d) 第 `L=50` 步恰好触发 `raw_env_done` 时是否先锁定成功。
   - 泄漏审计升级为白名单 + 非干扰测试：固定公开轨迹并篡改隐藏 `won/score/reward` 不得改变控制、摘要与选择；变更合法 `raw_env_done` 才触发统一锁定提交。
3. **六类透明成本账本**：
   1. **新执行环境交互**：`live_steps`、`spec_steps`、`E`（并附 `invalid/null`、`info_gathering` 重叠标签）；
   2. **恢复资源**：`reset_count`、`replay_steps (P)`、`restore_s`、摘要校验与独立审计开销；
   3. **Actor 推理**：`prefill/cached/decode tokens`、调用次数、所有草案/自然补采/约束补采/被放弃草案（`review_discarded`）、实测 GPU 秒；
   4. **Controller 推理**：同上，另记触发次数、解析失败率、`continue/fork/abandon` 比例；
   5. **系统运行资源**：总墙钟、环境 CPU 秒、峰值 `allocated/reserved` 显存、峰值活跃 PDDL 句柄与库映射数；
   6. **一次性与离线成本**：摘要构建、校准、预检、评测与未来训练成本（本轮训练成本为 0）。

### 3.4 议题四：解耦停滞检测、`horizon`、选择器与资源池生命周期

1. **四类解耦公开信号（彻底废除旧 `no_progress` 整题杀伤）**：
   - **无效反馈**：规范化失败或公开反馈 `Nothing happens.` → 连续 `2` 次触发审阅/重新调度，不杀整题。
   - **公开状态-动作循环**：基于公开 belief 摘要（位置、手持、已知开关/处理事实）的 `1/2/3` 步周期且零新事实 → 重复 `2` 次告警审阅，重复 `3` 次仅触发局部 `end_path` 交回调度器。
   - **信息获取动作**：`look / inventory / open / close` 产生新事实或状态更新 → 正常扣 `E`，绝不计为无效或停滞。
   - **长期低收益窗口**：连续 `W = 12` 个新执行步零新公开事实且无可观察子目标推进 → 触发审阅/重新调度，默认不自动杀整题。
2. **可续跑视界 `h = 12`**：
   - `h=12` 到期后仅将分支置为 `suspended/frontier`（保留续跑资格），不再把尚未到放置阶段的中段后缀当成永久失败。
3. **`NonOracleSelector` 修复**：
   - 统一公开成功终态锁定优先于一切启发式打分；仅在 `E=160` 耗尽仍无公开成功时启用共享确定性选择器。
   - 废弃裸字符串计数 `put `/`use lamp`，改用共享事实表中**有成功反馈支撑的里程碑** + 分支可延续性 + 局部新事实 - 重复/无效惩罚（严禁跨兄弟分支拼接里程碑）。
4. **Fast Downward 解释器池与密封评测重构**：
   - 沿用 11:57 已验证的 `_IDLE_PDDL_ENVS` 复用池（**不手工 `dlclose`**，避免 SIGSEGV），为 V2 增加明确的并发活跃句柄上限（如最多 `4` 个活跃解释器），非活跃分支及时归还句柄。
   - **必须修复所有权耦合**：归还池后该解释器会被下一游戏或分支重载，不能再靠活体 `AlfworldAdapter` 支撑提交后的 `evaluate_explored()`；改为在每个分支到达终态或归还句柄前写入**分支身份（`branch_id + prefix_hash`）绑定的不可变密封评测记录**（仅评测层在 `mark_committed` 后可解封），杜绝跨游戏污染。

---

## 4. 精简两阶段实验矩阵与统计判据

冻结模型与配置：`Qwen3-8B` Actor、`Qwen3-14B` Controller、BF16、`E=160`、`L=50`、`k=2`、`h=12`；所有模型/数据/代码/提示/摘要解析器哈希绑定同一 release，零模型训练。

### 4.1 阶段 A：开发门控与小样本归因（`train_dev`, 共 `168 episodes`）

1. **5 主臂 × 24 题（六类均衡，每类 4 题）× 1 固定种子 `s0` = `120 episodes`**：

| 主臂 | 架构与信息 | 控制动作与展开 | 核心验证作用 |
|---|---|---|---|
| `N_X` | 架构 X（纯单路径 ReAct Actor） | 仅共同局部结束 + `restart_root` | 全预算 `E=160` 独立重试强基线 |
| `T_rule` | 架构 X + 控制层共享摘要 | 公开无效/循环规则 `fork` + 展开 `O` | 廉价规则树基线 |
| `H4` | 架构 X + 控制层共享摘要 | 4 自然候选动作分歧熵 `fork` + 展开 `O` | 经典熵分叉基线 |
| `D3_1B` | 架构 X + 控制层共享摘要 | **唯一预定主方法**：1B 单草案审阅 + 三动作 + 展开 `O` | 动态三动作军师主候选 |
| `D_no_fork` | 架构 X + 控制层共享摘要 | 1B + `{continue, abandon_branch}`（无中间分叉） | 分离“中间分叉”相对“早期止损”的增量贡献 |

2. **4 项定点诊断 × 12 题（从上述 24 题预选六类各 2 题，复用主臂配对记录）× `s0` = `48 episodes`**：
   - `D3_ctrl_raw`（配对 `D3_1B`）：军师不看结构化表、仅看原始付费历史档案 → 检验结构化表示贡献；
   - `D3_1A`（配对 `D3_1B`）：同触发点先问军师再生成 Actor 动作 → 验证 1A vs 1B 信息/成本权衡；
   - `D3_O-natural`（配对 `D3_1B`）：展开 `O` 换纯自然拒绝补采（同最大采样数）→ 检验受控排除补采对低熵节点的作用；
   - `N_Y`（配对 `N_X`）：Actor 本身也注入带来源的跨尝试地图（无 LLM 反思）→ 检查架构 Y 是否足以支配架构 X。

> **开发门控原则**：先查协议与工程硬指标（失败题全部 `E==160`、零泄漏、密封评测一致、池句柄有界、`K_eff` 与账本守恒），再看机制诊断。不以 24 题单 seed 显著性宣称成功或终局否决；但若 `D3_1B` 仍无法兑现有效分叉或明显落后于共同基线，须先定位机制后再决定是否进入确认集。

### 4.2 阶段 B：零污染确认主测（`train_sealed`, 预选其一并事前锁定）

- **数据池**：从冻结清单 `alfworld_manifest.json` 中完全未触碰且与开发隔离的 **`train_sealed`（300 题）**按 6 类分层、优先不同 `scene_group` 抽取并冻结新确认清单（不以任何方式查看题面/结果筛题）。
- **固定 5 主臂**：`N_X`、`T_rule`、`H4`、`D3_1B`、`D_no_fork`（`T_rule` 与 `H4` 均完整保留，避免 24 题挑赢家偏差）。
- **规模二选一（开跑前锁定，禁止看过 60 题结果后临时加到 90 题）**：
  - **推荐版**：`90 题（每类 15）× 2 seeds × 5 臂 = 900 episodes`（同算力下优先覆盖更多独立任务，第二 seed 控随机性）；
  - **紧预算版**：`60 题（每类 10）× 2 seeds × 5 臂 = 600 episodes`（更窄预算，相应收窄精度主张）。

### 4.3 统计检验与诚实裁定标准

- **主指标**：`Y_commit`；并行报告 `Y_any`、公开终态命中率、`selector regret`、`E` 利用率、`K_eff`、`abandon/fork/reset` 分布、首次成功 `E` 曲线（过程描述，不冒充独立低预算策略）与六类成本表。
- **配对分析**：同题两 seed 先在题内求均值，再按 `scene_group` 聚类配对重采样（禁止把 `90×2` 当 180 个独立游戏）；附单 seed 精确 McNemar 与六类分拆方向。
- **三项主要比较**：`D3_1B` 对比 `N_X`、`T_rule`、`H4` 采用预注册同时置信区间 / 多重性控制；`D3_1B vs D_no_fork` 作为预注册机制比较。
  - **支持继续（进入 All-In 端到端效率评估 / Stage 2）**：`D3_1B` 对 `N_X`、`T_rule`、`H4` 均显正向增益且同时区间下界 `> 0`（机制上若同时优于 `D_no_fork` 则归因含中间分叉贡献）；
  - **仅树协议收益**：`T_rule / H4` 与 `D3_1B` 相当或更强 → 保留规则/熵树搜索，不启动控制器训练；
  - **仅摘要/地图收益**：`N_Y` 显著支配且 `D3_1B` 在架构 X 下无增量 → 转向确定性记忆系统而非 LLM 军师；
  - **区间跨零**：如实报告证据不足（60–90 题不保证对 +5 pp 具备 80% 把握度，常规规划约需数倍独立任务），不冒充显著，也不误判为终局无效。

---

## 5. 代码改动范围与上线前 CPU 验收清单（尚未实施）

若获你批准进入实现，改动严格限定于新的独立发布目录（部署在 `:34591` `/root/data2/w2s_mvp/releases/` 下独立 release，不动旧运行及现有 `STOP`）：

| 模块 | 拟改内容 |
|---|---|
| `w2s/agentic/env_adapter.py` | 拆分 `raw_env_done` 与 `local_step_limit_reached`（按 `len(actions)>=L`）；活跃解释器上限与 `_IDLE_PDDL_ENVS` 归还；分支身份绑定的不可变密封评测记录（`evaluate_explored` 脱离活体句柄） |
| `w2s/agentic/ledger.py` | 分离 `E (live+spec)` 与 `P (replay)`；新增六类账本字段（`review_discarded`、自然/约束补采、`K_eff`、活跃句柄峰值、非绑定 `R_guard` 校验） |
| `w2s/agentic/world_memory.py`（新） | 确定性公开事实解析器：构建 `ControlView`（严分分支物理态与跨分支发现事实、容器五分法、精确前缀 `tried_actions`、四类解耦停滞信号） |
| `w2s/agentic/models.py` | 独立 RNG 流与前缀采样键；实现共享受控排除展开算子 `O`（Action 槽位完整合法动作差集约束选择，校验规范化后 `a1 != a0`） |
| `w2s/agentic/controllers.py` | 分离 `ActorView / ControlView`；支持 1B 单草案审阅、1A 对照、`D3_1B` 三动作、`D_no_fork` 二动作、共享公开触发门控与 `feasible_actions` 护栏 |
| `w2s/agentic/tree_runner.py` | 全预算 `Full-Budget Until Public Success` 调度状态机；统一 `raw_env_done` 锁定；可续跑 `h=12` frontier 调度；`abandon_branch` 防零步循环；新 `NonOracleSelector` |
| `w2s/agentic/mve_runner.py` & `tests/` | 接入 Stage 1.5 开发/确认臂表、泄漏白名单非干扰测试、CPU 专项验收脚本 |

**开跑 GPU 前的 9 项必过 CPU 验收**：
1. 冻结远端 ALFWorld/TextWorld 包上 `raw_env_done` 实测语义验证（无失败终态、无隐式 time limit、非法命令与 `moves` 关系）；
2. 第 `L=50` 步恰好成功优先锁定；
3. 局部循环 / 连续无效 / `abandon_branch` 后继续消费至 `E == 160`（零早死）；
4. 仅剩 1 步 `E` 仍执行 `continue`；`admissible \ {a0}` 空集正常 `fork_degenerated`；
5. 恢复/重启后 `feasible_actions` 禁用零步 `abandon_branch` 循环；
6. 兄弟分支物理态不串味、跨分支历史发现带来源可见；
7. 解释器归还 `_IDLE_PDDL_ENVS` 重载另一游戏后，旧分支密封评测结果不被污染且活跃映射有界；
8. Replay 摘要不一致立即 fail closed；
9. 篡改隐藏 `won/score/reward` 的非干扰泄漏审计全通过。

---

## 6. 算力容量示例与后续估算约定

- 以下**仅为容量量级示例，不是已测吞吐承诺**（V2 失败题需跑满 `E=160` 且含结构化上下文与恢复开销，不能简单按 V1 均值推算）。
- 若在 `:34591` 使用 **3 张空闲 A800-80GB 并行**（每卡同配置独立任务单元、跨臂/类平衡排程，假设并行效率 `0.8`，假设实测均值 `4–8 分钟/episode`）：
  - **开发阶段（`168 ep`）**：约 **4.7–9.3 小时**；
  - **确认推荐版（`900 ep`）**：约 **25–50 小时**；
  - **确认紧预算版（`600 ep`）**：约 **16.7–33.3 小时**。
- **正式启动承诺**：获准实施并通过 CPU 验收后，先做小规模同配置 GPU 预检实测真实吞吐，再按 `AGENTS.md` 规定在每次开跑前向你汇报精确的实验名、GPU/预算、预计耗时区间与北京时间预计完成窗口。

---

## 7. 待你拍板的 3 个决策项

1. **是否批准按本联合 V2 方案进入代码实现 + 远端 CPU 实测验收（含 `raw_env_done` 核验）？**（本轮实现不自动开跑 GPU，验收通过后再向你申请启动开发预检。）
2. **确认集规模事前锁定选择**：倾向 **推荐版 `90 题 × 2 seeds`（`900 ep`）** 还是 **紧预算版 `60 题 × 2 seeds`（`600 ep`）**？
3. **远端 GPU 0 当前运行中的 V1 `actor_only sealed_test`**：是否继续让它自然跑完保留完整 V1 终测档案？（默认不中断。）
