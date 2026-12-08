# 树状分叉采样优化与特权信息蒸馏（Tree-Branching Sampling & Privileged OPD for Agentic RL）

本项目聚焦 **强化学习采样效率与信用分配优化**：在严格对齐学生模型生成 Token 预算的前提下，研究如何利用**树状分叉选点（Tree-Branching Selection）**与**训练期特权信息 / 强教师分布指导（Privileged Information & On-Policy Distillation, OPD）**，显著提升多轮交互智能体与多跳知识检索任务的学习信号密度与最终泛化表现。

---

## 一、核心研究主线与版本演进

| 版本 | 核心机制与研究问题 | 验证赛道 | 状态与协议 / 结论 |
|---|---|---|---|
| **V1 – V3** | Weak-to-Strong 因果似然差选点与树状分叉采样（GRPO / Random / Entropy / Weak） | 数学推理（GSM8K） | 已完成 MVP 与等预算账本基建 |
| **V4.1 – V5.1** | 强教师 Logits 指导的树分叉 + Action-only OPD 探索；定位短程交互任务前缀依赖、同胞坍缩（Sibling Collapse）与低剂量梯度稀释（`ERR-001`） | 短程交互环境 | 已归档复盘，见 [ROI 与可行性评估报告](reports/alfworld_disagreement_opd_roi_assessment.md) 与 [ARCHIVE_INDEX](reports/ARCHIVE_INDEX.md) |
| **MuSiQue-V2** | **去 DAG 化按需反事实树分叉（De-DAG Lazy-Miss Counterfactual Tree-GRPO）**：仅用无序金段落集合，在主干检索漏检处按需采样候选并施加查询正文特权损失（`G1_PR / G3_A / G3_B / G3_C`） | 多跳知识检索（MuSiQue-Ans） | 动态四卡队列推进中，协议见 [MUSIQUE_V2_DEDAG_LAZY_MISS_PROTOCOL](docs/MUSIQUE_V2_DEDAG_LAZY_MISS_PROTOCOL_20261205.md) |
| **ADOPD-V6** | **纯 Agentic 对数分歧分叉 + 全森林 1:1 梯度配比 Action-OPD**：GPU 0 常驻全量无量化 BF16 `Qwen3-32B` 共享教师服（`memfd` 零近似全词表 FP32 IPC），GPU 1–3 并行跑 `Qwen3-8B` LoRA 严格两臂对照（`ADOPD+GRPO` vs `Root-GRPO`） | 多跳检索（MuSiQue）+ 科学实验（ScienceWorld）+ 交互环境对照 | 四卡高利用运行中（`eval=16 / opt=8 / B=2&8`），协议见 [ADOPD_V6_PROTOCOL](docs/ADOPD_V6_4GPU_BF16_32B_3BENCH_PROTOCOL_20261207.md) |

> **关键设计原则**
> 1. **纯可执行载荷掩码**：分歧打分与 OPD/GRPO 损失仅作用于真正改变环境状态的可执行动作/检索查询/终答正文，严格屏蔽 `Thought`、外部观察、格式标签、尾标点与 `EOS`，防止模板噪声劫持分叉选点。
> 2. **对数平均分歧与全森林送达**：采用有界对称分歧的对数平均 $D_t = \frac{1}{|M_t|}\sum_{j \in M_t}\log(1+\mathrm{JSD}(p_j\|q_j))$ 抑制单 token 尖峰；全森林（含零方差与 `K=0` 森林）施加 Action-OPD，并用逐森林预裁剪 `1:1` LoRA 梯度范数配比配合 Update-8 交付门禁，杜绝安慰剂式稀释。
> 3. **严格等生成预算与按任务批处理**：所有对照臂严格对齐学生实际生成 Token 数（共享前缀仅计一次），并按题目长度与显存余量前置配置最优盲评/反传/并发 batch，避免默认 `bs=1` 空耗算力。

---

## 二、仓库结构导航

| 目录 / 文件 | 说明 |
|---|---|
| `w2s/adopd_v6/` | **ADOPD-V6 核心实现**：全量 BF16 32B 共享教师服（`teacher.py`）、`memfd` 全词表 FP32 IPC（`ipc.py`）、纯可执行载荷掩码与脱敏（`action.py`）、1:1 梯度配比与微批反传（`optimization.py`）、三基准并行两臂学生（`student.py` / `benchmarks.py`） |
| `w2s/musique_frontier_pi/` | **MuSiQue-V2 去 DAG 化按需反事实 Tree-GRPO**：BM25 检索、`K_pre=0` 困难面板预选、按需补采与 `G1_PR / G3_A / G3_B / G3_C` 四臂训练与盲评 |
| `scripts/adopd_v6_chain.py` | 四卡 `ADOPD-V6` 生命周期总控与进程正规命名入口（`adopd-32b-tchr` / `adopd-8b-*`） |
| `scripts/musique_v2_dynamic_queue.py` | 断点续跑式动态分卡队列（`msqv2-queue` / `msqv2-hard` / `msqv2-g3b / g1pr / g3a / g3c`） |
| `scripts/scienceworld_rented_a800_2arm.py` | 单卡 80GB 量化教师（NF4 `Qwen3-32B` → `Qwen3-8B`）ScienceWorld 严格两臂独立脚本 |
| `scripts/sync_git.py` & `scripts/sync_git.ps1` | **实验前带版本号自动同步 GitHub 门禁脚本**（白名单暂存 + 密钥/大文件拦截 + 自动 commit & push） |
| `tests/` | 各模块极简定向 CPU 单元测试（`< 5s` 校验掩码、账本、IPC、梯度配比与队列恢复） |
| `docs/` | 冻结实验协议与架构设计文档 |
| `reports/` | 阶段性归档索引与可行性/算力 ROI 评估报告 |
| [STATE.md](STATE.md) & [error.md](error.md) | 实盘状态快照与错误防复发档案（静态历史记录，不代表实时运行态） |

---

## 三、实验代码修改后自动同步 GitHub（带版本号）

每次修改实验代码并通过定向单元测试后、部署上卡前，执行一条命令即可完成**安全扫描（拦截密码/凭据/`>5 MB` 文件）→ 带版本号 Commit → 自动 Push 到远端分支**，并输出精确 `GIT_COMMIT_SHA` 写入远端实验配置：

```powershell
# PowerShell 快捷命令（参数1：版本号，参数2：变更摘要）
.\scripts\sync_git.ps1 ADOPD-V6 "修复 ScienceWorld 非确定性重放并提升学生批处理吞吐"

# 或直接调用 Python 脚本（支持 --json 输出给自动化部署脚本读取 SHA）
python scripts/sync_git.py --version ADOPD-V6 --msg "更新说明" --json
```

- 仅自动提交白名单代码与文档目录（模型权重、`runs/` 日志、`*.clixml`、`monitor/servers.json` 等敏感与大文件由 `.gitignore` 与 `pre-push` 钩子双重拦截，绝不入库）。
- 克隆或推送本仓库不会触发任何远程 GPU 任务。
