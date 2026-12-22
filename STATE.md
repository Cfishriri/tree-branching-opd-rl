# 当前实验主线状态（STATE.md）

> 历史 ALFWorld / V4 / V5 完整流水账已归档至 [STATE_20261222.md](file:///C:/Users/23008/orca/workspaces/orca-workspace/实验/docs/archive/STATE_20261222.md)。

## 当前主线：W2S Latent-OPD（Stage 1a：`JustRL-1.5B → Qwen3-4B` Full-FT + 动态 OT）

- **`:34591` 弹性队列版（已冻结预部署，未启动）**：
  - Git Commit：`264a9ad2f76372f41d79ec23d0fb9c3e41ac18eb`
  - 远端发布：`/root/data2/w2s_mvp/releases/w2s_latent_opd_v1_20261222_r01`（数据与五卷 153 题金标齐备，只读 `--dry-run` 通过；`/root/data2` 剩余 ~145.3 GiB，按单 4B 串行配置）
- **Colab Ultra 单卡 H100 80GB + 24h 自动接力版（已验收推仓）**：
  - Git Commit：`c5c0dc57a5d34f2772e66ac5914f0a4050d5d93b`
  - 核心模块：`w2s/latent_opd/{cpu_adamw,colab_train,colab_fidelity}.py`、`scripts/w2s_latent_opd_colab.py`、`colab/W2S_Latent_OPD_Colab_Ultra_H100.ipynb`（114/114 测试全绿，待真机 `smoke` 实测步时与 Drive 吞吐）
- **多号多卡 Colab 控制面（`colab_hub` / 独立开源目标 `Cfishriri/colab-fleet-hub`）**：
  - 架构设计已定稿：[W2S_COLAB_MULTI_ACCOUNT_HF_CONTROL_PLANE_DESIGN_20261222.md](file:///C:/Users/23008/orca/workspaces/orca-workspace/实验/docs/W2S_COLAB_MULTI_ACCOUNT_HF_CONTROL_PLANE_DESIGN_20261222.md)
  - P0 开发中（`colab-hub-ultra`）：白号 Drive / 黑号 NVMe+HF Private Repo（512 MiB 分片 + `parent_commit` CAS + `--durable-every 50`）、本地 Web 监管面板 + Agent CLI、合规自动探卡认领引导器。
