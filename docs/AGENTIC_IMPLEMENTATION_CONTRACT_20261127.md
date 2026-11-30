# Agentic 动态分叉 MVE 实现接口契约（供多模型协同开发锁定）

本契约锁定 `w2s/agentic/` 子包、`scripts/agentic_mve_queue.py` 与 `monitor/remote_probe.py` 之间的精确 JSON 数据结构、CLI 参数与退出验收标准，确保并行开发的模块零摩擦对接，且**不破坏任何既有数学模块或 482 项既有单元测试**。

---

## 1. 模块边界与文件归属（互不重叠）

- **Slice A（核心环境、账本、模型、控制器、树运行器与 MVE 主程序）**：
  - `w2s/agentic/__init__.py`
  - `w2s/agentic/ledger.py`
  - `w2s/agentic/env_adapter.py`
  - `w2s/agentic/models.py`
  - `w2s/agentic/controllers.py`
  - `w2s/agentic/tree_runner.py`
  - `w2s/agentic/mve_runner.py`
  - `tests/test_agentic_mve.py`
- **Slice B（ALFWorld 数据清单构建、Fail-Closed 空闲 GPU 队列监督器、监控集成与队列测试）**：
  - `w2s/agentic/data_manifest.py`
  - `scripts/agentic_mve_queue.py`
  - `monitor/remote_probe.py`（仅增量扩展白名单识别，保持既有行为与 39 项监控测试 100% 兼容）
  - `tests/test_agentic_queue.py`

严禁修改 `w2s/` 根目录下的任何既有 `.py` 文件、`AGENTS.md` 或 `STATE.md`。

---

## 2. 数据清单契约（`data_manifest.py` 产出 → `mve_runner.py` 读取）

### 2.1 清单主文件（如 `alfworld_manifest.json`）

```json
{
  "schema_version": 1,
  "kind": "alfworld_tw_v1",
  "grammar_version": "2.1.1",
  "alfworld_data_root": "/root/data2/w2s_mvp/data/alfworld",
  "seed": 20261127,
  "task_types": [
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place"
  ],
  "partitions": {
    "train_smoke":  {"count": 12,  "file": "train_smoke.jsonl",  "sha256": "<64-hex>"},
    "train_dev":    {"count": 60,  "file": "train_dev.jsonl",    "sha256": "<64-hex>"},
    "valid_seen":   {"count": 140, "file": "valid_seen.jsonl",   "sha256": "<64-hex>"},
    "valid_unseen": {"count": 134, "file": "valid_unseen.jsonl", "sha256": "<64-hex>"},
    "train_sealed": {"count": 300, "file": "train_sealed.jsonl", "sha256": "<64-hex>"}
  }
}
```
注：`--smoke` 模式下 `kind` 为 `"synthetic_smoke_v1"`，可生成较小规模（如 `train_smoke: 6`, `train_dev: 12`, `valid_seen: 12`, `valid_unseen: 12`, `train_sealed: 12`），`game_file` 为 `"synthetic://<task_type>/<idx>"`。真实模式下 `train_smoke`、`train_dev`、`train_sealed` 从 `train` 按 `scene_group`（房间/布局组）互斥切分并按 6 类尽量均衡抽样，保证 `train_dev` 与 `train_sealed` 之间 `task_id`、`game_sha256`、`scene_group` 均无交集（若真实 `scene_group` 数量不足以严格组间互斥则按 `trial_dir/problem` 互斥并记录 `group_isolation_mode`）。

### 2.2 分区 JSONL 行格式（相对 `alfworld_manifest.json` 所在目录存放）

```json
{
  "task_id": "valid_unseen/pick_clean_then_place_in_recep/0000",
  "partition": "valid_unseen",
  "task_type": "pick_clean_then_place_in_recep",
  "scene_group": "201",
  "game_file": "/root/data2/w2s_mvp/data/alfworld/json_2.1.1/valid_unseen/.../game.tw-pddl",
  "game_sha256": "<64-hex>",
  "seed": 20261127
}
```

---

## 3. `w2s.agentic.mve_runner` CLI 与输出契约

### 3.1 命令行参数

```text
python -m w2s.agentic.mve_runner
  --stage {preflight,dev_calibrate,seen_lock,sealed_test}
  --data-manifest <Path>
  --output <Path>
  [--executor-model <Path>]
  [--controller-model <Path>]
  [--cost-rates <Path>]
  [--locked-config <Path>]
  [--budget-mode {all_in,actor_only}]      # default: all_in
  [--arms <comma-separated or multi>]       # optional override; defaults by stage
  [--max-steps-per-episode <int>]           # default: 50 (smoke: 12)
  [--max-total-env-steps <int>]             # default: 160 (smoke: 36)
  [--max-resets <int>]                      # default: 4 (smoke: 3)
  [--seed <int>]                            # default: 20261127
  [--smoke]
```

### 3.2 各阶段默认行为与必需产物（位于 `--output` 目录，目录已存在则报错拒绝覆盖）

所有阶段均实时原子更新 `status.json` 并在结束时写入 `summary.json`、`manifest.json` 和 `episodes.jsonl`：

#### `status.json` 必需字段：
```json
{
  "status": "loading | running | completed | failed",
  "stage": "preflight | dev_calibrate | seen_lock | sealed_test",
  "budget_mode": "all_in | actor_only",
  "processed_episodes": 12,
  "target_episodes": 12,
  "determinism_verified": true,
  "leakage_audit_passed": true,
  "ledger_conserved": true,
  "gate_passed": true,
  "gate_reasons": [],
  "peak_cuda_gib": 0.0,
  "peak_reserved_cuda_gib": 0.0,
  "wall_seconds": 1.23,
  "mean_episode_seconds": 0.10,
  "selected_b_star": null,
  "error": null
}
```

#### 各阶段特定产物与门控（`gate_passed`）：
1. **`preflight`**：
   - 在 `train_smoke` 上运行：先执行硬件算力标定写出 `cost_rates.json`（含 `executor` 与 `controller` 的 prefill/cached/decode 单位耗时成本系数及实测 `peak_cuda_gib`、`peak_reserved_cuda_gib`），再对 `single_react`、`fixed_branch`、`llm_dynamic` 各跑 `train_smoke` 子集（验证 `Reset + Action-Prefix Replay` 摘要链 100% 一致、`NodeView` 防泄漏检查通过、账本守恒）。
   - 写出 `preflight_receipt.json`（记录 `peak_cuda_gib`、`peak_reserved_cuda_gib`、`mean_episode_seconds`、`determinism_verified`、`leakage_audit_passed`）。
   - `gate_passed = determinism_verified and leakage_audit_passed and ledger_conserved and processed_episodes == target_episodes`。
2. **`dev_calibrate`**：
   - 读取 `--cost-rates <preflight_out>/cost_rates.json`，在 `train_dev` 上运行全部 6 个主对照（`single_react`, `independent_retry`, `fixed_branch`, `invalid_backtrack`, `entropy_branch`, `llm_dynamic`）及 `live_only` 诊断，并计算事后 `oracle_any_rate`（`Y_any`）。
   - 写出 `dev_calibration.json`（含冻结的候选触发配置与事后搜索余量诊断 `oracle_headroom = max_arm_y_any - y_commit_single_react`）。
   - 注意：遵守 `AGENTS.md`（不设隐含任意效果门槛阻断实验！除非确定性/防泄漏/账本工程检查失败，`gate_passed` 在工程全部合规时为 `true`，同时如实记录 `oracle_headroom_warning` 供分析报告）。
3. **`seen_lock`**：
   - 读取 `--cost-rates`，在 `valid_seen` 上运行非大模型动态控制基线池（`single_react`, `independent_retry`, `fixed_branch`, `invalid_backtrack`, `entropy_branch`），按 `y_commit_rate`（平局按更低平均 `all_in_cost`、再按固定优先级 `entropy_branch > invalid_backtrack > independent_retry > fixed_branch > single_react`）唯一锁定最强竞争基线 `selected_b_star`！
   - 写出 `locked_b_star.json`（含 `selected_b_star`、各基线 `valid_seen` 得分、冻结时间戳与 `config_sha256`）。
4. **`sealed_test`**：
   - 必须传入 `--cost-rates` 与 `--locked-config <seen_lock_out>/locked_b_star.json`。
   - 在 `valid_unseen` 与 `train_sealed` 两个封存分区上运行 `llm_dynamic`、`selected_b_star`、`single_react`、`independent_retry`（去重后最多 4 组）。
   - 在 `summary.json` 中分别输出 `valid_unseen`、`train_sealed` 及 `combined_confirmatory` 三个层级的：各组 `y_commit_rate`（含 Wilson 95% CI）、`y_any_rate`、`llm_dynamic` vs `selected_b_star` 的四格配对表（`both_success`, `dynamic_only`, `b_star_only`, `both_fail`）、**双侧精确 McNemar $p$ 值**、配对差值 bootstrap 95% CI、6 类任务宏/微平均，以及完整六维成本汇总。

---

## 4. `scripts/agentic_mve_queue.py` 与 `monitor/remote_probe.py` 契约

- 队列锁路径：`<working_dir>/deployment/locks/agentic_mve_queue.lock`（独立于旧 `queue.lock` 与 `reward_ablation_queue.lock`，绝不修改任何旧 `STOP` 文件），单卡设备锁仍共用 `<working_dir>/deployment/locks/<gpu_uuid>.lock` 实现跨队列同卡互斥！
- 停止屏障：`<run_dir>/STOP` 或 `<state_dir>/STOP`。存在时在下一阶段派发前正常停止（`status="stopped"`），不向正在运行的当前子进程发强杀信号。
- 显卡准入条件（生产模式）：
  1. 目标服务器 hostname、根目录（新机 `/root/data2/w2s_mvp` 或旧机 `/root/blockdata/w2s_mvp`）、全部固定资产 SHA-256 校验通过；
  2. 同一 A800 GPU 连续空闲严格 `> 600` 秒（`processes == []`, `used_mib <= 256`, `free_mib >= 65536`, `util_percent <= 2`）；
  3. 双时刻检查（`t0` 获取设备锁前、`t1` 获取设备锁并等待短暂确认窗口后）：无任何外部计算进程，且若已知前一阶段 `peak_reserved_cuda_gib > 0`，要求 `free_gib >= peak_gib + max(0.20 * peak_gib, 8.0)`；写出 `admission_receipt_<job_name>.json`。
- `monitor/remote_probe.py` 识别规则：
  - 当子进程 `args` 含 `w2s.agentic.mve_runner` 时，`task_label` 读取 `--output` 下 `status.json`，返回形如 `W2S agentic:<stage> <processed>/<target>` 的简洁进度标签；
  - 当进程含 `agentic_mve_queue` 时，`queue_notes` 读取 `--plan` 中 `state_dir/state.json`，返回 `W2S Agentic队列（<状态>）：已完成 <done>/<total>；当前：<active_job>`。
