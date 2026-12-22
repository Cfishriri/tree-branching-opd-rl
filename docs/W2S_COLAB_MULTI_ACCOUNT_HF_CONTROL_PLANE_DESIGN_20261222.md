# 多号多卡 Colab 实验管理控制台 + HF Private Repo 持久层 + Agent 编排脚手架

**设计状态**：架构草案，供协调者/用户拍板；本轮只读核查，未修改业务代码、未启动训练。
**工作日**：2026-12-22
**推荐落地顺序**：P0 先跑 Stage 1a（白号/黑号均可接入），P1 再扩展自动认领与跨平台编排。

## 0. 结论先行（硬决策）

1. **HF Private Repo 是异步中继/持久化中心，不是把现有训练代码改成网络文件系统。** 训练仍在本地文件树运行；只有已经通过现有 `COMMITTED`/SHA256/receipt 校验的不可变产物才进入 HF。远端 `latest.json` 是最后发布的小指针，任何未被指针引用的 staging 内容一律不可恢复、不可计入完成度。
2. **所有写入按逻辑单写者隔离。** 每个训练 arm、评测 shard、worker 心跳都有独立路径/分支；共享 `control` 分支只接受小型 CAS 元数据提交。禁止多个窗口直接向同一个 arm 的同一个 `gen-*` 或同一个 `latest.json` 写入。
3. **45 GiB FP32 不上传为单文件。** P0 在不改变 checkpoint 序列化契约的前提下，将已有 `rank-*.pt` 流式切为 512 MiB（可测后调整到 1 GiB）内容分片，分片文件带 SHA256，最终以一个小型 CAS commit 原子发布 `manifest.json`、`COMMITTED`、`latest.json`。P1 再把 checkpoint writer 改为 tensor/参数级固定 shard，减少重传和恢复时的无效字节。
4. **“本地快照”与“远端耐久断点”必须区分。** 当前 `save_every=10` 每 10 步会生成约 45 GiB 的完整 FP32 状态；若黑号也每 10 步上传，Stage 1a 的流量/时延/仓库历史都不可接受。P0 推荐把黑号的 `save_every` 定为经实测可承受的耐久断点间隔（优先 100 步、milestone、22.5h handoff、完成时强制保存），或在用户拍板后实现 P1 tensor-delta。不能把每 10 步完整上传伪装成“可扩展”。
5. **旧代回收分两层：** 先 `retire` 逻辑删除旧代并保留当前 `latest` 可验证；确认无活动 lease 后再对 per-run/per-arm branch 做显式 `super-squash`。删除当前树中的路径不会自动消除 Git/LFS/Xet 历史，故不能把普通 delete 当作配额回收。
6. **自动认领只做合规状态/文件操作。** 不自动点击 Colab、不防闲置、不绕过验证码/反爬、不调用未公开接口；用户手动连接 GPU 后粘贴固定 bootstrap 脚本，脚本只探卡、读队列、CAS 认领、启动已授权命令。

## 1. 现有 Colab Ultra H100 套件契约（只读核查）

### 1.1 训练入口和目录语义

- `scripts/w2s_latent_opd_colab.py` 现有命令为 `prepare / wave0 / smoke / train / eval / report`，`--drive-dir` 是必需参数；默认本地缓存为 `/content/hf_cache`，本地工作目录为 `/content/work`，会话预算默认 `22.5h`、预留 `30min`。
- `main()` 生成 `run.json`/`manifest_id`，身份包括 model、固定 model/data revision、Protocol、代码 fingerprint；已有 Drive 身份不一致会硬失败。这一契约必须保留，HF 远端也必须把 `manifest_id` 作为根身份。
- `prepare()` 将输入面板、Skywork split、receipts 写入 root；`wave0()` 通过临时目录生成 `cal4/plan4/scale4/fidelity` 后复制到 root；这些文件均是不可变输入/校准证据。
- `train()` 使用 `root/<arm>/checkpoints` 作为发布目录、`work/<arm>/checkpoints` 作为本地临时目录；`D0` 与 `L0` 之间是一臂一写者。
- `eval()` 的每个 block 具有独立的 generated/graded lineage；多 shard 写到 `evaluation/<task>/shards/<k>-of-n`，当前注释明确“只有单一 report writer 合并 marks”。远端也必须保持这个边界，不能让多个 shard 合并写一个 marks 文件。

### 1.2 事务/校验语义必须复用

- `colab_train.copy_verified()`：复制前后 SHA256、fsync、随机 `.part`、`os.replace`；目标已存在时只能相同哈希，不能覆盖冲突文件。
- `publish_tree()`：只发布不可变树；已有 final tree 不替换外部内容。
- `save_generation()`：本地 NVMe transaction -> `checkpoint.commit()` -> 发布 `gen-N` -> 校验 `COMMITTED` -> 发布 `latest.json` -> 显式 `cp.retire()` 旧代。
- `checkpoint.py`：`rank-i.pt` + receipt、`manifest.json`、`COMMITTED`、`latest.json`；reader lease 与 `.checkpoint-lock` 防止恢复/退休窗口冲突；`_read_shards()` 会拒绝 `.part` 或哈希/尺寸/shape/dtype 不一致的代。
- `cpu_adamw.py`：训练参数、master weight、AdamW moments 为 FP32 CPU 状态；`publish_snapshot()` 通过 `policy_export` 输出 BF16，并逐 tensor 写文件、记录 manifest/COMMITTED，适合直接上传为独立小对象。
- `eval_runner.py`：`publish_file()` 原子写 JSON；block checksum 包含 parent lineage；已有完成 block 若内容不同会硬失败；`reconcile_marks()` 从经校验文件重建状态，不能只信中断时的 marks ledger。
- `runtime_data.py`：receipt 记录相对路径 SHA256 和 run identity；`verified()` 会重新哈希；根目录 `STOP` 是现有评测/训练停止信号。远端 mirror 不替代本地 receipt，远端只接受已在本地通过校验的文件。
- Notebook 当前只允许单卡 H100 >= 76 GiB、High-RAM、`/content` 至少约 85 GiB，挂载 Drive 后手动选择 arm/task/shard；设计新增的 bootstrap 必须保持旧手工命令可用。

## 2. 总体架构与数据流

```text
                         (127.0.0.1 only)
  +---------------------------------------------------------------+
  | Local Control Plane                                           |
  |  - SQLite/JSON ledger (accounts/tasks/leases/progress)        |
  |  - stdlib HTTP server + single-page HTML/JS                   |
  |  - deterministic Agent CLI (--json)                           |
  |  - HF CAS publisher / remote read-only :34591 adapter         |
  +-----------------------+--------------------+------------------+
                          |                    |
             local API/tunnel (preferred)       | HF API, HF_TOKEN only in env/Secret
                          |                    |
  +-----------------------v--------------------v------------------+
  | HF Private Repo                                               |
  |  control branch: queue + lease CAS + small summaries           |
  |  worker/<id> branch or isolated path: heartbeat/intents        |
  |  arm/<run>/<arm> branch: one writer's immutable checkpoint      |
  |  eval/<run>/<task>/<shard> branch: one writer per eval shard   |
  |  refs/latest.json only after all bytes + hashes verify         |
  +-----------+----------------------+----------------+-----------+
              |                      |                |
       white Colab             black Colab       optional :34591 view
   Drive canonical root       /content NVMe       read-only status pull
   + optional HF mirror       HF durable barrier  no remote writes
              \                      |                /
               +--------------------v----------------+
               | existing scripts/w2s_latent_opd_colab.py |
               | existing local file contracts              |
               +-------------------------------------------+
```

### 2.1 控制面职责

- 本地控制面是**唯一的计划/授权来源**：`planned` 任务不会被 worker 自动执行，只有显式 `activate` 后才可被认领。
- 控制面保存账号台账、任务规格、队列优先级、lease/fencing token、最近心跳和远端 commit 游标；本地 JSON/SQLite 是快速查询缓存，HF 是跨窗口异步中继和持久副本。
- 控制面默认绑定 `127.0.0.1`。若用户把 UI/API 通过隧道暴露，必须显式注入 `CONTROL_TOKEN`，不把 token 写入 repo、Notebook 或命令生成结果。
- `:34591` 适配器只能拉取允许的状态 JSON/任务清单并标注 `source=server34591`；不执行 SSH 写操作，不杀进程，不接管 GPU。

### 2.2 Worker 数据流

1. bootstrap 探测 GPU/显存/High-RAM/本地磁盘/软件契约，并向控制面读取已 `active` 的任务。
2. worker 以 `(run_id, task_id, worker_id, lease_id, fencing_token)` 组成身份；没有有效 lease 不启动训练/评测。
3. 先按现有代码写本地 `/content` 事务目录；本地文件通过现有 `copy_verified`/`publish_file`/`checkpoint.commit` 形成可恢复状态。
4. StorageBackend 只在本地事务成功后发布远端 immutable artifact；远端发布成功后再更新远端 `latest`/progress。心跳和上传状态走独立路径，不放入 `gen-*`。
5. 22.5h handoff 或黑号质保将到期时，先停止新 step/block，刷完正在进行的远端上传，发布 handoff；只有远端 pointer 已验证才释放 lease。
6. 新窗口/新账号只从远端 `latest.json` 重新水合到本地路径，再调用现有 `cp._recover()`/`read_rank()`/`resume`；不改变 optimizer/模型/tokenizer 契约。

## 3. HF Private Repo 设计（重点）

### 3.1 仓库布局

推荐一个私有仓库、多个专用 branch。branch 不是安全边界，但可将冲突面降到最小：

```text
control                                      # 小型计划/lease CAS
  schema/v1.json
  queue.json
  leases/<task_id>.json
  intents/<worker_id>/<event_id>.json
  summaries/<run_id>/<task_id>.json

worker/<worker_id>                          # 该 worker 的心跳/上传意图
  heartbeat/latest.json
  heartbeat/<sequence>.json
  uploads/<attempt_id>/ready.json

arm/<run_id>/<arm>                          # 一个 arm 一次只允许一个发布者
  runs/<run_id>/identity.json
  inputs/...                                 # 可选，仅同步小型共享输入
  staging/<lease_id>/gen-<step>/part-*.bin  # 不被恢复者直接信任
  generations/gen-<step>/manifest.json
  generations/gen-<step>/COMMITTED
  generations/gen-<step>/rank-0/part-*.bin
  generations/gen-<step>/rank-0.json
  refs/latest.json
  refs/previous.json
  progress/<sequence>.json
  audit/<source>-<step>.json
  exports/<arm>@<step>/manifest.json, COMMITTED, <tensor-files>

# 每个 eval shard 一个 branch，避免不同窗口写同一 marks
 eval/<run_id>/<task>/<k>-of-<n>/
  generated/<block>.json
  graded/<block>.json
  marks.json
  progress.json
  session_handoff.json
```

实际 API 若不方便创建多 branch，等价退化为一个 branch + 上述唯一前缀；关键要求是**物理路径唯一、单 writer、所有 final pointer 用 CAS**。

### 3.2 45 GiB FP32 checkpoint：P0 可靠路径

当前 `checkpoint.write_rank()` 先产生一个完整 `rank-0.pt`。P0 不修改其序列化格式：

1. 只在本地 `/content/work/.../gen-N.part` 写完整文件并算 `file_sha256`；不能把远端 staging 当作 checkpoint。
2. 用固定窗口流式读取，每次取 512 MiB（可用实测调整为 1 GiB），生成临时 part 或直接交给支持 seek/read 的上传适配器；**不复制第二份 45 GiB 文件**。临时 part 上传完成并核验后立即删除。
3. 每个 part 名称包含 `sha256` 或 `(file_sha256, ordinal, offset, length)`，例如 `part-000037-<sha256>.bin`；远端已存在且 hash/size 相同的 part 直接跳过，网络中断只重传缺失/坏 part。
4. `manifest.json` 记录：run/manifest/science/code/model/arm/step/lease/fence、原始文件 bytes、原始文件 sha256、part 顺序/offset/length/sha256、父 generation、生成时间和 uploader commit。
5. 先上传所有 part 到 `staging/<lease_id>/gen-N/`。中途崩溃只留下 staging；reader 绝不读取 staging。
6. 最后一次小 commit **同时**写 `generations/gen-N/manifest.json`、`COMMITTED`、`rank-0.json`、`refs/latest.json`，并使用当前 branch head 作为 `parent_commit`。`latest.json` 的 sha 必须指向该代 `COMMITTED`，且包含 `remote_commit_sha`。
7. 立即用 API 下载/读取 final pointer 和 manifest，再逐 part 验证 size/hash；验证失败不推进 durable_step，保留上一代 latest 并标记 `sync_state=retrying`。
8. 恢复时先下载 `latest.json` 指向的 manifest/parts，流式重建本地 `gen-N/rank-0.pt`，验证原始 file_sha256 后才写本地 `latest.json`；之后复用现有 `checkpoint._read_shards()`。

**为什么仍不用单个 45 GiB 文件：**这不是声称 45 GiB 超过 Hub 当前硬上限；官方当前建议大文件尽量小于 200 GB、单文件硬上限为 500 GB，而 Python `upload_file` 还有 50 GB 级别的客户端路径。选择分片的原因是失败重试粒度、跨版本客户端行为、HTTP commit 超时、恢复/校验速度和历史回收，而不是把“低于上限”误认为“适合训练断点”。分片文件应该标记为 LFS/Xet 对象，metadata 保持小型普通文件。

**为什么不直接 tar 整个 checkpoint：**一个 tar 的任意局部修改会使整个归档失去可复用性；固定分片/参数 shard 能让重试和 GC 以对象为粒度工作。P1 可将 `checkpoint.write_rank()` 改成固定参数/tensor shard，避免 P0 的“先写一个大文件再切片”。

### 3.3 BF16 export、audit、generated/graded

- `policy_export.publish()` 已经逐 tensor 文件输出 BF16、manifest、COMMITTED；直接把这些小对象按现有树上传，不能重新打包成一个大文件。
- `workers._audit()` 产生的 dynamic OT audit 每次通过 `publish_file` 后立即排队上传；路径包含 arm/source/step，任何已存在不同 hash 的文件都是冲突而不是覆盖。
- `eval_runner.write_block()` 产生的 generated/graded 文件沿用现有 `generation_id`/`grading_id` lineage；每个 shard 只写自己的路径。远端 `marks.json` 只能在本 shard 的文件已验证后发布；总报告继续由单一 report writer 生成。
- `progress.json`/`session_handoff.json`/heartbeat 是小型 metadata，可按 60–120s 本地更新、2–5min 远端提交一次；上传失败只标记 warning/retry，不伪造 healthy。

### 3.4 Hub commit 并发冲突的硬解法

#### 正常路径：分支隔离

- `control`：只有本地控制面或 HF-only 模式下的 CAS claimant 写 lease/queue；不上传大文件。
- `arm/<run>/<arm>`：一个 active lease 只有一个 publisher；另一个窗口必须先 CAS claim 失败，不能进入此 branch。
- `eval/<run>/<task>/<shard>`：一 shard 一 writer；不同 shard 互不争用。
- `worker/<id>`：心跳和上传意图按 worker 分支/目录隔离，避免心跳与 45 GiB data commit 互相抢 parent。

#### CAS 路径：小文件共享控制

所有共享元数据 commit 都使用：

```text
read branch head H
read/validate current queue or lease
prepare one small commit with parent_commit=H
if conflict/409: sleep(full-jitter exponential), reread H, recompute, retry
```

- 409/parent conflict：只重做 metadata CAS，不重传已经验证的 part。
- 429/5xx/timeout：尊重 `Retry-After`，full-jitter 退避；part 级别重试，最多若干次后进入 `sync_state=retrying`，不把软门禁变成 `RuntimeError`。
- 401/403、repo 不存在、权限不足、manifest/tokenizer/code identity 不匹配、SHA 不一致：属于配置/正确性硬故障，拒绝推进 durable pointer；不能假装 checkpoint 已持久化。
- 绝不用 stale `parent_commit` force-push 覆盖别人的 queue/lease；不做“最后写者获胜”的 blind overwrite。

#### `latest.json` 原子性

Hub 上传大文件可能先产生若干中间 commit；这些 commit 只包含不被引用的 staging part。**只有最后一个小 commit 才写 `manifest + COMMITTED + latest.json`**，并且 pointer 是 reader 的唯一入口。读者看到旧 commit 时继续读旧 latest，看到新 commit 时能一次性验证新代；看见 staging 不代表成功。

### 3.5 Xet/LFS、速度与限流策略

- 采用固定版本的 `huggingface_hub` + 可选 `hf_xet`；启动时记录客户端版本和是否启用 Xet。不能依赖 Notebook 中现有 `huggingface_hub<1` 的隐含行为，P0 先在小文件和一个 1–2 GiB synthetic shard 上做定向兼容测试。
- Xet/LFS 只负责对象传输/去重，不负责实验语义上的 commit 原子性；最终 pointer 仍由本方案管理。
- 默认上传并发 2，最多 4；与 vLLM/CPU AdamW 共用 Colab CPU/网络时不启用无限并发。只有测得 CPU/网络有余量才打开高性能 Xet 选项。
- part 默认 512 MiB；按实测吞吐/失败率调整，不追求过多小文件。每个 generation 的 part 数远小于 Hub 单 commit 的文件数上限，metadata 不超过普通 payload 限制。
- 上传器维护 `(remote_path, sha256, size, source_attempt)` 索引；重启时先 HEAD/metadata 检查，已有相同对象跳过；不同 hash 同路径直接换 lease/attempt，不能覆盖。
- 每次上传记录 `bytes_total/bytes_uploaded/reused/retried/duration_s/throughput_mbps`，控制面用它计算下一任务的可行性和 ETA；没有实测吞吐时不要承诺 22.5h 内完成。

### 3.6 Retire / super-squash / 配额

1. 新代 final pointer 和全量 hash 校验成功后，写 `refs/previous.json`（必要时）并在本地/远端把旧代标为 `retire_candidate`。
2. 保留当前代和一个可选上一代，直到新代被恢复探针验证；旧 generation 只能由显式 retire 命令删除当前树路径。
3. `retire` 后立即把 bytes 从进度统计中标为 `logical_deleted`，但不要声称物理配额已释放；Git/LFS/Xet 历史仍可能保留 blob。
4. 仅在该 run/arm 无 active lease、无上传、无读者、latest 已在另一个窗口验证后，执行控制面发起的 `super-squash`：每个 arm branch 单独压缩成当前树，随后重新读取/哈希 latest。该操作不可作为 worker 默认启动钩子，不能在共享 control branch 有活动写者时运行。
5. 如果仓库配额/限流不允许保留“当前+上一代”，启动前就拒绝将黑号训练任务放入队列，改派 eval/1.7B 或提高耐久断点间隔；不要运行到一半才发现无法持久化。

## 4. 白号/黑号 StorageBackend 与零破坏集成

### 4.1 接口边界

不要把整个 pathlib API 抽象成远端文件系统；只抽象“已完成本地事务的发布边界”：

```python
class StorageBackend(Protocol):
    kind: Literal['drive', 'hf_mirror', 'hf_nvme']
    durable: bool

    def publish_file(self, local: Path, remote_rel: str, *, kind: str,
                     identity: dict, lease: Lease) -> Receipt: ...
    def publish_tree(self, local_dir: Path, remote_rel: str, *,
                     identity: dict, lease: Lease) -> Receipt: ...
    def publish_checkpoint(self, local_generation: Path, *, arm: str,
                          step: int, identity: dict, lease: Lease) -> Receipt: ...
    def publish_heartbeat(self, payload: dict) -> Receipt | None: ...
    def restore_latest(self, *, run_id: str, arm: str, target: Path) -> RestoreReceipt: ...
    def flush(self, *, deadline: float) -> SyncReport: ...
```

`Receipt` 必须有 `sha256`, `bytes`, `remote_commit_sha`, `published_at`, `lease_id`, `fencing_token`, `durable_step`；任何异常不得返回成功 receipt。

### 4.2 三种实现

| Backend | canonical state | HF 行为 | 适用 |
|---|---|---|---|
| `DriveBackend` | `/content/drive/...`，现有 root | 不启用或仅同步 metadata/exports | 白号默认；保持当前代码路径 |
| `DriveMirrorBackend` | Drive | checkpoint/export/audit/eval 可选异步 mirror；本地 Drive 仍是 resume source | 白号可选共享成果 |
| `NvmeHfBackend` | `/content/w2s_state/...` | checkpoint/exports/audit/generated/graded/heartbeat 都需按策略发布；远端 latest 是 handoff source | 黑号；绝不依赖 Drive |

白号可在 mirror 失败时继续训练但面板显示 `warning`；黑号的耐久断点发布失败时不能将 `durable_step` 前移，22.5h handoff 之前必须继续重试或明确 `durability_degraded`，不把未上传的本地状态当作可接力状态。

### 4.3 最小侵入改动点

1. 新增独立模块（建议 `w2s/latent_opd/storage_backend.py` 和 `w2s/latent_opd/hf_persistence.py`），默认实例为 `DriveBackend`，其实现直接调用现有 `copy_verified`/`publish_tree`/`publish_file`。
2. `scripts/w2s_latent_opd_colab.py` 增加可选 `--storage-backend drive|hf-mirror|hf-nvme`、`--hf-repo-id`、`--worker-id`、`--account-alias`；旧命令和 `--drive-dir` 继续有效。黑号用新的 `--state-dir`/`--drive-dir` 兼容别名指向 `/content`，不挂载 Drive。
3. `main()` 只负责构造 backend/lease context；`prepare/wave0/train/evaluate/report` 的科学逻辑不变。
4. `colab_train.save_generation()` 在本地 `checkpoint.commit` 后调用 `backend.publish_checkpoint()`；只有返回 verified receipt 才写远端 durable pointer。白号默认 backend 的行为与当前 Drive 发布完全相同。
5. `_export()`、`wave0()` 的 `publish_tree`、eval 的 `ev.write_block()` 后增加可选 publish hook；没有 backend 或使用 default backend 时不产生额外网络调用。
6. `runtime_data.receipt/verified` 和 `eval_runner` 的本地校验保持原样；新增远端 receipt 只能追加，不替换本地证据。
7. 恢复路径先 `backend.restore_latest()` 水合到本地 root，再进入现有 `resume`；不能让 checkpoint.py 直接感知 HF API。

这样可保证旧 114 项全绿测试的默认路径仍是当前本地/Drive 语义；新增测试只覆盖 `Local/DriveBackend` 回归、fake HF CAS、分片重组/断点续传、lease fencing、eval block mirror。部署前只跑这些定向测试，不跑全仓重复预检。

## 5. 自动探卡、队列认领、租约和接力状态机

### 5.1 任务规格和硬件能力

任务记录必须预先给出：

```json
{
  "task_id": "stage1a.D0.train.100",
  "status": "planned|active|leased|running|handoff|complete|failed|retired",
  "authorized": false,
  "priority": 100,
  "kind": "train|eval|report|wave0",
  "run_id": "W2S_Ultra_r01_qwen4",
  "arm": "D0",
  "target_steps": 100,
  "shard": null,
  "requires": {
    "gpu_classes": ["H100_80G", "A100_80G"],
    "min_vram_gib": 76,
    "min_ram_gib": 145,
    "min_local_free_gib": 85,
    "account_types": ["white", "black"]
  },
  "depends_on": [],
  "storage_policy": "hf_required|drive_required|optional",
  "created_by": "user|coordinator",
  "created_at": "UTC ISO-8601"
}
```

`authorized=false` 永远不可自动认领。硬件探测只读 `torch.cuda.get_device_properties(0)`、`/proc/meminfo`、`shutil.disk_usage('/content')` 等本地信息，不调用 Colab 私有接口。

建议能力分层：H100 80G/A100 80G 可匹配 4B train；A100 40G/L4 只匹配已经标注最低显存的 eval shard 或 1.7B task。最终匹配只看任务显式 `requires`，不能把 GPU 名称字符串猜测当作安全保证。

### 5.2 状态机

```text
DISCOVER
  -> NO_MATCH_RELEASE (无合适任务，提示用户释放卡，不做空转)
  -> CANDIDATE
CANDIDATE
  -> CLAIMING (读取 control head)
CLAIMING
  -> RUNNING (CAS 成功，得到 lease_id + fencing_token)
  -> CANDIDATE (冲突，刷新队列重算)
RUNNING
  -> CHECKPOINTING (本地 COMMITTED 后上传)
  -> HEARTBEATING (周期性)
  -> HANDOFF_22_5H (接近 session limit)
  -> HANDOFF_WARRANTY (黑号质保窗口不够)
  -> COMPLETE
  -> ERROR_HARD (身份/权限/SHA/NaN/Inf/OOM/contract 破坏)
CHECKPOINTING
  -> RUNNING (远端 receipt 验证)
  -> RETRY_WARNING (429/5xx/网络抖动，保留旧 latest)
  -> HANDOFF_REQUIRED (在 deadline 前无法 durability flush)
HANDOFF_* 
  -> RELEASED (远端 latest + handoff receipt 验证后)
  -> RETRY_WARNING (不释放 lease，直到超时或人工处理)
```

### 5.3 Lease、心跳和 fencing

`leases/<task_id>.json` 至少包含：

```json
{
  "task_id": "...",
  "worker_id": "colab-<random>",
  "account_alias": "black-02",
  "lease_id": "uuid",
  "fencing_token": 17,
  "claimed_at": "UTC",
  "last_heartbeat_at": "UTC",
  "expires_at": "UTC",
  "state": "running",
  "last_remote_commit": "..."
}
```

- 推荐 heartbeat interval 120s，lease TTL 10min；续租在 TTL 剩余低于 2 个 interval 时执行。
- reclaim 条件：超过 `max(3 * heartbeat_interval, 10min)` 未见有效 heartbeat，先写 `reclaim_pending`，再经过一个额外 heartbeat interval 用 CAS 替换 lease，fencing_token 单调递增。
- 每个 checkpoint manifest、eval block、export receipt 都带 lease_id/fencing_token；worker 在上传前和最终 pointer 前重新读取 lease。旧 worker 即使留在本地也不能发布新的 final pointer；其 staging 目录可由 GC 处理。
- 更强的 P1 方案：每 worker 上传到 `worker/<id>` branch，只有本地控制面验证当前 lease 后才把 arm `refs/latest` 提升；这样旧 worker 的大文件上传不会直接影响当前 arm。
- 质保倒计时以台账中明确的 `warranty_end_at` 为准，不从“黑号通常三天”推算。黑号进入 `warranty_end_at - handoff_guard` 时禁止再认领新的长任务，只允许 finish/handoff/eval。

### 5.4 22.5h 优雅交接

现有 `Session.reason()` 逻辑必须原样保留并对面板可解释：

- train：`needed = 1.5 * last_step_seconds + 2 * last_sync_seconds`；当 `remaining <= max(reserve_seconds, needed)` 进入 handoff。
- eval：`needed = 2 * last_block_seconds`；同样与 reserve 比较。
- UI 同时显示：`session_limit_at = start + 22.5h`、距 limit 的真实剩余、算法触发的 `handoff_at`、最近一次 sync 是否仍在 retry。
- handoff 顺序：停止新 step/block -> 完成本地 `.part` 清理 -> publish checkpoint/marks -> publish `session_handoff.json` -> verified receipt -> CAS release lease。不能先释放 lease 再上传。

## 6. 本地 Web 面板、JSON API、Agent CLI

### 6.1 本地状态文件

建议 `control/state/`：

```text
accounts.json
runs.json
tasks.json
leases.json
workers/<worker_id>.json
progress/<task_id>.json
events/<YYYY-MM-DD>.jsonl
remote/<repo_id>.json
locks/control.lock
```

所有 JSON 使用临时文件 + fsync + `os.replace`；事件 JSONL 只追加，单条事件有 `event_id`、`created_at`、`actor`、`task_id`、`before_sha`、`after_sha`。HF_TOKEN 永远不出现在文件、日志、CLI argv、Notebook 输出。

### 6.2 核心 CLI 契约

命令输出默认人读文本；加 `--json` 时 stdout 只输出一个 JSON 对象，诊断写 stderr，错误也带稳定 `error_code`。

```text
control server start --host 127.0.0.1 --port 8765
control status [--run RUN] [--json]
control accounts list|add|update|retire [--json]
control queue list [--state ...] [--json]
control queue add --spec task.json                 # 只写 planned
control queue activate --task-id ID --authorized-by USER
control queue pause|resume|cancel --task-id ID
control queue split-eval --task-id ID --count N
control queue requeue --task-id ID --reason ...
control claim preview --hardware-json ...
control claim reconcile --task-id ID --json
control leases list|inspect|reclaim --task-id ID [--json]
control heartbeat inspect --worker-id ID --json
control checkpoint inspect|verify --run RUN --arm ARM [--json]
control sync status|retry|flush --task-id ID [--json]
control command bootstrap --task-id ID --account ALIAS [--json]
control remote34591 pull --read-only [--json]
control hf gc --run RUN --arm ARM --squash       # 显式、需无活动 lease
```

`queue add` 与 `activate` 分离，避免 Agent 因“排队”误启动未授权实验；`claim preview` 只匹配不写 lease；真正 claim 必须带 worker/account identity 并执行 CAS。

### 6.3 关键 JSON Schema 字段

**Account**：`alias`, `type=white|black`, `status`, `connected_at`, `warranty_start_at`, `warranty_end_at`, `drive_trusted`, `hf_repo_id`, `balance_note`, `current_task_id`, `last_seen_at`。

**Worker heartbeat**：`worker_id`, `account_alias`, `gpu_name`, `gpu_class`, `vram_bytes`, `ram_bytes`, `local_free_bytes`, `task_id`, `lease_id`, `fencing_token`, `local_step`, `durable_step`, `target_steps`, `completed_blocks`, `total_blocks`, `step_seconds`, `sample_peak_bytes`, `train_peak_bytes`, `last_sync_seconds`, `sync_state`, `last_remote_commit`, `code_sha`, `manifest_id`, `updated_at`。

**Task progress**：`task_id`, `kind`, `run_id`, `arm`, `shard`, `step`, `target_steps`, `blocks_done`, `blocks_total`, `fraction`, `eta_at`, `session_limit_at`, `session_remaining_seconds`, `warranty_remaining_seconds`, `durability_lag_steps`, `sync_state`, `updated_at`。

**Sync report**：`artifact_id`, `artifact_kind`, `bytes_total`, `bytes_uploaded`, `parts_total`, `parts_reused`, `parts_retried`, `sha256`, `remote_commit_sha`, `duration_seconds`, `throughput_mbps`, `verified`, `warning`。

### 6.4 HTTP API

只提供本地 JSON API；核心端点：

```text
GET  /api/v1/status
GET  /api/v1/accounts
GET  /api/v1/tasks?state=...
GET  /api/v1/tasks/<id>/progress
GET  /api/v1/leases
GET  /api/v1/workers/<id>/heartbeat
POST /api/v1/tasks/<id>/activate
POST /api/v1/tasks/<id>/split-eval
POST /api/v1/tasks/<id>/requeue
POST /api/v1/claim/preview
POST /api/v1/claim/cas
POST /api/v1/sync/<id>/flush
GET  /api/v1/bootstrap/<id>       # 只返回不含密钥的参数块
GET  /api/v1/remote/34591        # read-only
```

### 6.5 面板区块

1. **全局摘要**：active/running/handoff/blocked 计数、最近同步成功率、durability lag 最大值。
2. **账号台账**：白/黑颜色标识、接入时间、质保起止、3 天倒计时、当前任务、Drive trusted、最近心跳。
3. **训练 arm 卡片**：`step/target_steps`、durable/local step、最近 step 秒、sample/train peak、checkpoint generation、最近同步耗时/状态。
4. **评测 shard 网格**：每 shard 的 generated/graded 完成块/总块、最近 block 秒、当前 writer、marks lineage。
5. **三类倒计时**：task ETA、`22.5h` session safety remaining、黑号 warranty remaining；全部以北京时间渲染，存储仍用 UTC。
6. **队列/租约**：硬件需求、优先级、依赖、lease/fencing、过期时间、reclaim pending。
7. **命令生成器**：复制固定 bootstrap 引导脚本和 Notebook 参数块；只输出 `${HF_TOKEN}`/Colab Secret 占位符，绝不回显 token。
8. **证据/告警**：SHA mismatch、身份不匹配、权限错误、网络 retry、旧 generation retire、未授权任务尝试；软门禁只有 warning，不自动杀健康训练。

### 6.6 ETA 算法

- **train ETA**：取最近 5–10 个已验证 step 的中位数或 EWMA `step_s`；每 `save_every` 步加实测 `sync_s`；`remaining_steps * effective_step_s`，然后与最新 heartbeat 时间相加。没有新样本超过 2 个 heartbeat interval 时标记 `stale=true`，不显示“保证完成”。
- **eval ETA**：按 block 完成时间的中位数（优先最近 5 个），`remaining_blocks * median_block_s`；generated 与 graded 分开计数，graded 完成才算 block 完成。
- **session safety**：严格显示 `session_limit_at` 以及 `Session.reason()` 的动态 handoff threshold；若 ETA 超过 limit 或 `durability_lag_steps>0`，显示黄色/红色而非修改训练目标。
- **warranty**：`max(0, warranty_end_at - now_AsiaShanghai)`；若小于预计 finish + sync guard，任务标成 `handoff_required`，不再给该黑号派新的长任务。

## 7. 合规 Auto-Detect + Auto-Claim 引导器

固定引导脚本只做以下动作：

1. 读运行时注入的 `HF_TOKEN`（优先 Colab Secrets/环境变量）和 `HF_REPO_ID`；任何日志、异常、Notebook output 都对 token 做 redact。
2. 探测 GPU 型号/显存、CUDA device count、RAM、`/content` 可用空间、Python/package/code fingerprint；GPU 不满足单卡契约立即退出，不试图重置 runtime。
3. 拉取 `control/queue.json` 和当前 lease；筛选 `authorized=true`、依赖满足、账号类型匹配、硬件/磁盘/质保满足的任务，按 `priority desc, created_at asc` 排序。
4. 通过 `parent_commit` CAS 写 lease；冲突就刷新并重新匹配，不抢占别人的 lease。
5. 生成不含密钥的环境变量/命令参数，调用现有 `scripts/w2s_latent_opd_colab.py`；训练/评测本身仍是用户可见的正常 Python 进程。
6. 周期 heartbeat；结束/22.5h/warranty handoff 按状态机提交 receipt 和 release。
7. 没有匹配任务时输出 `NO_MATCH_RELEASE`、硬件原因和建议释放卡；不空转、不做防闲置行为。

`:34591` 仅接入 `remote34591 pull --read-only`：读取已发布的 `progress.json`/`session_handoff.json`/summary，映射成 `source=server34591` 的虚拟 worker；不能从 Colab 控制该服务器上的队列或进程。

## 8. P0/P1 最小落地清单

### P0：可以马上跑 Stage 1a

1. 新增 `storage_backend.py`：`Local/DriveBackend` 默认实现 + `NvmeHfBackend` 的小文件/metadata路径；旧命令完全兼容。
2. 新增 `hf_persistence.py`：HF repo layout、sha/size manifest、分片 stream、remote latest/COMMITTED、retry/backoff、CAS parent commit、`restore_latest`。
3. 新增 `control/`：JSON ledger、`control status --json`、`queue add/activate/list`、`accounts list`、`leases list`、`command bootstrap`、本地 `http.server` 面板最小版。
4. 先只接入：训练 checkpoint、BF16 export、dynamic OT audit、eval generated/graded、heartbeat/session handoff；不在 P0 做报告跨 run 自动合并。
5. P0 黑号配置明确采用耐久 checkpoint 间隔（建议 100 步/milestone/hand-off），并在领取前做仓库配额和实测吞吐 gate；白号保持现有 Drive 路径，HF 只同步 metadata/exports 或用户明确勾选的 checkpoint。
6. P0 合规 bootstrap：探卡 -> claim preview/CAS -> 生成参数块 -> 正常调用现有 runner；无匹配就释放提示。
7. P0 定向测试：fake HF commit conflict/429、分片中断重试、latest 原子性、SHA mismatch、lease fencing、resume rehydrate、eval shard lineage；不跑全仓重复测试。
8. P0 验收证据：一个 1–2 GiB synthetic checkpoint 的中断续传；一个真实小 checkpoint；一个 generated/graded shard；一次 22.5h handoff 模拟；一次黑号无 Drive 恢复；一份面板 JSON/HTML 截图或导出。

### P1：扩大并行度和可观测性

1. checkpoint writer 输出固定 tensor/parameter shards，避免完整 45 GiB 写完后再切片；按对象 hash 复用未变化 shard。
2. worker branch + control-plane promotion：worker 只上传 immutable artifact，控制面验证 lease/fence 后提升 arm latest；旧 worker 的 staging 永远不能覆盖 current ref。
3. 每 arm/eval shard 专用 branch、远端 GC/super-squash、配额预测和按吞吐自动建议 checkpoint 间隔。
4. 远端 read-only `:34591` adapter、跨平台统一账本、报表/动态 OT 汇总和恢复演练自动化。
5. Web SSE/长轮询、历史曲线、失败原因分类、校验/重试审计；仍保持零重型前端构建链。

## 9. 不能在本轮默默决定的拍板项

1. 黑号“每次断点”是指现有每 10 步 local save，还是 P0 重新定义的耐久 checkpoint（建议后者，以 100 步/milestone/handoff 为基线）。
2. HF Private Repo 的实际配额、Xet/LFS 可用性、单窗口上行吞吐和多窗口限流；必须用 synthetic 1–2 GiB + 真实小 checkpoint 测量后再给 Stage 1a ETA。
3. 是否允许控制面通过用户自建隧道接收 worker heartbeat；默认支持 HF-only，不把隧道当硬依赖。
4. 黑号保留当前+上一代还是只保留当前代；若要 `super-squash`，需确认无活动 lease/reader 并接受不可回滚窗口。

## 10. 外部约束核验（联网资料，设计依据）

- Hugging Face Hub API 文档当前支持以 `parent_commit` 约束 branch commit；本方案把它作为小型 queue/lease/pointer 的 CAS 基础，不把普通 `upload_folder` 误当成全仓事务。当前文档还说明大目录可能自动拆成多个 commit，且 `parent_commit` 只约束第一段，因此 staging 与最终 pointer commit 必须分开。
- Hub 上传文档当前说明 `upload_folder`/Xet 可处理大目录、断点/重试与大文件对象；存储文档建议单文件小于 200 GB、每 commit 约少于 100 文件，并说明普通 payload/HTTP timeout/账号配额仍然存在。因此本方案按 512 MiB–1 GiB LFS/Xet 分片并限制并发。
- Hub 的 `super_squash_history` 是破坏性历史压缩，官方说明配额回收可能延迟到约 36 小时；不应在活跃 writer 或共享 control branch 上自动运行，本方案只允许显式、无 lease 的 per-run/per-arm GC。
- token 使用环境变量/Colab Secret，设计不把 token 作为 Notebook 字面量、CLI 参数或 repo 文件。

