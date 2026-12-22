# Fishlab — Colab Fleet Hub

Python 3.11+ multi-account control plane for operator-connected Colab sessions. The core has no training-framework dependency. The optional Stage 1a adapter lives in `adapters/w2s_latent_opd.py`; its training implementation remains in the host repository. To export, copy this directory (including `pyproject.toml`) and run `python -m pip install ".[hf]"` inside it. The installed command is `colab-hub`. Local-only ledger, API and dashboard also work without the HF extra.

## Windows：双击启动

首次使用需要 Python 3.11+、本地 `hf,cli` 依赖和官方 `google-colab-cli`。从宿主仓库运行时，启动器优先使用项目的 `.venv`，否则使用 PATH 中的 Python。需要一个已初始化 `main` 的 **HF 私有 Dataset 或 Model 仓库**，以及仅对该仓库有写权限的凭据。

1. 双击 `scripts/start_colab_hub.bat`，面板会自动打开 `http://127.0.0.1:8765`。首次确认你自己的 `namespace/name` 和仓库类型，按隐藏提示输入 HF Token。若已通过环境注入凭据，不再弹出保存提示。保留启动窗口；再次双击只会重用同一版本、同一账本的面板。若提示端口被占用，请先确认旧 Fishlab 没有正在等卡或派发的任务，关闭旧启动窗口（不只是浏览器标签页），再双击。已有标签页可按 `Ctrl+F5` 刷新，在「等卡监控」应能看到「A100 高内存 → L4」和「只试一轮」。
2. **账号台账 → 添加账号**。新号选 ADC，保存后点「授权登录」，在无痕窗口打开 Google 授权页，确认账号，把一次性授权码粘回本机面板并完成授权。10 分钟内有效，仅可交换一次。成功后自动刷新余额。已有官方 CLI 登录的首号可选 OAuth2；不挂载 Drive 的白号保留「纯 CLI 无 Drive」。
3. **任务队列 → 一键生成 Stage 1a 实验队列**。默认新建 8 个待授权任务：准备数据 → Wave 0 → D0 100 步 → L0 100 步 → S0 四个并列评测分片。任务 ID 带实验 ID 前缀。再次生成会跳过已有项，不重置授权和进度；改变模型或分片布局请换实验 ID。单个任务可填前置任务 ID；未拆分的计划评测可拆 4 片。
4. **授权放行**只对选定任务生效。先确认预算和账号，再选择在线 CLI 会话并确认「一键派发到 CLI 卡」，或为网页版 Colab 复制引导代码。派发在后台运行：`launching` 表示已提交，取得有效租约后显示 `running`，失败显示错误码。暂停、取消和退役会请求安全交接，不会替你关闭在线卡。过期租约可手动回收。
5. **等卡监控**只在你明确确认后申请算力。成功分配即可扣费，不会自动启动任务。停止蹲卡不等于停卡；不用的会话请确认「停掉在线卡」，再刷新余额。`[?]` 会话未绑定名称，不能从面板派发或停止，请在官方界面核对。

**等卡监控默认只跑一轮**：先申请 A100 High-RAM；若返回 502、503 或 504，核对没有在线会话后再试 L4。每种卡只申请一次，分配成功后通过官方 `colab sessions` 核实实际卡型和内存配置。两次均失败时结束，不会后台继续刷。也可选「最多 2 轮」。如果只需要轻量任务，才选「A100 高内存 → L4 → T4」或单独选 T4；T4 的显存不满足宿主 Stage 1a 训练和评测要求。**看到「待核实」时先点「刷新余额」，不要重复申请**，此时可能已开始扣费。

**不启动面板也可直接申请**：`colab-hub cli acquire --alias first --json` 使用相同策略，执行完一轮后返回实际卡型、会话名称、来源和各次耗时。它不启动任务，也不释放已有会话。若旧版面板仍在运行，请先停止旧版蹲卡；新版面板与 `acquire` 通过本地同账号文件锁互斥。

## Configuration and API

```text
colab-hub config set --hf-repo-id namespace/name --hf-repo-type dataset --save-token
colab-hub config show --json
colab-hub server start --open
```

`config set` stores only repository ID, type, loopback host and port in `~/.colab_hub/hub.local.json`. `--save-token` requires a human terminal and a supported OS Keyring. Credentials are read from `HF_TOKEN` first, then the OS vault (`colab-fleet-hub` / `hf_token`). `config show` reports only `token_configured` for the credential. Never include credentials in command arguments, notebook cells, forms, notes, task specs or source. Use only trusted workers and operator identities: CAS coordinates cooperating clients, not malicious writers.

Explicit `--hf-repo-id` and `--hf-repo-type` override `HF_REPO_ID` and `HF_REPO_TYPE`. `datasets/namespace/name` and `models/namespace/name` select the type directly. An unqualified ID defaults to `model` for compatibility; the launcher and notebook suggest `dataset`. Only the default root reads saved connection preferences automatically or accesses the HF Keyring. An isolated `--root` or `COLAB_HUB_ROOT` still honors explicit arguments and environment variables. A missing repo means **local only**, not a queue that will later be pushed. Failed HF reads never fall back to local claims.

The UI is one packaged HTML file, no tunnel or build step. All dates are shown in Beijing time. GET `/api/v1/status` includes the connection, accounts, tasks, leases, progress and asynchronous launches. Additional GETs under `/api/v1/`: `accounts`, `tasks`, `leases`, `workers`, `progress`, `events`, `bootstrap/<task-id>?account=<alias>`, `cli/watch`, `cli/launch`. Mutating routes require loopback Host, matching Origin, `Sec-Fetch-Site: same-origin` and JSON. Use the Agent CLI for automation. Do not proxy or expose this local operator API: browser origin checks do not authenticate other processes on this computer.

## Agent CLI examples

```text
colab-hub accounts add --alias white-01 --type white --json
colab-hub accounts add --alias black-01 --type black --json
colab-hub accounts update --alias black-01 --balance-note 450 --json
colab-hub queue add --spec prepare.json --json
colab-hub queue add --spec wave0.json --json
colab-hub queue add --spec train.json --json
colab-hub queue list --json
```

Example files, one JSON object per file in the order above. Use a distinct run ID per model and immutable code/data contract. For already purchased black accounts supply `--warranty-start` and/or `--warranty-end` with offsets; the default is 72 hours from connection.

```json
{"task_id":"prep","run_id":"stage1a-r01","kind":"prepare","model":"qwen4"}
```
```json
{"task_id":"wave0","run_id":"stage1a-r01","kind":"wave0","depends_on":["prep"]}
```
```json
{"task_id":"d0-100","run_id":"stage1a-r01","kind":"train","arm":"D0","target_steps":100,"priority":20,"depends_on":["wave0"],"requires_gpu_classes":["H100_80G","A100_80G"],"min_ram_gib":145,"save_every":10,"durable_every":50}
```

`queue add` only accepts **planned, unauthorized** work. After explicit operator approval, run `colab-hub queue activate --task-id <id> --json` for each approved ID. Planned work cannot be claimed or requeued into authorization. For evaluation use `kind: eval`, `eval_task: D0.early` (or `S0.4.eval`, `L0.early`, `D0.end`, `L0.end`) and the prerequisite training task in `depends_on`. `queue split-eval --task-id <id> --count 4` retires the planned parent and creates four individually planned, zero-based shards. Activate only the intended children. Use `target_steps` 100 or 300 for training and report tasks. Hardware constraints include `min_vram_gib`, `min_ram_gib`, `min_local_free_gib`, `requires_gpu_classes` and `account_types`. The adapter additionally screens for safe model-specific runtime budgets; these are admission estimates, not measured throughput guarantees.

## Worker and operations

- Manually connect a Colab runtime. In the provided notebook set `MODE = 'A'`, `ACCOUNT_ALIAS`, `ACCOUNT_TYPE`, `HF_REPO_ID`, `HF_REPO_TYPE` and authorize the Colab Secret `HF_TOKEN`. Run cells 1–3. One invocation claims at most one task. The copy button generates code for the prepared notebook after cells 1–2. A prepared runtime may instead set `COLAB_ACCOUNT_ALIAS` and invoke `python scripts/w2s_colab_bootstrap.py`; `--dry-run` previews without claiming. `NO_MATCH_RELEASE` means release the runtime manually. No browser actions, keep-alive tricks, platform internals or remote GPU services are involved.
- Mode B retains manual Drive publication by default. The opt-in `hf-mirror` mirrors a trusted Drive tree; `hf-nvme` requires `/content` outside Drive, and black accounts in auto mode always use it. A manually run HF job must use a separate, unmanaged run ID and one operator-controlled writer; it cannot bypass an existing managed run. Do not mix different source revisions in one run. A failed mirror does not invalidate local Drive data or authorize a false handoff.
- `status`, `accounts list|retire`, `queue list|pause|cancel|requeue`, `leases list|inspect|reclaim`, `heartbeat inspect --worker-id <id>`, `claim preview|cas --account-alias <alias> --worker-id <id>`, `command bootstrap --account-alias <alias> --task-id <id>`, `checkpoint verify --run-id <run> --arm D0` (or `--path <local-checkpoint-directory>`) and `hf sync-pull` all support `--json`. Errors use nonzero exit and `error_code`. `claim cas` takes a real lease but does not launch a runner. `queue requeue --task-id <id> --priority N` changes priority or resumes authorized paused/failed work once the previous lease is clear. `accounts retire --alias <alias>` requests handoff; pausing or cancelling a running task also drains it at a safe boundary.
- A background heartbeat renews every 90 seconds through loading and checkpoint transfer. A missing heartbeat becomes stale at 270 seconds; writes are fenced at the 600-second lease expiry. Explicit reclaim requires expiry. Automatic takeover allows a further 120 seconds of clock skew. Failed execution keeps the fence, marks the task failed when reachable, and requires operator inspection/requeue. Training and evaluation stop at safe boundaries ahead of the session or warranty deadline; nominal session budget is 22.5 hours, with at least a 30-minute transfer allowance for black accounts. Actual runtime can end earlier. Local progress beyond the last verified HF checkpoint may be lost.

## Optional official Colab CLI bridge

Install the official `google-colab-cli` executable separately (the bridge targets the 0.8.1 command/output format). Install the local extras with `python -m pip install ".[hf,cli]"` from the package directory. The bridge uses `COLAB_CLI_BIN`, PATH or the local user bin directory. Use only your authorized accounts, within Colab terms and quotas. No command solves challenges, simulates activity, rotates identities on failure, or starts training just because capacity appeared.

```text
colab-hub accounts add --alias first --type white --no-drive --json
colab-hub accounts add --alias second --type white --no-drive --colab-auth adc --json
colab-hub cli login --alias second
colab-hub cli usage --alias second --json
colab-hub cli sessions --alias second --json
colab-hub cli sync --alias first --json
colab-hub cli sync --json
```

- An existing default `oauth2` login uses the CLI's system Keyring. Different `--colab-config` session files **do not** isolate Google logins. Use `--colab-auth adc` for additional identities. This defaults to separate `sessions.json` and `adc_credentials.json` files under `~/.colab_hub/profiles/<alias>/`. Override with `accounts update --alias second --colab-auth adc --colab-config <sessions-path> --colab-adc-file <adc-path>`. Keep both outside source repositories. The CLI receives only this account's paths; these settings are local and must be configured on each control computer. Never share or commit the profile directory.
- `cli login` is terminal-only, manual and ADC-only. It uses the official package's public OAuth client configuration (same interpreter or `uv tool install google-colab-cli`), prompts for a hidden authorization code, writes a user-only ADC file and never overwrites an existing file or the Keyring. Other bridge commands do not accept interactive input. `cli sync` without an alias refreshes active configured or previously synced profiles. Use `--alias` for the initial default-profile sync. The displayed CU data is a snapshot, not a billing guarantee.
- Optional `--proxy-url http://127.0.0.1:30809` configures a single account's CLI process, not the parent shell or HF. Otherwise it inherits system routing. SOCKS requires support in the official CLI environment too. Do not put proxy credentials on the command line. For authenticated proxies, configure a masked URL with `<redacted>@` and inject the matching full URL only at runtime as `COLAB_HUB_PROXY_<alias>`. Keyring and shared network warnings are advisory.
- `--no-drive` keeps a white account white, without a three-day warranty. The CLI always uses `/content/colab_hub_runs` and `hf-nvme`, never mounts Drive and never claims `drive_required` tasks. A notebook worker also falls back to NVMe if Drive is absent.

**Billable operations require explicit confirmation in the dashboard or a CLI command.** Use one of these allocation paths at a time. `acquire` is a single foreground round without a server. `watch` runs in the local dashboard (default port 8765). `provision` is the lower-level raw single-request command, not a verified acquisition.

```text
colab-hub cli acquire --alias second --session worker --json
colab-hub cli acquire --alias second --gpus A100,L4,T4 --high-mem --json
colab-hub cli provision --alias second --session worker --gpu H100 --json
colab-hub cli watch start --alias second --session worker --gpus A100,L4 --high-mem --interval-minutes 12 --max-rounds 2 --json
colab-hub cli watch status --json
colab-hub cli watch stop --alias second --json
colab-hub cli launch --alias second --session worker --task-id approved-id --repo-zip worker-source.zip --json
colab-hub cli stop --alias second --session worker --json
```

The dashboard owns one in-memory watcher per alias. Every round checks existing sessions (including `[?]` orphans) first, then tries the listed GPU types in order. The hub sets `COLAB_CLI_ASSIGN_RETRIES=0` for `colab new` only; the watcher, not the CLI, controls retries. The `attempts` snapshot shows each GPU, requested High-RAM flag, result and wall time for the current round. A 502/503/504 triggers a fresh session check before changing GPU. A 412 ends the round; uncertain timeouts are reconciled, then stop rather than blindly retry. A failed session check stops allocation. A balance refresh that finds a session while waiting also ends the watch. The legacy CLI error codes `capacity_unavailable` and `session_limit` indicate 503 and 412 respectively, not confirmed inventory or quota diagnoses. Default: A100 High-RAM then L4, one round. Custom `--gpus` orders request standard memory unless `--high-mem` is present; T4 used as a fallback always requests standard memory. The interval between explicit extra rounds is at least 3 minutes (default 12). Two consecutive rounds consisting only of 502/503/504 responses stop even a longer watch. `unconfirmed` means the CLI reported ready but the server list could not verify it: check sessions before retrying. `online_only` means a CPU or unmanaged session was found, not a usable CLI GPU. An existing or newly allocated session stops watching and may incur charges immediately. Stopping a watcher cancels future attempts, **not** an in-flight request or allocated session. Check `cli sessions` and explicitly `cli stop` unused sessions. Stopping the local server stops its watchers, not the allocated sessions. Closing a browser tab alone does not stop the server. Browser consent writes a new user-only `authorized_user` file (POSIX 0600, Windows current-user ACL), never the OAuth2 Keyring. No ADC contents, profile paths or authorization codes are published to HF.

`cli launch` requires an eligible authorized shared task and checks again during worker CAS. The CLI command remains synchronous; the web button is asynchronous and only accepts an existing named session, account and task ID. Web launch requires the host worker checkout; the browser cannot supply arbitrary code or paths. Without `--repo-zip`, run from a host checkout containing the worker scripts. Standalone installations need a trusted host source ZIP. Only allowlisted Python sources are repacked for upload. The Python bridge also accepts trusted, credential-free HTTPS source ZIPs or Git URLs. Only send credentials to a trusted runtime and trusted source. The official CLI records `exec` source, including `--env`, and output in local history. Consequently the bridge sends **only non-secret flags and a one-use sealed ciphertext**; a key in the same remote kernel decrypts the HF token into the worker subprocess environment. It fails closed on a missing key and suppresses raw worker output. Monitor progress via the ledger. No plaintext token is passed to `colab`, or included in the bundle, dashboard or ledger.

## Durability and concurrency

All writers use the same private branch head so `control/state.json`, worker fences, and final pointers share **one CAS boundary**. Every mutation reads a pinned revision, checks authority, rebuilds operations and commits with `parent_commit`; contention, 429 and server/network failures receive bounded full-jitter retries. Workers have individual `workers/<id>/heartbeat.json` records. Small artifacts live under `runs/<run>/files/` with SHA sidecars. Restore is pinned; evaluation reconstructs marks from verified blocks, not from a counter.

Training saves locally every 10 steps or 90 minutes. HF publication is independent: every 50 steps, at 100/160/200/300, at handoff and completion. One checkpoint file is streamed via 8 MiB buffers and 512 MiB temporary pieces into `runs/<run>/arms/<arm>/staging/gen-N/`. Content-derived names permit resume. A full remote SHA256 readback verifies piece order, lengths and file digests **before** one commit publishes `generations/gen-N/{manifest.json,COMMITTED}` and `latest.json`. Only after checking the new pointer is the previous generation logically retired. This costs up to a full upload plus readback per checkpoint; do not assume deduplication of changed optimizer states. Logical deletion is not quota reclamation: history and abandoned staging may remain. No automatic history rewrite or super-squash is performed. Schedule any destructive maintenance separately, after stopping writers/readers and validating an independent backup.

The local tests use a fake Hub and real tiny CPU Qwen models. They do not measure Colab hardware, HF quota, Xet speed, or production cross-account network reliability.
