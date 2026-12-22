# Colab Hub

Python 3.11+ multi-account control plane for operator-connected Colab sessions. The core has no training-framework dependency. The optional Stage 1a adapter lives in `adapters/w2s_latent_opd.py`; its training implementation remains in the host repository. To export, copy this directory (including `pyproject.toml`) and run `python -m pip install ".[hf]"` inside it. The installed command is `colab-hub`. Local-only ledger, API and dashboard also work without the HF extra.

## Start here

1. Create a **private dataset or model repository** with an initialized `main` branch. Set `HF_REPO_ID=namespace/name` and `HF_REPO_TYPE=dataset` for a dataset, or `HF_REPO_TYPE=model` for a model. The `datasets/namespace/name` and `models/namespace/name` prefixes override the global `--hf-repo-type` option, which overrides the environment. An unqualified ID defaults to `model` for compatibility; the notebook selector defaults to `dataset`. The type changes only the experiment store, not model downloads. Inject a fine-grained write credential scoped to this repo as the runtime environment variable `HF_TOKEN` using your secret manager. Never enter its value in commands, task specs, notebook cells or source. Each worker needs the same repo ID and a runtime credential. Use only workers and operator identities you trust with repo write access: CAS handles cooperating clients, not malicious writers.
2. Start the dashboard from the host repository: `python scripts/colab_hub.py server start`. Open `http://127.0.0.1:8765`. There is no tunnel or frontend build. The read-only GET routes expose `/api/v1/status`, `/accounts`, `/tasks`, `/leases`, `/workers`, `/progress`, `/events` (all under `/api/v1`), and `/api/v1/bootstrap/<task-id>?account=<alias>`. Refresh interval: 30 seconds; times shown in Beijing time.
3. Use a second terminal with the same environment for mutations. `HF_REPO_ID` selects an authoritative shared ledger; without it the CLI is local-only, **not** a staging queue that will later be pushed. `--root` or `COLAB_HUB_ROOT` selects the local atomic JSON cache (default: `.colab_hub` in the user home). Credentials are neither arguments nor cached. An HF read failure never silently falls back to local claims.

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

Install the official `google-colab-cli` executable separately (the bridge targets the 0.8.1 command/output format). Install the local extras with `python -m pip install ".[hf,cli]"` from the package directory. `colab` must be on PATH. Use only your authorized accounts, within Colab terms and quotas. No command solves challenges, simulates activity, rotates identities on failure, or starts training just because capacity appeared.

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

**Billable operations require explicit commands.** Either provision once, or start a bounded watcher in the running local dashboard (default port 8765), not both:

```text
colab-hub cli provision --alias second --session worker --gpu H100 --json
colab-hub cli watch start --alias second --session worker --gpus H100,G4,A100 --interval-minutes 12 --max-rounds 20 --json
colab-hub cli watch status --json
colab-hub cli watch stop --alias second --json
colab-hub cli launch --alias second --session worker --task-id approved-id --repo-zip worker-source.zip --json
colab-hub cli stop --alias second --session worker --json
```

The dashboard owns one in-memory watcher per alias. Every round checks existing sessions (including `[?]` orphans) first, then tries the listed GPU types in order on capacity errors. A 412 ends the round; unknown failures stop the watcher. Minimum interval is 3 minutes, default 12, default 20 rounds. An existing or newly allocated session stops watching and may incur charges immediately. Stopping a watcher cancels future attempts, **not** an in-flight request or allocated session. Check `cli sessions` and explicitly `cli stop` unused sessions. Closing the dashboard stops its watchers. The only POST routes are same-origin loopback JSON `/api/v1/cli/watch/start`, `/api/v1/cli/watch/stop` and `/api/v1/cli/sync`; `GET /api/v1/cli/watch` returns status. There is no HTTP login, task authorization or launch endpoint.

`cli launch` requires an eligible authorized shared task and checks again during worker CAS. It runs synchronously; use a separate terminal for status. Without `--repo-zip`, run from a host checkout containing the worker scripts. Standalone installations need a trusted host source ZIP. Only allowlisted Python sources are repacked for upload. The Python bridge also accepts trusted, credential-free HTTPS source ZIPs or Git URLs. Only send credentials to a trusted runtime and trusted source. The official CLI records `exec` source, including `--env`, and output in local history. Consequently the bridge sends **only non-secret flags and a one-use sealed ciphertext**; a key in the same remote kernel decrypts the HF token into the worker subprocess environment. It fails closed on a missing key and suppresses raw worker output. Monitor progress via the ledger. No plaintext token is passed to `colab`, or included in the bundle, dashboard or ledger.

## Durability and concurrency

All writers use the same private branch head so `control/state.json`, worker fences, and final pointers share **one CAS boundary**. Every mutation reads a pinned revision, checks authority, rebuilds operations and commits with `parent_commit`; contention, 429 and server/network failures receive bounded full-jitter retries. Workers have individual `workers/<id>/heartbeat.json` records. Small artifacts live under `runs/<run>/files/` with SHA sidecars. Restore is pinned; evaluation reconstructs marks from verified blocks, not from a counter.

Training saves locally every 10 steps or 90 minutes. HF publication is independent: every 50 steps, at 100/160/200/300, at handoff and completion. One checkpoint file is streamed via 8 MiB buffers and 512 MiB temporary pieces into `runs/<run>/arms/<arm>/staging/gen-N/`. Content-derived names permit resume. A full remote SHA256 readback verifies piece order, lengths and file digests **before** one commit publishes `generations/gen-N/{manifest.json,COMMITTED}` and `latest.json`. Only after checking the new pointer is the previous generation logically retired. This costs up to a full upload plus readback per checkpoint; do not assume deduplication of changed optimizer states. Logical deletion is not quota reclamation: history and abandoned staging may remain. No automatic history rewrite or super-squash is performed. Schedule any destructive maintenance separately, after stopping writers/readers and validating an independent backup.

The local tests use a fake Hub and real tiny CPU Qwen models. They do not measure Colab hardware, HF quota, Xet speed, or production cross-account network reliability.
