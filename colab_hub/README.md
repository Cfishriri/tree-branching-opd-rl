# Colab Hub

Python 3.11+ multi-account control plane for operator-connected Colab sessions. The core has no training-framework dependency. The optional Stage 1a adapter lives in `adapters/w2s_latent_opd.py`; its training implementation remains in the host repository. To export, copy this directory (including `pyproject.toml`) and run `python -m pip install ".[hf]"` inside it. The installed command is `colab-hub`. Local-only ledger, API and dashboard also work without the HF extra.

## Start here

1. Create a **private model repository** with an initialized `main` branch. In the control terminal set `HF_REPO_ID` to `namespace/name`. Inject a fine-grained write credential scoped to this repo as the runtime environment variable `HF_TOKEN` using your secret manager. Never enter its value in commands, task specs, notebook cells or source. Each worker needs the same repo ID and a runtime credential. Use only workers and operator identities you trust with repo write access: CAS handles cooperating clients, not malicious writers.
2. Start the dashboard from the host repository: `python scripts/colab_hub.py server start`. Open `http://127.0.0.1:8765`. There is no tunnel or frontend build. The read-only API exposes `/api/v1/status`, `/accounts`, `/tasks`, `/leases`, `/workers`, `/progress`, `/events` (all under `/api/v1`), and `/api/v1/bootstrap/<task-id>?account=<alias>`. Refresh interval: 30 seconds; times shown in Beijing time.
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

- Manually connect a Colab runtime. In the provided notebook set `MODE = 'A'`, `ACCOUNT_ALIAS`, `ACCOUNT_TYPE`, `HF_REPO_ID` and authorize the Colab Secret `HF_TOKEN`. Run cells 1–3. One invocation claims at most one task. The copy button generates code for the prepared notebook after cells 1–2. A prepared runtime may instead set `COLAB_ACCOUNT_ALIAS` and invoke `python scripts/w2s_colab_bootstrap.py`; `--dry-run` previews without claiming. `NO_MATCH_RELEASE` means release the runtime manually. No browser actions, keep-alive tricks, platform internals or remote GPU services are involved.
- Mode B retains manual Drive publication by default. The opt-in `hf-mirror` mirrors a trusted Drive tree; `hf-nvme` requires `/content` outside Drive, and black accounts in auto mode always use it. A manually run HF job must use a separate, unmanaged run ID and one operator-controlled writer; it cannot bypass an existing managed run. Do not mix different source revisions in one run. A failed mirror does not invalidate local Drive data or authorize a false handoff.
- `status`, `accounts list|retire`, `queue list|pause|cancel|requeue`, `leases list|inspect|reclaim`, `heartbeat inspect --worker-id <id>`, `claim preview|cas --account-alias <alias> --worker-id <id>`, `command bootstrap --account-alias <alias> --task-id <id>`, `checkpoint verify --run-id <run> --arm D0` (or `--path <local-checkpoint-directory>`) and `hf sync-pull` all support `--json`. Errors use nonzero exit and `error_code`. `claim cas` takes a real lease but does not launch a runner. `queue requeue --task-id <id> --priority N` changes priority or resumes authorized paused/failed work once the previous lease is clear. `accounts retire --alias <alias>` requests handoff; pausing or cancelling a running task also drains it at a safe boundary.
- A background heartbeat renews every 90 seconds through loading and checkpoint transfer. A missing heartbeat becomes stale at 270 seconds; writes are fenced at the 600-second lease expiry. Explicit reclaim requires expiry. Automatic takeover allows a further 120 seconds of clock skew. Failed execution keeps the fence, marks the task failed when reachable, and requires operator inspection/requeue. Training and evaluation stop at safe boundaries ahead of the session or warranty deadline; nominal session budget is 22.5 hours, with at least a 30-minute transfer allowance for black accounts. Actual runtime can end earlier. Local progress beyond the last verified HF checkpoint may be lost.

## Durability and concurrency

All writers use the same private branch head so `control/state.json`, worker fences, and final pointers share **one CAS boundary**. Every mutation reads a pinned revision, checks authority, rebuilds operations and commits with `parent_commit`; contention, 429 and server/network failures receive bounded full-jitter retries. Workers have individual `workers/<id>/heartbeat.json` records. Small artifacts live under `runs/<run>/files/` with SHA sidecars. Restore is pinned; evaluation reconstructs marks from verified blocks, not from a counter.

Training saves locally every 10 steps or 90 minutes. HF publication is independent: every 50 steps, at 100/160/200/300, at handoff and completion. One checkpoint file is streamed via 8 MiB buffers and 512 MiB temporary pieces into `runs/<run>/arms/<arm>/staging/gen-N/`. Content-derived names permit resume. A full remote SHA256 readback verifies piece order, lengths and file digests **before** one commit publishes `generations/gen-N/{manifest.json,COMMITTED}` and `latest.json`. Only after checking the new pointer is the previous generation logically retired. This costs up to a full upload plus readback per checkpoint; do not assume deduplication of changed optimizer states. Logical deletion is not quota reclamation: history and abandoned staging may remain. No automatic history rewrite or super-squash is performed. Schedule any destructive maintenance separately, after stopping writers/readers and validating an independent backup.

The local tests use a fake Hub and real tiny CPU Qwen models. They do not measure Colab hardware, HF quota, Xet speed, or production cross-account network reliability.
