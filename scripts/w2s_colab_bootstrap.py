"""Run once after the operator connects a Colab runtime. No browser or platform automation."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colab_hub.adapters.w2s_latent_opd import runner_args, supported
from colab_hub.bootstrap import NO_MATCH_RELEASE, WorkerSession, claim_task, detect_hardware
from colab_hub.hf_store import HFStore
from colab_hub.ledger import Ledger
from colab_hub.models import redact


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker-id", default="colab-"+uuid4().hex[:12])
    p.add_argument("--account-alias", default=os.environ.get("COLAB_ACCOUNT_ALIAS"))
    p.add_argument("--task-id", default=os.environ.get("COLAB_TASK_ID"))
    p.add_argument("--hf-repo-id", default=os.getenv("HF_REPO_ID"))
    p.add_argument("--hf-repo-type", choices=("model", "dataset"), default=os.getenv("HF_REPO_TYPE"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    start = float(os.environ.get("COLAB_SESSION_START", time.time()))
    if not args.account_alias or not args.hf_repo_id:
        raise ValueError("set HF_REPO_ID and COLAB_ACCOUNT_ALIAS first")
    os.environ.update(HF_HOME="/content/hf_cache", HF_XET_CACHE="/content/hf_cache/xet", TMPDIR="/content")
    store = HFStore(args.hf_repo_id, repo_type=args.hf_repo_type, scratch="/content")
    ledger = Ledger("/content/colab_hub_state", store)
    account = ledger.get_account(args.account_alias)
    if os.environ.get("COLAB_ACCOUNT_TYPE", account.type) != account.type:
        raise ValueError("account type differs from ledger")
    hw = detect_hardware()
    print(f"{hw.gpu_name}: VRAM {hw.vram_bytes/2**30:.1f}, RAM {hw.ram_bytes/2**30:.1f}, NVMe {hw.local_free_bytes/2**30:.1f} GiB")
    if os.getenv("COLAB_NO_DRIVE") == "1" or not Path("/content/drive/MyDrive").is_dir():
        account = replace(account, drive_trusted=False)
    if (time.time()-start) >= 22*3600:
        print(NO_MATCH_RELEASE, "Session safety window reached. Release the runtime.")
        return 3
    lease = claim_task(ledger, worker_id=args.worker_id, account_alias=args.account_alias, hardware=hw,
                       task_id=args.task_id, preview=args.dry_run, accepts=lambda t: supported(t, hw, account))
    if not lease or lease == NO_MATCH_RELEASE:
        print(NO_MATCH_RELEASE, "No matching authorized task. Release this runtime and choose another GPU.")
        return 3
    if args.dry_run:
        print("Matching tasks:", [t.task_id for t in lease])
        return 0
    task = ledger.get_task(lease.task_id)
    store.lease = lease
    worker = WorkerSession(ledger, lease, hw, task, session_start=datetime.fromtimestamp(start, timezone.utc).isoformat())
    def execute():
        from scripts import w2s_latent_opd_colab as runner
        hours = 22.5 - max(0, time.time()-start)/3600
        return runner.main(runner_args(task, account, lease, store.repo_id, repo_type=store.repo_type, hours=hours), worker=worker, store=store)
    print(f"Claimed {task.task_id}, fence {lease.fencing_token}", flush=True)
    worker.run(execute)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        raise SystemExit(redact(f"{type(exc).__name__}: {exc}")) from None
