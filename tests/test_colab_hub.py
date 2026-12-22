from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
import time

import pytest

from colab_hub.bootstrap import NO_MATCH_RELEASE, claim_task, match_tasks
from colab_hub.eta import eval_eta, session_countdown, train_eta, warranty_countdown
from colab_hub.hf_store import HFStore
from colab_hub.ledger import AuthorizationError, Ledger, LeaseConflict
from colab_hub.models import Account, HardwareInfo, Heartbeat, TaskSpec
from colab_hub.server import make_handler
from colab_hub.storage import DriveBackend, durable_due


class HubError(RuntimeError):
    def __init__(self, status_code: int, message: str = "failure"):
        super().__init__(message)
        self.status_code = status_code


class FakeHub:
    def __init__(self):
        self.requests = []
        self.files: dict[str, bytes] = {}
        self.commits: list[dict] = []
        self.failures: list[int] = []
        self.head = "root"
        self.staging_seen = []
        self.lock = threading.Lock()
        self.history = {"root": {}}
        self.before_commit = None

    def repo_info(self, repo_id, revision=None, repo_type=None):
        self.requests.append((repo_id, repo_type))
        return {"sha": self.head, "private": True}

    def download_file(self, repo_id, path, revision=None, repo_type=None):
        self.requests.append((repo_id, repo_type))
        files = self.files if revision == self.head else self.history[revision]
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    def list_files(self, repo_id, prefix=None, revision=None, repo_type=None):
        self.requests.append((repo_id, repo_type))
        return [path for path in sorted(self.files) if not prefix or path.startswith(prefix)]

    def create_commit(self, repo_id, operations, commit_message, repo_type="model", revision="control", parent_commit=None):
        self.requests.append((repo_id, repo_type))
        if self.before_commit:
            self.before_commit(commit_message)
        with self.lock:
            return self._commit(operations, commit_message, parent_commit)

    def _commit(self, operations, commit_message, parent_commit):
        if self.failures:
            raise HubError(self.failures.pop(0))
        if parent_commit != self.head:
            raise HubError(409, "parent conflict")
        for op in operations:
            path = getattr(op, "path_in_repo", None) or op.path_in_repo
            if type(op).__name__ == "CommitOperationDelete":
                self.files.pop(path, None)
                continue
            source = getattr(op, "path_or_fileobj", None)
            if source is not None:
                if isinstance(source, str):
                    data = Path(source).read_bytes()
                else:
                    source.seek(0)
                    data = source.read()
            else:
                data = op.data
            self.files[path] = bytes(data)
        self.head = f"commit-{len(self.commits)+1}"
        self.history[self.head] = dict(self.files)
        result = {"oid": self.head}
        self.commits.append({"operations": operations, "message": commit_message, "parent": parent_commit})
        return result


def test_package_models_and_ledger_authorization_and_fence(tmp_path):
    ledger = Ledger(tmp_path)
    account = ledger.add_account(Account("black-1", "black", warranty_end_at="2099-01-01T00:00:00Z"))
    task = ledger.add_task(TaskSpec("task-1", "train", "run-1", requires_gpu_classes=("H100_80G",), min_vram_gib=1))
    hardware = HardwareInfo(gpu_class="H100_80G", vram_bytes=2**30, ram_bytes=200 * 2**30, local_free_bytes=100 * 2**30)
    assert claim_task(ledger, worker_id="worker-1", account_alias=account.alias, hardware=hardware) == NO_MATCH_RELEASE
    ledger.activate_task(task.task_id)
    lease = claim_task(ledger, worker_id="worker-1", account_alias=account.alias, hardware=hardware)
    assert lease.task_id == task.task_id
    with pytest.raises(LeaseConflict):
        ledger.claim_task(task.task_id, "worker-2", account.alias)
    with pytest.raises(LeaseConflict):
        ledger.renew_lease(task.task_id, lease.lease_id, lease.fencing_token + 1)


def test_ledger_expired_reclaim_increments_fence(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.add_account(Account("black-1", "black", warranty_end_at="2099-01-01T00:00:00Z"))
    ledger.add_task(TaskSpec("task-1", "eval", "run-1"))
    ledger.activate_task("task-1")
    first = ledger.claim_task("task-1", "w1", "black-1", ttl_seconds=1, now="2020-01-01T00:00:00Z")
    ledger.reclaim_lease("task-1", now="2020-01-01T00:02:00Z")
    second = ledger.claim_task("task-1", "w2", "black-1", ttl_seconds=600, now="2020-01-01T00:02:01Z")
    assert second.fencing_token == first.fencing_token + 1


def test_eta_countdowns_and_stale():
    now = "2026-12-22T00:00:00Z"
    result = train_eta(50, 100, step_seconds=2, sync_seconds=1, now=now)
    assert result["remaining"] == 50 and not result["stale"]
    assert eval_eta(2, 4, block_seconds=3, now=now)["seconds"] == 6
    assert session_countdown(now, now=now)["seconds"] == 22.5 * 3600
    assert warranty_countdown("2026-12-23T00:00:00Z", now=now)["seconds"] == 24 * 3600


def test_durable_schedule():
    assert durable_due(10, last_durable_step=0, durable_every=50) is False
    assert durable_due(50, last_durable_step=0, durable_every=50) is True
    assert durable_due(100, last_durable_step=50, durable_every=50) is True
    assert durable_due(7, last_durable_step=1, durable_every=50, force=True) is True


def test_hf_store_chunk_resume_cas_and_restore(tmp_path):
    api = FakeHub()
    store = HFStore("org/private", api=api, chunk_bytes=64 * 1024, sleep=lambda _: None)
    source = tmp_path / "payload.bin"
    source.write_bytes(bytes(range(256)) * 1024)
    receipt = store.publish_file(source, "worker/w1/payload.bin")
    assert receipt.bytes_total == source.stat().st_size
    assert any(path == "worker/w1/payload.bin" for path in api.files)
    api.failures = [409, 429]
    assert store.publish_file(source, "worker/w1/payload.bin").verified

    generation = tmp_path / "gen-50"
    (generation / "rank-0").mkdir(parents=True)
    (generation / "rank-0" / "shard.pt").write_bytes(bytes(range(128)) * 2048)
    committed = store.publish_checkpoint(generation, run_id="run-1", arm="D0", step=50)
    assert committed.verified
    assert "runs/run-1/arms/D0/latest.json" in api.files
    assert not any("latest.json" in p and "/staging/" in p for p in api.files)
    restored = tmp_path / "restored"
    manifest = store.restore_latest(run_id="run-1", arm="D0", target=restored)
    assert manifest["step"] == 50
    assert (restored / "rank-0" / "shard.pt").read_bytes() == (generation / "rank-0" / "shard.pt").read_bytes()


def test_hf_store_rejects_tampered_chunk(tmp_path):
    api = FakeHub()
    store = HFStore("org/private", api=api, chunk_bytes=16, sleep=lambda _: None)
    generation = tmp_path / "gen-1"
    generation.mkdir()
    (generation / "state.bin").write_bytes(b"checkpoint")
    store.publish_checkpoint(generation, run_id="run-1", arm="L0", step=1)
    chunk = next(path for path in api.files if "/staging/" in path)
    api.files[chunk] = b"tampered"
    with pytest.raises(ValueError, match="checksum"):
        store.restore_latest(run_id="run-1", arm="L0", target=tmp_path / "bad")


def test_drive_backend_atomic(tmp_path):
    source = tmp_path / "source"; source.write_bytes(b"ok")
    backend = DriveBackend(tmp_path / "drive")
    receipt = backend.publish_file(source, "a/b.txt")
    assert receipt.verified and (tmp_path / "drive" / "a/b.txt").read_bytes() == b"ok"


def test_bootstrap_hardware_no_match():
    task = TaskSpec("t", "train", "r", authorized=True, status="active", requires_gpu_classes=("H100_80G",), min_vram_gib=80)
    assert match_tasks([task], HardwareInfo(gpu_class="L4_24G", vram_bytes=24 * 2**30), "white") == []


def test_sync_git_patterns_include_hf_token_and_colab_hub():
    text = Path("scripts/sync_git.py").read_text(encoding="utf8")
    assert '"colab_hub"' in text
    assert "hf_[A-Za-z0-9]{20,}" in text


def test_notebook_is_valid_and_secret_free():
    path = Path("colab/W2S_Latent_OPD_Colab_Ultra_H100.ipynb")
    doc = json.loads(path.read_text(encoding="utf8"))
    assert doc["cells"]
    source = "\n".join("".join(cell.get("source", [])) for cell in doc["cells"])
    assert "HF_TOKEN" not in source or "os.environ" in source
    assert "HF_REPO_TYPE = 'dataset'" in source and "--hf-repo-type" in source
    assert not any(part.startswith("hf_") and len(part) >= 20 for part in source.split())


def test_server_status_tasks_bootstrap_and_dashboard(tmp_path):
    import urllib.request
    from http.server import ThreadingHTTPServer
    from threading import Thread
    ledger = Ledger(tmp_path)
    ledger.add_account(Account("white-1", "white"))
    ledger.add_task(TaskSpec("task-1", "train", "run-1"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ledger))
    thread = Thread(target=server.serve_forever, daemon=True); thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        status = json.loads(urllib.request.urlopen(base + "/api/v1/status").read())
        assert len(status["tasks"]) == 1
        tasks = json.loads(urllib.request.urlopen(base + "/api/v1/tasks").read())
        assert tasks["tasks"] == status["tasks"]
        html = urllib.request.urlopen(base + "/").read().decode("utf8")
        assert "Colab Hub 多号多卡控制面" in html and "账号台账" in html
        bootstrap = json.loads(urllib.request.urlopen(base + "/api/v1/bootstrap/task-1").read())
        assert bootstrap["args"]["hf_repo_id"] == "${HF_REPO_ID}"
    finally:
        server.shutdown(); thread.join(timeout=2); server.server_close()


def test_streamed_interruption_retry_atomic_publish_and_retire(tmp_path):
    api, sleeps = FakeHub(), []
    store = HFStore("org/private", api=api, chunk_bytes=64*1024, sleep=sleeps.append)
    gen = tmp_path/"gen"
    gen.mkdir()
    payload = gen/"rank-0.pt"
    payload.write_bytes(bytes(range(256))*800)
    def fail_second(message):
        if message == "stage checkpoint chunk" and len(api.files) == 1:
            raise InterruptedError("interrupted")
    api.before_commit = fail_second
    opts = dict(run_id="r", arm="L0")
    with pytest.raises(InterruptedError):
        store.publish_checkpoint(gen, step=1, **opts)
    assert store.latest(**opts) is None and len(api.files) == 1
    api.before_commit = None
    api.failures = [409, 429, 503]
    result = store.publish_checkpoint(gen, step=1, **opts)
    assert len(sleeps) == 3 and result.bytes_uploaded == payload.stat().st_size-64*1024
    final = api.commits[-1]["operations"]
    assert {op.path_in_repo.split("/")[-1] for op in final} == {"manifest.json", "COMMITTED", "latest.json"}
    payload.write_bytes(b"new-state")
    store.publish_checkpoint(gen, step=2, **opts)
    assert store.verify_checkpoint(**opts)["step"] == 2
    assert not any("/gen-1/" in p for p in api.files)
    with pytest.raises(ValueError, match="current"):
        store.retire(generation="gen-2", **opts)
    assert all(c["parent"] for c in api.commits)


def test_bad_readback_cannot_publish_new_pointer(tmp_path):
    api = FakeHub()
    store = HFStore("org/private", api=api, chunk_bytes=8)
    root = tmp_path/"g"
    root.mkdir()
    (root/"state").write_bytes(b"old")
    store.publish_checkpoint(root, run_id="run", arm="D0", step=1)
    (root/"state").write_bytes(b"new")
    raw = api.download_file
    def corrupt(repo_id, path, revision, repo_type=None):
        return b"bad" if "/staging/gen-2/" in path else raw(repo_id, path, revision)
    api.download_file = corrupt
    with pytest.raises(ValueError, match="checksum"):
        store.publish_checkpoint(root, run_id="run", arm="D0", step=2)
    assert store.verify_checkpoint(run_id="run", arm="D0")["step"] == 1


def test_concurrent_hf_workers_recompute_cas_and_fence(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from colab_hub.models import utc_now
    api = FakeHub()
    clients = [Ledger(tmp_path/str(i), HFStore("org/private", api=api, sleep=lambda _: None)) for i in range(2)]
    primary = clients[0]
    for i in range(2):
        primary.add_account(Account(f"a{i}", "white"))
    primary.add_task(TaskSpec("t", "train", "r", arm="D0", target_steps=100))
    with pytest.raises(AuthorizationError):
        primary.requeue_task("t")
    primary.activate_task("t")
    barrier = threading.Barrier(2)
    def rendezvous(message):
        if message == "lease.claim":
            barrier.wait(timeout=5)
    api.before_commit = rendezvous
    def attempt(i):
        try:
            return clients[i].claim_task("t", f"w{i}", f"a{i}")
        except LeaseConflict:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, range(2)))
    api.before_commit = None
    winner, = [r for r in results if r]
    primary.reclaim_lease("t", now=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())
    new = primary.claim_task("t", "next", "a0")
    assert new.fencing_token == winner.fencing_token + 1
    with pytest.raises(LeaseConflict):
        clients[1].store.publish_metadata("runs/r/files/D0/progress.json", {"step": 1}, lease=winner)
    with pytest.raises(LeaseConflict):
        clients[1].mark_failed(winner)
    assert primary.get_task("t").status == "running"
    assert primary.store.publish_metadata("runs/r/files/D0/progress.json", {"step": 1}, lease=new).verified
    hb = Heartbeat("next", "a0", "t", new.lease_id, new.fencing_token, HardwareInfo(), local_step=1,
                   target_steps=100, step_seconds=2, updated_at=utc_now())
    primary.write_heartbeat(hb)
    status = clients[1].read_status()
    assert status["progress"]["t"]["eta"]["at"].endswith("+08:00")
    assert status["progress"]["t"]["session"]["seconds"] > 0
    assert "workers/next/heartbeat.json" in api.files
    primary.retire_account("a0")
    assert clients[1].get_lease("t").state == "handoff"


def test_lease_change_during_final_commit_is_rechecked(tmp_path):
    api = FakeHub()
    store = HFStore("org/private", api=api, sleep=lambda _: None)
    admin = Ledger(tmp_path/"admin", HFStore("org/private", api=api))
    admin.add_account(Account("white", "white"))
    admin.add_task(TaskSpec("t", "train", "run", arm="L0"))
    admin.activate_task("t")
    old = admin.claim_task("t", "old", "white")
    store.lease = old
    gen = tmp_path/"gen"
    gen.mkdir()
    (gen/"x").write_bytes(b"abc")
    def steal(message):
        if message == "commit verified checkpoint":
            api.before_commit = None
            admin.reclaim_lease("t", now="2099-01-01T00:00:00Z")
            admin.claim_task("t", "new", "white")
    api.before_commit = steal
    with pytest.raises(LeaseConflict):
        store.publish_checkpoint(gen, run_id="run", arm="L0", step=8)
    assert store.latest("run", "L0") is None


def test_cli_json_queue_commands_and_local_gate(tmp_path, capsys, monkeypatch):
    from colab_hub.cli import main
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    def cmd(*args, expected=0):
        assert main(["--root", str(tmp_path), *args, "--json"]) == expected
        return json.loads(capsys.readouterr().out)
    account = cmd("accounts", "add", "--type", "black", "--alias", "a")
    assert datetime.fromisoformat(account["warranty_end_at"]) - datetime.fromisoformat(account["warranty_start_at"]) == timedelta(days=3)
    spec = tmp_path/"task.json"
    spec.write_text(json.dumps({"task_id":"eval", "kind":"eval", "run_id":"run", "eval_task":"D0.early"}))
    assert not cmd("queue", "add", "--spec", str(spec))["authorized"]
    assert cmd("queue", "requeue", "--task-id", "eval", expected=2)["error_code"] == "not_authorized"
    shards = cmd("queue", "split-eval", "--task-id", "eval", "--count", "3")
    assert [s["shard"] for s in shards] == ["0/3", "1/3", "2/3"] and not any(s["authorized"] for s in shards)
    child = shards[1]["task_id"]
    assert cmd("queue", "activate", "--task-id", child, "--priority", "15")["priority"] == 15
    script = cmd("command", "bootstrap", "--task-id", child, "--account-alias", "a")["script"]
    compile(script, "bootstrap", "exec")
    assert child in script and "userdata.get" in script
    assert cmd("queue", "pause", "--task-id", child)["status"] == "paused"
    assert cmd("queue", "requeue", "--task-id", child)["status"] == "active"
    assert cmd("queue", "cancel", "--task-id", child)["status"] == "cancelled"
    assert cmd("hf", "sync-pull", expected=2)["error_code"] == "invalid_input"
    assert cmd("status")["accounts"][0]["warranty"]["seconds"] > 0
    assert cmd("accounts", "retire", "--alias", "a")["status"] == "retired"


def test_lease_failure_does_not_release_or_retry(tmp_path):
    from colab_hub.bootstrap import WorkerSession
    ledger = Ledger(tmp_path)
    ledger.add_account(Account("a", "white"))
    ledger.add_task(TaskSpec("t", "train", "r", arm="L0", target_steps=100))
    task = ledger.activate_task("t")
    lease = ledger.claim_task("t", "w", "a")
    worker = WorkerSession(ledger, lease, HardwareInfo(), task)
    def execute():
        raise ValueError("bad checksum")
    with pytest.raises(ValueError, match="checksum"):
        worker.run(execute)
    assert ledger.get_lease("t").state == "running"
    ledger.reclaim_lease("t", now="2099-01-01T00:00:00Z")
    assert ledger.get_task("t").status == "failed" and not ledger.candidates("a")


def test_local_lock_and_schema_secret_safety(tmp_path, monkeypatch):
    from colab_hub.models import from_jsonable, redact
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: Ledger(tmp_path).add_account(Account(f"a{i}", "white")), range(12)))
    assert len(Ledger(tmp_path).list_accounts()) == 12
    with pytest.raises(ValueError):
        from_jsonable(TaskSpec, dict(task_id="x", kind="train", run_id="r", authorized="false"))
    with pytest.raises(ValueError):
        from_jsonable(TaskSpec, dict(task_id="x", kind="train", run_id="r", unknown=True))
    with pytest.raises(ValueError):
        Account("../escape", "white")
    token = "hf_"+"Z"*25
    monkeypatch.setenv("HF_TOKEN", token)
    assert token not in redact(f"permission denied {token}")
    with pytest.raises(ValueError, match="secret"):
        Ledger(tmp_path).update_account("a0", balance_note=token)
    assert token not in next(tmp_path.glob("ledger-*.json")).read_text()


def test_adapter_hardware_and_explicit_args():
    from colab_hub.adapters.w2s_latent_opd import supported, runner_args
    from scripts.w2s_latent_opd_colab import parser
    from types import SimpleNamespace
    account = Account("a", "black", warranty_end_at="2099-01-01T00:00:00Z")
    t = TaskSpec("eval", "eval", "run", eval_task="L0.early", shard="1/3")
    hw = HardwareInfo("L4", "L4_24G", 22*2**30, 48*2**30, 80*2**30, 1)
    assert supported(t, hw, account)
    assert not supported(TaskSpec("t", "train", "r", arm="D0", target_steps=100), hw, account)
    args = parser().parse_args(runner_args(t, account, SimpleNamespace(worker_id="w"), "org/private"))
    assert (args.task, args.shard, args.storage_backend) == ("L0.early", "1/3", "hf-nvme")
    assert "drive" not in str(args.drive_dir) and args.hf_repo_id == "org/private"

@pytest.fixture
def cpu_qwen(tmp_path, monkeypatch):
    import torch
    from transformers import Qwen3ForCausalLM
    from test_latent_opd_colab import _bundle, inputs, P, fake_answer
    from w2s.latent_opd import workers, runtime_data as rd
    from w2s.latent_opd.eval_runner import publish_file, read_json
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root, _ = inputs(tmp_path)
        from w2s.latent_opd import student
        tiny = student.tiny_qwen
        objects = []
        def checked(*args, **kwargs):
            model = tiny(*args, **kwargs)
            if isinstance(model, Qwen3ForCausalLM):
                objects.append(model)
            return model
        monkeypatch.setattr(student, "tiny_qwen", checked)
        models = _bundle()
        assert models.actor.model is objects[0].model
        fixed = fake_answer(workers.requests(read_json(root/'inputs/calibration.json'), 0, P, calibration=True))
        publish_file(root/'cal4.json', fixed)
        rd.receipt(root, 'cal4', [root/'cal4.json'])
        plan = workers.wave_plan(root, models, fixed, P)
        workers.calibrate(root, models, fixed, plan, P)
        yield root, models, dict(steps=2, protocol=P, model_id={'qwen4': 'mock'}, code_sha='cpu')
    finally:
        torch.set_num_threads(old)


@pytest.mark.parametrize('reason', ['wall_budget', 'warranty_budget'])
def test_qwen_handoff_and_black_diskless_resume(tmp_path, cpu_qwen, reason, monkeypatch):
    from types import SimpleNamespace
    from test_latent_opd_colab import _bundle, fake_answer
    from w2s.latent_opd import colab_train as ct, runtime_data as rd
    from w2s.latent_opd.eval_runner import read_json
    from colab_hub.adapters.w2s_latent_opd import hydrate
    from colab_hub.bootstrap import WorkerSession
    from colab_hub.storage import NvmeHfBackend
    from colab_hub.cli import _verify_local
    root, models, opts = cpu_qwen
    api = FakeHub()
    store = HFStore('org/private', api=api, chunk_bytes=64*1024)
    # The first window prepared the shared inputs before the operator queued this arm.
    backend = NvmeHfBackend(root, store)
    for name in ('run.json', 'inputs', 'receipts', 'cal4.json', 'plan4.json', 'scale4.json'):
        backend.publish(root/name)
    ledger = Ledger(tmp_path/'ledger', store)
    ledger.add_account(Account('a', 'black', warranty_end_at='2099-01-01T00:00:00Z'))
    ledger.add_task(TaskSpec('arm', 'train', root.name, arm='L0', target_steps=2))
    task = ledger.activate_task('arm')
    lease = store.lease = ledger.claim_task('arm', 'w', 'a')
    worker = backend.worker = WorkerSession(ledger, lease, HardwareInfo(), task)
    tick = [0.]
    session = ct.Session(clock=lambda:tick[0], argv=['python','test'])
    seen = []
    def rollout(snapshot, version, wanted):
        seen.append(version.step)
        if reason == 'wall_budget':
            tick[0] += 22.5*3600
        else:
            session.warranty_end = time.time()+30
        return fake_answer(wanted), 1
    def run():
        return ct.train(root, tmp_path/'nvme', 'L0', models, rollout, session, resume=False, **opts,
                        save_every=1, storage_backend=backend, durable_every=50)
    assert worker.run(run) is False
    assert ledger.get_lease('arm').state == 'released'
    assert store.verify_checkpoint(run_id=root.name, arm='L0')['step'] == 1
    hand = store.read_json(f'runs/{root.name}/files/L0/session_handoff.json')
    assert hand['reason'] == reason and hand['resume_required']
    messages = [c['message'] for c in api.commits]
    assert messages.index('commit verified checkpoint') < messages.index('publish handoff') < messages.index('lease.active')
    assert store.read_json(f'runs/{root.name}/files/L0/progress.json')['step'] == 1
    assert _verify_local(root/'L0/checkpoints')['step'] == 1
    # A new empty disk, with no Drive, no local inputs and no local checkpoint.
    new = tmp_path/'other-window'/root.name
    new_lease = store.lease = ledger.claim_task('arm', 'w2', 'a')
    new_worker = WorkerSession(ledger, new_lease, HardwareInfo(), task)
    remote = NvmeHfBackend(new, store, worker=new_worker)
    args = SimpleNamespace(command='train', arm='L0', resume=False)
    hydrate(remote, args)
    assert args.resume and rd.verified(new, 'data') and rd.verified(new, 'scale4')
    assert read_json(new/'L0/checkpoints/latest.json')['generation'] == 1
    monkeypatch.setattr(rd, 'EXPORTS', (2,))
    assert new_worker.run(lambda: ct.train(new, tmp_path/'work2', 'L0', _bundle(), rollout, ct.Session(),
        resume=True, **opts, save_every=10, durable_every=50, storage_backend=remote))
    assert seen == [0,1] and ledger.get_task('arm').status == 'complete'
    assert store.latest(root.name, 'L0')['step'] == 2
    assert any('/exports/L0@2/' in path and path.endswith('COMMITTED') for path in api.files)
    assert len([p for p in api.files if '/audit/' in p and not p.endswith('.sha256.json')]) == 4
    assert not any('/gen-1/' in p for p in api.files)


@pytest.mark.parametrize('backend_name', ['drive','hf-nvme','hf-mirror'])
def test_qwen_local_save_vs_durable_and_terminal(tmp_path, cpu_qwen, backend_name):
    from test_latent_opd_colab import fake_answer
    from w2s.latent_opd import colab_train as ct
    from colab_hub.adapters.w2s_latent_opd import build_backend
    root, models, opts = cpu_qwen
    api = FakeHub()
    store = HFStore('org/private', api=api, chunk_bytes=64*1024)
    backend = build_backend(backend_name, root=root, store=store)
    def rollout(snapshot, version, wanted):
        if version.step == 1:
            assert (root/'D0/checkpoints/gen-1/COMMITTED').is_file()
            assert store.latest(root.name,'D0') is None
        return fake_answer(wanted), 1
    assert ct.train(root, tmp_path/'work', 'D0', models, rollout, ct.Session(), resume=False,
                    save_every=1, durable_every=50, storage_backend=backend, **opts)
    if backend_name == 'drive':
        assert not api.commits
    else:
        assert store.latest(root.name, 'D0')['step'] == 2
        assert sum(c['message']=='commit verified checkpoint' for c in api.commits) == 1


def test_eval_handoff_persists_marks(tmp_path, monkeypatch):
    from test_latent_opd_colab import inputs
    from scripts.w2s_latent_opd_colab import evaluate
    from w2s.latent_opd.colab_train import Session
    from colab_hub.storage import NvmeHfBackend
    root, _ = inputs(tmp_path)
    store = HFStore('org/private', api=FakeHub())
    backend = NvmeHfBackend(root, store)
    session = Session(start=0, clock=lambda: 22.5*3600, argv=['python', 'eval'])
    assert evaluate(root, 'S0.4.eval', '0/4', session, None, backend) is False
    prefix = f'runs/{root.name}/files/evaluation/S0.4.eval/shards/0-of-4'
    assert store.read_json(prefix+'/marks.json')['graded'] == []
    assert store.read_json(prefix+'/session_handoff.json')['resume_required']

def test_eval_one_block_and_cross_window_reconciliation(tmp_path):
    from test_latent_opd_colab import inputs
    from scripts.w2s_latent_opd_colab import evaluate
    from w2s.latent_opd.colab_train import Session
    from colab_hub.storage import NvmeHfBackend
    from colab_hub.adapters.w2s_latent_opd import hydrate
    from types import SimpleNamespace
    root, _ = inputs(tmp_path)
    api = FakeHub()
    store = HFStore('org/private', api=api)
    backend = NvmeHfBackend(root, store)
    for name in ('run.json','inputs','receipts'):
        backend.publish(root/name)
    def engine(manifest):
        def generate(rows):
            return [dict(panel=r['panel'], qid=r['qid'], rep=r['rep'], seed=r['seed'], token_ids=[42],
                         finish_reason='stop', seconds=.01) for r in rows]
        space = SimpleNamespace(text_positions=lambda ids:ids, model=SimpleNamespace(eos=99),
                                tokenizer=SimpleNamespace(decode=lambda *a, **k:r'</think>\boxed{42}'))
        return generate, space
    assert evaluate(root,'S0.4.eval','0/128',Session(),engine,backend)
    data = [p for p in api.files if not p.endswith('.sha256.json')]
    assert sum('/generated/' in p for p in data) == sum('/graded/' in p for p in data) == 1
    dest = tmp_path/'second'/root.name
    new = NvmeHfBackend(dest,store)
    hydrate(new, SimpleNamespace(command='eval',task='S0.4.eval',shard='0/128'))
    assert evaluate(dest,'S0.4.eval','0/128',Session(),lambda _:pytest.fail('must not resample'),new)


def test_dependencies_auto_reclaim_and_exclusive_arm(tmp_path):
    ledger = Ledger(tmp_path)
    for a in ('a', 'b'):
        ledger.add_account(Account(a,'white'))
    for spec in (TaskSpec('pr','prepare','r'),TaskSpec('a','train','r',depends_on=('pr',),arm='D0'),
                 TaskSpec('b','train','r',depends_on=('pr',),arm='D0')):
        ledger.add_task(spec)
        ledger.activate_task(spec.task_id)
    assert [t.task_id for t in ledger.candidates('a')] == ['pr']
    pr = ledger.claim_task('pr','w','a')
    ledger.release_lease('pr',pr.lease_id,pr.fencing_token,complete=True)
    a = ledger.claim_task('a','w','a',ttl_seconds=60,now='2020-01-01T00:00:00Z')
    with pytest.raises(LeaseConflict):
        ledger.claim_task('b','w2','b',now='2020-01-01T00:02:59Z')
    again = ledger.claim_task('a','w2','b',now='2020-01-01T00:03:00Z')
    assert again.fencing_token == a.fencing_token+1
    with pytest.raises(LeaseConflict):
        ledger.renew_lease('a',a.lease_id,a.fencing_token)


def test_private_only_and_fenced_arm_scope(tmp_path):
    api = FakeHub()
    store = HFStore('org/private',api=api)
    ledger = Ledger(tmp_path,store)
    ledger.add_account(Account('a','white'))
    ledger.add_task(TaskSpec('t','train','r',arm='L0'))
    ledger.activate_task('t')
    store.lease = ledger.claim_task('t','w','a')
    gen = tmp_path/'gen'
    gen.mkdir()
    (gen/'file').write_bytes(b'x')
    with pytest.raises(LeaseConflict):
        store.publish_checkpoint(gen,run_id='r',arm='D0',step=1)
    api.repo_info=lambda *a, **kw:dict(sha=api.head,private=False)
    with pytest.raises(ValueError,match='private'):
        ledger.list_tasks()

def test_local_cache_miss_is_not_an_empty_queue(tmp_path):
    from huggingface_hub.errors import LocalEntryNotFoundError
    api = FakeHub()
    ledger = Ledger(tmp_path, HFStore('org/private', api=api, max_retries=1, sleep=lambda _:None))
    def missing(*args, **kwargs):
        raise LocalEntryNotFoundError('offline')
    api.download_file = missing
    with pytest.raises(RuntimeError, match='network'):
        ledger.add_account(Account('a','white'))
    assert not api.commits


def test_dataset_routing_priority_privacy_and_cache(tmp_path, monkeypatch):
    from colab_hub.server import bootstrap_payload
    api = FakeHub()
    monkeypatch.delenv("HF_REPO_TYPE", raising=False)
    model = HFStore("ns/repo", api=api)
    assert model.repo_type == "model"
    monkeypatch.setenv("HF_REPO_TYPE", "dataset")
    assert HFStore("ns/repo", api=api).repo_type == "dataset"
    assert HFStore("ns/repo", repo_type="model", api=api).repo_type == "model"
    assert HFStore("models/ns/repo", api=api).repo_type == "model"
    store = HFStore("datasets/ns/repo", repo_type="model", api=api)
    assert (store.repo_type, store.repo_id) == ("dataset", "ns/repo")
    ledger = Ledger(tmp_path, store)
    assert ledger.path != Ledger(tmp_path, model).path
    ledger.add_task(TaskSpec("t", "prepare", "r"))
    payload = bootstrap_payload(ledger, "t")
    assert payload["args"]["hf_repo_type"] == "dataset" and "HF_REPO_TYPE" in payload["script"]
    assert store.list_files("control/", store.head())
    assert set(api.requests) == {("ns/repo", "dataset")}
    for private in (False, None, 1):
        api.repo_info = lambda *a, **kw: dict(sha="x", private=private)
        with pytest.raises(ValueError, match="private"):
            store.head()
    with pytest.raises(ValueError):
        HFStore("ns/repo", repo_type="space", api=api)


def test_cli_only_white_account_never_requires_drive(tmp_path, monkeypatch, capsys):
    from colab_hub.cli import main
    from colab_hub.adapters.w2s_latent_opd import supported, runner_args
    from scripts.w2s_latent_opd_colab import parser
    from types import SimpleNamespace
    from dataclasses import replace
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    for action, extra in [("add", ["--type", "white"]), ("update", [])]:
        assert main(["--root",str(tmp_path),"accounts",action,"--alias","a","--no-drive",*extra,"--json"]) == 0
        row = json.loads(capsys.readouterr().out)
        assert row["type"] == "white" and not row["drive_trusted"] and row["warranty_end_at"] is None
    ledger = Ledger(tmp_path)
    a = ledger.get_account("a")
    t = TaskSpec("t", "train", "r", arm="D0", target_steps=100)
    hw = HardwareInfo("H100", "H100_80G", 80*2**30, 160*2**30, 100*2**30, 1)
    assert not supported(t, hw, a) and supported(t, hw, replace(a, drive_trusted=True))
    assert supported(t, replace(hw, local_free_bytes=140*2**30), a)
    ledger.add_task(replace(t, storage_policy="drive_required"))
    ledger.activate_task("t")
    assert not ledger.candidates("a")
    args = parser().parse_args(runner_args(t, a, SimpleNamespace(worker_id="w"), "ns/repo", repo_type="dataset"))
    assert args.storage_backend == "hf-nvme" and args.hf_repo_type == "dataset"
    assert args.drive_dir.as_posix() == "/content/colab_hub_runs/r" and args.warranty_end is None


USAGE = "Current balance: 2465.00 compute units\nUsage rate: 10.50/hr\nActive assignments: 2\n"
SESSIONS = ("[train-1] endpoint-1 | Hardware: H100 | Shape: High RAM | Variant: GPU\n"
            "[?] endpoint-2 | Hardware: L4 | Shape: Standard | Variant: GPU\n")
EMPTY_SESSIONS = "[colab] No active sessions found on server."


def _result(stdout="", stderr="", rc=0):
    from types import SimpleNamespace
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=rc)


def test_bridge_parsing_and_explicit_session_commands(tmp_path):
    from colab_hub import colab_cli as cli
    import subprocess
    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        assert kwargs["stdin"] == subprocess.DEVNULL and not kwargs.get("shell")
        return _result({"usage": USAGE, "sessions": SESSIONS}.get(cmd[-1], "[colab] Session READY."))
    assert cli.usage(tmp_path/"sessions.json", runner=run) == dict(balance_cu=2465, rate_per_hour=10.5, active_assignments=2)
    assert calls[-1] == ["colab", "--config", str(tmp_path/"sessions.json"), "usage"]
    rows = cli.sessions(runner=run)
    assert rows[0] == dict(name="train-1", orphan=False, endpoint="endpoint-1", hardware="H100", shape="High RAM", variant="GPU")
    assert rows[1]["orphan"] and rows[1]["name"] == "?"
    assert cli.sessions(runner=lambda *a, **k: _result(EMPTY_SESSIONS)) == []
    with pytest.raises(cli.ColabError):
        cli.sessions(runner=lambda *a, **k: _result("unexpected format"))
    for gpu in cli.GPUS:
        assert cli.provision("test", gpu=gpu, high_mem=True, runner=run)["ok"]
        assert calls[-1][:6] == ["colab", "new", "-s", "test", "--gpu", gpu]
        assert ("--high-mem" in calls[-1]) == (gpu in ("A100", "T4"))
    assert cli.stop("test", runner=run)["ok"] and calls[-1] == ["colab", "stop", "-s", "test"]
    with pytest.raises(ValueError):
        cli.stop("--all", runner=run)


@pytest.mark.parametrize("message,status,code", [("Backend returned HTTP 503",503,"capacity_unavailable"),
    ("HTTP 412",412,"session_limit"), ("Allocation refused (precondition failed).",412,"session_limit")])
def test_provision_is_one_shot_and_classifies_limits(message, status, code, monkeypatch):
    from colab_hub import colab_cli as cli
    from unittest.mock import Mock
    secret = "hf_" + "x"*28
    monkeypatch.setenv("HF_TOKEN", secret)
    run = Mock(return_value=_result(stderr=message+" "+secret, rc=1))
    reply = cli.provision("test", runner=run)
    assert reply["error_code"] == code and reply["http_status"] == status and not reply["ok"]
    assert run.call_count == 1 and secret not in repr(reply) and secret not in repr(run.call_args)
    with pytest.raises(cli.ColabError) as caught:
        cli.usage(runner=Mock(side_effect=RuntimeError(secret)))
    assert secret not in str(caught.value)


def test_cli_profile_defaults_local_isolation_and_warnings(tmp_path, monkeypatch, capsys):
    from colab_hub.cli import main
    from colab_hub import colab_cli as cli
    from colab_hub.models import from_jsonable, redact
    from dataclasses import replace
    import os
    from unittest.mock import Mock
    old = from_jsonable(Account, {"alias":"old", "type":"white"})
    assert old.colab_auth_mode == "oauth2" and old.cli_active_sessions == () and old.cli_synced_at is None
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "parent-only")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8000")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:8000")
    args = ["--root",str(tmp_path),"accounts"]
    assert main([*args,"add","--alias","a","--type","white","--colab-auth","adc","--json"]) == 0
    default = json.loads(capsys.readouterr().out)
    assert Path(default["colab_config"]).name == "sessions.json" and Path(default["colab_adc_file"]).name == "adc_credentials.json"
    cred, config = str(tmp_path/"adc.json"), str(tmp_path/"sessions.json")
    route = "socks5h://127.0.0.1:30123"
    assert main([*args,"update","--alias","a","--colab-config",config,"--colab-adc-file",cred,"--proxy-url",route,"--json"]) == 0
    a = Account(**json.loads(capsys.readouterr().out))
    run = Mock(return_value=_result(USAGE))
    cli.usage(account=a, runner=run)
    cmd, opts = run.call_args.args[0], run.call_args.kwargs
    assert cmd == ["colab", "--auth=adc", "--config", config, "usage"]
    assert opts["env"]["GOOGLE_APPLICATION_CREDENTIALS"] == cred
    assert all(opts["env"][k] == route for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "https_proxy"))
    cli.usage(account=old, runner=run)
    assert run.call_args.args[0] == ["colab", "usage"] and "GOOGLE_APPLICATION_CREDENTIALS" not in run.call_args.kwargs["env"]
    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == "parent-only" and os.environ["HTTP_PROXY"].endswith(":8000")
    api = FakeHub()
    ledger = Ledger(tmp_path, HFStore("datasets/org/private", api=api))
    auth_proxy = "http://operator:" + "example-only" + "@127.0.0.1:30001"
    ledger.add_account(replace(a, proxy_url=auth_proxy))
    assert "<redacted>@" in ledger.get_account("a").proxy_url and "example-only" not in redact(auth_proxy)
    assert "example-only" not in ledger.path.read_text("utf8")
    assert all(x.encode() not in api.files["control/state.json"] for x in ("example-only", "adc.json", "sessions.json", "30001"))
    with pytest.raises(ValueError):
        cli.usage(account=ledger.get_account("a"), runner=run)
    monkeypatch.setenv("COLAB_HUB_PROXY_a", auth_proxy)
    cli.usage(account=ledger.get_account("a"), runner=run)
    assert run.call_args.kwargs["env"]["HTTPS_PROXY"] == auth_proxy
    for name in ("one", "two"):
        ledger.add_account(Account(name, "white", colab_config=str(tmp_path/(name+".json"))))
    warnings = " ".join(ledger.read_status()["warnings"])
    assert "Keyring" in warnings and "代理" in warnings
    ledger.retire_account("one")
    assert not ledger.read_status()["warnings"]
    with pytest.raises(ValueError):
        replace(a, colab_adc_file=str(Path.cwd()/"credentials.json"))
    with pytest.raises(ValueError):
        replace(a, colab_config="hf_"+"x"*30)


def test_manual_login_requires_tty_and_never_overwrites(tmp_path, monkeypatch):
    from colab_hub import profiles
    from types import SimpleNamespace
    path = tmp_path/"profile"/"adc.json"
    a = Account("a", "white", colab_auth_mode="adc", colab_adc_file=str(path), colab_config=str(path.with_name("s.json")))
    monkeypatch.setattr(profiles, "sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda:False), stderr=SimpleNamespace(isatty=lambda:True)))
    with pytest.raises(ValueError, match="human"):
        profiles.login(a)
    assert not path.exists()
    profiles.sys.stdin.isatty = lambda: True
    monkeypatch.setattr(profiles, "_authorize", lambda a: {"type":"test-only"})
    assert profiles.login(a)["ok"]
    assert json.loads(path.read_text()) == {"type":"test-only"}
    with pytest.raises(ValueError, match="exists"):
        profiles.login(a)


def test_launch_uses_sealed_secret_and_only_worker_inputs(monkeypatch, tmp_path):
    import io, re, sys, zipfile
    from types import SimpleNamespace
    from contextlib import redirect_stdout
    from nacl.public import PrivateKey, SealedBox
    from colab_hub import colab_cli as cli
    token = "hf_" + "private"*5
    monkeypatch.setenv("HF_TOKEN", token)
    calls, child = [], []
    key = PrivateKey.generate()
    def run(cmd, **options):
        calls.append((cmd,options))
        assert token not in repr((cmd, options))
        if "upload" in cmd:
            with zipfile.ZipFile(cmd[-2]) as z:
                assert "scripts/w2s_colab_bootstrap.py" in z.namelist() and not any(".git" in s for s in z.namelist())
                assert all(token.encode() not in z.read(s) for s in z.namelist())
            return _result()
        code = options["input"]
        compile(code, "remote", "exec")
        if "HUB_PUBLIC_KEY=" in code:
            return _result("HUB_PUBLIC_KEY=" + bytes(key.public_key).hex())
        assert "COLAB_NO_DRIVE=1" in cmd and "COLAB_TASK_ID=t" in cmd and "HF_REPO_TYPE=dataset" in cmd
        assert "HF_REPO_ID=ns/test" in cmd and "COLAB_ACCOUNT_TYPE=white" in cmd
        variable = re.search(r'globals\(\).pop\("(_hub_[a-f0-9]+)"\)',code)[1]
        def worker(*a, **kw):
            child.append(kw["env"]["HF_TOKEN"] == token)
            return _result()
        ns = {variable:(key,tmp_path/"scripts"/"w2s_colab_bootstrap.py",123), "os":SimpleNamespace(environ={}),
              "sys":sys, "subprocess":SimpleNamespace(run=worker, DEVNULL=-3), "SealedBox":SealedBox}
        with redirect_stdout(io.StringIO()) as capture:
            exec(code, ns)
        assert variable not in ns and token not in capture.getvalue()
        return _result(capture.getvalue())
    params = dict(repo_url_or_zip=None,account_alias="a",account_type="white",hf_repo_id="datasets/ns/test",task_id="t")
    result = cli.launch_bootstrap("test", **params, runner=run)
    assert len(calls) == 3 and result["ok"] and child == [True] and token not in repr(result)
    params["repo_url_or_zip"] = "https://example.org/source.zip"
    with pytest.raises(cli.ColabError, match="bootstrap_key_missing"):
        cli.launch_bootstrap("test", **params, runner=lambda *a,**kw: _result(token))
    params["repo_url_or_zip"] = "https://example.org/source.zip?token=forbidden"
    with pytest.raises(ValueError):
        cli.launch_bootstrap("test", **params, runner=run)
    assert len(calls)==3


def test_cli_launch_requires_authorized_exact_task(tmp_path, monkeypatch, capsys):
    from colab_hub import cli
    from unittest.mock import Mock
    store = HFStore("datasets/ns/repo", api=FakeHub())
    ledger = Ledger(tmp_path,store)
    ledger.add_account(Account("a","white",drive_trusted=True))
    for name in ("approved", "pending", "blocked", "drive"):
        ledger.add_task(TaskSpec(name,"prepare",name,depends_on=("approved",) if name=="blocked" else (),
                                 storage_policy="drive_required" if name=="drive" else "optional"))
        if name != "pending":
            ledger.activate_task(name)
    launch = Mock(return_value=dict(ok=True))
    monkeypatch.setattr(cli.colab_cli,"launch_bootstrap",launch)
    monkeypatch.setattr(cli,"HFStore",lambda repo_id,repo_type:store)
    args = ["--root",str(tmp_path),"--hf-repo-id","ns/repo","--hf-repo-type","dataset","cli","launch","--alias","a","--session","s","--json"]
    for name in ("pending", "missing", "blocked", "drive"):
        assert cli.main([*args,"--task-id",name]) == 2
        assert json.loads(capsys.readouterr().out)["error_code"] == "not_authorized"
    launch.assert_not_called()
    assert cli.main([*args,"--task-id","approved"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] and launch.call_args.kwargs["task_id"] == "approved"
    assert launch.call_args.kwargs["hf_repo_type"] == "dataset"
    ledger.pause_task("approved")
    assert cli.main(args) == 2 and launch.call_count == 1


def _wait_watch(manager, alias, status):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        row = manager.snapshot().get(alias, {})
        if row.get("status") == status:
            return row
        time.sleep(.01)
    pytest.fail(f"watcher did not reach {status}: {manager.snapshot()}")


def test_watcher_cadence_retries_quota_and_allocation(tmp_path, monkeypatch):
    from colab_hub import watcher
    ledger = Ledger(tmp_path)
    ledger.add_account(Account("a", "white"))
    calls, waits = [], []
    class FastEvent(threading.Event):
        def wait(self, seconds):
            waits.append(seconds)
            return self.is_set()
    monkeypatch.setattr(watcher, "Event", FastEvent)
    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[-1] == "sessions":
            return _result(SESSIONS.replace('train-1', 'hub_a') if len(calls) == 8 else EMPTY_SESSIONS)
        return {2:_result(stderr="HTTP 503",rc=1),4:_result(stderr="HTTP 412",rc=1),
                7:_result("[colab] Session READY.")}[len(calls)]
    manager = watcher.GPUWatcherManager(ledger, runner=run)
    for options in (dict(interval_minutes=2),dict(max_rounds=-1),dict(max_rounds=False),dict(gpus=["H100","H100"]),dict(gpus=["bad"])):
        with pytest.raises(ValueError):
            manager.start("a", **options)
    manager.start("a", gpus=["H100", "G4", "A100"], max_rounds=2000, interval_minutes=3)
    row = _wait_watch(manager,"a","allocated")
    assert row["round"] == 2 and row["session_name"] == "hub_a" and len(waits) == 1 and 180 <= waits[0] <= 480
    assert [cmd[-1] for cmd in calls] == ["sessions","H100","sessions","G4","sessions","sessions","H100","sessions"]
    assert not any("--high-mem" in cmd for cmd in calls)
    assert ledger.get_account("a").cli_active_sessions[0]["hardware"] == "H100"
    calls.clear()
    manager = watcher.GPUWatcherManager(ledger,runner=lambda cmd,**kw:calls.append(cmd) or _result(SESSIONS))
    manager.start("a")
    assert _wait_watch(manager,"a","allocated")["session_name"] == "train-1"
    assert len(calls) == 1 and calls[0][-1] == "sessions"


def test_watcher_stop_is_prompt_exclusive_and_unlimited(tmp_path):
    from colab_hub.watcher import GPUWatcherManager
    ledger = Ledger(tmp_path)
    ledger.add_account(Account("a","white"))
    def capacity(cmd, **kwargs):
        return _result(EMPTY_SESSIONS) if "sessions" in cmd else _result(stderr="HTTP 503",rc=1)
    manager = GPUWatcherManager(ledger, runner=capacity)
    manager.start("a", gpus=["L4"], max_rounds=0)
    row = _wait_watch(manager,"a","waiting")
    assert row["last_result"] == 503 and row["current_gpu"] == "L4"
    remaining = (datetime.fromisoformat(row["next_attempt_at"]) - datetime.now(timezone.utc)).total_seconds()
    assert row['max_rounds'] == 0 and 418 <= remaining <= 1020
    with pytest.raises(ValueError,match="already"):
        manager.start("a")
    manager.stop("a")
    assert _wait_watch(manager,"a","stopped")["next_attempt_at"] is None
    short = GPUWatcherManager(ledger, runner=capacity)
    short.start("a", max_rounds=1)
    assert _wait_watch(short,"a","exhausted")["round"] == 1
    unknown = GPUWatcherManager(ledger, runner=lambda *a,**kw:_result("unexpected response"))
    unknown.start("a")
    assert _wait_watch(unknown,"a","failed")["last_result"] == "invalid_sessions"


def test_cli_sync_and_watch_api_security_and_ui(tmp_path, monkeypatch, capsys):
    from colab_hub import cli
    from colab_hub.watcher import GPUWatcherManager
    from http.client import HTTPConnection
    from http.server import ThreadingHTTPServer
    from unittest.mock import patch
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    ledger = Ledger(tmp_path)
    ledger.add_account(Account("a","white",colab_config=str(tmp_path/"a.json")))
    ledger.add_account(Account("b","black",colab_config=str(tmp_path/"b.json"),warranty_end_at="2099-01-01T00:00:00Z"))
    ledger.add_account(Account("unconfigured","white"))
    ledger.add_account(Account("retired","white",status="retired",colab_config=str(tmp_path/"old.json")))
    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[-1] == "usage":
            return _result(USAGE)
        if cmd[-1] == "sessions":
            return _result(SESSIONS)
        raise AssertionError("must not provision when sessions already exist")
    with patch.object(cli.colab_cli.subprocess,"run",run):
        assert cli.main(["--root",str(tmp_path),"cli","sync","--json"]) == 0
        assert [x["alias"] for x in json.loads(capsys.readouterr().out)] == ["a","b"]
        assert len(calls) == 4
    a = ledger.get_account("a")
    assert a.cli_balance_cu == 2465 and a.cli_rate_per_hour == 10.5 and a.cli_synced_at
    assert len(a.cli_active_sessions) == 2 and "CU/h" in a.balance_note
    assert not ledger.get_account("unconfigured").cli_synced_at
    manager = GPUWatcherManager(ledger, runner=run)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ledger,manager))
    thread = threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    host = f"127.0.0.1:{server.server_port}"
    def request(path, data=None, expected=200, **headers):
        conn = HTTPConnection("127.0.0.1", server.server_port,timeout=5)
        try:
            conn.request("GET" if data is None else "POST", path, None if data is None else json.dumps(data),
                {"Content-Type":"application/json", "Origin":"http://"+host, "Sec-Fetch-Site":"same-origin", **headers})
            response = conn.getresponse()
            assert response.status == expected
            raw = response.read().decode()
            return raw if path == "/" else json.loads(raw)
        finally:
            conn.close()
    try:
        status = request("/api/v1/status")
        assert status["accounts"][0]["cli_balance_cu"] == 2465 and len(status["warnings"]) == 2
        html = request("/")
        assert 'id="roundLimit" type="number" min="0"' in html and '±5 分钟' in html
        assert all(x in html for x in ("等卡监控","开始蹲卡","停止蹲卡","刷新余额","CLI 余额","CU/h","在线会话","同步时间","503 分配服务暂不可用","412 分配条件受限","只试一轮","High-RAM"))
        base = "/api/v1/cli/"
        data = {"alias":"a"}
        for extra in ({"Host":"attacker.invalid"}, {"Origin":"https://attacker.invalid"}, {"Origin":"null"},
                      {"Host":"localhost:123@evil.invalid"}, {"Sec-Fetch-Site":"cross-site"}):
            request(base+"watch/start", data, 403, **extra)
        request(base+"watch/start",data,415,**{"Content-Type":"text/plain"})
        request(base+"watch/start",{**data,"interval_minutes":2},400)
        request(base+"watch/start",{**data,"task_id":"anything"},400)
        request(base+"launch",data,400)
        assert not manager.snapshot() and len(calls)==4
        assert request(base+"sync", data, Origin="http://"+host)["ok"]
        started = request(base+"watch/start", {**data,"max_rounds":0,"interval_minutes":17}, Origin="http://"+host)
        assert started["status"] == "starting" and started["max_rounds"] == 0 and started["interval_minutes"] == 17
        assert _wait_watch(manager,"a","allocated")["current_gpu"] == "H100"
        snapshot = request(base+"watch")
        assert snapshot["watchers"]["a"]["status"]=="allocated" and snapshot["warnings"]
        request(base+"watch/stop",data)
        for action in ("start","status","stop"):
            args = ["cli","watch",action,"--port",str(server.server_port),"--json"]
            if action != "status":
                args.extend(["--alias","b"])
            assert cli.main(args)==0
            assert json.loads(capsys.readouterr().out)
        assert not any("new" in cmd for cmd in calls)
    finally:
        manager.close();server.shutdown();thread.join(timeout=2);server.server_close()


def test_cli_zip_is_repacked_and_paths_checked(tmp_path):
    from colab_hub._launch import _bundle, ENTRY
    from zipfile import ZipFile
    before, after = tmp_path/"source.zip", tmp_path/"worker.zip"
    with ZipFile(before,"w") as archive:
        archive.writestr("revision/"+ENTRY,"print('stub')")
        archive.writestr("revision/.env","not worker input")
        archive.writestr("revision/profiles/adc.json","not worker input")
    _bundle(before,after)
    with ZipFile(after) as archive:
        assert archive.namelist() == [ENTRY]
    with ZipFile(before,"a") as archive:
        archive.writestr("revision/../bad.py","not worker input")
    with pytest.raises(ValueError):
        _bundle(before,after)


def test_worker_cli_flag_overrides_trusted_drive_and_filters_task(tmp_path, monkeypatch):
    from scripts import w2s_colab_bootstrap as entry
    from types import SimpleNamespace
    import os
    store = HFStore("datasets/ns/repo", api=FakeHub())
    ledger = Ledger(tmp_path, store)
    ledger.add_account(Account("trusted", "white", drive_trusted=True))
    ledger.add_task(TaskSpec("drive", "prepare", "root", storage_policy="drive_required"))
    ledger.activate_task("drive")
    monkeypatch.setattr(entry,"detect_hardware",lambda:HardwareInfo(ram_bytes=64*2**30,local_free_bytes=64*2**30))
    monkeypatch.setattr(entry,"Ledger",lambda *a:ledger)
    def mock_store(repo_id,repo_type,scratch):
        assert repo_id=="ns/repo" and repo_type=="dataset"
        return store
    monkeypatch.setattr(entry,"HFStore",mock_store)
    monkeypatch.setattr(entry,"Path",lambda p:SimpleNamespace(is_dir=lambda:True))
    env = dict(os.environ, COLAB_ACCOUNT_ALIAS="trusted",COLAB_ACCOUNT_TYPE="white",HF_REPO_ID="ns/repo",
               HF_REPO_TYPE="dataset",COLAB_TASK_ID="drive",COLAB_NO_DRIVE="1",COLAB_SESSION_START=str(time.time()))
    monkeypatch.setattr(entry,"os",SimpleNamespace(environ=env,getenv=env.get))
    assert entry.main(["--dry-run"]) == 3
    env["COLAB_NO_DRIVE"] = "0"
    assert entry.main(["--dry-run"]) == 0 and not ledger.list_leases()


def test_detect_additional_cli_gpu_names_offline(monkeypatch):
    from colab_hub.bootstrap import detect_hardware
    from types import SimpleNamespace
    import sys
    props = SimpleNamespace(name="NVIDIA RTX PRO 6000 Blackwell Server Edition",total_memory=90*2**30)
    cuda = SimpleNamespace(device_count=lambda:1,get_device_properties=lambda _:props)
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace(cuda=cuda))
    assert detect_hardware().gpu_class == "G4"
    props.name="Tesla T4"
    assert detect_hardware().gpu_class == "T4_16G"


def test_connection_config_keyring_precedence_and_root_isolation(tmp_path, monkeypatch, capsys):
    from colab_hub import cli, local_config
    import os
    from types import SimpleNamespace
    from unittest.mock import Mock
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    for name in ('HF_REPO_ID', 'HF_REPO_TYPE', 'HF_TOKEN', 'COLAB_HUB_ROOT'):
        monkeypatch.delenv(name, raising=False)
    ring = {}
    fake = SimpleNamespace(get_password=lambda service, key: ring.get((service, key)),
                           set_password=lambda service, key, value: ring.update({(service,key): value}))
    monkeypatch.setattr(local_config, '_keyring', lambda: fake)
    monkeypatch.setattr(local_config, '_prompt_token', lambda: 'test-in-memory')
    def invoke(*args, rc=0):
        assert cli.main([*args, '--json']) == rc
        text = capsys.readouterr().out
        assert 'test-in-memory' not in text
        return json.loads(text)
    assert not invoke('config','show')['token_configured']
    assert invoke('config','set','--hf-repo-id','ns/data','--hf-repo-type','dataset','--save-token')['token_configured']
    assert ring == {('colab-fleet-hub','hf_token'):'test-in-memory'}
    root = tmp_path/'.colab_hub'
    data = json.loads((root/'hub.local.json').read_text())
    assert data == dict(host='127.0.0.1', port=8765, hf_repo_id='ns/data', hf_repo_type='dataset')
    assert invoke('--root',str(root),'config','show') == dict(data,token_configured=True)
    calls = []
    def store(repo_id,repo_type):
        calls.append((repo_id, repo_type, os.getenv('HF_TOKEN')))
        return HFStore(repo_id, repo_type=repo_type, api=FakeHub())
    monkeypatch.setattr(cli, 'HFStore',store)
    invoke('status')
    assert calls == [('ns/data','dataset','test-in-memory')] and 'HF_TOKEN' not in os.environ
    with monkeypatch.context() as patch:
        def failure(*a, **kw):
            raise ValueError('failure containing '+os.environ['HF_TOKEN'])
        patch.setattr(cli,'HFStore',failure)
        assert invoke('status',rc=2)['error_code']=='operation_failed' and 'HF_TOKEN' not in os.environ
    ring_access = Mock(side_effect=AssertionError('isolated profile must not read Keyring'))
    monkeypatch.setattr(local_config, '_keyring', ring_access)
    invoke('--root',str(tmp_path/'other'),'status')
    assert len(calls)==1
    monkeypatch.setenv('HF_REPO_ID','ns/env'); monkeypatch.setenv('HF_TOKEN','from-env')
    invoke('status'); invoke('--hf-repo-id','ns/cli','--hf-repo-type','dataset','status')
    assert [c[0] for c in calls] == ['ns/data','ns/env','ns/cli'] and calls[-1][2]=='from-env'
    ring_access.assert_not_called()
    invoke('config','set','--hf-repo-id','ns/hf_'+'x'*25,rc=2)
    assert json.loads((root/'hub.local.json').read_text()) == data


def test_server_open_only_after_bind(tmp_path, monkeypatch):
    from colab_hub import server
    import socket
    opened=[]
    def open_browser(url):
        with socket.create_connection(('127.0.0.1', int(url.rsplit(':',1)[1])), timeout=2):
            opened.append(url)
    monkeypatch.setattr(server.webbrowser,'open',open_browser)
    monkeypatch.setattr(server.ThreadingHTTPServer,'serve_forever',lambda self:None)
    server.serve(Ledger(tmp_path),port=0,open_browser=True)
    assert len(opened)==1 and opened[0].startswith('http://127.0.0.1:')
    with pytest.raises(ValueError):
        server.serve(Ledger(tmp_path),host='0.0.0.0',open_browser=True)
    assert len(opened)==1


def test_server_reopens_only_same_dashboard_and_ledger(tmp_path, monkeypatch):
    from colab_hub import server
    opened = []
    monkeypatch.setattr(server.webbrowser, 'open', opened.append)
    with server._DashboardServer(('127.0.0.1', 0), make_handler(Ledger(tmp_path))) as first:
        thread = threading.Thread(target=first.serve_forever, daemon=True)
        thread.start()
        try:
            port = first.server_port
            monkeypatch.setattr(server._DashboardServer, 'serve_forever', lambda self: pytest.fail('second listener'))
            server.serve(Ledger(tmp_path), port=port, open_browser=True)
            with pytest.raises(OSError):
                server.serve(Ledger(tmp_path), port=port)
            for ledger in (Ledger(tmp_path/'other'), Ledger(tmp_path, HFStore('datasets/ns/data', api=FakeHub()))):
                with pytest.raises(ValueError, match=str(port)):
                    server.serve(ledger, port=port, open_browser=True)
            monkeypatch.setattr(server, 'HTML', server.HTML + '<!-- updated -->')
            with pytest.raises(ValueError, match=str(port)):
                server.serve(Ledger(tmp_path), port=port, open_browser=True)
            assert opened == [f'http://127.0.0.1:{port}']
            assert thread.is_alive()
            with pytest.raises(OSError), server.ThreadingHTTPServer(first.server_address, make_handler(Ledger(tmp_path))):
                pytest.fail('an old launcher could take over the port')
        finally:
            first.shutdown()
            thread.join(timeout=2)


def test_server_does_not_open_an_unidentified_listener(tmp_path, monkeypatch):
    from colab_hub import server
    monkeypatch.setattr(server.webbrowser, 'open', lambda url: pytest.fail('opened unrelated listener'))
    with server.ThreadingHTTPServer(('127.0.0.1', 0), server.BaseHTTPRequestHandler) as other:
        thread = threading.Thread(target=other.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setattr(server.ThreadingHTTPServer, 'serve_forever', lambda self: pytest.fail('second listener'))
            with pytest.raises(ValueError, match=str(other.server_port)):
                server.serve(Ledger(tmp_path), port=other.server_port, open_browser=True)
            assert thread.is_alive()
        finally:
            other.shutdown()
            thread.join(timeout=2)


@pytest.fixture
def dashboard_api(tmp_path):
    from types import SimpleNamespace
    from http.client import HTTPConnection
    from http.server import ThreadingHTTPServer
    from colab_hub.watcher import GPUWatcherManager
    fake = FakeHub()
    ledger = Ledger(tmp_path, HFStore('datasets/ns/private', api=fake))
    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[-1] == 'usage':
            return _result(USAGE)
        if cmd[-1] == 'sessions':
            return _result(SESSIONS)
        if 'stop' in cmd:
            return _result()
        raise AssertionError('unexpected CLI operation')
    manager = GPUWatcherManager(ledger, runner=run)
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(ledger,manager))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def request(path, body=None, status=200, **headers):
        defaults = {'Origin':f'http://127.0.0.1:{server.server_port}', 'Sec-Fetch-Site':'same-origin',
                    'Content-Type':'application/json', **headers}
        conn = HTTPConnection('127.0.0.1', server.server_port, timeout=10)
        try:
            data = json.dumps(body) if body is not None and not isinstance(body,bytes) else body
            conn.request('POST' if body is not None else 'GET', '/api/v1/'+path if path else '/', data,
                         {k:v for k,v in defaults.items() if v is not None})
            response = conn.getresponse()
            raw = response.read().decode()
            assert response.status == status, (response.status, path, raw)
            return json.loads(raw) if path else raw
        finally:
            conn.close()
    try:
        yield SimpleNamespace(request=request, ledger=ledger, calls=calls, fake=fake)
    finally:
        manager.close(); server.shutdown(); thread.join(timeout=2); server.server_close()


def test_dashboard_controls_and_origin_barrier(dashboard_api):
    api = dashboard_api.request
    html = api('')
    assert all(s in html for s in ('Fishlab', '添加账号', '授权登录', '打开 Google 授权页', '完成授权', '停掉在线卡',
        '退役', '一键生成 Stage 1a 实验队列', '新建单个任务', '授权放行', '重新排队', '拆 4 片', '回收租约',
        '一键派发到 CLI 卡', '一键刷新全部余额', '复制引导代码', '仅本地模式'))
    assert api('status')['connection'] == dict(hf_repo_type='dataset', hf_repo_id='ns/private', healthy=True)
    for path in ('accounts/add', 'accounts/retire', 'cli/login/start', 'cli/login/finish', 'cli/watch/start',
                 'cli/watch/stop', 'cli/sync', 'cli/stop', 'cli/launch', 'tasks/preset/stage1a', 'tasks/add',
                 'tasks/activate', 'tasks/pause', 'tasks/cancel', 'tasks/requeue', 'tasks/split-eval', 'leases/reclaim'):
        for header in ({'Origin':None}, {'Origin':'http://localhost'}, {'Host':'other.invalid'},
                       {'Sec-Fetch-Site':'cross-site'}, {'Sec-Fetch-Site':None}):
            assert api(path,{},403,**header)['error_code']=='forbidden_origin'
        api(path,{},415,**{'Content-Type':'text/plain'})
        for invalid in (b'{', b'[]', b'{"alias":"a","alias":"b"}', b'{"priority":NaN}', b' ' * 8200):
            api(path,invalid,400)
    assert not dashboard_api.fake.commits and not dashboard_api.calls


def test_dashboard_accounts_and_adc_single_use_consent(dashboard_api,monkeypatch,tmp_path):
    from colab_hub import profiles
    from types import SimpleNamespace
    import os
    api, ledger = dashboard_api.request, dashboard_api.ledger
    row = api('accounts/add',dict(alias='new',type='white',no_drive=True,balance_note='test'))
    assert not row['drive_trusted'] and not row['warranty_end_at'] and row['login_required']
    assert 'colab_adc_file' not in row and 'colab_config' not in row
    black = api('accounts/add',dict(alias='black',type='black',colab_auth_mode='oauth2',proxy_url='http://127.0.0.1:3010'))
    assert (datetime.fromisoformat(black['warranty_end_at']) - datetime.fromisoformat(black['connected_at'])).days==3
    assert not black['drive_trusted'] and not black['login_required']
    api('accounts/add',dict(alias='bad',type='white',colab_adc_file='outside.json'),400)
    api('cli/login/start',dict(alias='black'),400)
    seen=[]
    class Flow:
        oauth2session = SimpleNamespace(scope=None)
        credentials = SimpleNamespace(client_id='test-client', client_secret='mock-only',refresh_token='mock-only')
        def fetch_token(self,code,timeout):
            seen.append(code)
            if code == 'invalid-one-use':
                raise RuntimeError(code)
            return {'scope':'https://www.googleapis.com/auth/colaboratory'}
    monkeypatch.setattr(profiles,'begin_consent',lambda account:(Flow(),'https://accounts.google.com/o/oauth2/auth?state=test'))
    path = tmp_path/'profiles'/'new'/'adc_credentials.json'
    def start():
        result = api('cli/login/start',dict(alias='new'))
        assert result['authorization_url'].startswith('https://accounts.google.com/')
        return dict(alias='new',login_id=result['login_id'])
    stale = start(); bad = start()
    api('cli/login/finish',dict(**stale,code='ignored'),400)
    assert api('cli/login/finish',dict(**bad,code='invalid-one-use'),502)=={'error_code':'login_failed'}
    assert not path.exists()
    body = dict(**start(),code='fake-single-use')
    result = api('cli/login/finish',body)
    assert result['synced'] and seen==['invalid-one-use','fake-single-use'] and 'fake-single-use' not in str(result)
    assert json.loads(path.read_text())['type']=='authorized_user'
    if os.name!='nt':
        assert path.stat().st_mode & 0o777 == 0o600
    api('cli/login/finish',body,400); api('cli/login/start',dict(alias='new'),400)
    assert len(seen)==2 and ledger.get_account('new').cli_balance_cu==2465
    status = api('status')
    assert next(a for a in status['accounts'] if a['alias']=='new')['adc_ready']
    for data in (str(status), str(dashboard_api.fake.files), ledger.path.read_text(encoding='utf8')):
        assert 'fake-single-use' not in data and 'mock-only' not in data
    assert 'adc_credentials' not in str(dashboard_api.fake.files)
    assert api('accounts/retire',dict(alias='black'))['status']=='retired'


def test_dashboard_preset_idempotence_and_queue_transitions(dashboard_api):
    api = dashboard_api.request
    assert api('tasks/preset/stage1a',{}) == dict(created=8,skipped=0)
    assert len(dashboard_api.fake.commits)==1
    rows=api('tasks')['tasks']
    assert all(not x['authorized'] and x['status']=='planned' for x in rows)
    by_id={x['task_id']:x for x in rows}
    prefix='stage1a-r01-'
    for name,dep in (('wave0','prep'),('d0-100','wave0'),('l0-100','d0-100')):
        assert by_id[prefix+name]['depends_on']==[prefix+dep]
    shards = [x for x in rows if x['kind']=='eval']
    assert [x['shard'] for x in shards]==['0/4','1/4','2/4','3/4']
    assert all(x['depends_on']==[prefix+'l0-100'] and x['eval_task']=='S0.4.eval' for x in shards)
    prep=dict(task_id=prefix+'prep')
    api('tasks/requeue',prep,403)
    assert api('tasks/activate',prep)['authorized']
    count = len(dashboard_api.fake.commits)
    assert api('tasks/preset/stage1a',{})==dict(created=0,skipped=8)
    assert len(dashboard_api.fake.commits)==count
    assert dashboard_api.ledger.get_task(prep['task_id']).authorized
    api('tasks/preset/stage1a',dict(model='qwen17'),400)
    api('tasks/preset/stage1a',dict(shard_count=2),400)
    assert len(api('tasks')['tasks'])==8
    assert api('tasks/preset/stage1a',dict(run_id='next',model='qwen17',shard_count=2,durable_every=70))['created']==6
    assert dashboard_api.ledger.get_task('next-d0-100').durable_every==70
    for action, status in [('pause','paused'),('requeue','active'),('cancel','cancelled')]:
        assert api('tasks/'+action,prep)['status']==status
    task = dict(task_id='my-eval',run_id='other',kind='eval',eval_task='D0.early',priority=15,depends_on='prep, train')
    api('tasks/add',dict(**task,authorized=True),400)
    api('tasks/add',dict(task_id='bad',kind='train',run_id='r',arm='S0',target_steps=100),400)
    assert api('tasks/add',task)['depends_on']==['prep','train']
    assert [x['shard'] for x in api('tasks/split-eval',{'task_id':'my-eval'})]==[f'{i}/4' for i in range(4)]


def test_dashboard_lease_reclaim_and_session_stop(dashboard_api):
    api, ledger = dashboard_api.request,dashboard_api.ledger
    ledger.add_account(Account('a','white'))
    assert api('cli/sync',{})[0]['alias']=='a'
    for session in ('unknown','?'):
        api('cli/stop',dict(alias='a',session=session),400)
    assert api('cli/stop',dict(alias='a',session='train-1'))['ok']
    assert ledger.get_account('a').cli_active_sessions[0]['orphan']
    api('cli/stop',dict(alias='a',session='train-1'),400)
    assert sum('stop' in c for c in dashboard_api.calls)==1
    for name, now, expected in [('old','2020-01-01T00:00:00Z',200),('live',None,409)]:
        ledger.add_task(TaskSpec(name,'prepare',name)); ledger.activate_task(name)
        ledger.claim_task(name,'worker','a',now=now)
        status=api('leases/reclaim',dict(task_id=name),expected)
        assert status.get('state')=='expired' if expected==200 else status['error_code']=='lease_conflict'


def test_dashboard_async_launch_fenced_and_redacted(dashboard_api,monkeypatch):
    from colab_hub import colab_cli
    api,ledger=dashboard_api.request,dashboard_api.ledger
    ledger.add_account(Account('a','white'))
    api('cli/sync',dict(alias='a'))
    ledger.add_task(TaskSpec('prep','prepare','r'))
    ledger.add_task(TaskSpec('blocked','wave0','r',depends_on=('prep',)))
    ledger.activate_task('blocked')
    target=dict(alias='a',session='train-1',task_id='prep')
    api('cli/launch',target,403)
    api('cli/launch',{**target,'task_id':'blocked'},403)
    api('cli/launch',{**target,'repo_zip':'arbitrary'},400)
    api('cli/launch',{**target,'session':'unknown'},400)
    assert len(dashboard_api.calls)==2
    ledger.activate_task('prep')
    ready,release=threading.Event(),threading.Event()
    def launch(name,**kw):
        assert kw['task_id']=='prep' and kw['hf_repo_type']=='dataset' and kw['repo_url_or_zip'] is None
        ready.set(); release.wait(5)
        raise RuntimeError('sensitive internal failure')
    monkeypatch.setattr(colab_cli,'launch_bootstrap',launch)
    try:
        assert api('cli/launch',target)['status']=='launching'
        assert ready.wait(3)
        api('cli/launch',target,400)
        ledger.claim_task('prep','worker','a')
        assert api('status')['launches']['prep']['status']=='running'
    finally:
        release.set()
    for _ in range(50):
        row=api('cli/launch')['launches']['prep']
        if row['status']=='failed':
            break
        time.sleep(.01)
    assert row['error_code']=='launch_failed' and 'sensitive' not in str(row)


def test_dashboard_imported_adc_is_local_and_login_expires(dashboard_api, tmp_path, monkeypatch):
    from colab_hub import profiles, web_control
    from unittest.mock import Mock
    api = dashboard_api.request
    imported = Ledger(tmp_path/'from-other-host', dashboard_api.ledger.store)
    imported.add_account(Account('fresh','white',colab_auth_mode='adc'))
    assert api('accounts')['accounts'][0]['login_required']
    monkeypatch.setattr(profiles,'begin_consent',lambda account:(object(),'https://accounts.google.com/o/oauth2/auth'))
    monkeypatch.setattr(web_control,'monotonic',lambda:10)
    exchange = Mock()
    monkeypatch.setattr(profiles,'exchange_code',exchange)
    started=api('cli/login/start',dict(alias='fresh'))
    account=dashboard_api.ledger.get_account('fresh')
    assert Path(account.colab_adc_file)==tmp_path/'profiles'/'fresh'/'adc_credentials.json'
    assert not imported.get_account('fresh').colab_adc_file
    monkeypatch.setattr(web_control,'monotonic',lambda:611)
    api('cli/login/finish',dict(alias='fresh',login_id=started['login_id'],code='expired'),400)
    exchange.assert_not_called()
    assert not Path(account.colab_adc_file).exists()
    monkeypatch.setattr(profiles,'begin_consent',lambda account:(object(),'https://example.invalid/login'))
    assert api('cli/login/start',dict(alias='fresh'),502)=={'error_code':'login_unavailable'}


@pytest.mark.parametrize('status', [502, 503, 504])
def test_colab_new_no_implicit_retries_and_no_numeric_false_positives(monkeypatch, status):
    import os
    from colab_hub import colab_cli
    from unittest.mock import Mock
    monkeypatch.setenv('COLAB_CLI_ASSIGN_RETRIES','7')
    run=Mock(return_value=_result(stderr=f'[colab] Backend returned HTTP {status} while allocating L4.',rc=1))
    reply=colab_cli.provision('s',gpu='L4',runner=run)
    assert not reply['ok'] and reply['http_status']==status
    assert run.call_count==1 and run.call_args.kwargs['env']['COLAB_CLI_ASSIGN_RETRIES']=='0'
    assert os.environ['COLAB_CLI_ASSIGN_RETRIES']=='7'
    run.return_value=_result(EMPTY_SESSIONS)
    assert not colab_cli.sessions(runner=run) and run.call_args.kwargs['env']['COLAB_CLI_ASSIGN_RETRIES']=='7'
    run.return_value=_result(stderr="[colab] Creating session 'hub-503'...\nconnection lost",rc=1)
    assert colab_cli.provision('hub-503',runner=run)['http_status'] is None


def test_watcher_reconciles_ambiguous_result_before_fallback(tmp_path):
    from colab_hub.watcher import GPUWatcherManager
    ledger=Ledger(tmp_path)
    ledger.add_account(Account('a','white'))
    calls=[]
    def run(cmd,**kw):
        calls.append(cmd)
        if 'sessions' in cmd:
            return _result(EMPTY_SESSIONS if len(calls)==1 else SESSIONS)
        return _result(stderr='[colab] Backend returned HTTP 503 while allocating A100.',rc=1)
    manager=GPUWatcherManager(ledger,runner=run)
    manager.start('a',gpus=['A100','L4'],high_mem=True,max_rounds=1)
    row=_wait_watch(manager,'a','allocated')
    assert [cmd[-1] for cmd in calls]==['sessions','--high-mem','sessions']
    assert row['allocation_source']=='reconciled' and row['current_gpu']=='H100'
    assert row['attempts'][0]['gpu']=='A100' and row['attempts'][0]['result']==503
    assert row['attempts'][0]['high_mem'] is True and row['attempts'][0]['elapsed_seconds']>=0
    assert ledger.get_account('a').cli_active_sessions[0]['name']=='train-1'


def test_watcher_records_each_gpu_and_does_not_repeat_uncertain_new(tmp_path):
    from colab_hub.watcher import GPUWatcherManager
    ledger=Ledger(tmp_path)
    ledger.add_account(Account('a','white'))
    calls=[]
    def run(cmd,**kw):
        calls.append(cmd)
        if 'sessions' in cmd:
            return _result(EMPTY_SESSIONS)
        if 'L4' in cmd:
            return _result(stderr='[colab] Allocation request for L4 timed out.',rc=1)
        return _result(stderr='[colab] Backend returned HTTP 503 while allocating A100.',rc=1)
    manager=GPUWatcherManager(ledger,runner=run)
    manager.start('a',gpus=['A100','L4','H100'],high_mem=True,max_rounds=1)
    row=_wait_watch(manager,'a','failed')
    assert [cmd[-1] for cmd in calls]==['sessions','--high-mem','sessions','L4','sessions']
    assert [attempt['result'] for attempt in row['attempts']]==[503,'colab_timeout']
    assert row['last_result']=='colab_timeout' and not row['next_attempt_at']
    assert not row['attempts'][-1]['high_mem']


def test_dashboard_balance_refresh_notices_manually_acquired_session(tmp_path):
    from colab_hub.watcher import GPUWatcherManager
    from colab_hub.web_control import WebControl
    ledger=Ledger(tmp_path)
    ledger.add_account(Account('a','white'))
    seen=threading.Event()
    def run(cmd,**kw):
        if 'sessions' in cmd:
            return _result(SESSIONS if seen.is_set() else EMPTY_SESSIONS)
        if 'usage' in cmd:
            return _result(USAGE)
        return _result(stderr='HTTP 503',rc=1)
    manager=GPUWatcherManager(ledger,runner=run)
    try:
        manager.start('a', gpus=['L4'], max_rounds=20)
        _wait_watch(manager,'a','waiting')
        seen.set()
        WebControl(ledger,manager).sync('a')
        row=_wait_watch(manager,'a','allocated')
        assert not row['next_attempt_at'] and row['allocation_source']=='existing'
        assert row['current_gpu']=='H100' and row['attempts'][0]['result']==503
    finally:
        manager.close()


def test_watcher_failed_recheck_stops_without_another_request(tmp_path):
    from colab_hub.watcher import GPUWatcherManager
    ledger = Ledger(tmp_path)
    ledger.add_account(Account('a', 'white'))
    calls = []
    def run(cmd, **kw):
        calls.append(cmd[-1])
        if cmd[-1] == 'sessions':
            return _result(EMPTY_SESSIONS if len(calls) == 1 else 'unrecognized response')
        return _result(stderr='HTTP 503', rc=1)
    manager = GPUWatcherManager(ledger, runner=run)
    manager.start('a', gpus=['L4', 'A100'])
    row = _wait_watch(manager, 'a', 'failed')
    assert calls == ['sessions', 'L4', 'sessions']
    assert row['last_result'] == 'invalid_sessions' and row['attempts'][0]['result'] == 503


def test_cli_default_falls_back_once_and_verifies_real_hardware(tmp_path, monkeypatch, capsys):
    from colab_hub import cli, watcher
    ledger = Ledger(tmp_path)
    ledger.add_account(Account('demo', 'white'))
    calls = []
    def run(cmd, **kw):
        calls.append(cmd)
        if 'sessions' in cmd:
            # The server, not the request, is authoritative; unrelated sessions may appear first.
            online = SESSIONS.replace('[?]', '[hub_demo]')
            return _result(online if len(calls) == 5 else EMPTY_SESSIONS)
        if 'A100' in cmd:
            return _result(stderr='HTTP 503', rc=1)
        return _result('[colab] Session READY.')
    manager = watcher.GPUWatcherManager(ledger, runner=run)
    monkeypatch.setattr(cli, 'watch_request', lambda verb, port, payload: manager.start(**payload))
    assert cli.main(['--root', str(tmp_path), 'cli', 'watch', 'start', '--alias', 'demo', '--json']) == 0
    opts = json.loads(capsys.readouterr().out)
    assert opts['max_rounds'] == 1 and opts['gpus'] == ['A100', 'L4'] and opts['high_mem']
    row = _wait_watch(manager, 'demo', 'allocated')
    assert [cmd[-1] for cmd in calls] == ['sessions', '--high-mem', 'sessions', 'L4', 'sessions']
    assert row['session_name'] == 'hub_demo' and row['current_gpu'] == 'L4'
    assert row['allocation_source'] == 'created' and not row['next_attempt_at']
    assert ledger.get_account('demo').cli_active_sessions[0]['endpoint'] == 'endpoint-2'


def test_ready_downgrade_displays_actual_card_and_no_further_new(tmp_path):
    from colab_hub.watcher import GPUWatcherManager
    ledger = Ledger(tmp_path)
    ledger.add_account(Account('a', 'white'))
    calls = []
    def run(cmd, **kw):
        calls.append(cmd[-1])
        if 'sessions' in cmd:
            return _result(EMPTY_SESSIONS if len(calls) == 1 else SESSIONS.replace('[?]', '[hub_a]'))
        return _result('[colab] Session READY.')
    manager = GPUWatcherManager(ledger, runner=run)
    manager.start('a', gpus=['A100', 'L4', 'T4'], high_mem=True)
    row = _wait_watch(manager, 'a', 'allocated')
    assert calls == ['sessions', '--high-mem', 'sessions']
    assert row['attempts'][0]['gpu'] == 'A100' and row['current_gpu'] == 'L4'
    assert row['current_shape'] == 'Standard' and row['session_name'] == 'hub_a'


@pytest.mark.parametrize('answer', [EMPTY_SESSIONS, 'invalid output'])
def test_ready_unverified_never_allocates_again(tmp_path, answer):
    from colab_hub.watcher import GPUWatcherManager
    ledger = Ledger(tmp_path)
    ledger.add_account(Account('a', 'white'))
    calls = []
    def run(cmd, **kw):
        calls.append(cmd[-1])
        if 'sessions' in cmd:
            return _result(EMPTY_SESSIONS if len(calls) == 1 else answer)
        return _result('[colab] Session READY.')
    manager = GPUWatcherManager(ledger, runner=run)
    manager.start('a', gpus=['A100', 'L4', 'T4'], max_rounds=20)
    row = _wait_watch(manager, 'a', 'unconfirmed')
    assert calls == ['sessions', 'A100', 'sessions'] and not row['next_attempt_at']
    assert row['current_gpu'] is None and not ledger.get_account('a').cli_active_sessions
    manager.sessions_refreshed('a', [dict(name='hub_a', hardware='L4', shape='Standard', variant='GPU')])
    assert _wait_watch(manager, 'a', 'allocated')['current_gpu'] == 'L4'


def test_t4_is_opt_in_standard_memory_fallback(tmp_path):
    from colab_hub.watcher import GPUWatcherManager
    ledger = Ledger(tmp_path)
    ledger.add_account(Account('a', 'white'))
    calls = []
    def run(cmd, **kw):
        calls.append(cmd[-1])
        if 'sessions' in cmd:
            return _result('[hub_a] host | Hardware: T4 | Shape: Standard | Variant: GPU' if 'T4' in calls else EMPTY_SESSIONS)
        return _result('[colab] Session READY.') if 'T4' in cmd else _result(stderr='HTTP 503', rc=1)
    manager = GPUWatcherManager(ledger, runner=run)
    manager.start('a', gpus=['A100', 'L4', 'T4'], high_mem=True, max_rounds=1)
    row = _wait_watch(manager, 'a', 'allocated')
    assert calls == ['sessions', '--high-mem', 'sessions', 'L4', 'sessions', 'T4', 'sessions']
    assert row['current_gpu'] == 'T4' and row['attempts'][-1]['high_mem'] is False


def test_watch_rotation_covers_all_shapes_without_t4_or_extra_requests(tmp_path, monkeypatch, capsys):
    from colab_hub import cli, watcher
    ledger = Ledger(tmp_path)
    ledger.add_account(Account('demo', 'white'))
    requests, waits = [], []
    class FastEvent(threading.Event):
        def wait(self, seconds):
            waits.append(seconds)
            return self.is_set()
    monkeypatch.setattr(watcher, 'Event', FastEvent)
    def run(cmd, **kw):
        if 'sessions' in cmd:
            return _result(EMPTY_SESSIONS)
        assert kw['env']['COLAB_CLI_ASSIGN_RETRIES'] == '0'
        requests.append((cmd[cmd.index('--gpu')+1], '--high-mem' in cmd))
        return _result(stderr='HTTP 503', rc=1)
    manager = watcher.GPUWatcherManager(ledger, runner=run)
    for bad in ({'gpus':['T4']}, {'high_mem':True}, {'rotate_gpus':1}):
        with pytest.raises(ValueError):
            manager.start('demo', **{'rotate_gpus':True, **bad})
    monkeypatch.setattr(cli, 'watch_request', lambda verb, port, payload: manager.start(**payload))
    args = ['--root',str(tmp_path),'cli','watch','start','--alias','demo','--rotate-gpus','--max-rounds','5','--json']
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)['rotate_gpus'] is True
    row = _wait_watch(manager, 'demo', 'exhausted')
    assert row['round'] == 5 and len(waits) == 4
    assert requests == [('A100',False),('L4',False), ('H100',False),('G4',False),
                        ('A100',True),('L4',False), ('H100',False),('G4',False), ('A100',False),('L4',False)]


def test_repeated_503_respects_requested_rounds_and_jitters_each_wait(tmp_path, monkeypatch):
    from colab_hub import watcher
    ledger = Ledger(tmp_path)
    ledger.add_account(Account('a', 'white'))
    calls, waits = [], []
    class FastEvent(threading.Event):
        def wait(self, seconds):
            waits.append(seconds)
            return False
    monkeypatch.setattr(watcher, 'Event', FastEvent)
    samples = iter([420, 1020, 729])
    def sample(low, high):
        assert (low, high) == (420, 1020)
        return next(samples)
    monkeypatch.setattr(watcher, 'randint', sample)
    def run(cmd, **kw):
        calls.append(cmd[-1])
        return _result(EMPTY_SESSIONS) if 'sessions' in cmd else _result(stderr='HTTP 503', rc=1)
    manager = watcher.GPUWatcherManager(ledger, runner=run)
    manager.start('a', gpus=['A100', 'L4'], high_mem=True, max_rounds=4)
    row = _wait_watch(manager, 'a', 'exhausted')
    assert row['round'] == 4 and not row['next_attempt_at'] and waits == [420, 1020, 729]
    assert calls == ['sessions', '--high-mem', 'sessions', 'L4', 'sessions'] * 4


def test_acquire_foreground_cli_returns_verified_session_without_server(tmp_path, monkeypatch, capsys):
    from colab_hub import cli, colab_cli
    ledger = Ledger(tmp_path)
    ledger.add_account(Account('demo', 'white'))
    calls = []
    def run(cmd, **kw):
        calls.append(cmd[-1])
        if 'sessions' in cmd:
            return _result('[hub_demo] host | Hardware: L4 | Shape: Standard | Variant: GPU' if 'L4' in calls else EMPTY_SESSIONS)
        assert kw['env']['COLAB_CLI_ASSIGN_RETRIES'] == '0'
        return _result('[colab] Session READY.') if 'L4' in cmd else _result(stderr='HTTP 503', rc=1)
    monkeypatch.delenv('HF_REPO_ID', raising=False)
    monkeypatch.setattr(colab_cli.subprocess, 'run', run)
    args = ['--root', str(tmp_path), 'cli', 'acquire', '--alias', 'demo', '--json']
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['ok'] and result['current_gpu'] == 'L4' and result['status'] == 'allocated'
    assert calls == ['sessions', '--high-mem', 'sessions', 'L4', 'sessions']
    assert cli.main([*args, '--max-rounds', '2']) == 2
    assert json.loads(capsys.readouterr().out)['error_code'] == 'invalid_input'
    assert len(calls) == 5


def test_watch_and_foreground_acquire_exclude_each_other_across_managers(tmp_path):
    from colab_hub.watcher import GPUWatcherManager
    ledger = Ledger(tmp_path)
    ledger.add_account(Account('a', 'white'))
    calls = []
    def run(cmd, **kw):
        calls.append(cmd[-1])
        return _result(EMPTY_SESSIONS) if cmd[-1] == 'sessions' else _result(stderr='HTTP 503', rc=1)
    manager = GPUWatcherManager(ledger, runner=run)
    try:
        manager.start('a', gpus=['A100'], max_rounds=2)
        _wait_watch(manager, 'a', 'waiting')
        row = GPUWatcherManager(Ledger(tmp_path), runner=run).acquire('a')
        assert not row['ok'] and row['last_result'] == 'allocation_busy'
        assert calls == ['sessions', 'A100', 'sessions']
    finally:
        manager.close()


@pytest.mark.parametrize('session', ['[?] host | Hardware: L4 | Shape: Standard | Variant: GPU',
                                    '[worker] host | Hardware: CPU | Shape: Standard | Variant: DEFAULT'])
def test_non_cli_gpu_is_not_success_or_permission_to_duplicate(tmp_path, session):
    from colab_hub.watcher import GPUWatcherManager
    ledger = Ledger(tmp_path)
    ledger.add_account(Account('a', 'white'))
    calls = []
    manager = GPUWatcherManager(ledger, runner=lambda cmd, **kw: calls.append(cmd[-1]) or _result(session))
    result = manager.acquire('a')
    assert not result['ok'] and result['status'] == 'online_only' and calls == ['sessions']
