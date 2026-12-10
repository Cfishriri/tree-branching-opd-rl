import ast
import builtins
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import gpu_any2_3bench_ablations_r03 as abl


def test_ast_no_undefined_top_level_names():
    source = Path('scripts/gpu_any2_3bench_ablations_r03.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    defined = set(dir(builtins)) | {'__file__', '__name__'}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            for arg in getattr(node, 'args', SimpleNamespace(posonlyargs=[], args=[], kwonlyargs=[], vararg=None, kwarg=None)).posonlyargs:
                defined.add(arg.arg)
            for arg in getattr(node, 'args', SimpleNamespace(args=[])).args:
                defined.add(arg.arg)
            for arg in getattr(node, 'args', SimpleNamespace(kwonlyargs=[])).kwonlyargs:
                defined.add(arg.arg)
            if getattr(getattr(node, 'args', None), 'vararg', None):
                defined.add(node.args.vararg.arg)
            if getattr(getattr(node, 'args', None), 'kwarg', None):
                defined.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
    loaded = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    assert not (loaded - defined), f'Undefined symbols: {sorted(loaded - defined)}'


def test_idle_accepts_a800_767mib_baseline_and_rejects_busy():
    assert abl.idle(dict(pids=[], used=767 * 2**20))
    assert abl.idle(dict(pids=[], used=2048 * 2**20))
    assert not abl.idle(dict(pids=[], used=2049 * 2**20))
    assert not abl.idle(dict(pids=[999], used=0))


def test_guard_run_protects_live_r05_and_releases_on_exit_or_failure(monkeypatch, tmp_path):
    guard = tmp_path / 'r05'
    guard.mkdir()
    (guard / 'gpu_plan.json').write_text(json.dumps(dict(uuids={'1': 'GPU-1', '3': 'GPU-3'})), encoding='utf-8')
    (guard / 'status.json').write_text(json.dumps(dict(pid=43981, phase='running_smoke_lr_5e5')), encoding='utf-8')

    monkeypatch.setattr(abl, 'proc_alive', lambda pid: pid == 43981)
    assert abl.guarded_uuids(guard) == {'GPU-1', 'GPU-3'}

    # If r05 supervisor crashes or exits, guard immediately releases GPU-1 and GPU-3.
    monkeypatch.setattr(abl, 'proc_alive', lambda pid: False)
    assert abl.guarded_uuids(guard) == set()

    # If r05 finishes or fails cleanly, guard also immediately releases.
    monkeypatch.setattr(abl, 'proc_alive', lambda pid: True)
    (guard / 'status.json').write_text(json.dumps(dict(pid=43981, phase='failed')), encoding='utf-8')
    assert abl.guarded_uuids(guard) == set()
    (guard / 'status.json').write_text(json.dumps(dict(pid=43981, phase='completed')), encoding='utf-8')
    assert abl.guarded_uuids(guard) == set()


def test_admit_skips_guarded_r05_gpus_and_takes_other_idle_pair(monkeypatch, tmp_path):
    class FakeNV:
        def nvmlDeviceGetCount(self):
            return 4

        def nvmlDeviceGetHandleByIndex(self, idx):
            return idx

        def nvmlDeviceGetIndex(self, h):
            return h

        def nvmlDeviceGetUUID(self, h):
            return f'GPU-{h}'

        def nvmlDeviceGetComputeRunningProcesses(self, h):
            return []

        def nvmlDeviceGetMemoryInfo(self, h):
            return SimpleNamespace(used=767 * 2**20)

    guard = tmp_path / 'r05'
    guard.mkdir()
    (guard / 'gpu_plan.json').write_text(json.dumps(dict(uuids={'1': 'GPU-1', '3': 'GPU-3'})), encoding='utf-8')
    (guard / 'status.json').write_text(json.dumps(dict(pid=43981, phase='running_e')), encoding='utf-8')
    monkeypatch.setattr(abl, 'RUN', tmp_path / 'run')
    (tmp_path / 'run').mkdir()
    monkeypatch.setattr(abl, 'proc_alive', lambda pid: pid == 43981)

    @contextmanager
    def fake_lock(uuid):
        yield 77

    monkeypatch.setattr(abl, 'uuid_lock', fake_lock)
    with abl.admit(FakeNV(), None, False, guard_run=guard) as (pair, leases):
        assert pair == (0, 2)
        assert leases[0][0] == 'GPU-0' and leases[2][0] == 'GPU-2'

    # Strictly pinned to (1, 3): NEVER touches idle GPU 0/2 while r05 guards (1, 3)!
    with pytest.raises(RuntimeError, match='unavailable'):
        with abl.admit(FakeNV(), (1, 3), False, guard_run=guard):
            pass

    # Once r05 exits, pinned (1, 3) is immediately admitted.
    monkeypatch.setattr(abl, 'proc_alive', lambda pid: False)
    with abl.admit(FakeNV(), (1, 3), False, guard_run=guard) as (pair, leases):
        assert pair == (1, 3)
        assert leases[1][0] == 'GPU-1' and leases[3][0] == 'GPU-3'


def test_ensure_assets_stages_manifests_and_ipc(monkeypatch, tmp_path):
    src = tmp_path / 'ref'
    (src / 'scienceworld').mkdir(parents=True)
    (src / 'musique').mkdir(parents=True)
    for b in ('scienceworld', 'musique'):
        (src / b / 'panels.json').write_text('{}', encoding='utf-8')
        (src / b / 'initial.jsonl').write_text('', encoding='utf-8')
    manifest = src / 'scienceworld_manifest.json'
    manifest.write_text('{"ok": true}', encoding='utf-8')
    monkeypatch.setattr(abl, 'EXPECTED_MANIFEST_SHA256', abl.sha256_file(manifest))
    run_dir = tmp_path / 'run'
    abl.ensure_assets(run_dir=run_dir, manifest_src=manifest, ref_dir=src)
    assert (run_dir / 'teacher32b' / 'ipc').is_dir()
    for role in ('scienceworld_32b_nopriv', 'scienceworld_root_opd', 'scienceworld_opsd_8b_priv'):
        assert (run_dir / role / 'scienceworld_manifest.json').is_file()
