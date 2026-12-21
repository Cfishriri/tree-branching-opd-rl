"""CPU-5: verify the staged bytes, real local interfaces and a read-only subprocess."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from w2s import latent_opd
from w2s.latent_opd import assets, preflight as pf, report
from w2s.latent_opd.spec import Protocol


ROOT = Path(__file__).resolve().parents[1]
WAKE = 'scripts/w2s_latent_opd_wake.sh'
SCRIPT = 'scripts/w2s_latent_opd_preflight.py'


def test_stage_1a_pair_zero(tmp_path):
    ids = {p: [str(i) for i in range(n)] for p, n in assets.PANEL_SIZES.items()}
    ledger = assets.panel_ledger(ids)
    direct = {r: report.Outcome(False, r.rep in (2, 3), False, 4) for r in ledger.generation}
    latent = {r: report.Outcome(r.rep == 0, r.rep == 3, False, 6) for r in ledger.generation}
    result = report.paired_report(ledger, [(direct, latent)], repeats=128)
    assert result['physical_requests'] == 3888 and result['independent_questions'] == 153
    for key, n, k in [('main', 90, 32), ('extension', 93, 16)]:
        x = result[key]
        assert x['questions'] == n and x['by_seed'] == [1/k]
        assert x['pair0'] == x['delta'] == 1/k and x['ci95'] == pytest.approx([1/k]*2)
        assert x['seed_sd'] is x['leave_one_range'] is x['pair12'] is None
        assert 0 < x['question_sign_flip_two_sided'] <= 1
        assert x['truncation']['neither']['wins'] == n
        assert x['truncation']['one']['ties'] == x['truncation']['both']['ties'] == n
    report.publish_report(tmp_path, result)
    assert json.loads((tmp_path/'report.json').read_bytes()) == result
    text = (tmp_path/'report.md').read_text(encoding='utf8')
    assert 'Pair 0 only' in text and 'independent pairs' not in text and 'sample SD' not in text
    with pytest.raises(ValueError):
        report.paired_report(ledger, [(direct, latent)]*2)


@pytest.fixture
def staged(tmp_path):
    manifest = pf.build_release_manifest(ROOT, version='cpu5-v1', git_sha='a'*40)
    root = tmp_path/'release'
    for key in manifest['files']:
        (root/key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/key, root/key)
    return root, manifest


def test_manifest_exact_allowlist_and_shadow_detection(staged, monkeypatch):
    root, manifest = staged
    expected = {'w2s/__init__.py', 'scripts/__init__.py', SCRIPT, WAKE, 'scripts/w2s_latent_opd_queue.py',
                'w2s/answers.py', 'w2s/sympy_verifier.py'}
    expected.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'w2s/latent_opd').glob('*.py'))
    assert set(manifest['files']) == expected
    assert pf.audit_release_tree(ROOT, manifest)['file_count'] == len(expected)
    for key, entry in manifest['files'].items():
        data = (root/key).read_bytes()
        assert '\\' not in key and not key.startswith('/') and b'\r' not in data
        assert entry == dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError, match='shadowed'):
        pf.audit_release_tree(root, manifest)
    monkeypatch.setattr(latent_opd, '__file__', str(root/'w2s/latent_opd/__init__.py'))
    with pytest.raises(ValueError, match='shadowed'):
        pf.audit_release_tree(ROOT, manifest)
    path = root/'w2s/latent_opd/report.py'
    data = path.read_bytes()
    path.write_bytes(b'#'+data[1:])  # same size, different digest
    with pytest.raises(ValueError, match='SHA256'):
        pf.audit_release_tree(root, manifest)
    path.unlink()
    with pytest.raises(ValueError):
        pf.audit_release_tree(root, manifest)


def test_release_rejects_crlf_and_credentials(staged):
    root, _ = staged
    path = root/WAKE
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b'\n', b'\r\n'))
    with pytest.raises(ValueError, match='LF'):
        pf.build_release_manifest(root, version='v')
    for key in (b'PASSWORD', b'api_key', b'HF_TOKEN', b'GITHUB_TOKEN'):
        path.write_bytes(raw+key+b"='example-not-a-real-credential'\n")
        with pytest.raises(ValueError, match='credential'):
            pf.build_release_manifest(root, version='v')


def test_real_runtime_objects_and_optional_blockers():
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER='0')
    result = pf.check_runtime_contracts(env=env)
    assert result['ok'], result['blocked']
    assert not result['device_attempts']
    assert not any(result[k] for k in ('cuda_initialized', 'nvml_queried', 'run_started', 'run_created'))
    for name in ('torch', 'transformers', 'scipy', 'sympy'):
        item = result['modules'][name]
        assert item['version'] and Path(item['file']).is_file()
    for name in ('fully_shard', 'MixedPrecisionPolicy', 'Qwen2Config', 'Qwen3Config',
                 'Qwen2ForCausalLM', 'Qwen3ForCausalLM', 'AutoTokenizer.from_pretrained',
                 'linprog', 'spearmanr', 'Symbol'):
        assert result['signatures'][name]
    if 'vllm' in result['missing']:
        strict = pf.check_runtime_contracts(require_vllm=True, env=env)
        assert not strict['ok'] and 'missing vllm' in strict['blocked']
        assert strict['sampler'] is None
    else:
        assert result['sampler'] == 'forward_native' and result['ninja']['executable']
        assert result['signatures']['LLM.apply_model'] and result['signatures']['SamplingParams']


def test_sampler_route_negative_controls():
    class Probe:
        def forward_native(self):
            pytest.fail('must not execute the sampler')
        forward = forward_native

    sampler = Probe()
    disabled = {'VLLM_USE_FLASHINFER_SAMPLER': '0'}
    assert pf.check_sampler_route(disabled, sampler) == 'forward_native'
    with pytest.raises(ValueError, match='must be 0'):
        pf.check_runtime_contracts(env={'VLLM_USE_FLASHINFER_SAMPLER': '1'})
    sampler.forward = lambda: None
    with pytest.raises(ValueError, match='forward_native'):
        pf.check_sampler_route(disabled, sampler)


def test_standalone_read_only_cli(staged, tmp_path):
    root, manifest = staged
    path = root/'release.json'
    path.write_text(json.dumps(manifest), encoding='utf8')
    run = tmp_path/'never-create-me'
    protocol = tmp_path/'protocol.json'
    protocol.write_text(json.dumps(dict(protocol=asdict(Protocol()), run_id='test', run_dir=str(run),
                                        authorized_gpus=['GPU-a'], cluster_mode='shared', tier='A')), encoding='utf8')
    command = [sys.executable, str(root/SCRIPT), '--release-root', str(root), '--manifest', str(path),
               '--protocol', str(protocol), '--json']
    before = set(root.rglob('*'))
    child = subprocess.run(command, cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT)),
                           capture_output=True, timeout=90)
    receipt = json.loads(child.stdout)
    assert child.returncode == 0 and receipt['ok'], (receipt, child.stderr)
    assert Path(receipt['release']['package']).resolve().is_relative_to(root)
    assert receipt['launch']['status'] == 'DRY_RUN' and not receipt['launch']['run_exists']
    assert not any(receipt[k] for k in ('cuda_initialized', 'nvml_queried', 'run_started', 'run_created'))
    assert not run.exists() and before == set(root.rglob('*'))
    (root/'w2s/latent_opd/report.py').write_bytes(b'# changed\n')
    child = subprocess.run(command, cwd=tmp_path, capture_output=True, timeout=30)
    assert child.returncode != 0 and 'SHA256' in json.loads(child.stdout)['blocked'][0]
    assert not run.exists()


def test_wake_shell_syntax_and_isolated_paths():
    raw = (ROOT/WAKE).read_bytes()
    assert raw.startswith(b'#!/usr/bin/env bash\n') and b'\r' not in raw and not pf._CREDENTIAL.search(raw.decode())
    text = raw.decode()
    for key in ('TMPDIR', 'TMP', 'TEMP', 'VLLM_CACHE_ROOT', 'HF_HOME', 'TORCH_HOME',
                'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'XDG_CACHE_HOME'):
        assert key+'=' in text
    assert 'TMPDIR="$PROJECT_ROOT/tmp/$run/$role"' in text and 'TMPDIR=/tmp' not in text
    assert 'mkdir -p' in text and '.venv-agentic/bin' in text and 'command -v ninja' in text
    for item in ('VLLM_USE_V1=1', 'VLLM_ENABLE_V1_MULTIPROCESSING=0', 'VLLM_USE_FLASHINFER_SAMPLER=0',
                 'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1', 'PYTHONDONTWRITEBYTECODE=1',
                 'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=""', '--require-vllm'):
        assert item in text
    bash = shutil.which('bash')
    if not bash and os.name == 'nt':
        candidate = Path(os.environ.get('ProgramFiles', 'C:/Program Files'))/'Git/bin/bash.exe'
        if candidate.is_file():
            bash = str(candidate)
    if bash:
        subprocess.run([bash, '-n', WAKE], cwd=ROOT, timeout=20, check=True)
