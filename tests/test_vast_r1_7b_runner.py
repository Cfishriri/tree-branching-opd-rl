"""No live instance, GPU, Hub, driver or model downloads in this module."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
from types import SimpleNamespace
from urllib.error import HTTPError
from unittest.mock import Mock
from uuid import uuid4

import pytest

from scripts import vast_r1_7b_runner as v
from w2s.latent_opd import launch, runtime_data as rd
from w2s.latent_opd.eval_runner import publish_file, read_json


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    for name in ('HF_TOKEN', 'VAST_API_KEY', 'VAST_CONTAINERLABEL', 'CONTAINER_ID'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(v, 'urlopen', lambda *a, **kw: pytest.fail('network'))
    monkeypatch.setattr(v, 'smi', lambda *a: pytest.fail('GPU'))
    monkeypatch.setattr(v, 'monitor', lambda *a: None)


def options(path, *extra):
    return v.parse(['--work-root', str(path), '--run-id', 'test', *extra])


@pytest.mark.parametrize('label', ['C.12345678', '12345678'])
def test_instance_precedence(monkeypatch, label):
    monkeypatch.setenv('CONTAINER_ID', '987')
    assert v.instance_id() == '987'
    monkeypatch.setenv('VAST_CONTAINERLABEL', label)
    assert v.instance_id() == '12345678' and v.instance_id('321') == '321'


@pytest.mark.parametrize('value', [None, '', '0', '-1', ' C.2', 'C.123x', 'Cx12', '12/34', 'C.0', 'C.42\n'])
def test_invalid_id(value):
    with pytest.raises(ValueError):
        v.instance_id(value)


class Response:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return b'{"success":true}'


@pytest.mark.parametrize('requested,verified,code,allow,method', [
    ('stop', True, 0, False, 'PUT'), ('destroy', False, 0, False, 'PUT'),
    ('destroy', True, 0, False, 'DELETE'), ('destroy', True, 1, False, 'PUT'),
    ('destroy', True, 1, True, 'DELETE'), ('destroy', False, 1, True, 'PUT')])
def test_vast_api_and_hard_gate(monkeypatch, tmp_path, requested, verified, code, allow, method):
    key = uuid4().hex
    monkeypatch.setenv('VAST_API_KEY', key)
    api = Mock(return_value=Response())
    monkeypatch.setattr(v, 'urlopen', api)
    args = options(tmp_path, '--auto-action', requested)
    args.allow_destroy_on_fail = allow
    action = v.action_for(args, code, verified)
    attempts = []
    assert v.vast_request('123', action, attempts)
    req = api.call_args.args[0]
    assert req.full_url == 'https://console.vast.ai/api/v0/instances/123/'
    assert req.get_header('Authorization') == 'Bearer '+key
    assert req.method == method and api.call_args.kwargs['timeout'] > 0
    if method == 'PUT':
        assert json.loads(req.data) == {'state': 'stopped'}
    else:
        assert req.data is None
    assert attempts[-1]['http_status'] == 200 and key not in json.dumps(attempts)


def test_retry_redacts_and_fails_closed(monkeypatch, capsys):
    key = uuid4().hex
    monkeypatch.setenv('VAST_API_KEY', key)
    api = Mock(side_effect=[HTTPError('url', 503, key, {}, None), OSError(key), OSError(key), Response()])
    monkeypatch.setattr(v, 'urlopen', api)
    delays = []
    monkeypatch.setattr(v.time, 'sleep', delays.append)
    events = []
    assert v.vast_request('3', 'stop', events)
    assert delays == [5, 5, 5] and [d['http_status'] for d in events] == [503, None, None, 200]
    assert key not in str(capsys.readouterr())+json.dumps(events)


@pytest.mark.parametrize('mode', ['step1', 'paired40'])
def test_real_launch_dry_run_and_extend(tmp_path, mode):
    args = options(tmp_path, '--mode', mode)
    cards = ['GPU-'+str(uuid4()) for _ in range(4)]
    models = {k: str(tmp_path/k) for k in args.revisions}
    doc = v.manifest(args, cards, 'a'*40, models, {'x': 'pinned'})
    cfg = doc['runtime']
    assert cfg['train_steps'] == (3 if mode == 'step1' else 40)
    assert cfg['export_steps'] == ([] if mode == 'step1' else [40])
    assert cfg['student_key'] == 'r1_7' and cfg['schedule_horizon'] == 100
    assert not cfg['save_checkpoints'] and cfg['overlap_telemetry'] and cfg['selection'] == 'fixed'
    assert cfg['eval_panels'] == ['aime24', 'aime25'] and cfg['eval_repeats'] == 4
    publish_file(args.launch, doc)
    command = v.queue_args(args, cards)
    status = launch.control([*command, '--dry-run'])
    assert status['status'] == 'DRY_RUN' and not args.root.exists()
    if mode == 'paired40':
        publish_file(args.root/'frozen.json', doc)
        publish_file(args.root/'run.json', rd.run_identity(doc))
        extended = options(tmp_path, '--mode', mode, '--resume', '--eval-repeats', '8')
        publish_file(args.launch, v.manifest(extended, cards, 'a'*40, models, {'x': 'pinned'}))
        assert launch.control([*v.queue_args(extended, cards), '--dry-run'])['manifest_id'] == status['manifest_id']
        assert read_json(args.root/'frozen.json')['runtime']['eval_repeats'] == 4


def test_sampling_and_capacity_estimate(tmp_path):
    samples = {}
    v.update_peaks(samples, '0, 1200, 20\n1, 3400, 80')
    v.update_peaks(samples, '0, 2400, 17\n1, 1, 94')
    assert samples['0']['peak_mib'] == 2400 and samples['1']['peak_mib'] == 3400
    assert samples['0']['peak_util_pct'] == 20 and samples['1']['peak_util_pct'] == 94
    args = options(tmp_path, '--eval-tokens', '1000', '--eval-tps-per-gpu', '100')
    for arm in rd.ARMS:
        for i in (1, 2, 3):
            publish_file(args.root/arm/'steps'/f'{i}.json', dict(step=i, wall_s=10*i, host_peak_bytes=133,
                         parent_peak_allocated=12, rollout_peak_reserved=15))
    stats = v.step_stats(args.root)
    assert stats['L0'][1]['host_peak_bytes'] == 133 and stats['D0'][2]['rollout_peak_reserved'] == 15
    costs = v.project(args, stats, 200)
    for n in (4, 8):
        seconds = 200+37*(25+25)+120*n*1000/(4*100)
        assert costs[f'paired40_at{n}_cny'] == pytest.approx(seconds*3.741*7.2/3600)


@pytest.mark.parametrize('failure', ['oom', 'returncode', 'signal', 'success', 'upload_timeout'])
def test_finally_order_and_redaction(tmp_path, monkeypatch, capsys, failure):
    args = options(tmp_path, '--auto-action', 'destroy')
    key, token = uuid4().hex, uuid4().hex
    monkeypatch.setenv('VAST_API_KEY', key)
    monkeypatch.setenv('HF_TOKEN', token)
    monkeypatch.setenv('VAST_CONTAINERLABEL', 'C.42')
    events = []
    def run(opts, receipt):
        events.append('work')
        if failure == 'oom':
            raise RuntimeError('OOM '+key+token)
        if failure == 'signal':
            signal.raise_signal(signal.SIGTERM)
        return 137 if failure == 'returncode' else 0
    def upload(opts):
        events.append('upload')
        assert read_json(opts.receipt)['exit_code'] == {'signal': 143, 'returncode': 137, 'oom': 1}.get(failure, 0)
        if failure == 'upload_timeout':
            raise subprocess.TimeoutExpired(token, 12)
        return True
    def shutdown(instance, action, attempts):
        assert instance == '42'
        assert read_json(args.receipt)['hf_upload_verified'] == (failure != 'upload_timeout')
        events.append(action)
        return True
    monkeypatch.setattr(v, 'work', run)
    monkeypatch.setattr(v, 'upload', upload)
    monkeypatch.setattr(v, 'vast_request', shutdown)
    v.run(args)
    assert events == ['work', 'upload', 'destroy' if failure == 'success' else 'stop']
    saved = str(capsys.readouterr())+args.receipt.read_text()
    assert key not in saved and token not in saved


def test_dry_run_no_power_even_on_error(tmp_path, monkeypatch):
    args = options(tmp_path, '--dry-run', '--auto-action', 'destroy')
    monkeypatch.setattr(v, 'work', Mock(side_effect=OSError()))
    monkeypatch.setattr(v, 'upload', lambda *_: pytest.fail('upload'))
    assert v.run(args) != 0
    assert read_json(args.receipt)['auto_action'] == 'none'


@pytest.mark.parametrize('mode', ['ok', 'bad_hash', 'public', 'missing', 'exports', 'incomplete'])
def test_verified_private_archive(tmp_path, monkeypatch, mode):
    import huggingface_hub as hub
    args = options(tmp_path, *(['--upload-exports'] if mode in ('exports', 'incomplete') else []))
    args.tmp.mkdir(parents=True)
    publish_file(args.receipt, dict(exit_code=0, hf_upload_verified=False))
    publish_file(args.root/'frozen.json', {'student_key': 'r1_7'})
    publish_file(args.root/'D0/steps/2.json', {'step': 2})
    publish_file(args.root/'inputs/train.json', [])
    publish_file(args.root/'evaluation/D0.early.0/abc/graded/block.json', [])
    out = args.root/'exports/D0@40'
    publish_file(out/'0.pt', 'tensor')
    publish_file(out/'manifest.json', {'tensors': [{'sha256': rd.sha(out/'0.pt')}]})
    if mode != 'incomplete':
        publish_file(out/'COMMITTED', {'sha256': rd.sha(out/'manifest.json')})
    monkeypatch.setenv('HF_TOKEN', uuid4().hex)
    remote = {}
    def commit(operations, **kwargs):
        for op in operations:
            data = Path(op.path_or_fileobj).read_bytes()
            sha = hashlib.sha1(f'blob {len(data)}\0'.encode()+data, usedforsecurity=False).hexdigest()
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if op.path_in_repo.endswith('gz') else None
            remote[op.path_in_repo] = SimpleNamespace(path=op.path_in_repo, size=len(data), lfs=lfs,
                                                      blob_id='bad' if mode == 'bad_hash' else sha, data=data)
        return SimpleNamespace(oid='committed')
    def listing(revision, **kwargs):
        assert revision == 'committed'
        return [] if mode == 'missing' else remote.values()
    api = Mock()
    api.repo_info.return_value.private = mode != 'public'
    api.create_commit.side_effect, api.list_repo_tree.side_effect = commit, listing
    monkeypatch.setattr(hub, 'HfApi', Mock(return_value=api))
    if mode not in ('ok', 'exports'):
        with pytest.raises(ValueError):
            v.upload_child(args)
        if mode == 'public':
            assert not remote
        else:
            assert not json.loads(remote['runs/test/vast_run_receipt.json'].data)['hf_upload_verified']
        return
    v.upload_child(args)
    assert json.loads(remote['runs/test/vast_run_receipt.json'].data)['hf_upload_verified'] is True
    assert 'runs/test/frozen.json' in remote
    assert ('runs/test/exports/D0@40/0.pt' in remote) == (mode == 'exports')
    with tarfile.open(args.tmp/'evidence.tar.gz') as archive:
        assert set(archive.getnames()) == {'D0/steps/2.json', 'evaluation/D0.early.0/abc/graded/block.json'}


@pytest.mark.parametrize('dry', [True, False])
def test_preflight_before_queue(tmp_path, monkeypatch, dry):
    args = options(tmp_path, *(['--dry-run'] if dry else []))
    monkeypatch.setenv('VAST_API_KEY', uuid4().hex)
    monkeypatch.setenv('HF_TOKEN', uuid4().hex)
    monkeypatch.setattr(v, 'dependencies', lambda: None)
    monkeypatch.setattr(v, 'hardware', lambda _: dict(cards={i: dict(uuid='GPU-'+str(uuid4())) for i in range(4)}))
    monkeypatch.setattr(v, 'stage_release', lambda _: (tmp_path, 'a'*40))
    monkeypatch.setattr(v.shutil, 'disk_usage', lambda _: SimpleNamespace(free=360*v.GIB))
    seen = []
    def run(cmd, env, **kwargs):
        assert not {'VAST_API_KEY', 'HF_TOKEN'} & env.keys()
        if '-c' in cmd:
            publish_file(args.tmp/'inputs.json', [{k: str(tmp_path/k) for k in args.revisions}, {}])
            seen.append('prepare')
        elif '--require-vllm' in cmd:
            seen.append('preflight')
        else:
            assert '--dry-run' in cmd
            seen.append('dry')
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(v, 'run_queue', lambda *a: seen.append('queue') or 0)
    assert not v.work(args, {})
    assert seen == ['prepare', 'preflight', 'dry'] + ([] if dry else ['queue'])


@pytest.mark.parametrize('state,expected', [('FAILED', 1), ('STOPPED', 1), ('DONE', 0), ('WAITING', 1)])
def test_queue_failure_is_not_completion(tmp_path, monkeypatch, state, expected):
    import psutil
    args = options(tmp_path)
    publish_file(args.root/'status.json', dict(status=state))
    proc = Mock()
    if state in ('FAILED', 'WAITING'):
        if state == 'FAILED':
            publish_file(args.root/'failures/D0.json', {'retry': False})
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired('queue', 2)]*(1 if state == 'FAILED' else 2)+[1]
        monkeypatch.setattr(v.time, 'monotonic', Mock(side_effect=[0, 121]))
        tree = Mock()
        tree.return_value.children.return_value = [Mock()]
        monkeypatch.setattr(psutil, 'Process', tree)
        monkeypatch.setattr(psutil, 'wait_procs', Mock())
    else:
        proc.wait.return_value = proc.poll.return_value = 0
    monkeypatch.setattr(subprocess, 'Popen', Mock(return_value=proc))
    assert v.run_queue(args, ['queue'], tmp_path) == expected
    assert proc.kill.called == (state in ('FAILED', 'WAITING'))


def test_pinned_blind_skywork_and_panel_fields():
    row = dict(prompt=[dict(role='user', content='A valid question')], answer='discard')
    result = v.convert('skywork', [row]*105055, lambda text: None)
    assert len(result) == 1 and set(result[0]) == {'id', 'text'} and result[0]['text'] == 'A valid question'
    panel = v.convert('aime24', [dict(Problem='Q', Answer=i) for i in range(30)], lambda text: None)
    assert panel[2] == dict(id='aime24:2', text='Q', gold='2')


def test_bad_hardware_rejected_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(v, 'smi', lambda _: '0, GPU-'+str(uuid4())+', 75000')
    with pytest.raises(ValueError, match='75 GiB'):
        v.hardware(options(tmp_path))


def test_pinned_model_snapshot_validation(tmp_path, monkeypatch):
    import huggingface_hub as hub
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen2Config
    from w2s.latent_opd.policy_export import schema
    args = options(tmp_path)
    key = 'r1_7'
    snapshot = tmp_path/args.revisions[key]
    cfg = Qwen2Config(num_hidden_layers=1, vocab_size=32, hidden_size=16, intermediate_size=24,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    cfg.save_pretrained(snapshot)
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        publish_file(snapshot/name, {})
    tensors = {name: torch.zeros(slot.shape, device='cpu') for name, slot in schema(cfg).items()}
    save_file(tensors, snapshot/'model.safetensors')
    files = [SimpleNamespace(rfilename=f.name, size=f.stat().st_size, blob_id=v.git_blob_id(f),
                             lfs=SimpleNamespace(sha256=rd.sha(f)) if f.suffix == '.safetensors' else None)
             for f in snapshot.iterdir()]
    files.append(SimpleNamespace(rfilename='optimizer.bin'))
    api = Mock()
    info = SimpleNamespace(sha=snapshot.name, siblings=files)
    api.model_info.return_value = info
    monkeypatch.setattr(hub, 'HfApi', Mock(return_value=api))
    download = Mock(return_value=snapshot)
    monkeypatch.setattr(hub, 'snapshot_download', download)
    assert v.model_path(args, key) == str(snapshot)
    assert 'optimizer.bin' not in download.call_args.kwargs['allow_patterns']
    assert download.call_args.kwargs['revision'] == snapshot.name
    (snapshot/'tokenizer.json').write_bytes(b'[]')
    with pytest.raises(ValueError, match='checksum'):
        v.model_path(args, key)
    info.sha = 'other'
    with pytest.raises(ValueError, match='unpinned'):
        v.model_path(args, key)
