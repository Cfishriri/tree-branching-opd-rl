"""Dedicated Vast runner. Only the small parent owns the power-off credential.

The queue and preparation are disposable children. Never put secrets in CLI arguments,
job JSON, exceptions or training environments. A dry run prepares assets but never powers off.
"""
import argparse
from dataclasses import asdict
import hashlib
from importlib import metadata, util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

REPO = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(REPO))

from w2s.latent_opd import assets, preflight, runtime_data as rd
from w2s.latent_opd.eval_runner import publish_file, read_json
from w2s.latent_opd.spec import MODELS, SINGLE_L0_MODES, Protocol, check_pure_weights

VERSION = 'w2s-latent-opd-r1_7b-r05'
PINS = dict(r1_7='916b56a44061fd5cd7d6a8fb632557ed4f724f60',
            r1_15='530ca3e1ad39d440e182c2e4317aa40f012512fa', justrl='0637e4096c789c67f9eecbe8355e0bdeddede1c2')
GIB = 2**30


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--mode', choices=['step1', 'paired40', 'daily24', *SINGLE_L0_MODES], default='step1')
    p.add_argument('--work-root', type=Path, default=Path('/workspace/w2s_mvp'))
    p.add_argument('--run-id')
    p.add_argument('--source-run-id', help='reuse daily frozen order, plan and local models (default r1_day01)')
    p.add_argument('--warmup-steps', type=int)
    p.add_argument('--pure-latent-lambda', type=float)
    p.add_argument('--pure-latent-kl-alpha', type=float)
    p.add_argument('--total-steps', type=int)
    p.add_argument('--export-steps', type=int, nargs='+')
    p.add_argument('--band-rho', type=float, nargs=3, metavar=('SHALLOW', 'MIDDLE', 'DEEP'))
    p.add_argument('--skip-eval', action='store_true', help='implicit in single-arm modes')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--save-checkpoints', action='store_true')
    p.add_argument('--eval-repeats', type=int, choices=(4, 8), default=4)
    p.add_argument('--auto-action', choices=['stop', 'destroy', 'none'])
    p.add_argument('--fallback-action', choices=['eval_at8', 'stop'], default='eval_at8')
    p.add_argument('--hf-endpoint', help='HTTPS origin for anonymous pinned downloads only')
    p.add_argument('--instance-id')
    p.add_argument('--allow-destroy-on-fail', action='store_true')
    p.add_argument('--no-upload', action='store_true')
    p.add_argument('--upload-exports', action='store_true')
    p.add_argument('--hf-repo', default='Cfishriri/W2S')
    p.add_argument('--upload-timeout', type=int, help='total seconds, default 180 (1800 with exports)')
    p.add_argument('--hourly-usd', type=float)
    p.add_argument('--usd-cny', type=float, default=7.2)
    p.add_argument('--eval-tokens', type=float, default=16000, help='assumed mean tokens per eval answer')
    p.add_argument('--eval-tps-per-gpu', type=float, default=1000, help='assumed aggregate eval tokens/s/card')
    for key, rev in PINS.items():
        p.add_argument('--'+key.replace('_', '-')+'-revision', dest=key, default=rev)
    argv = list(sys.argv[1:] if argv is None else argv)
    a = p.parse_args(argv)
    daily = a.mode == 'daily24'
    pure = a.mode == 'pure_latent_kl'
    if not pure and (a.pure_latent_lambda is not None or a.pure_latent_kl_alpha is not None):
        p.error('pure loss weights require --mode pure_latent_kl')
    if a.mode in SINGLE_L0_MODES:
        if a.auto_action not in (None, 'none') or a.upload_exports or a.instance_id or a.allow_destroy_on_fail:
            p.error('single L0 is local only: no power action, instance or upload')
        a.auto_action, a.no_upload, a.save_checkpoints, a.skip_eval = 'none', True, True, True
        if a.total_steps is None:
            a.total_steps = 30 if pure else 40
        a.export_steps = a.export_steps or [a.total_steps]
        if (not 1 <= a.total_steps <= 100 or max(a.export_steps) != a.total_steps
                or min(a.export_steps) < 1 or len(set(a.export_steps)) != len(a.export_steps)
                or not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', a.source_run_id or 'r1_day01')):
            p.error('invalid steps or source run')
        if pure:
            if a.warmup_steps is not None or a.band_rho is not None:
                p.error('pure_latent_kl does not use a warm schedule or band ratios')
            a.pure_latent_lambda = 30. if a.pure_latent_lambda is None else a.pure_latent_lambda
            a.pure_latent_kl_alpha = 1.5 if a.pure_latent_kl_alpha is None else a.pure_latent_kl_alpha
            try:
                check_pure_weights(a.pure_latent_lambda, a.pure_latent_kl_alpha)
            except ValueError as exc:
                p.error(str(exc))
        else:
            a.warmup_steps = 10 if a.warmup_steps is None else a.warmup_steps
            a.band_rho = a.band_rho or [1., 1.2, 1.2]
            if (not 1 <= a.warmup_steps <= a.total_steps or a.band_rho[0] > 1.
                    or any(not math.isfinite(r) or r < 0 for r in a.band_rho)):
                p.error('invalid warm steps or band ratios')
    elif any(x is not None for x in (a.source_run_id, a.warmup_steps, a.total_steps, a.export_steps, a.band_rho)) or a.skip_eval:
        p.error('single-arm settings require warm_l0_only or pure_latent_kl')
    if a.hf_endpoint and not re.fullmatch(r'https://[A-Za-z0-9.-]+(?::[0-9]{1,5})?/?', a.hf_endpoint):
        p.error('expected HTTPS origin without userinfo, query or path')
    if daily and (a.resume or a.eval_repeats != 4):
        p.error('daily24 controls its own continuation and @4/@8 work list')
    if a.auto_action is None:
        a.auto_action = 'none' if daily else 'stop'
    if a.hourly_usd is None:
        a.hourly_usd = 320/(24*a.usd_cny) if daily and a.usd_cny > 0 else 3.741
    if a.resume and not a.run_id:
        p.error('resume requires --run-id')
    if not a.run_id:
        a.run_id = 'r1_7b_'+a.mode+'_'+time.strftime('%Y%m%d_%H%M%S', time.gmtime())+'_'+uuid4().hex[:6]
        argv.extend(['--run-id', a.run_id])
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', a.run_id):
        p.error('invalid run-id')
    if a.mode == 'step1' and (a.save_checkpoints or a.eval_repeats != 4 or a.resume):
        p.error('step1 is a fresh 3-step capacity check without checkpoints or evaluation')
    if a.no_upload and a.upload_exports:
        p.error('cannot upload exports with --no-upload')
    if a.upload_timeout is None:
        a.upload_timeout = 1800 if a.upload_exports else 180
    if a.upload_timeout <= 0 or not all(math.isfinite(x) and x > 0 for x in (
            a.hourly_usd, a.usd_cny, a.eval_tokens, a.eval_tps_per_gpu)):
        p.error('expected positive finite cost and timeout settings')
    a.revisions = {k: getattr(a, k) for k in PINS}
    if not all(re.fullmatch('[a-f0-9]{40}', v) for v in a.revisions.values()):
        p.error('model revisions must be pinned 40-character commits')
    a.argv = argv
    a.work_root = a.work_root.resolve()
    if Path('/tmp') in (a.work_root, *a.work_root.parents):
        p.error('work root must be on persistent workspace storage')
    a.root = a.work_root/'runs'/a.run_id
    a.control = a.work_root/'control'/a.run_id
    a.launch = a.control/f'launch_r1_7b_{a.mode}.json'
    a.receipt = a.control/('dry-run' if a.dry_run else 'final')/'vast_run_receipt.json'
    a.log = a.work_root/'logs'/(a.run_id+'.log')
    a.tmp = a.work_root/'tmp'/a.run_id
    return a


def instance_id(explicit=None):
    value = explicit if explicit is not None else os.environ.get('VAST_CONTAINERLABEL') or os.environ.get('CONTAINER_ID')
    match = re.fullmatch(r'(?:C\.)?([1-9][0-9]*)', str(value))
    if not match:
        raise ValueError('need a valid Vast instance ID')
    return match[1]


def action_for(a, code, verified):
    if a.dry_run:
        return 'none'
    if a.auto_action == 'destroy' and not (verified is True and (code == 0 or a.allow_destroy_on_fail)):
        return 'stop'
    return a.auto_action


def vast_request(instance, action, attempts):
    if action not in ('stop', 'destroy'):
        raise ValueError('unexpected power action')
    url = f'https://console.vast.ai/api/v0/instances/{instance_id(instance)}/'
    for attempt in range(4):  # one attempt + three retries
        if attempt:
            time.sleep(5)
        status, ok = None, False
        try:
            req = Request(url, method='DELETE' if action == 'destroy' else 'PUT',
                          data=None if action == 'destroy' else b'{"state":"stopped"}',
                          headers={'Content-Type': 'application/json'})
            req.add_unredirected_header('Authorization', 'Bearer '+os.environ['VAST_API_KEY'])
            with urlopen(req, timeout=10) as response:
                status = response.status
                ok = 200 <= status < 300 and json.loads(response.read()).get('success') is True
        except HTTPError as exc:
            status = exc.code
        except Exception:
            pass  # never log request objects, headers or server error text
        attempts.append(dict(action=action, http_status=status, accepted=ok))
        if ok:
            return True
    return False


def child_env(*, upload=False):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               VLLM_USE_FLASHINFER_SAMPLER='0', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    env.pop('VAST_API_KEY', None)
    if upload:
        env.pop('HF_ENDPOINT', None)  # Never send the private upload credential to a mirror.
    if not upload:
        env.pop('HF_TOKEN', None)
    elif util.find_spec('hf_transfer') is None:
        env['HF_HUB_ENABLE_HF_TRANSFER'] = '0'  # still archive dependency errors
    return env


def smi(fields):
    return subprocess.check_output(['nvidia-smi', '--query-gpu='+fields, '--format=csv,noheader,nounits'],
                                   timeout=8, text=True, env=child_env(), stderr=subprocess.DEVNULL)


def hardware(a):
    cards = {}
    for line in smi('index,uuid,memory.total').splitlines():
        index, card, mib = map(str.strip, line.split(','))
        if not card.startswith('GPU-') or str(UUID(card[4:])) != card[4:] or int(mib) < 75*1024:
            raise ValueError('need full GPUs with at least 75 GiB')
        cards[int(index)] = dict(uuid=card, total_mib=int(mib))
    if set(cards) != set(range(4)) or len({c['uuid'] for c in cards.values()}) != 4:
        raise ValueError('need exactly four unique full GPUs')
    mem = {line.split(':')[0]: int(line.split()[1])//2**20 for line in Path('/proc/meminfo').read_text().splitlines()
           if line.startswith(('MemTotal:', 'MemAvailable:'))}
    limits = Path('/sys/fs/cgroup/memory.max')
    if limits.is_file() and limits.read_text().strip().isdigit():
        mem['cgroup'] = int(limits.read_text())//GIB
    result = dict(hostname=socket.gethostname(), cards=cards, ram_gib=mem,
                  disk_free_gib=shutil.disk_usage(a.work_root).free//GIB,
                  shm_free_gib=shutil.disk_usage('/dev/shm').free//GIB)
    print('Hardware:', result, flush=True)
    if min(mem.values()) < 108 or result['shm_free_gib'] < 16 or result['disk_free_gib'] < 32:
        raise ValueError('insufficient host, shared-memory or staging capacity')
    return result


def update_peaks(peaks, csv):
    for line in csv.splitlines():
        idx, used, util_pct = map(int, line.split(','))
        rec = peaks.setdefault(str(idx), dict(peak_mib=0, peak_util_pct=0, samples=0))
        rec.update(peak_mib=max(rec['peak_mib'], used), peak_util_pct=max(rec['peak_util_pct'], util_pct),
                   samples=rec['samples']+1)


def monitor(done, receipt):
    while not done.is_set():
        try:
            update_peaks(receipt['gpu_peaks'], smi('index,memory.used,utilization.gpu'))
            if receipt['mode'] == 'daily24':
                mem = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                       if line.startswith(('MemTotal:', 'MemAvailable:'))}
                used = (mem['MemTotal']-mem['MemAvailable'])*1024
                receipt['host_peak_bytes'] = max(receipt.get('host_peak_bytes', 0), used)
        except (OSError, ValueError, subprocess.SubprocessError):
            receipt['sample_errors'] += 1
        done.wait(5)


def step_stats(root, arms=rd.ARMS):
    stats = {arm: [] for arm in arms}
    for arm in stats:
        for path in sorted((root/arm/'steps').glob('*.json'), key=lambda p: int(p.stem)):
            row = read_json(path)
            stats[arm].append({k: v for k, v in row.items() if k in ('step', 'host_peak_bytes', 'wall_s')
                               or k.startswith(('parent_peak_', 'rollout_peak_'))})
    return stats


def project(a, steps, elapsed):
    # Retain measured single-run setup, calibration and both expensive first steps once.
    result = dict(assumed_tokens=a.eval_tokens, assumed_tps_per_gpu=a.eval_tps_per_gpu,
                  includes_export_and_upload_overhead=False)
    extra = 0.
    for arm in rd.ARMS:
        rows = {x['step']: x['wall_s'] for x in steps[arm]}
        if not {1, 2, 3} <= rows.keys():
            return dict(result, insufficient_steps=True)
        extra += 37*(rows[2]+rows[3])/2
    for n in (4, 8):
        evaluation = 2*60*n*a.eval_tokens/(4*a.eval_tps_per_gpu)
        result[f'paired40_at{n}_cny'] = (elapsed+extra+evaluation)*a.hourly_usd*a.usd_cny/3600
    return result


def manifest(a, cards, sha, models, revisions):
    paired = a.mode != 'step1'
    cfg = dict(project_root=str(a.work_root), hostname=socket.gethostname(), shared_root='/dev/shm/w2s_'+a.run_id,
               code_sha=sha, disk_gib=324 if a.save_checkpoints else (96 if paired else 64), ram_gib=108,
               models=models, model_revisions=a.revisions, skywork=str(a.work_root/'data/skywork.json'),
               panels={k: str(a.work_root/'data'/(k+'.json')) for k in assets.PANEL_SIZES}, revisions=revisions,
               student_key='r1_7', train_gpus=4, train_steps=40 if paired else 3, export_steps=[40] if paired else [],
               save_checkpoints=a.save_checkpoints, checkpoint_every=20, selection='fixed', competence_gate='none',
               dynamic_align_rho=.7, dynamic_align_probe_q=64, dynamic_align_schedule='cosine_m2', schedule_horizon=100,
               dynamic_align_band_telemetry=True, overlap_telemetry=True, rollout_kv_gib=6.5, rollout_max_num_seqs=32,
               eval_teachers=False, eval_panels=['aime24', 'aime25'], eval_repeats=a.eval_repeats,
               eval_block_order='panel_round_robin', sharded_early_eval=4)
    if a.mode in SINGLE_L0_MODES:
        cfg.update(mode=a.mode, source_run_id=a.source_run_id or 'r1_day01', train_steps=a.total_steps,
                   export_steps=a.export_steps,
                   checkpoint_every=a.total_steps, dynamic_align_rho=None, dynamic_align_schedule=None,
                   schedule_horizon=None, dynamic_align_band_telemetry=False, overlap_telemetry=False,
                   sharded_early_eval=False, disk_gib=202+16*len(a.export_steps))
        if a.mode == 'pure_latent_kl':
            cfg.update(pure_latent_lambda=a.pure_latent_lambda, pure_latent_kl_alpha=a.pure_latent_kl_alpha)
        else:
            cfg.update(relation_stop_step=a.warmup_steps, band_rho=a.band_rho)
    if a.mode == 'daily24':
        cfg.update(disk_gib=640, save_checkpoints=True, keep_checkpoint_steps=[40], early_eval_step=40)
        cfg = rd.daily_config(cfg, 'train40')
    return dict(runtime=cfg, run_id=a.run_id, run_dir=str(a.root), protocol=asdict(Protocol()),
                cluster_mode='dedicated', tier='A', authorized_gpus=cards)


def queue_args(a, cards):
    return ['launch', '--protocol', str(a.launch), '--cluster-mode', 'dedicated', '--tier', 'A',
            '--gpus', ','.join(cards)] + (['--resume'] if a.resume else [])


def stage_release(a):
    env = child_env()
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True, env=env).strip()
    manifest_doc = preflight.build_release_manifest(REPO, version=VERSION, git_sha=sha)
    files = [*manifest_doc['files'], 'scripts/vast_r1_7b_runner.py', 'scripts/w2s_latent_opd_colab.py']
    subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *files],
                   cwd=REPO, env=env, check=True)
    tracked = subprocess.check_output(['git', 'ls-files', '--', *files], cwd=REPO, env=env, text=True)
    if set(tracked.splitlines()) != set(files):
        raise ValueError('untracked release files')
    release = a.work_root/'releases'/(VERSION+'-'+sha)
    if not release.exists():
        stage = release.with_name(release.name+'.'+uuid4().hex+'.part')
        for key in manifest_doc['files']:
            dst = stage/key
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO/key, dst)
        publish_file(stage/'release.json', manifest_doc)
        stage.rename(release)
    if read_json(release/'release.json') != manifest_doc:
        raise ValueError('conflicting launch release')
    return release, sha


def git_blob_id(path):
    with path.open('rb') as f:
        digest = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode(), usedforsecurity=False)
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def model_path(a, key):
    from huggingface_hub import HfApi, snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig
    from w2s.latent_opd.policy_export import schema
    repo, revision = MODELS[key].repo, a.revisions[key]
    info = HfApi(token=False).model_info(repo, revision=revision, files_metadata=True, timeout=30)
    if info.sha != revision:
        raise ValueError('unpinned model revision')
    allowed = {'config.json', 'generation_config.json', 'model.safetensors.index.json', 'tokenizer.json',
               'tokenizer_config.json', 'added_tokens.json', 'special_tokens_map.json', 'chat_template.jinja',
               'vocab.json', 'merges.txt', 'tokenizer.model'}
    files = {s.rfilename: s for s in info.siblings if s.rfilename in allowed or
             re.fullmatch(r'model(-[0-9]+-of-[0-9]+)?\.safetensors', s.rfilename)}
    if not {'config.json', 'tokenizer.json', 'tokenizer_config.json'} <= files.keys():
        raise ValueError('missing model configuration or tokenizer')
    folder = Path(snapshot_download(repo, revision=revision, allow_patterns=list(files), token=False,
                                    cache_dir=str(a.work_root/'models')))
    if folder.name != revision:
        raise ValueError('wrong snapshot')
    weights = set()
    for name, expected in files.items():
        file = folder/name
        if file.stat().st_size != expected.size:
            raise ValueError('incomplete snapshot: '+key+'/'+name)
        if (rd.sha(file) != expected.lfs.sha256 if expected.lfs else git_blob_id(file) != expected.blob_id):
            raise ValueError('bad model checksum: '+key+'/'+name)
        if name.endswith('.safetensors'):
            weights.add(name)
    index = folder/'model.safetensors.index.json'
    if (set(read_json(index)['weight_map'].values()) if index.exists() else {'model.safetensors'}) != weights:
        raise ValueError('incomplete model shard set')
    expected = schema(AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False))
    for name in weights:  # inspect only metadata, no model allocation
        with safe_open(folder/name, framework='pt', device='cpu') as f:
            for tensor in f.keys():
                if tensor not in expected or tuple(f.get_slice(tensor).get_shape()) != expected.pop(tensor).shape:
                    raise ValueError('unexpected tensor/shape in '+key)
    if expected:
        raise ValueError('missing tensors in '+key)
    return str(folder)


def convert(name, raw, validate):
    # Same immutable input IDs, leakage rules and question ordering as the Colab contract.
    if name != 'skywork':
        records = []
        for i, x in enumerate(raw):
            idx = x.get('problem_idx', i)
            uid = {'hmmt_feb26': f'hmmt26:{idx}', 'hmmt_nov25': f'hmmt_nov25-{idx}'}.get(name, f'{name}:{idx}')
            text = (x.get('problem') or x['Problem']).strip()
            validate(text)
            records.append(dict(id=uid, text=text, gold=str(x['Answer'] if 'Answer' in x else x['answer']).strip()))
        if len(records) != assets.PANEL_SIZES[name] or len({r['id'] for r in records}) != len(records):
            raise ValueError('wrong panel: '+name)
        return records
    if len(raw) != 105055:
        raise ValueError('unexpected Skywork revision')
    train = {}
    for x in raw:
        turns = x['prompt']
        if len(turns) != 1 or turns[0]['role'] != 'user':
            continue
        text = turns[0]['content'].strip()
        try:
            uid = hashlib.sha256(assets.normalized(text).encode()).hexdigest()
            if uid in train:
                continue
            row = assets._blind(dict(id=uid, text=text))
            validate(text)
        except ValueError:
            continue
        train[uid] = row
    return [train[uid] for uid in sorted(train)]


def prepare_data(a, spaces):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from scripts.w2s_latent_opd_colab import DATA
    from w2s.latent_opd.grade import audit_gold_panels
    from w2s.latent_opd.tokens import render, common_boundaries
    folder = a.work_root/'data'
    revisions = {k: rev for k, (_, rev, _) in DATA.items()}
    identity = dict(revisions=revisions, models=a.revisions, protocol=asdict(Protocol()))
    binding = rd.fingerprint('vast-inputs-v1', identity)
    metadata_file = folder/'sources.json'
    cached = read_json(metadata_file) if metadata_file.is_file() else {}
    hashes = {}

    def validate(text):
        prompts = [render(space, text) for space in spaces]
        common_boundaries(*prompts)
        if max(len(p.ids) for p in prompts) > Protocol.prompt_cap:
            raise ValueError('prompt too long')

    for name, (repo, revision, file) in DATA.items():
        path = folder/(name+'.json')
        if not (cached.get('binding') == binding and cached.get('revisions') == revisions and path.is_file()
                and cached['sha256'].get(name) == rd.sha(path)):
            src = Path(hf_hub_download(repo, file, repo_type='dataset', revision=revision, token=False,
                                        cache_dir=str(a.work_root/'datasets')))
            if not any(p.name == revision and p.parent.name == 'snapshots' for p in src.parents):
                raise ValueError('unexpected dataset snapshot')
            rows = pq.read_table(src, columns=['prompt'] if name == 'skywork' else None).to_pylist()
            publish_file(path, convert(name, rows, validate))
            del rows
        hashes[name] = rd.sha(path)
    audit_gold_panels({k: [r['gold'] for r in read_json(folder/(k+'.json'))] for k in assets.PANEL_SIZES})
    publish_file(metadata_file, dict(binding=binding, revisions=revisions, sha256=hashes))
    return revisions


def prepare(a):
    from w2s.latent_opd.worker_entry import _spaces
    models = {}
    for key in a.revisions:
        print('Checking model:', key, flush=True)
        models[key] = model_path(a, key)
    print('Binding native R1 actions; checking datasets', flush=True)
    revisions = prepare_data(a, _spaces(dict(student_key='r1_7', models=models)))
    return models, revisions


def dependencies():
    required = ('torch', 'vllm', 'transformers', 'pyarrow', 'huggingface_hub', 'hf_transfer', 'pynvml',
                'safetensors', 'setproctitle', 'psutil', 'scipy', 'sympy')
    missing = [m for m in required if util.find_spec(m) is None]
    if missing or not shutil.which('ninja'):
        print('Missing dependencies:', missing, 'ninja:', bool(shutil.which('ninja')), flush=True)
        print('Add missing extras only (hf_transfer, pyarrow, nvidia-ml-py for pynvml, setproctitle, ninja); '
              'use a prebuilt torch/vLLM image.', flush=True)
        raise ImportError('missing dependencies')
    if metadata.version('vllm') != '0.11.0':
        print('Runtime requires vllm==0.11.0', flush=True)
        raise ValueError('wrong vLLM version')


def run_queue(a, cmd, release):
    # This dedicated rental must not start another arm after an OOM. Worker sessions
    # are independent of the supervisor's process group, so scope cleanup to its tree.
    import psutil
    proc = subprocess.Popen(cmd, cwd=release, env=child_env())
    waiting_since = None
    try:
        while True:
            try:
                code = proc.wait(timeout=2)
                break
            except subprocess.TimeoutExpired:
                status = a.root/'status.json'
                state = read_json(status) if status.is_file() else {}
                if state.get('failed') or any((a.root/'failures').glob('*.json')):
                    print('Worker failed; aborting dedicated queue', flush=True)
                    return 1
                # Only idle WAITING counts, never a long healthy training/prepare step.
                if state.get('status') != 'WAITING':
                    waiting_since = None
                elif waiting_since is None:
                    waiting_since = time.monotonic()
                elif time.monotonic()-waiting_since >= 120:
                    print('No active tasks on dedicated rental; aborting idle queue', flush=True)
                    return 1
    finally:
        if proc.poll() is None:
            try:
                children = psutil.Process(proc.pid).children(recursive=True)
            except psutil.Error:
                children = []
            proc.kill()
            proc.wait()
            for child in children:
                try:
                    child.kill()
                except psutil.Error:
                    pass
            psutil.wait_procs(children, timeout=3)
    if code:
        return code if code > 0 else 128-code
    status = read_json(a.root/'status.json')
    return int(status['status'] != 'DONE' or bool(status.get('failed')) or bool(status.get('stop')))


def warm_manifest(a, cards, sha):
    source = a.work_root/'runs'/(a.source_run_id or 'r1_day01')
    if a.root == source:
        raise ValueError('warm run must not overwrite its source')
    old = read_json(source/'frozen.json')['runtime']
    doc = manifest(a, cards, sha, old['models'], old['revisions'])
    cfg = doc['runtime']
    rd.validate_runtime(cfg)
    cfg['source_files'] = rd.warm_inputs(cfg, Protocol())
    if any(not (Path(model)/'config.json').is_file() for model in cfg['models'].values()):
        raise ValueError('missing frozen local models')
    return doc


def warm_dry_run(a):
    # No lock, directories, downloads, NVML or GPU queries. Explicit source requires audited inputs.
    from w2s.latent_opd.scheduler import warm_tasks
    cards = ['GPU-'+str(i) for i in range(4)]
    checked = bool(a.source_run_id or (a.work_root/'runs/r1_day01/frozen.json').is_file())
    if checked:
        doc = warm_manifest(a, cards, '0'*40)
    else:
        doc = manifest(a, cards, '0'*40, dict.fromkeys(PINS, 'offline'), {})
    cfg = doc['runtime']
    rd.validate_runtime(cfg)
    if a.resume:
        frozen = read_json(a.root/'frozen.json')
        current = warm_manifest(a, frozen['authorized_gpus'], frozen['runtime']['code_sha'])
        rd.check_resume(a.root, json.loads(json.dumps(current)), dry_run=True)
    elif a.root.exists():
        raise ValueError('warm run directory already exists')
    print(json.dumps(dict(status='DRY_RUN', mode=a.mode, tasks=[t.key for t in warm_tasks(cfg)],
                          source_checked=checked, train_steps=a.total_steps, export_steps=a.export_steps,
                          **{k: cfg[k] for k in ('pure_latent_lambda', 'pure_latent_kl_alpha',
                                                 'relation_stop_step', 'band_rho') if k in cfg},
                          skip_eval=True, run_started=False,
                          cuda_initialized=False, nvml_queried=False, auto_action=a.auto_action)))
    return 0


def work(a, receipt):
    dependencies()
    receipt['hardware'] = hardware(a)
    cards = [receipt['hardware']['cards'][i]['uuid'] for i in range(4)]
    release, sha = stage_release(a)
    receipt['code_sha'] = sha
    if a.mode in SINGLE_L0_MODES:
        doc = warm_manifest(a, cards, sha)
        if not a.resume and shutil.disk_usage(a.work_root).free < doc['runtime']['disk_gib']*GIB:
            raise ValueError('insufficient disk for warm checkpoint and exports')
        return launch_checked(a, release, doc)
    # Keep HF clients and the large CPU preprocessing heap out of the power-off parent.
    subprocess.run([sys.executable, '-B', '-u', '-c',
                    'from scripts.vast_r1_7b_runner import *; a=parse(); publish_file(a.tmp/"inputs.json", prepare(a))',
                    *a.argv], cwd=REPO, env=child_env(), check=True, timeout=5400)
    models, revisions = read_json(a.tmp/'inputs.json')
    doc = manifest(a, cards, sha, models, revisions)
    if not a.resume and shutil.disk_usage(a.work_root).free < doc['runtime']['disk_gib']*GIB:
        raise ValueError('insufficient disk after model preparation')
    if a.mode == 'daily24':
        return daily_queue(a, receipt, release, doc)
    return launch_checked(a, release, doc)


def launch_checked(a, release, doc, *, validate_only=False):
    cards = doc['authorized_gpus']
    publish_file(a.launch, doc)
    pre = [sys.executable, '-B', 'scripts/w2s_latent_opd_preflight.py', '--release-root', str(release),
           '--manifest', str(release/'release.json'), '--protocol', str(a.launch), '--require-vllm', '--json']
    subprocess.run(pre, cwd=release, env=child_env(), check=True, timeout=180)
    cmd = [sys.executable, '-B', '-u', 'scripts/w2s_latent_opd_queue.py', *queue_args(a, cards)]
    subprocess.run([*cmd, '--dry-run'], cwd=release, env=child_env(), check=True, timeout=60)
    if a.dry_run or validate_only:
        return 0
    return run_queue(a, cmd, release)


def capacity_check(root, peaks, host_peak=0):
    stats = step_stats(root)
    if set(peaks) != set('0123') or any(not x['samples'] for x in peaks.values()):
        raise ValueError('incomplete capacity telemetry')
    for rows in stats.values():
        if [r['step'] for r in rows] != [1, 2, 3]:
            raise ValueError('incomplete capacity run')
        for r in rows:
            if not all(math.isfinite(r[k]) and r[k] > 0 for k in ('wall_s', 'host_peak_bytes')):
                raise ValueError('invalid capacity measurement')
    host = max(host_peak, max(row['host_peak_bytes'] for rows in stats.values() for row in rows))
    peak = max(x['peak_mib'] for x in peaks.values())
    return dict(steps=stats, gpu_peaks={k: dict(v) for k, v in peaks.items()}, host_peak_bytes=host,
                passed=peak <= 78*1024 and host <= 116*GIB)


def eval_verdict(root, repeats):
    # Reconcile against the immutable requests, not glob counts or potentially stale @4 summaries.
    from w2s.latent_opd import eval_runner as ev
    arms = {}
    for arm in rd.ARMS:
        grades = {}
        for task in rd.early_shards(4, arm):
            if not rd.verified(root, task):
                raise ValueError('missing graded shard '+task)
            manifest = rd.eval_manifest(root, task, Protocol())
            folder = root/'evaluation'/task
            marks = ev.reconcile_marks(folder, manifest)
            if not marks['exported'] or len(marks['graded']) != len(manifest.blocks):
                raise ValueError('incomplete grades')
            for block in manifest.blocks:
                for row in read_json(ev._path(folder, manifest, block, 'graded'))['records']:
                    key = tuple(row[k] for k in ('panel', 'qid', 'rep', 'seed'))
                    if key in grades or type(row['truncated']) is not bool:
                        raise ValueError('duplicate or invalid grade')
                    grades[key] = row
        arms[arm] = grades
    total = 60*repeats
    if len(arms['D0']) != total or arms['D0'].keys() != arms['L0'].keys():
        raise ValueError('incomplete or unpaired daily evaluation')
    result = dict(total_per_arm=total, repeats=repeats)
    for arm, rows in arms.items():
        result[arm] = {k: sum(r[k] for r in rows.values()) for k in ('correct', 'truncated')}
    for k in ('correct', 'truncated'):
        result[k+'_delta_pp'] = 100*(result['L0'][k]-result['D0'][k])/total
    return result


def stage4_action(a, verdict):
    override = a.work_root/'STAGE4_OVERRIDE.txt'
    if override.is_file():
        action = override.read_text(encoding='utf-8-sig').strip()
        if action not in ('continue_100', 'eval_at8', 'stop'):
            raise ValueError('invalid stage 4 override')
        return action
    score, trunc = verdict['correct_delta_pp'], verdict['truncated_delta_pp']
    return 'continue_100' if score > -3 and (trunc < 3 or score > 0) else a.fallback_action


def daily_queue(a, receipt, release, doc):
    from copy import copy
    cap = copy(a)
    cap.run_id += '_cap'
    cap.mode, cap.save_checkpoints = 'step1', False
    cap.root, cap.launch = a.root.with_name(cap.run_id), a.control/'launch_r1_7b_capacity.json'
    if cap.root.exists():
        raise ValueError('capacity run already exists')
    cfg = doc['runtime']
    cap_doc = manifest(cap, doc['authorized_gpus'], cfg['code_sha'], cfg['models'], cfg['revisions'])
    stages = a.control/'stages'
    started = time.monotonic()
    receipt['stages'] = {}
    last_backup = 0

    def record(name, **fields):
        nonlocal last_backup
        row = dict(stage=name, elapsed_s=time.monotonic()-started, **fields)
        publish_file(stages/(name+'.json'), row)
        receipt['stages'][name] = row
        print('Daily stage:', name, 'receipt:', stages/(name+'.json'), flush=True)
        if not a.no_upload and os.environ.get('HF_TOKEN') and not name.startswith('stage4'):
            # Intermediate archives never transfer large exports; finalization handles them once.
            interim = copy(a)
            interim.argv = [x for x in a.argv if x != '--upload-exports']
            interim.upload_timeout = min(a.upload_timeout, 180)
            cutoff = time.time_ns()
            publish_file(a.receipt, dict(receipt, exit_code=None, in_progress=True,
                                         delta_stage=name, since_ns=last_backup))
            try:
                row['backup_verified'] = upload(interim)
            except Exception:
                row['backup_verified'] = False
            if row['backup_verified']:
                last_backup = cutoff
            else:
                print('WARNING: stage backup not verified; retaining local evidence', flush=True)
            publish_file(stages/(name+'.json'), row)

    def launch_phase(phase):
        job = copy(a)
        job.resume = phase != 'train40'
        return launch_checked(job, release, dict(doc, runtime=rd.daily_config(cfg, phase)))

    launch_checked(a, release, doc, validate_only=True)
    launch_checked(cap, release, cap_doc, validate_only=True)
    if a.dry_run:
        return 0
    record('stage0_ready', code_sha=cfg['code_sha'])
    code = launch_checked(cap, release, cap_doc)
    if code:
        record('stage1_capacity', exit_code=code, passed=False, steps=step_stats(cap.root))
        return code
    check = capacity_check(cap.root, receipt['gpu_peaks'], receipt.get('host_peak_bytes', 0))
    record('stage1_capacity', **check)
    if not check['passed']:
        return 1
    code = launch_phase('train40')
    record('stage2_train40', exit_code=code)
    if code:
        return code
    code = launch_phase('eval4')
    if code:
        record('stage3_failed', exit_code=code)
        return code
    record('stage3_at4_verdict', **eval_verdict(a.root, 4))
    action = stage4_action(a, read_json(stages/'stage3_at4_verdict.json'))
    publish_file(stages/'stage4_decision.json', dict(action=action))
    print('Daily stage 4:', action, flush=True)
    if action == 'continue_100':
        code = launch_phase('train100')
    elif action == 'eval_at8':
        code = launch_phase('eval8')
    extra = eval_verdict(a.root, 8) if not code and action == 'eval_at8' else {}
    record('stage4_result', action=action, exit_code=code, **extra)
    return code


def archive(a):
    """Only allowlisted evidence, not training inputs, HF caches, environments or temporary files."""
    # Intermediate deltas advance only after remote verification. Final evidence is self-contained.
    state = read_json(a.receipt) if a.mode == 'daily24' else {}
    since = state.get('since_ns', 0)
    path = a.tmp/(state['delta_stage']+'.tar.gz' if state.get('in_progress') else 'evidence.tar.gz')
    patterns = ('*.log', 'events.jsonl', 'status.json', 'run.json', 'plan4.json', 'scale4.json', 'failures/*.json',
                'receipts/*.json', '*/steps/*.json', '*/audit/*.json', '*/progress.json', 'reports/**/*.json', 'reports/**/*.md',
                'evaluation/*/marks.json', 'evaluation/*/progress.json', 'evaluation/*/*/graded/*.json')
    roots = [a.root]
    if a.mode == 'daily24':
        roots.append(a.root.with_name(a.run_id+'_cap'))
    with tarfile.open(path, 'w:gz', compresslevel=2) as tar:
        if a.log.is_file() and not a.log.is_symlink():
            tar.add(a.log, arcname='runner.log', recursive=False)
        for root in roots:
            for pattern in patterns:
                for item in root.glob(pattern):
                    if item.is_file() and item.resolve() == item and item.stat().st_mtime_ns >= since:
                        prefix = '' if root == a.root else 'capacity/'
                        tar.add(item, arcname=prefix+item.relative_to(root).as_posix(), recursive=False)
    files = {'vast_run_receipt.json': a.receipt, path.name: path}
    if a.mode == 'daily24':
        for item in (a.control/'stages').glob('*.json'):
            files['stages/'+item.name] = item
        if (roots[1]/'frozen.json').is_file():
            files['capacity/frozen.json'] = roots[1]/'frozen.json'
    for item in (a.launch, a.root/'frozen.json'):
        if item.is_file() and item.resolve() == item:
            files[item.name] = item
    return files


def commit_verified(api, repo, prefix, files):
    """Read the *returned commit*, not a possibly stale main listing; verify size and content ID."""
    from huggingface_hub import CommitOperationAdd
    ops = [CommitOperationAdd(path_in_repo=prefix+'/'+name, path_or_fileobj=str(path))
           for name, path in files.items()]
    kwargs = dict(repo_id=repo, repo_type='dataset')
    for i in range(0, len(ops), 50):
        result = api.create_commit(**kwargs, operations=ops[i:i+50], commit_message='Archive '+prefix)
    remote = {x.path: x for x in api.list_repo_tree(**kwargs, path_in_repo=prefix, revision=result.oid,
                                                    recursive=True) if hasattr(x, 'size')}
    for op in ops:
        obj = remote.get(op.path_in_repo)
        if not obj or obj.size != op.upload_info.size:
            raise ValueError('missing or partial remote file')
        if obj.lfs:
            match = obj.lfs.sha256 == op.upload_info.sha256.hex()
        else:
            match = obj.blob_id == git_blob_id(Path(op.path_or_fileobj))
        if not match:
            raise ValueError('remote checksum mismatch')
    return result.oid


def upload_child(a):
    from huggingface_hub import HfApi
    api = HfApi(endpoint='https://huggingface.co', token=os.environ['HF_TOKEN'])
    if api.repo_info(repo_id=a.hf_repo, repo_type='dataset').private is not True:
        raise ValueError('refusing a public destination')
    prefix = 'runs/'+a.run_id
    files = archive(a)
    commit = commit_verified(api, a.hf_repo, prefix, files)
    if a.upload_exports and (a.root/'exports').is_dir():
        exports = {}
        for path in (a.root/'exports').iterdir():
            manifest_file = path/'manifest.json'
            if (path.name.endswith('.part') or path.resolve() != path or not (path/'COMMITTED').is_file()
                    or read_json(path/'COMMITTED')['sha256'] != rd.sha(manifest_file)):
                raise ValueError('uncommitted exports')
            tensors = read_json(manifest_file)['tensors']
            names = {'manifest.json', 'COMMITTED'} | {f'{i}.pt' for i in range(len(tensors))}
            if not tensors or names != {file.name for file in path.iterdir()}:
                raise ValueError('incomplete exports')
            for name in sorted(names):
                x = path/name
                if x.is_symlink() or not x.is_file():
                    raise ValueError('invalid export')
                exports[x.relative_to(a.root).as_posix()] = x
        if not exports:
            raise ValueError('empty exports')
        commit = commit_verified(api, a.hf_repo, prefix, exports)
    # Do not claim the power request was accepted in a receipt written *before* that request.
    verified = a.tmp/'verified.json'
    publish_file(verified, dict(read_json(a.receipt), hf_upload_verified=True, evidence_commit=commit))
    commit_verified(api, a.hf_repo, prefix, {'vast_run_receipt.json': verified})


def upload(a):
    # A stalled network, a Hub SDK retry loop or a broken optional dependency cannot hold the rental forever.
    child = subprocess.run([sys.executable, '-B', '-c',
                            'from scripts.vast_r1_7b_runner import parse, upload_child; upload_child(parse())', *a.argv],
                           cwd=REPO, env=child_env(upload=True), timeout=a.upload_timeout,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return child.returncode == 0


def store(a, receipt, start):
    elapsed = time.monotonic()-start
    usd = elapsed*a.hourly_usd/3600
    receipt.update(wall_s=elapsed, estimated_usd=usd, estimated_cny=usd*a.usd_cny)
    try:
        publish_file(a.receipt, receipt)
        if a.root.is_dir() and not a.dry_run:
            publish_file(a.root/a.receipt.name, receipt)
        return True
    except Exception:
        print('WARNING: receipt not persisted', flush=True)
        return False


def finalize(a, instance, receipt, start):
    code = receipt['exit_code']
    try:
        receipt['steps'] = step_stats(a.root, ('L0',)) if a.mode in SINGLE_L0_MODES else step_stats(a.root)
        if a.mode == 'step1' and not a.dry_run:
            receipt['projection'] = project(a, receipt['steps'], time.monotonic()-start)
    except Exception as exc:
        receipt['metrics_error'] = type(exc).__name__
    try:
        stored = store(a, receipt, start)
        if not a.dry_run and not a.no_upload and os.environ.get('HF_TOKEN'):
            print('Archiving private run evidence before power action', flush=True)
            receipt['hf_upload_verified'] = upload(a) is True and stored
            if not receipt['hf_upload_verified']:
                print('WARNING: archive not verified; retaining instance disk', flush=True)
    except Exception as exc:
        receipt['upload_error'] = type(exc).__name__
        print('WARNING: private archive failed:', receipt['upload_error'], flush=True)
    finally:
        action = action_for(a, code, receipt['hf_upload_verified'])
        receipt['auto_action'] = action
        store(a, receipt, start)
        if action != 'none':
            attempts = receipt['power_attempts']
            accepted = vast_request(instance, action, attempts)
            if not accepted and action == 'destroy':
                receipt['auto_action'] = 'stop'
                accepted = vast_request(instance, 'stop', attempts)
            receipt['power_accepted'] = accepted
            store(a, receipt, start)
            if not accepted:
                print('URGENT: power request failed; stop the instance in the Vast console now!', flush=True)
                return code or 2
    return code


def run(a):
    instance = None
    if not a.dry_run and a.auto_action != 'none':
        instance = instance_id(a.instance_id)
        if not os.environ.get('VAST_API_KEY'):
            raise ValueError('automatic shutdown requires a runtime key')
    start = time.monotonic()
    receipt = dict(run_id=a.run_id, mode=a.mode, dry_run=a.dry_run, hourly_usd=a.hourly_usd, usd_cny=a.usd_cny,
                   eval_repeats=a.eval_repeats, upload_exports=a.upload_exports, sample_interval_s=5,
                   exit_code=1, hf_upload_verified=False, gpu_peaks={}, sample_errors=0,
                   power_attempts=[], requested_action=a.auto_action, instance_id=instance)
    done = threading.Event()
    thread = threading.Thread(target=monitor, args=(done, receipt), daemon=True)

    def interrupt(sig, frame):
        raise SystemExit(128+sig)

    handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        a.tmp.mkdir(parents=True, exist_ok=True)
        os.environ.update(TMPDIR=str(a.tmp), TMP=str(a.tmp), TEMP=str(a.tmp), HF_HUB_ENABLE_HF_TRANSFER='1',
                          HF_HUB_DISABLE_PROGRESS_BARS='1', HF_HOME=str(a.work_root/'hf'),
                          VLLM_USE_FLASHINFER_SAMPLER='0')
        if a.hf_endpoint:
            os.environ['HF_ENDPOINT'] = a.hf_endpoint.rstrip('/')
        if not a.dry_run:
            thread.start()
        receipt['exit_code'] = work(a, receipt)
    except SystemExit as exc:
        receipt['exit_code'] = exc.code or 1
        receipt['interrupted'] = True
    except Exception as exc:
        receipt['error_type'] = type(exc).__name__
        if isinstance(exc, subprocess.CalledProcessError):
            receipt['exit_code'] = exc.returncode if exc.returncode > 0 else 128-exc.returncode
        print('Runner failed:', receipt['error_type'], flush=True)
    finally:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            done.set()
            if thread.is_alive():
                thread.join(timeout=9)
            code = finalize(a, instance, receipt, start)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    return code


def main():
    a = parse()
    if a.mode in SINGLE_L0_MODES and a.dry_run:
        return warm_dry_run(a)
    import fcntl
    os.umask(0o077)
    a.work_root.mkdir(parents=True, exist_ok=True)
    # A duplicate launcher must not power off a live run or overwrite its receipts.
    with (a.work_root/'vast.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('Another Vast runner owns this workspace; refusing duplicate launch.')
        if not a.resume and a.root.exists():
            sys.exit('Run directory exists; use a fresh run ID or explicit paired40 --resume.')
        if a.resume and not (a.root/'frozen.json').is_file():
            sys.exit('No existing paired40 run for this --run-id.')
        return run(a)


if __name__ == '__main__':
    raise SystemExit(main())
