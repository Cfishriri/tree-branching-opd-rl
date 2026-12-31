"""Control plane. Hardware discovery is restricted to an explicit live launch."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re

from .eval_runner import publish_file
from .leases import try_lock
from .runtime_data import check_resume, paired_run, run_identity, validate_runtime, single_l0
from .spec import Protocol, student_key


def _manifest(path):
    doc = json.loads(Path(path).read_bytes())
    settings = doc['protocol']
    protocol = Protocol(**settings)
    approved = asdict(Protocol(thinking=protocol.thinking, answer=protocol.answer))
    devices = doc['authorized_gpus']
    if (settings.keys() != approved.keys() or asdict(protocol) != approved
            or not doc['run_id'] or not Path(doc['run_dir']).is_absolute()
            or not isinstance(devices, list) or not 1 <= len(set(devices)) == len(devices) <= 4
            or any(not re.fullmatch('[A-Za-z0-9_-]+', u) for u in devices)
            or doc['cluster_mode'] not in ('shared', 'dedicated') or doc['tier'] not in ('A', 'B', 'C')):
        raise ValueError('invalid launch manifest')
    return doc


def control(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('launch', 'health', 'logs', 'stop'), nargs='?', default='launch')
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--cluster-mode', choices=('shared', 'dedicated'), default='shared')
    parser.add_argument('--gpus', help='comma-separated authorized UUIDs')
    parser.add_argument('--tier', choices=('A', 'B', 'C'))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    doc = _manifest(args.protocol)
    root = Path(doc['run_dir'])
    identity = run_identity(doc)
    if args.command == 'launch':
        devices = args.gpus.split(',') if args.gpus else []
        if (not devices or len(set(devices)) != len(devices) or not set(devices) <= set(doc['authorized_gpus'])
                or args.cluster_mode != doc['cluster_mode'] or args.tier != doc['tier']):
            raise ValueError('unapproved cluster, tier or device mapping')
        result = dict(**identity, cuda_initialized=False, nvml_queried=False, run_started=False,
                      run_created=False, run_exists=root.exists(), stop=(root/'STOP').exists(),
                      cluster_mode=args.cluster_mode, gpus=devices, tier=args.tier)
        cfg = doc.get('runtime', {})
        validate_runtime(cfg)
        result['student_key'] = student_key(cfg)
        if single_l0(cfg):
            from .scheduler import warm_tasks
            result.update(mode=cfg['mode'], tasks=[t.key for t in warm_tasks(cfg)],
                          train_steps=cfg['train_steps'], export_steps=cfg['export_steps'], skip_eval=True)
            if cfg['mode'] == 'pure_latent_kl':
                result.update(pure_latent_lambda=cfg['pure_latent_lambda'],
                              pure_latent_kl_alpha=cfg['pure_latent_kl_alpha'])
            else:
                result.update(relation_stop_step=cfg['relation_stop_step'])
        if paired_run(cfg):
            if cfg.get('train_gpus', 0) > len(devices):
                raise ValueError('train_gpus exceeds authorized devices')
            if args.dry_run and args.resume:
                check_resume(root, doc, dry_run=True)
        if cfg.get('competence_gate', 'none') != 'none':
            from . import gate
            plan = root/'plan4.json'
            _, digest = gate.load(
                root, Protocol(**doc['protocol']), mode=cfg['competence_gate'],
                path=cfg.get('gate_cal_path', 'gate_cal.json'), budget=cfg.get('gate_dose_budget', 100.),
                rho=cfg.get('dynamic_align_rho'),
                calibration_id=json.loads(plan.read_bytes())['calibration_id']
                if cfg['competence_gate'] != gate.ZPD and plan.is_file() else None)
            if digest is None:
                result['gate_mode'] = gate.ZPD
            else:
                result['gate_calibration_fingerprint'] = digest
        if args.dry_run:
            return dict(result, status='DRY_RUN')
        if 'runtime' in doc:
            from .supervisor import run_supervisor
            return run_supervisor(doc, devices, resume=args.resume)
        if not root.is_dir():
            return dict(result, status='BLOCKED', reason='CPU_ONLY')
    if not (root/'run.json').is_file() or json.loads((root/'run.json').read_bytes()) != identity:
        raise ValueError('missing or foreign run identity')
    if args.command == 'health':
        state = root/'status.json'
        return dict(stop=(root/'STOP').exists(), state=json.loads(state.read_bytes()) if state.is_file() else None)
    if args.command == 'logs':
        path = root/'events.jsonl'
        return dict(lines=path.read_text(encoding='utf8').splitlines()[-100:] if path.is_file() else [])
    if args.command == 'stop':
        if not args.dry_run and not (root/'STOP').exists():
            publish_file(root/'STOP', dict(**identity, action='stop_at_safe_boundary'))
        return dict(stop=(root/'STOP').exists(), boundary='next_committed_update')
    handle = try_lock(root/'supervisor.lock')
    if handle is None:
        return dict(result, status='BLOCKED', reason='SUPERVISOR_BUSY')
    with handle:
        return dict(result, status='BLOCKED', reason='STOP' if result['stop'] else 'CPU_ONLY')


if __name__ == '__main__':
    print(json.dumps(control(), ensure_ascii=False))
