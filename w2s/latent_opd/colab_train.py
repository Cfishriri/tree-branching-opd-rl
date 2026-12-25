"""One writer per arm. Drive is a publication target, never a torch.save destination."""
from dataclasses import replace
from pathlib import Path
import math
import os
import re
import shlex
import shutil
import signal
import sys
import tempfile
import time
from uuid import uuid4

import torch

from . import checkpoint as cp, fsdp_step as fs, objective, policy_export as pe, runtime_data as rd, workers
from .cpu_adamw import CPUAdamW, offload_to_cpu, reload_to_device
from .eval_runner import publish_file, read_json
from .spec import PAIR_SEEDS, Protocol, fingerprint

class Session:
    def __init__(self, hours=22.5, reserve=30., *, start=None, clock=time.monotonic, argv=None):
        if not (0 < hours <= 24 and 0 <= reserve < 1440):
            raise ValueError('invalid session budget')
        self.clock = clock
        self.start = clock() if start is None else start
        self.limit, self.reserve = hours*3600, reserve*60
        self.signal = None
        self.warranty_end = None
        self.operator_reason = None
        self.argv = argv if argv is not None else [sys.executable, *sys.argv]

    def install(self):
        def stop(signum, frame):
            self.signal = signal.Signals(signum).name
        for name in ('SIGTERM', 'SIGHUP', 'SIGINT'):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), stop)

    def reason(self, seconds, sync=0., *, evaluation=False):
        needed = 2*seconds if evaluation else 1.5*seconds+2*sync
        remaining = self.limit-(self.clock()-self.start)
        if self.operator_reason:
            reason = self.operator_reason()
            if reason:
                return reason
        if self.warranty_end and self.warranty_end - time.time() <= max(self.reserve, 1800, needed):
            return 'warranty_budget'
        return self.signal or ('wall_budget' if remaining <= max(self.reserve, needed) else None)

    def handoff(self, directory, reason, completed, target):
        cmd = self.argv+([] if self.operator_reason or '--resume' in self.argv else ['--resume'])
        record = dict(reason=reason, completed_step=completed, target_steps=target,
                      elapsed_s=self.clock()-self.start, resume_required=True, next_cmd=shlex.join(cmd))
        publish_file(directory/'session_handoff.json', record)
        print('Resume in a fresh session:', record['next_cmd'], flush=True)
        return False


def clean_parts(path):
    """Only top-level interrupted writes in this arm; never descend into a generation."""
    if path.name != 'checkpoints' or path.is_symlink():
        raise ValueError('not an owned checkpoint directory')
    for child in path.glob('*.part'):
        if child.is_symlink():
            continue
        if child.is_file():
            child.unlink()
        elif re.fullmatch(r'gen-\d+\.part', child.name):
            if any(p.is_symlink() or p.name in ('COMMITTED', 'STOP', 'pin') for p in child.rglob('*')):
                continue
            shutil.rmtree(child)


def copy_verified(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = cp.digest(source)
    if target.exists():
        if cp.digest(target) != expected:
            raise ValueError('conflicting publication: '+str(target))
        return
    part = target.with_name(target.name+'.'+uuid4().hex+'.part')
    with source.open('rb') as src, part.open('xb') as out:
        shutil.copyfileobj(src, out, length=8*1024**2)
        out.flush()
        os.fsync(out.fileno())
    if cp.digest(part) != expected:
        raise ValueError('Drive copy checksum mismatch')
    os.replace(part, target)


def publish_tree(source, target):
    """Publish immutable trees. Never replace a foreign or incomplete final tree."""
    stage = target.with_name(target.name+'.part')
    dest = target if target.exists() else stage
    for p in sorted(source.rglob('*')):
        if p.is_file():
            copy_verified(p, dest/p.relative_to(source))
    if dest == stage:
        os.replace(stage, target)


def _recover(path, run):
    """Repair the narrow crash window after gen-N rename but before latest.json."""
    clean_parts(path)
    latest = cp._latest(path, run) if (path/'latest.json').is_file() else 0
    for g in sorted((p for p in path.glob('gen-*') if re.fullmatch('gen-[0-9]+', p.name)),
                    key=lambda p: int(p.name[4:])):
        if int(g.name[4:]) <= latest:
            continue
        manifest = cp._manifest(g, run)
        cp._read_shards(g, manifest)
        latest = manifest['generation']
        publish_file(path/'latest.json', dict(run=run, generation=latest, sha256=cp.digest(g/'COMMITTED')))
    return latest


def save_generation(local, drive, actor, optimizer, controller, progress, *, nvme=False):
    run, step = progress.arm_id, progress.step
    for path in (local, drive):
        path.mkdir(parents=True, exist_ok=True)
        clean_parts(path)
    previous = cp._latest(drive, run) if (drive/'latest.json').exists() else 0
    if previous >= step:
        raise ValueError('refusing checkpoint rollback')
    # Private NVMe transaction per save. A killed writer cannot block a different session.
    with tempfile.TemporaryDirectory(dir=local, suffix='.part', prefix='save-') as name:
        stage = Path(name)
        cp.write_rank(stage, run, step, actor, optimizer, controller, progress)
        cp.commit(stage, run, step, rotatable=True)
        gen = f'gen-{step}'
        if nvme and stage.stat().st_dev == drive.stat().st_dev:
            os.replace(stage/gen, drive/gen)
        else:
            publish_tree(stage/gen, drive/gen)
        pointer = read_json(stage/'latest.json')
        if cp.digest(drive/gen/'COMMITTED') != pointer['sha256']:
            raise ValueError('invalid checkpoint publication')
        publish_file(drive/'latest.json', pointer)
    if previous:
        cp.retire(drive, run, previous)


def _export(root, work, optimizer, actor, identity):
    key = f'{identity.arm}@{identity.step}'
    out = root/'exports'/key
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=work) as name:
            stage = Path(name)/key
            optimizer.publish_snapshot(stage, actor, identity)
            for _ in pe.checked_stream(actor.config, pe.read_snapshot(stage, actor.config, identity)):
                pass
            publish_tree(stage, out)
    for _ in pe.checked_stream(actor.config, pe.read_snapshot(out, actor.config, identity)):
        pass
    rd.receipt(root, key, [out/'manifest.json', out/'COMMITTED'])


def train(root, work, arm, models, rollout, session, *, steps, resume, model_id, code_sha,
          protocol=Protocol(), save_every=10, save_minutes=90., smoke=False,
          storage_backend=None, durable_every=50, account_alias=None, worker_id=None,
          lease=None, warranty_end=None, selection='jsd', dynamic_align_rho=None,
          dynamic_align_probe_q=8, dynamic_align_anchor_steps=(1, 50, 100)):
    """The horizon is a stop target, not a component of the arm's identity."""
    if arm not in rd.ARMS or save_every < 1 or not save_minutes > 0 or durable_every < 1:
        raise ValueError('invalid arm or saving schedule')
    if selection not in ('jsd', 'fixed'):
        raise ValueError('unknown selection mode')
    if getattr(storage_backend, 'kind', None) == 'drive' or smoke:
        storage_backend = None  # native Drive transactions already implement the original contract
    if warranty_end:
        from colab_hub.models import timestamp
        session.warranty_end = timestamp(warranty_end).timestamp()
    folder = root/arm
    drive, local = folder/'checkpoints', work/arm/'checkpoints'
    local.mkdir(parents=True, exist_ok=True)
    if not resume and folder.exists():
        raise ValueError('existing arm; use --resume')
    if resume:
        clean_parts(local)
    rows = read_json(root/'inputs/order0.json')
    if len(rows) < steps*protocol.prompts:
        raise ValueError('short training order')
    fixed = read_json(root/'cal4.json') if not smoke else []
    doc = read_json(root/'plan4.json') if not smoke else None
    if not smoke and (not rd.verified(root, 'plan4') or fingerprint('calibration', fixed) != doc['calibration_id']):
        raise ValueError('invalid frozen plan')
    if smoke:
        shape = models.base.config.num_hidden_layers, models.actor.config.num_hidden_layers
        plan = torch.full(shape, 1/(shape[0]*shape[1]), dtype=torch.float64)
    else:
        plan = torch.tensor(doc['plan'], dtype=torch.float64)
    scale = 0.
    if arm == 'L0':
        if not smoke and not rd.verified(root, 'scale4'):
            raise ValueError('missing lambda calibration')
        scale = 1. if smoke else read_json(root/'scale4.json')['lambda_1to1']
    data = read_json(root/'inputs/split.json')['split_id']
    science = protocol.science_id(split_id=data, revisions=model_id, implementation=code_sha)
    identity = [science, arm, PAIR_SEEDS[0], plan.tolist(), scale, rows, smoke]
    alignment = {}
    if arm == 'L0' and dynamic_align_rho is not None:
        if (type(dynamic_align_rho) not in (int, float) or not math.isfinite(dynamic_align_rho)
                or dynamic_align_rho < 0 or type(dynamic_align_probe_q) is not int
                or not 0 < dynamic_align_probe_q <= protocol.prompts
                or not isinstance(dynamic_align_anchor_steps, (list, tuple))
                or any(type(t) is not int or t < 1 for t in dynamic_align_anchor_steps)):
            raise ValueError('invalid dynamic alignment configuration')
        alignment = dict(dynamic_align_rho=dynamic_align_rho, dynamic_align_probe_q=dynamic_align_probe_q,
                         dynamic_align_anchor_steps=tuple(dynamic_align_anchor_steps))
        identity.append(alignment)
    if selection != 'jsd':
        identity.append(dict(selection=selection))
    run = fingerprint('colab-arm', identity)
    actor = models.actor
    device = next(actor.parameters()).device
    opt, controller = CPUAdamW(actor.parameters(), lr=protocol.lr), objective.KLController()
    progress = cp.Progress(0, 0, 0., 0, dict(seed=PAIR_SEEDS[0]), plan, scale, science, run,
                           fingerprint('env', [str(torch.__version__), device.type]), code_sha,
                           None, (1,), data, fingerprint('models', model_id), {})
    if resume and _recover(drive, run):
        state = cp.read_rank(drive, run)
        progress = cp.restore(state, actor, opt, controller, science_id=science, arm_id=run)
        del state
        if (progress.step > steps or progress.cursor != progress.step*protocol.prompts or
                progress.scale != scale or not torch.equal(progress.plan, plan)):
            raise ValueError('incompatible resume')
    committed = progress.step
    durable_committed = getattr(storage_backend, "durable_step", 0)
    last_save = time.monotonic()
    step_s, sync_s = progress.marks.get('step_s', 0.), 0.
    durable_sync_s = 0.
    if (folder/'progress.json').exists():
        timing = read_json(folder/'progress.json')
        sync_s = timing.get('sync_s', 0.)
        durable_sync_s = timing.get('durable_sync_s', 0.)

    def version(i):
        return pe.Version(arm, PAIR_SEEDS[0], i, run)

    def sync(path, kind):
        if storage_backend:
            storage_backend.publish(path, kind=kind)

    def audit(step, online):
        workers._audit(root, models, arm, step, fixed, online, plan, protocol, workers.Group())
        for source in ('fixed_cal', 'on_policy'):
            sync(folder/'audit'/f'{source}-{step}.json', 'audit')

    def export(step):
        key = f'{arm}@{step}'
        _export(root, work, opt, actor, version(step))
        sync(root/'exports'/key, 'policy_export')
        sync(root/'receipts'/(key+'.json'), 'receipt')

    def due(step, force=False):
        if not storage_backend:
            return False
        from colab_hub.storage import durable_due
        return durable_due(step, last_durable_step=durable_committed, durable_every=durable_every,
                           milestones=rd.EXPORTS, force=force)

    def save(*, force_durable=False):
        nonlocal committed, durable_committed, last_save, sync_s, durable_sync_s
        before = time.monotonic()
        if progress.step > committed:
            save_generation(local, drive, actor, opt, controller, progress,
                            nvme=getattr(storage_backend, 'kind', None) == 'hf-nvme')
            committed, last_save = progress.step, time.monotonic()
        if due(committed, force_durable):
            storage_backend.progress(sync_state='uploading', local_step=committed)
            receipt = storage_backend.publish_checkpoint(drive/f'gen-{committed}', run_id=root.name, arm=arm,
                step=committed, identity=dict(arm_id=run, science_id=science, code_sha=code_sha,
                account_alias=account_alias, worker_id=worker_id), lease=lease)
            if not receipt.verified or receipt.durable_step != committed:
                raise ValueError('incomplete durable checkpoint')
            durable_committed = committed
            durable_sync_s = time.monotonic()-before
            storage_backend.progress(sync_state='verified', durable_step=committed,
                last_sync_seconds=durable_sync_s, last_remote_commit=receipt.remote_commit_sha)
        sync_s = time.monotonic()-before

    if due(committed):
        save()
    if committed in rd.EXPORTS and not smoke and (storage_backend or not rd.verified(root, f'{arm}@{committed}')):
        export(committed)
    for i in range(committed, steps):
        reason = session.reason(step_s, max(sync_s, durable_sync_s))
        if reason:
            if i > committed or due(i, True):
                save(force_durable=True)
            result = session.handoff(folder, reason, i, steps)
            sync(folder/'session_handoff.json', 'handoff')
            return result
        start = time.monotonic()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        wanted = workers.requests(rows[progress.cursor:progress.cursor+protocol.prompts], i, protocol)
        with tempfile.TemporaryDirectory(dir=work) as name:
            snapshot = Path(name)/f'policy-{i}'
            opt.publish_snapshot(snapshot, actor, version(i))
            offload_to_cpu(*models.args[:4])
            exported = time.monotonic()
            online, sample_peak = rollout(snapshot, version(i), wanted)
            workers.validate_outputs(wanted, online, models.student, protocol.response_cap)
            sampled = time.monotonic()
            reload_to_device(*models.args[:4], device=device)
        loaded = time.monotonic()
        if not smoke and i == 0 and i in protocol.dynamic_ot_steps:
            audit(i, online)
        batches = workers._batches(models, online, plan, i, protocol, workers.Group())
        metrics = fs.train_step(*models.args, batches, opt, controller, scale=scale, protocol=protocol,
                                selection=selection, step=i+1, **alignment)
        opt.zero_grad(set_to_none=True)
        step = i+1
        if not smoke and step in protocol.dynamic_ot_steps:
            audit(step, online)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        end = time.monotonic()
        step_s = end-start
        progress = replace(progress, step=step, tokens=progress.tokens+metrics['global_tokens'],
                           seconds=progress.seconds+step_s, cursor=step*protocol.prompts,
                           parent_version=f'{arm}@{i}', marks=dict(step_s=step_s))
        if step == steps or step in rd.EXPORTS or step % save_every == 0 or end-last_save >= save_minutes*60 or due(step):
            save(force_durable=step == steps)
        if step in rd.EXPORTS and not smoke:
            export(step)
        info = dict(**metrics, step=step, committed=committed, export_offload_s=exported-start,
                    sample_s=sampled-exported, reload_s=loaded-sampled, train_audit_s=end-loaded,
                    step_s=step_s, sync_s=sync_s, sample_peak_bytes=sample_peak,
                    train_peak_bytes=torch.cuda.max_memory_reserved() if device.type == 'cuda' else 0,
                    eta_hours=(progress.seconds/step+sync_s/save_every)*((300 if smoke else steps)-step)/3600)
        if storage_backend:
            info.update(durable_step=durable_committed, durable_sync_s=durable_sync_s)
        if sys.platform == 'linux':
            import resource
            info['cpu_peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        publish_file(folder/'steps'/f'{step}.json', info)
        publish_file(folder/'progress.json', info)
        sync(folder/'progress.json', 'progress')
        if storage_backend:
            storage_backend.progress(local_step=step, durable_step=durable_committed, target_steps=steps,
                step_seconds=step_s, train_peak_bytes=info['train_peak_bytes'], sample_peak_bytes=sample_peak)
        print(info, flush=True)
    if due(progress.step, True):
        save(force_durable=True)
    if storage_backend and not (folder/'progress.json').exists():
        publish_file(folder/'progress.json', dict(step=steps, committed=committed, step_s=step_s, sync_s=sync_s))
        sync(folder/'progress.json', 'progress')
    rd.receipt(root, f'{arm}-complete-{steps}', [drive/'latest.json', folder/'progress.json'])
    publish_file(folder/'session_handoff.json', dict(completed_step=steps, target_steps=steps, resume_required=False))
    sync(folder/'session_handoff.json', 'handoff')
    sync(root/'receipts'/f'{arm}-complete-{steps}.json', 'receipt')
    return True
