"""Stage 1a model operations, shared by live ranks and CPU replay. No vLLM imports."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
import math
import time

import torch

from . import checkpoint as cp, controls, dynamic_ot, fsdp_step as fs, objective, policy_export as pe
from . import gate, tokens, transport
from .anchors import truncated_jsd
from .eval_runner import publish_file, read_json
from .runtime_data import ARMS, EXPORTS, receipt, verified
from .scheduler import estimate
from .spec import PAIR_SEEDS, Protocol, calibration_id, check_pure_weights, fingerprint


@dataclass
class Models:
    actor: object
    reference: object
    plus: object
    base: object
    student: tokens.ActionSpace
    teacher: tokens.ActionSpace

    @property
    def args(self):
        return self.actor, self.reference, self.plus, self.base, self.student, self.teacher

    def route(self, row, protocol):
        prompts = [tokens.render(space, row['text'], protocol=protocol) for space in (self.student, self.teacher)]
        if max(len(p.ids) for p in prompts) > protocol.prompt_cap:
            raise ValueError('prompt too long')
        ids = tuple(row['token_ids'])
        self.student.text_positions(ids)
        if not 0 < len(ids) <= protocol.response_cap:
            raise ValueError('wrong response length')
        return fs.Route(*prompts, ids)


@dataclass(frozen=True)
class Group:
    rank: int = 0
    world: int = 1

    def sync(self):
        if self.world > 1:
            torch.distributed.barrier()

    def total(self, x):
        if self.world > 1:
            torch.distributed.all_reduce(x)
        return x

    def broadcast(self, x):
        if self.world > 1:
            torch.distributed.broadcast(x, 0)
        return x

    def agreed(self, condition, device):
        return bool(self.broadcast(torch.tensor(int(condition), device=device)).item())


def requests(rows, step, protocol, *, calibration=False):
    repeats = 1 if calibration else protocol.repeats
    if (len(rows) != (protocol.calibration_size if calibration else protocol.prompts)
            or len({r['id'] for r in rows}) != len(rows) or any(set(r) != {'id', 'text'} for r in rows)):
        raise ValueError('invalid blind question batch')
    stream = 'calibration' if calibration else 'rollout'
    return [dict(**r, rep=i, seed=controls.stream_seed(PAIR_SEEDS[0], 0, step, r['id'], i, stream) % 2**32)
            for r in rows for i in range(repeats)]


def validate_outputs(requested, outputs, space, cap):
    for request, row in zip(requested, outputs, strict=True):
        ids = row['token_ids']
        space.text_positions(ids)
        if (not 0 < len(ids) <= cap or set(row) != set(request) | {'token_ids', 'finish_reason'}
                or any(row[k] != v for k, v in request.items()) or row['finish_reason'] not in ('length', 'stop')
                or (row['finish_reason'] == 'length' and len(ids) != cap)
                or (row['finish_reason'] == 'stop' and ids[-1] != space.model.eos)):
            raise ValueError('invalid rollout identity, termination or length')


def _batches(models, rows, plan, step, protocol, group, *, calibration=False):
    count = 1 if calibration else protocol.repeats
    if len(rows) % (group.world*count):
        raise ValueError('unbalanced trajectory shards')
    for i in range(group.rank*count, len(rows), group.world*count):
        rng = controls.generator(PAIR_SEEDS[0], 0, step, rows[i]['id'], 0, 'layers')
        pairs = () if plan is None else transport.sample_layers(plan, rng, protocol.layer_samples)
        for j in range(i, i+count, 2):
            routes = tuple(models.route(r, protocol) for r in rows[j:min(j+2, i+count)])
            yield fs.Microbatch(routes, pairs, rows[i]['id'])


@torch.no_grad()
def _extract(models, row, protocol, *, logits=False):
    route = models.route(row, protocol)
    body = models.student.text_positions(route.ids)
    mapped = tuple(models.teacher.actions[models.student.rank[i]] for i in route.ids)
    device = next(models.actor.parameters()).device

    def forward(model, prompt, response):
        ids = torch.tensor([prompt.ids+response], device=device)
        positions = torch.tensor(body, dtype=torch.long, device=device)+len(prompt.ids)

        def project(h, blocks, w):
            return blocks[0].index_select(1, positions), h[0, positions-1] if logits else None
        return model(ids, torch.ones_like(ids), tuple(range(model.config.num_hidden_layers)), project)

    w0, h0 = forward(models.base, route.teacher, mapped)
    wp, hp = forward(models.plus, route.teacher, mapped)
    student, hs = forward(models.actor, route.student, route.ids)
    return (w0, wp, student), (h0, hp, hs)


def trajectories(models, rows, protocol):
    for row in rows:
        yield _extract(models, row, protocol)[0]


def _probabilities(h, w, actions, chunk=2048):
    """Two passes, no full T x vocabulary materialization. FP64 for probability mass."""
    ids = torch.tensor(actions, device=h.device)

    def tiles():
        for idx in ids.split(chunk):
            yield (h.float() @ w.detach().index_select(0, idx).float().T).double()
    z = torch.full((len(h), 1), -torch.inf, device=h.device, dtype=torch.float64)
    for tile in tiles():
        z = torch.logaddexp(z, tile.logsumexp(1, keepdim=True))
    for tile in tiles():
        yield (tile-z).exp()


def _diagnostics(models, row, plan, protocol):
    (w0, wp, _), (h0, hp, hs) = _extract(models, row, protocol, logits=True)
    if not len(hs):
        return dict(id=row['id'], body=0)
    with torch.no_grad():
        _, ranks = objective.chunked_log_probs(hs, models.actor.lm_head.weight, models.student.actions,
                                               k=protocol.top_k)
        teacher = models.teacher.actions
        heads = [(hp, models.plus.lm_head.weight), (h0, models.base.lm_head.weight)]
        tiles = zip(*(_probabilities(h, w, teacher) for h, w in heads), strict=True)
        jsd = objective.diagnose_jsd_truncation(ranks, tiles, stride=protocol.stride)
        kept = [objective.chunked_log_probs(h, w, teacher, ranks=ranks)[0].exp() for h, w in heads]
        scores = truncated_jsd(ranks, *kept).score
        rng = controls.generator(PAIR_SEEDS[0], 0, 0, row['id'], 0, 'compression')
        pair_ids = [i for i, _ in transport.sample_layers(plan, rng)]
        positions = torch.arange(len(hs), device=hs.device)
        delta = controls.relations(wp[pair_ids], positions, 0)-controls.relations(w0[pair_ids], positions, 0)
    # At S0 the student change is identically zero. Cosines here are in relation space.
    compression = objective.diagnose_token_compression(scores, torch.zeros_like(delta, requires_grad=True),
                                                        delta, rng=rng, stride=protocol.stride)
    return dict(id=row['id'], body=len(hs), jsd=jsd, compression=compression, gradient_space='relation')


def wave_plan(root, models, rows, protocol=Protocol(), *, student_key='qwen4'):
    if len(rows) != protocol.calibration_size:
        raise ValueError('incomplete calibration')
    stats = transport.StreamingCKA(models.base.config.num_hidden_layers, models.actor.config.num_hidden_layers)
    for base, _, student in trajectories(models, rows, protocol):
        stats.add(base, student)
    options = dict(gamma=protocol.gamma, beta=protocol.depth_bias, epsilon=protocol.epsilon)
    initial = transport.layer_plan(stats, **options)
    ot = transport.diagnose_ot(stats.mean(), **options)
    output = dict(plan=initial.probability.tolist(), counts=stats.count.tolist(), cka=stats.mean().tolist(),
                  residual=initial.residual, mass=initial.mass, cost=initial.cost.tolist(),
                  calibration_id=calibration_id(rows, student_key),
                  ot={k: v.tolist() if torch.is_tensor(v) else v for k, v in ot.items()},
                  diagnostics=[_diagnostics(models, r, initial.probability, protocol) for r in rows])
    if student_key != 'qwen4':
        output['student_key'] = student_key
    publish_file(root/'plan4.json', output)
    receipt(root, 'plan4', [root/'plan4.json'])
    return initial.probability


def load_plan(root, student_key):
    doc = read_json(root/'plan4.json')
    fixed = read_json(root/'cal4.json')
    if (doc.get('student_key', 'qwen4') != student_key
            or calibration_id(fixed, student_key) != doc['calibration_id']):
        raise ValueError('wrong calibration trajectories')
    return doc, fixed


def _scale_contract(rows, plan, student_key, selection):
    key = calibration_id(rows, student_key)
    return dict(student_key=student_key, selection=selection, calibration_id=key,
                scale_id=fingerprint('relation-scale', [key, plan.tolist(), student_key, selection]))


def calibrate(root, models, calibration, plan, protocol=Protocol(), group=Group(), *,
              student_key='qwen4', selection='jsd'):
    batches = _batches(models, calibration, plan, 0, protocol, group, calibration=True)
    scored = [fs.score_batch(*models.args, batch, protocol=protocol, selection=selection) for batch in batches]
    info = fs.calibrate_lambda(models.actor, scored, alpha=objective.KLController().alpha,
                               world_size=group.world, reduce_sum=group.total)
    if not group.rank:
        info.update(_scale_contract(calibration, plan, student_key, selection))
        publish_file(root/'scale4.json', info)
        if info['lambda_1to1'] is not None:
            receipt(root, 'scale4', [root/'scale4.json'])
    if info['lambda_1to1'] is None:
        raise ValueError('no nondegenerate calibration scale')
    group.sync()
    return info['lambda_1to1']


def _audit(root, models, arm, step, fixed, online, plan, protocol, group):
    for source, rows in [('fixed_cal', fixed), ('on_policy', online)]:
        record = dynamic_ot.audit_dynamic_ot(trajectories(models, rows, protocol), initial_plan_w0=plan,
                                             step=step, arm=arm, trajectory_source=source, protocol=protocol)
        if record['trajectories'] != record['expected_trajectories']:
            raise ValueError('incomplete audit')
        if not group.rank:
            publish_file(root/arm/'audit'/f'{source}-{step}.json', record)
    cp._reshard(models.actor)
    group.sync()


def _save(root, arm, models, optimizer, controller, progress, group, keep_checkpoint_steps=()):
    path = root/arm/'checkpoints'
    run = progress.arm_id
    # On four ranks parallel CPU copies of weights + both moments would consume ~85 GiB.
    serial = group.world > 1 and models.actor.config.model_type == 'qwen2'
    for writer in range(group.world if serial else 1):
        if not serial or writer == group.rank:
            cp.write_rank(path, run, progress.step, models.actor, optimizer, controller, progress,
                          rank=group.rank, world=group.world)
        group.sync()
    if not group.rank:
        previous = cp.commit(path, run, progress.step, world=group.world,
                             rotatable=progress.step not in keep_checkpoint_steps)
        if previous is not None and previous not in keep_checkpoint_steps:
            cp.retire(path, run, previous)
    group.sync()


def _export(root, arm, model, version, group, optimizer=None):
    key = f'{arm}@{version.step}'
    out = root/'exports'/key
    if not group.agreed(out.exists(), next(model.parameters()).device):
        if optimizer is not None:
            optimizer.publish_snapshot(out, model, version)
        else:
            pe.publish(out, model, version, writer=not group.rank)
    group.sync()
    if not group.rank:
        for _ in pe.checked_stream(model.config, pe.read_snapshot(out, model.config, version)):
            pass
        receipt(root, key, [out/'manifest.json', out/'COMMITTED'])
    group.sync()


@contextmanager
def capacity_monitor(enabled):
    """Sample total host pressure (including tmpfs and all ranks) during the whole update."""
    if not enabled or not Path('/proc/meminfo').is_file():
        yield None
        return
    from threading import Event, Thread
    done = Event()
    peaks = {}

    def sample():
        while not done.is_set():
            with Path('/proc/meminfo').open() as stream:
                mem = {line.split(':')[0]: int(line.split()[1]) for line in stream
                       if line.startswith(('MemTotal:', 'MemAvailable:'))}
            used = (mem['MemTotal']-mem['MemAvailable'])*1024
            peaks['host_peak_bytes'] = max(peaks.get('host_peak_bytes', 0), used)
            done.wait(.2)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield peaks
    finally:
        done.set()
        thread.join()


def _capacity_metrics(peaks, allocated, reserved, device, group):
    values = dict(parent_peak_allocated=allocated, parent_peak_reserved=reserved,
                  rollout_peak_allocated=peaks['rollout_peak_allocated'],
                  rollout_peak_reserved=peaks['rollout_peak_reserved'], host_peak_bytes=peaks['host_peak_bytes'])
    if group.world > 1:
        packed = torch.tensor(list(values.values()), device=device, dtype=torch.int64)
        torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.MAX)
        values = dict(zip(values, packed.tolist(), strict=True))
    return values


def train(root, arm, models, rollout, *, protocol=Protocol(), steps=300, group=Group(),
          exports=EXPORTS, save_every=10, code_sha, model_id, scratch, after_commit=None,
          cpu_adamw=False, save_checkpoints=True, selection='jsd', dynamic_align_rho=None,
          dynamic_align_probe_q=8, dynamic_align_anchor_steps=(1, 50, 100),
          dynamic_align_schedule=None, dynamic_align_band_telemetry=False,
          export_steps=None, keep_checkpoint_steps=(), competence_gate='none',
          gate_cal_path='gate_cal.json', gate_dose_budget=100., student_key='qwen4', schedule_horizon=None,
          overlap_telemetry=False, rollout_metrics=None, daily=False,
          relation_stop_step=None, band_rho=(1., 1.2, 1.2),
          pure_latent_lambda: float | None = None, pure_latent_kl_alpha: float | None = None):
    """All ranks participate in exports and audits; rollout returns this arm's global ordered rows."""
    if arm not in ARMS or not verified(root, 'plan4'):
        raise ValueError('unknown arm or missing frozen plan')
    if selection not in ('jsd', 'fixed'):
        raise ValueError('unknown selection mode')
    if (dynamic_align_schedule not in (None, 'cosine_m2') or type(dynamic_align_band_telemetry) is not bool
            or ((dynamic_align_schedule is not None or dynamic_align_band_telemetry)
                and (arm != 'L0' or dynamic_align_rho is None))):
        raise ValueError('invalid dynamic alignment options')
    warm = relation_stop_step is not None
    pure = pure_latent_lambda is not None or pure_latent_kl_alpha is not None
    if pure:
        check_pure_weights(pure_latent_lambda, pure_latent_kl_alpha)
        if (arm != 'L0' or daily or warm or selection != 'fixed' or competence_gate != 'none'
                or dynamic_align_rho is not None):
            raise ValueError('invalid pure_latent_kl training contract')
        save_every = steps
    if warm and (arm != 'L0' or daily or competence_gate != 'none' or dynamic_align_rho is not None
                 or type(relation_stop_step) is not int or not 1 <= relation_stop_step <= steps):
        raise ValueError('invalid warm training contract')
    gated = competence_gate != 'none'
    dose_gate = competence_gate == 'dual_quantile_cr'
    if competence_gate == gate.ZPD:
        dynamic_align_schedule = 'cosine_m2'
    if gated and arm != 'L0':
        raise ValueError('competence gate requires L0')
    if save_checkpoints and (type(save_every) is not int or save_every < 1):
        raise ValueError('invalid checkpoint_every')
    if schedule_horizon is not None and (dynamic_align_schedule != 'cosine_m2' or dose_gate):
        raise ValueError('schedule_horizon requires cosine_m2')
    if dynamic_align_schedule is not None and not dose_gate:
        fs._cosine_m2(1, steps, schedule_horizon)
    for milestones in (keep_checkpoint_steps, () if export_steps is None else export_steps):
        if not isinstance(milestones, (tuple, list)) or any(type(t) is not int or t < 1 for t in milestones):
            raise ValueError('expected positive integer milestone steps')
    # Legacy exports also requested checkpoints. Custom snapshots must not add 45 GiB saves.
    checkpoint_steps = (*keep_checkpoint_steps, steps) if gated or warm or pure else (*keep_checkpoint_steps, 5, steps)
    if export_steps is not None:
        exports = tuple(sorted(set(export_steps)))
    elif pure:
        exports = (steps,)
    else:
        checkpoint_steps += tuple(exports)
    plan_doc, fixed = load_plan(root, student_key)
    plan = torch.tensor(plan_doc['plan'], dtype=torch.float64)
    order = read_json(root/'inputs/order0.json')
    data_id = read_json(root/'inputs/split.json')['split_id']
    science = protocol.science_id(split_id=data_id, revisions=model_id, implementation=code_sha)
    scale = 0.
    if arm == 'L0' and not (warm or pure):
        if not verified(root, 'scale4'):
            raise ValueError('missing calibrated lambda')
        scale_doc = read_json(root/'scale4.json')
        if student_key != 'qwen4' or 'scale_id' in scale_doc:
            # Old 4B fixed-stride runs deliberately used the default JSD scale.
            calibrated = selection if student_key != 'qwen4' else scale_doc['selection']
            contract = _scale_contract(fixed, plan, student_key, calibrated)
            if not contract.items() <= scale_doc.items():
                raise ValueError('foreign calibration scale or selection')
        scale = scale_doc['lambda_1to1']
    # The V5 dose horizon is fixed independently of the stopping/export milestones.
    lineage_steps = 100 if daily else steps
    if daily and (student_key != 'r1_7' or steps not in (40, 100) or len(order) != 100*protocol.prompts
                  or not save_checkpoints or 40 not in keep_checkpoint_steps):
        raise ValueError('incomplete daily training lineage')
    identity = [science, arm, PAIR_SEEDS[0], None if dose_gate else lineage_steps, plan_doc['plan'], scale, order]
    if student_key != 'qwen4':
        if student_key not in model_id or 'qwen4' in model_id:
            raise ValueError('student_key does not match model revisions')
        identity.append(dict(student_key=student_key, calibration_id=plan_doc['calibration_id']))
    if schedule_horizon is not None:
        identity.append(dict(schedule_horizon=schedule_horizon))
    gate_options = {}
    if gated:
        cdfs, digest = gate.load(root, protocol, mode=competence_gate, path=gate_cal_path, budget=gate_dose_budget,
                                 rho=dynamic_align_rho, calibration_id=plan_doc['calibration_id'],
                                 spaces=(models.student, models.teacher))
        if dose_gate:
            gate_options = dict(gate_cdfs=cdfs, gate_dose_budget=gate_dose_budget, gate_rank=group.rank)
            identity.append(dict(competence_gate=competence_gate, calibration=digest, budget=int(gate_dose_budget)))
        else:
            gate_options = dict(inbatch_zpd=True, gate_rank=group.rank)
            identity.append(dict(competence_gate=competence_gate))
        dynamic_align_probe_q = protocol.prompts
    if overlap_telemetry:
        gate_options.update(overlap_telemetry=True, gate_rank=group.rank)
    alignment = {}
    if pure:
        alignment = dict(pure_latent_lambda=pure_latent_lambda, pure_latent_kl_alpha=pure_latent_kl_alpha)
        identity.append(alignment)
    if warm:
        alignment = dict(relation_stop_step=relation_stop_step, band_rho=tuple(band_rho))
        identity.append(alignment)
    if arm == 'L0' and dynamic_align_rho is not None:
        if (type(dynamic_align_rho) not in (int, float) or not math.isfinite(dynamic_align_rho)
                or dynamic_align_rho < 0 or type(dynamic_align_probe_q) is not int
                or not 0 < dynamic_align_probe_q <= protocol.prompts or dynamic_align_probe_q % group.world
                or not isinstance(dynamic_align_anchor_steps, (list, tuple))
                or any(type(t) is not int or t < 1 for t in dynamic_align_anchor_steps)):
            raise ValueError('invalid dynamic alignment configuration')
        alignment = dict(dynamic_align_rho=dynamic_align_rho, dynamic_align_probe_q=dynamic_align_probe_q,
                         dynamic_align_anchor_steps=tuple(dynamic_align_anchor_steps))
        identity.append(alignment)
    if selection != 'jsd':
        identity.append(dict(selection=selection))
    if not dose_gate and (dynamic_align_schedule is not None or export_steps is not None):
        identity.append(dict(schedule_mode=dynamic_align_schedule, steps=lineage_steps, base_rho=dynamic_align_rho,
                             export_steps=(40, 100) if daily else exports if export_steps is not None else None))
    arm_id = fingerprint('train', identity)
    path = root/arm/'checkpoints'
    device = next(models.actor.parameters()).device
    if cpu_adamw:
        if group.world != 1:
            raise ValueError('cpu_adamw requires single-rank execution')
        from .cpu_adamw import CPUAdamW, offload_to_cpu, reload_to_device
        opt = CPUAdamW(models.actor.parameters(), lr=protocol.lr)
    else:
        opt = fs.optimizer_for(models.actor, lr=protocol.lr)
    controller = objective.KLController()
    progress = cp.Progress(0, 0, 0., 0, dict(seed=PAIR_SEEDS[0]), plan, scale, science, arm_id,
                           fingerprint('env', [str(torch.__version__), group.world, device.type]), code_sha,
                           None, (group.world,), data_id, fingerprint('models', model_id), {'first': []})
    if dose_gate:
        progress = replace(progress, dose_consumed=0.)
    if (path/'latest.json').is_file():
        state = cp.read_rank(path, arm_id, rank=group.rank, world=group.world)
        # Hash/validate in parallel, but fault in only one mapped AdamW shard at a time.
        serial = group.world > 1 and student_key == 'r1_7'
        for reader in range(group.world if serial else 1):
            if not serial or reader == group.rank:
                progress = cp.restore(state, models.actor, opt, controller, science_id=science, arm_id=arm_id)
                del state
            if serial:
                group.sync()
        if dose_gate and (progress.dose_consumed is None or not 0 <= progress.dose_consumed <= progress.step
                      or progress.step > steps):
            raise ValueError('invalid V5 checkpoint clock or stopping step')
        if not torch.equal(progress.plan, plan) or progress.scale != scale or progress.cursor != progress.step*protocol.prompts:
            raise ValueError('checkpoint contract mismatch')
    def version(step):
        return pe.Version(arm, PAIR_SEEDS[0], step, arm_id)

    if daily and steps == 100 and not 40 <= progress.step <= 100:
        raise ValueError('daily continuation requires gen-40 or later')
    if progress.step in exports and not verified(root, f'{arm}@{progress.step}'):
        _export(root, arm, models.actor, version(progress.step), group, opt if cpu_adamw else None)
    committed = progress.step
    audit_steps = () if warm or pure else protocol.dynamic_ot_steps
    for i in range(progress.step, steps):
        if group.agreed((root/'STOP').exists(), device):
            if save_checkpoints and i > committed:
                _save(root, arm, models, opt, controller, progress, group, keep_checkpoint_steps)
            return False
        start = time.monotonic()
        if rollout_metrics is not None:
            rollout_metrics['host_peak_bytes'] = 0
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
        wanted = requests(order[progress.cursor:progress.cursor+protocol.prompts], i, protocol)
        # Shared tmpfs, unique per attempt. Never keep a per-step disk copy.
        snap = Path(scratch)/f'policy-{i}'
        if cpu_adamw:
            opt.publish_snapshot(snap, models.actor, version(i))
            offload_to_cpu(*models.args[:4])
        else:
            pe.publish(snap, models.actor, version(i), writer=not group.rank)
        group.sync()
        exported = time.monotonic()
        online = rollout(snap, version(i), wanted, group)
        validate_outputs(wanted, online, models.student, protocol.response_cap)
        group.sync()
        if not group.rank:
            pe.retire_transient(snap, version(i))
        group.sync()
        if cpu_adamw:
            reload_to_device(*models.args[:4], device=device)
        sampled = time.monotonic()
        if i == 0 and i in audit_steps:
            _audit(root, models, arm, i, fixed, online, plan, protocol, group)
        batches = _batches(models, online, None if warm and i >= relation_stop_step else plan, i, protocol, group)
        if dose_gate:
            gate_options['dose_consumed'] = progress.dose_consumed
        metrics = fs.train_step(*models.args, batches, opt, controller, scale=scale, protocol=protocol,
                                world_size=group.world, reduce_sum=group.total, broadcast=group.broadcast,
                                selection=selection, step=i+1, steps=steps, **alignment,
                                dynamic_align_schedule=dynamic_align_schedule, schedule_horizon=schedule_horizon,
                                dynamic_align_band_telemetry=dynamic_align_band_telemetry,
                                m3_shadow_z=progress.marks.get('m3_shadow_z', 1.), **gate_options)
        opt.zero_grad(set_to_none=True)
        if device.type == 'cuda':
            torch.cuda.synchronize()
            metrics.update(peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                           free_bytes=torch.cuda.mem_get_info()[0])
        step = i+1
        if step in audit_steps:
            _audit(root, models, arm, step, fixed, online, plan, protocol, group)
        elapsed = group.broadcast(torch.tensor(time.monotonic()-start, dtype=torch.float64, device=device)).item()
        first = (progress.marks['first']+[elapsed])[:5]
        marks = dict(first=first)
        if dynamic_align_schedule is not None and not dose_gate:
            marks['m3_shadow_z'] = metrics['m3_shadow_z_next']
        progress = replace(progress, step=step, tokens=progress.tokens+metrics['global_tokens'],
                           seconds=progress.seconds+elapsed, cursor=progress.cursor+protocol.prompts,
                           parent_version=f'{arm}@{i}', marks=marks, dose_consumed=metrics.get('dose_after'))
        save = save_checkpoints and (step in checkpoint_steps
                                     or step % save_every == 0 or group.agreed((root/'STOP').exists(), device))
        if save:
            _save(root, arm, models, opt, controller, progress, group, keep_checkpoint_steps)
            committed = step
        if step in exports:
            _export(root, arm, models.actor, version(step), group, opt if cpu_adamw else None)
        if rollout_metrics is not None:
            allocated = torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0
            reserved = torch.cuda.max_memory_reserved() if device.type == 'cuda' else 0
            metrics.update(_capacity_metrics(rollout_metrics, allocated, reserved, device, group))
        if not group.rank:
            eta = estimate(first, steps_left=steps-step, train_gpus=group.world, eval_tokens=0,
                           eval_tokens_per_second=1) if len(first) == 5 else None
            info = dict(**metrics, arm=arm, step=step, committed=committed, export_s=exported-start,
                        rollout_s=sampled-exported, update_audit_s=elapsed-(sampled-start),
                        wall_s=time.monotonic()-start, training_eta=eta)
            publish_file(root/arm/'steps'/f'{step}.json', info)
            publish_file(root/arm/'progress.json', info)
            if save and after_commit:
                after_commit(step)
        group.sync()
    if not group.rank:
        audits = [root/arm/'audit'/f'{source}-{step}.json' for source in ('fixed_cal', 'on_policy')
                  for step in audit_steps if step <= steps]
        marker = path/'latest.json' if save_checkpoints else root/arm/'progress.json'
        receipt(root, arm, [marker, *audits])
    return True
