"""Cache-only, single-device Plan C V4 intervention audit; never trains or generates.

A block is the sampling unit. B constructs the step; G (a subset of B) can
reject it. H is used only for reporting. All trials use the same FP32 actor
and a virtual, reset-moment Direct step, not historical optimizer moments.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import itertools
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('release', 'r10-dir', 'cache-dir', 'out-dir'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--gpu-uuid', required=True)
    p.add_argument('--inherited-lock-fd', type=int, default=-1)
    p.add_argument('--mode', choices=('triage', 'confirm'), default='triage')
    p.add_argument('--winner', choices=('PATH', 'VEL', 'RC'))
    p.add_argument('--snapshots')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--max-minutes', type=float)
    a = p.parse_args(argv)
    if (a.mode == 'confirm') != bool(a.winner):
        p.error('--winner is required only for confirm')
    if a.max_minutes is not None and not (0 < a.max_minutes < math.inf):
        p.error('expected finite positive minutes')
    default = 'S0,L0@40' if not a.winner else 'S0,L0@40,L0@100'
    a.snapshots = [s.strip() for s in (a.snapshots or default).split(',')]
    if a.snapshots[0] != 'S0' or a.snapshots != [s for s in ('S0', 'L0@40', 'L0@100') if s in a.snapshots]:
        p.error('snapshots must be unique and in calibration order S0,L0@40,L0@100')
    return a


def read(path):
    return json.loads(path.read_bytes())


def publish(path, payload):
    data = json.dumps(payload, allow_nan=False, sort_keys=True, indent=2).encode()
    part = path.with_name(path.name+'.part')
    with part.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def acquire(uuid, directory, inherited=-1):
    import fcntl
    import pynvml as nv
    nv.nvmlInit()
    fd = None
    try:
        handle = nv.nvmlDeviceGetHandleByUUID(uuid)
        idx = nv.nvmlDeviceGetIndex(handle)
        physical = nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByIndex(idx))
        if isinstance(physical, bytes):
            physical = physical.decode()
        if physical != uuid or not uuid.startswith('GPU-'):
            raise ValueError('GPU UUID mismatch')
        directory.mkdir(parents=True, exist_ok=True)
        path = directory/(uuid+'.lock')
        fd = inherited if inherited >= 0 else os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        if not os.path.samestat(os.fstat(fd), path.stat(follow_symlinks=False)):
            raise ValueError('wrong inherited lock')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(2):
            if attempt:
                time.sleep(1)
            if nv.nvmlDeviceGetComputeRunningProcesses(handle) or nv.nvmlDeviceGetMemoryInfo(handle).used > 2048*2**20:
                raise RuntimeError('GPU not idle before admission')
        return idx, fd
    except BaseException:
        if fd is not None and inherited < 0:
            os.close(fd)
        raise
    finally:
        nv.nvmlShutdown()


def prepare(a):
    import ctypes
    import setproctitle
    name = 'w2s_lat_v4_shootout'
    setproctitle.setproctitle(name)
    ctypes.CDLL(None).prctl(15, name.encode(), 0, 0, 0)
    sys.path.insert(0, str(a.release.resolve(strict=True)))
    doc = read(a.r10_dir/'frozen.json')
    project = Path(doc['runtime']['project_root']).resolve()
    out = a.out_dir.resolve()
    if project/'tmp' not in out.parents or out == a.cache_dir.resolve():
        raise ValueError('use a separate output directory below project tmp')
    temp = out/'tmp'
    temp.mkdir(parents=True, exist_ok=True)
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', TMPDIR=str(temp), TEMP=str(temp), TMP=str(temp),
                      TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1', TRITON_CACHE_DIR=str(temp/'triton'),
                      CUDA_CACHE_PATH=str(temp/'cuda'), TORCHINDUCTOR_CACHE_DIR=str(temp/'inductor'))
    idx, fd = acquire(a.gpu_uuid, project/'deployment/locks', a.inherited_lock_fd)
    os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu_uuid
    print(f'Locked GPU {idx} {a.gpu_uuid}', flush=True)
    return fd


if __name__ == '__main__':
    args = parse_args()
    lease = prepare(args)  # Before importing torch or any model code; retained until process exit.

import torch
from torch.utils.checkpoint import checkpoint
from w2s.latent_opd import controls, objective, policy_export as pe, runtime_data as rd, transport, workers
from w2s.latent_opd.anchors import build_anchors
from w2s.latent_opd.spec import PAIR_SEEDS, Protocol, fingerprint
from w2s.latent_opd.tokens import common_boundaries, render


PLAN_ID = '26691a8ca3c3f235765a6f843f1c58d0578923cdc3dd03c48ebe481c7250a6db'
SEED = PAIR_SEEDS[0]
TILE = 2**20
RHO = .20


def split_blocks(questions, mode):
    if len(questions) != 128 or len({q['id'] for q in questions}) != 128:
        raise ValueError('need disjoint original 64 + 64 question sets')
    sides = [sorted((q['id'] for q in side), key=lambda q: fingerprint('v4-split', q))
             for side in (questions[:64], questions[64:])]
    start, n, width = (0, 4, 1) if mode == 'triage' else (4, 12, 4)
    return [dict(B=sides[0][i:i+width], H=sides[1][i:i+width]) for i in range(start, start+n*width, width)]


def cache_rows(data, tag, questions, space, protocol):
    if (data['snapshot'], data['order_offset'], data['n_diag'], data['n_holdout']) != (tag, 6400, 64, 64):
        raise ValueError('wrong rollout cache contract')
    step = 0 if tag == 'S0' else int(tag.split('@')[1])
    requests = [dict(id=q['id'], text=q['text'], rep=r,
                     seed=controls.stream_seed(SEED, 99, step, q['id'], r, 'plan_c_rollout') % 2**32)
                for q in questions for r in range(4)]
    rows = data['rows']
    if any(type(r['seed']) is not int or type(r['rep']) is not int or not isinstance(r['token_ids'], list)
           for r in rows):
        raise ValueError('invalid cache field types')
    workers.validate_outputs(requests, rows, space, protocol.response_cap)
    return {q['id']: rows[i*4:i*4+4] for i, q in enumerate(questions)}


def validate_snapshot(root, tag, cfg):
    snap = root/'exports'/tag
    manifest = read(snap/'manifest.json')
    ident = pe.Version(**manifest['identity'])
    step = int(tag.split('@')[1])
    digest = rd.sha(snap/'manifest.json')
    if (not rd.verified(root, tag) or read(snap/'COMMITTED')['sha256'] != digest
            or (ident.arm, ident.step, ident.seed) != ('L0', step, SEED) or not ident.version
            or manifest['aliases'] != pe.aliases(cfg) or any(snap.glob('*.part'))):
        raise ValueError('invalid export '+tag)
    schema = pe.schema(cfg)
    for i, record in enumerate(manifest['tensors']):
        slot = schema.pop(record['key'])
        if (tuple(record['shape']) != slot.shape or record['dtype'] != 'torch.bfloat16'
                or rd.sha(snap/f'{i}.pt') != record['sha256']):
            raise ValueError('damaged export '+tag)
    if schema:
        raise ValueError('missing export slots')
    step_log = read(root/f'L0/steps/{step}.json')
    alpha = float(step_log['alpha'])
    if step_log['arm'] != 'L0' or step_log['step'] != step or not .5 <= alpha <= 2.5:
        raise ValueError('wrong alpha log')
    return dict(manifest_sha256=digest, version=ident.version, alpha=alpha)


def validate(a):
    from transformers import AutoConfig
    from w2s.latent_opd.worker_entry import _spaces
    root = a.r10_dir
    doc = read(root/'frozen.json')
    cfg = doc['runtime']
    identity = dict(run_id=doc['run_id'], manifest_id=fingerprint('launch-v1', doc))
    if (identity != read(root/'run.json') or Path(doc['run_dir']).resolve() != root.resolve()
            or not rd.verified(root, 'data') or not rd.verified(root, 'plan4')):
        raise ValueError('foreign or corrupted r10 manifest/receipts')
    protocol = Protocol(**doc['protocol'])
    if (protocol.prompts, protocol.repeats, protocol.top_k, protocol.stride, protocol.layer_samples,
            protocol.response_cap, protocol.lr) != (64, 4, 16, 32, 3, 2048, 1e-6):
        raise ValueError('not the 4B r10 protocol')
    plan_doc = read(root/'plan4.json')
    plan_id = fingerprint('frozen-w0-v1', plan_doc['plan'])
    plan = torch.tensor(plan_doc['plan'], dtype=torch.float64)
    if (plan.shape != (28, 36) or plan_id != PLAN_ID or plan_doc['calibration_id'] !=
            fingerprint('calibration', read(root/'cal4.json'))):
        raise ValueError('wrong frozen OT/calibration')
    order = read(root/'inputs/order0.json')
    questions = order[6400:6528]
    blocks = split_blocks(questions, a.mode)
    forbidden = order[:6400]+read(root/'inputs/calibration.json')
    for panel in read(root/'inputs/panels.json').values():
        forbidden.extend(panel)
    for key in ('id', 'text'):
        if {q[key] for q in questions} & {q[key] for q in forbidden}:
            raise ValueError('training/calibration/evaluation overlap')
    spaces = _spaces(cfg)
    if any(len(space.actions) != 151646 for space in spaces):
        raise ValueError('wrong 4B action contract')
    for q in questions:
        prompts = [render(s, q['text'], protocol=protocol) for s in spaces]
        common_boundaries(*prompts)
        if max(len(p.ids) for p in prompts) > protocol.prompt_cap:
            raise ValueError('overlong prompt')
    hashes = {}
    configs = {}
    for key in ('qwen4', 'r1_15', 'justrl'):
        path = Path(cfg['models'][key])
        c = configs[key] = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        expected = ('qwen3', 36, 2560, True) if key == 'qwen4' else ('qwen2', 28, 1536, False)
        if (c.model_type, c.num_hidden_layers, c.hidden_size, c.tie_word_embeddings) != expected:
            raise ValueError('wrong architecture '+key)
        files = [path/'config.json', path/'tokenizer.json', *sorted(path.glob('*.safetensors'))]
        if len(files) < 3:
            raise ValueError('missing model files '+key)
        hashes[key] = {f.name: rd.sha(f) for f in files}
        for f in files[2:]:
            blob = f.resolve().name
            if len(blob) == 64 and blob != hashes[key][f.name]:
                raise ValueError('HF blob checksum mismatch')
    for field in ('num_attention_heads', 'num_key_value_heads', 'rope_theta', 'rope_scaling'):
        if getattr(configs['r1_15'], field, None) != getattr(configs['justrl'], field, None):
            raise ValueError('incompatible teacher segments: '+field)
    meta = dict(identity=identity, order_sha256=rd.sha(root/'inputs/order0.json'), plan_id=plan_id,
                frozen_sha256=rd.sha(root/'frozen.json'), model_revisions=cfg['model_revisions'],
                models=hashes, blocks=blocks, snapshots={}, legal_actions=len(spaces[0].actions))
    rows = {}
    for tag in a.snapshots:
        path = a.cache_dir/('rollouts_'+tag.replace('@', '_')+'.json')
        data = read(path)  # Missing cache is fatal. There is deliberately no generation path.
        rows[tag] = cache_rows(data, tag, questions, spaces[0], protocol)
        info = dict(alpha=2.5) if tag == 'S0' else validate_snapshot(root, tag, configs['qwen4'])
        meta['snapshots'][tag] = dict(info, cache_sha256=rd.sha(path))
    if len({v['version'] for v in meta['snapshots'].values() if 'version' in v}) > 1:
        raise ValueError('exports from different training arms')
    return meta, cfg, protocol, spaces, plan, rows


def proposals(winner=None):
    if winner:
        alt = {'PATH': 'OUT-P', 'VEL': 'OUT-V', 'RC': '36M.true'}[winner]
        return [winner+'.'+x for x in ('true', 'mismatch', 'noise')]+[alt, '3M.true', winner+'.ungated']
    return [f+'.'+c for f in ('3M', '36M', 'RC', 'VEL', 'PATH')
            for c in (('true',) if f == '36M' else ('true', 'mismatch', 'noise'))]+['OUT-V', 'OUT-P']


def family_mode(name):
    if name.startswith('OUT-'):
        return ('VEL' if name == 'OUT-V' else 'PATH'), 'out'
    return tuple(name.split('.'))


def relation(h, prompts):
    return controls.relations(h, torch.arange(h.size(1), device=h.device), prompts)


def row_center(y, mask):
    n = mask.sum(-1, keepdim=True)
    y = y.masked_fill(~mask, 0)
    z = (y-y.sum(-1, keepdim=True)/n.clamp_min(1)).masked_fill(~mask, 0)
    return z, (z.square().sum(-1, keepdim=True)/n.clamp_min(1)).sqrt()


def rc_target(y, mask, tau):
    z, rms = row_center(y, mask)
    return z*(tau[:, None, None]/rms.clamp_min(1e-30)).clamp(max=1)


def bary_loss(x, y, plan, mask, *, linear=False):
    """P already contains the student marginal. Keep the MSE constant too."""
    p = plan.to(x)
    mean = (p.T @ y.flatten(1)).reshape_as(x)
    value = -2*x*mean
    if not linear:
        value = value+p.sum(0)[:, None, None]*x.square()+(p.T @ y.square().flatten(1)).reshape_as(x)
    count = mask.sum(1)
    return (value.masked_fill(~mask, 0).sum(-1)/count.clamp_min(1)).sum()/(count > 0).sum().clamp_min(1)


def velocity_weights(plan):
    q = plan[:27, [23, 34]]
    q = q/q.sum(0)
    return q[:, 1]-q[:, 0]


def odds_loss(x, y, q, *, ungated=False):
    """Frozen coefficients on all unordered pairs, with no active-count normalization."""
    i, j = torch.triu_indices(x.shape[-1], x.shape[-1], 1, device=x.device)
    with torch.no_grad():
        dy = y[:, i]-y[:, j]
        u, m = dy.sign(), dy.abs()
        residual = (m-(u*(x[:, i]-x[:, j])).clamp_min(0)).clamp_min(0)
        weight = 2*q[:, i]*q[:, j]*u
        base = weight*(m/2).tanh()
        c = base if ungated else weight*(residual/2).tanh()
        # Fixed incidence matrix avoids unordered floating-point CUDA scatter atomics.
        eye = torch.eye(x.size(1), device=x.device, dtype=x.dtype)
        coeff = c @ (eye[i]-eye[j])
        stats = torch.stack((c.abs().double().sum(), base.abs().double().sum(), (c != 0).sum(),
                             c.square().double().sum(), (base != 0).sum()))
    return -(x*coeff).sum()/max(len(x), 1), stats


def energy_match(raw, true, q):
    def centered(z):
        return z-(q*z).sum(-1, keepdim=True)
    src, dst = centered(raw), centered(true)
    e, goal = [(q*z.square()).sum() for z in (src, dst)]
    scale = torch.where(e > 0, (goal/e.clamp_min(1e-30)).sqrt(), 0.)
    return src*scale, [float(e), float(goal), float(scale)]


def mapped_indices(dest, src):
    if not src.body or not dest.selected:
        return src.teacher[:0]
    offsets = [(2*i+1)*len(src.body)//(2*len(dest.body)) for i in dest.selected]
    return src.teacher.new_tensor([src.teacher_start+src.body[i] for i in offsets])


def selected(hidden, head, actions, ranks):
    """Look up recipient ranks, even if hidden rows come from another route."""
    weights = head.detach()[actions[ranks]].float()
    return torch.einsum('md,mkd->mk', hidden.float(), weights)


def lens(model, raw, actions, ranks):
    # Exactly one frozen base RMSNorm on pre-final-norm block outputs.
    return selected(model.model.norm(raw.float()), model.lm_head.weight, actions, ranks)


def block_hidden(out):
    return out[0] if isinstance(out, tuple) else out


def native(model, ids, taps=(), positions=None, entry=None):
    """Gather compact residuals, plus the *native* full segment input and RoPE/mask.

    Capture before the requested layer, not a reconstruction from sparse anchors.
    use_cache=False and no padding: the native SDPA causal mask may be None.
    """
    layers = model.model.layers
    handles, values, start = [], {}, []
    def save_input(module, args, kwargs):
        start.append((args[0].detach(), args[1:], kwargs))
    def make_tap(i):
        def save_output(module, args, output):
            # Gather outside checkpointed layer calls: recompute has no hooks.
            values[i] = block_hidden(output)
        return save_output
    try:
        if entry is not None:
            handles.append(layers[entry].register_forward_pre_hook(save_input, with_kwargs=True))
        for i in taps:
            handles.append(layers[i].register_forward_hook(make_tap(i)))
        h = model.model(input_ids=ids[None], use_cache=False, return_dict=True).last_hidden_state[0]
    finally:
        for handle in handles:
            handle.remove()
    compact = {i: x[0].index_select(0, positions) for i, x in values.items()}
    return h, compact, start[0] if start else None


def segment(start, donor, base, lo, hi, *, suffix=True):
    """Replay adjacent full-attention layers with HF's own native forward arguments."""
    hidden, args, kwargs = start
    for i in range(lo, len(base.model.layers) if suffix else hi+1):
        layer = (donor if i <= hi else base).model.layers[i]
        def run(x, layer=layer):
            return block_hidden(layer(x, *args, **kwargs))
        hidden = checkpoint(run, hidden, use_reentrant=False) if torch.is_grad_enabled() else run(hidden)
    return hidden[0]

@dataclass
class Route:
    qid: str
    rep: int
    ids: torch.Tensor
    rows: torch.Tensor
    ref_h: torch.Tensor
    target: objective.DirectTargets
    layout: object
    pairs: tuple
    aux: dict


def _mismatch_layout(dest, src):
    p = len(dest.boundaries)
    pos = mapped_indices(dest, src)
    idx = torch.cat((src.teacher[:p], pos))
    valid = dest.mask & (idx[None, :] < pos[:, None]) if len(pos) else torch.zeros_like(dest.mask)
    return idx, valid


def _noise(like, mask, rng):
    raw = torch.zeros_like(like)
    raw[:, mask] = torch.randn(len(like), int(mask.sum()), generator=rng, dtype=like.dtype).to(like.device)
    return controls._scaled(raw, like, mask, mask, 'noise').values


@torch.no_grad()
def score_question(models, routes, qid, protocol, plan, step, calibration, *, diagnostic, confirm=False):
    """Score all four routes jointly before constructing cyclic controls.

    Gather the union of native and requested donor rows; never stash a stack
    of full hidden sequences. Only the two student segment entries need all tokens.
    """
    actor, ref, plus, base, student, teacher = models.args
    device = next(actor.parameters()).device
    sa, ta = [torch.as_tensor(space.actions, device=device) for space in (student, teacher)]
    pairs = transport.sample_layers(plan, controls.generator(SEED, 99, step, qid, 0, 'plan_c_layers'))
    noise_rng = controls.generator(SEED, 99, step, qid, 0, 'plan_c_noise')
    layouts = [build_anchors(student, r.student, r.teacher, r.ids, torch.zeros(len(r.ids), device=device),
                             mode='fixed', protocol=protocol) for r in routes]
    result = []
    for i, (r, layout) in enumerate(zip(routes, layouts, strict=True)):
        ids = torch.tensor(r.student.ids+r.ids, device=device)
        rows, sampled = objective.response_rows(student, r.student, r.ids)
        rows, sampled = rows.to(device), sampled.to(device)
        t_ids = torch.cat((ids.new_tensor(r.teacher.ids), ta[sampled]))
        trows = rows+len(r.teacher.ids)-len(r.student.ids)
        post = layout.student
        p = len(layout.boundaries)
        ix = post[p:]-1
        timing = torch.cat((post, ix))
        taps = range(36) if diagnostic else ()
        h, _, actor_entry = native(actor, ids, entry=24 if diagnostic else None)
        lp, ranks = objective.chunked_log_probs(h[rows], actor.lm_head.weight, sa, k=16)
        h0, ref_blocks, ref_entry = native(ref, ids, taps, timing, 24 if diagnostic else None)
        ref_lp, _ = objective.chunked_log_probs(h0[rows], ref.lm_head.weight, sa, ranks=sampled[:, None])
        aux = {}
        if diagnostic:
            j = (i-1) % 4  # This source is also needed by recipient j.
            mapped, mapped_mask = _mismatch_layout(layouts[j], layout)
            post_t = torch.cat((layout.teacher, mapped))
            predict = torch.cat((layout.teacher[p:]-1, mapped[p:]-1))
            gather = torch.cat((post_t, predict))
            taps = range(28)
        else:
            gather, taps = None, ()
        w0, b0, start = native(base, t_ids, taps, gather, 19 if diagnostic else None)
        wp, bp, rev_start = native(plus, t_ids, taps, gather, 19 if diagnostic and confirm else None)
        teacher_lp = [objective.chunked_log_probs(z[trows], model.lm_head.weight, ta, ranks=ranks)[0]
                      for z, model in ((wp, plus), (w0, base))]
        direct = objective.freeze_direct(ranks, lp, *teacher_lp, sampled, ref_lp[:, 0])
        if diagnostic:
            idx = ix-rows[0]
            ri, q = ranks[idx], lp[idx].softmax(1)
            ref_gram = relation(torch.stack([ref_blocks[l][:len(post)] for l in range(36)]), p)
            b = len(post_t)
            raw_gram = []
            for lo, hi in ((0, len(layout.teacher)), (len(layout.teacher), b)):
                raw_gram.append(relation(torch.stack([bp[l][lo:hi] for l in range(28)]), p)
                                -relation(torch.stack([b0[l][lo:hi] for l in range(28)]), p))
            # Linear head commutes with the velocity sum, RMSNorm does not.
            vel_weights = velocity_weights(plan).to(device=device, dtype=torch.float32)
            vel = sum(vel_weights[l]*(base.model.norm(bp[l][b:].float()).float()
                                      -base.model.norm(b0[l][b:].float()).float()) for l in range(27))
            hybrid = base.model.norm(segment(start, plus, base, 19, 25)[predict])
            features = dict(PATH=hybrid.float()-w0[predict].float(), VEL=vel)
            if confirm:
                rev = plus.model.norm(segment(rev_start, base, plus, 19, 25)[predict])
                features['reverse'] = wp[predict].float()-rev.float()
            out = selected(wp[predict[:len(ix)]], plus.lm_head.weight, ta, ri)-selected(
                w0[predict[:len(ix)]], base.lm_head.weight, ta, ri)
            aux.update(q=q, ranks=ri, ix=ix, out=out, initial=ref_gram, features=features,
                       gram=raw_gram, mapped_mask=mapped_mask, actor_entry=actor_entry,
                       ref_entry=ref_entry, base_path=selected(h0[ix], ref.lm_head.weight, sa, ri),
                       base_vel=lens(ref, ref_blocks[34][len(post):], sa, ri)
                                -lens(ref, ref_blocks[23][len(post):], sa, ri),
                       meta=dict(top16_mass=float(lp[idx].double().exp().sum()), rows=len(ix),
                                 entropy=float(-torch.special.xlogy(q, q).sum()),
                                 control_mass=float((q*(ri >= len(sa)-3)).sum())))
        result.append(Route(qid, i, ids, rows, h0[rows], direct, layout, pairs, aux))
    if not diagnostic:
        return result
    if 'tau' not in calibration:
        rms = torch.cat([row_center(r.aux['gram'][0], r.layout.mask)[1] for r in result], dim=1)
        calibration['tau'] = [float(t[t > 0].median()) if (t > 0).any() else 0. for t in rms]
        calibration['tau_source'] = qid
    tau = torch.tensor(calibration['tau'], device=device)
    pair_i = [i for i, _ in pairs]
    for i, r in enumerate(result):
        a, src = r.aux, result[(i+1) % 4].aux
        mask = r.layout.mask
        raw = a['gram'][0].masked_fill(~mask, 0)
        wrong = src['gram'][1]
        if wrong.shape != raw.shape:  # Source may have zero body tokens.
            wrong = torch.zeros_like(raw)
        mis = controls._scaled(wrong, raw, mask, src['mapped_mask'], 'mismatch')
        rng = controls.generator(SEED, 99, step, qid, i, 'v4-controls')
        a['meta'].update(gram_mapped_fraction=mis.mapped_fraction, zero_rows=mis.zero_rows,
                         repeated_routes=4-len({x.ids for x in routes}))
        a['3M'] = dict(true=raw[pair_i], mismatch=mis.values[pair_i], noise=_noise(raw[pair_i], mask, noise_rng))
        a['36M'] = dict(true=raw)
        a['RC'] = dict(true=rc_target(raw, mask, tau), mismatch=rc_target(mis.values, mask, tau),
                       noise=rc_target(_noise(raw, mask, rng), mask, tau), ungated=row_center(raw, mask)[0])
        a['meta']['rc_energy'] = {key: float(val.square().sum()) for key, val in a['RC'].items()}
        n = len(a['ix'])
        for family in ('VEL', 'PATH'):
            truth = selected(a['features'][family][:n], base.lm_head.weight, ta, a['ranks'])
            mapped = src['features'][family][len(src['ix']):]
            mismatch = selected(mapped, base.lm_head.weight, ta, a['ranks']) if len(mapped) else torch.zeros_like(truth)
            noise = torch.randn(truth.shape, generator=rng).to(device)
            matched, mm = energy_match(mismatch, truth, a['q'])
            noisy, nm = energy_match(noise, truth, a['q'])
            a[family] = dict(true=truth, mismatch=matched, noise=noisy, out=a['out'], ungated=truth)
            a['meta'][family] = dict(mismatch_energy=mm, noise_energy=nm, mapped_rows=len(mapped))
            if confirm and family == 'PATH':
                rev = selected(a['features']['reverse'][:n], plus.lm_head.weight, ta, a['ranks'])
                left, right = [z-z.mean(1, keepdim=True) for z in (truth, rev)]
                a['meta']['reverse'] = dict(dot=float((left*right).sum()), energy=float(right.square().sum()),
                                            forward_energy=float(left.square().sum()))
    for r in result:
        for field in ('features', 'gram', 'mapped_mask', 'out'):
            del r.aux[field]
    return result


def aux_loss(models, r, name, plan, actions):
    family, mode = family_mode(name)
    actor, ref, a = models.actor, models.reference, r.aux
    y = a[family][mode]
    if family in ('PATH', 'VEL'):
        path = family == 'PATH'
        start = a['ref_entry' if path else 'actor_entry']
        end = segment(start, actor, ref, 24, 34, suffix=path)
        x = lens(ref, end[a['ix']], actions, a['ranks'])
        if not path:
            x = x-lens(ref, start[0][0, a['ix']], actions, a['ranks'])
        x = x-a['base_path' if path else 'base_vel']
        return odds_loss(x, y, a['q'], ungated=mode == 'ungated')
    sampled = family == '3M'
    which = [j for _, j in r.pairs] if sampled else list(range(36))
    _, h, _ = native(actor, r.ids, sorted(set(which)), r.layout.student)
    x = relation(torch.stack([h[l] for l in which]), len(r.layout.boundaries))
    if family != 'RC':
        x = x-a['initial'][which]
    if sampled:
        loss = objective._row_loss(x-y, r.layout.mask)
    else:
        loss = bary_loss(x, y, plan, r.layout.mask, linear=family == 'RC')
    return loss, None


def gradients(models, routes, actions, kind, alpha, plan=None):
    """One physical route at a time; weights are held fixed across the logical batch."""
    actor = models.actor
    actor.zero_grad(set_to_none=True)
    # Action segments use explicit checkpointing, not HF's second checkpoint wrapper.
    actor.train(family_mode(kind)[0] not in ('PATH', 'VEL'))
    count = sum(len(r.rows) for r in routes)
    total = torch.zeros(5, dtype=torch.float64, device=actions.device)
    for r in routes:
        if kind in ('s', 'k'):
            h = native(actor, r.ids)[0][r.rows]
            if kind == 's':
                loss = objective.direct_loss(h, actor.lm_head.weight, actions, r.target, alpha=0., global_tokens=count)
            else:
                lp, _ = objective.chunked_log_probs(h, actor.lm_head.weight, actions, ranks=r.target.sampled[:, None])
                loss = alpha*objective.low_var_kl(lp[:, 0], r.target.reference).sum()/count
        else:
            loss, stats = aux_loss(models, r, kind, plan, actions)
            loss = loss/len(routes)
            if stats is not None:
                total += stats
        loss.backward()
    actor.eval()
    g = {key: p.grad.detach() for key, p in actor.named_parameters() if p.grad is not None}
    actor.zero_grad(set_to_none=True)
    num, den, active, square, possible = total.tolist()
    gated = family_mode(kind)[0] in ('VEL', 'PATH') if kind not in ('s', 'k') else False
    if gated and set(g) != {key for key, _ in actor.named_parameters() if in_segment(key)}:
        raise ValueError('action gradient escaped or missed a segment parameter')
    return g, dict(a=(num/den if den else 0.) if gated else 1., gap_mass=num, ungated_mass=den,
                   active_pairs=active, eligible_pairs=possible, pair_ess=num*num/square if square else 0.)


def in_segment(key):
    return key.startswith('model.layers.') and 24 <= int(key.split('.')[2]) <= 34


def tiles(x):
    return x.view(-1).split(TILE)


def cross(vectors, device, *, first_only=False):
    """Stream partial FP64 Gram matrices without flattening 4B parameters.

    Return all-coordinate and common 24:34 Grams. For auxiliary gradients
    compute only the new row; all missing parameters are exact zeros.
    """
    n = len(vectors)
    acc = torch.zeros(2, 1 if first_only else n, n, device=device, dtype=torch.float64)
    for key, x in vectors[0].items():
        views = [tiles(v[key]) if key in v else None for v in vectors]
        for i, t in enumerate(views[0]):
            mat = torch.stack([view[i].to(device) if view is not None else torch.zeros_like(t, device=device)
                               for view in views]).double()
            row = (mat[:1] if first_only else mat) @ mat.T
            acc[0] += row
            if in_segment(key):
                acc[1] += row
    if not torch.isfinite(acc).all():
        raise FloatingPointError('non-finite gradient geometry')
    return acc.cpu()


def projection(gk, kk):
    return gk/kk if kk > 0 else 0.


def bounded_scale(norm_g, norm_w, norm_d, local_d, ref, gate):
    if min(norm_g, norm_w, norm_d, local_d, ref, gate) <= 0:
        return 0.
    return min(RHO*norm_d*gate/max(norm_g, ref), local_d/norm_w)


def norm2(x, gram):
    return max(0., float(x @ gram @ x))


def metrics(gram, local, ref, gate):
    """Basis [s,k,Hs,Hk,uD,g]. Projection and dose use B only, never H."""
    s, k, hs, hk, ud, g = torch.eye(6, dtype=torch.float64)
    def perp(x, axis, m):
        return x-projection(float(x @ m @ axis), norm2(axis, m))*axis
    def norm(x, m=gram):
        return math.sqrt(norm2(x, m))
    h = perp(hs, hk, gram)
    denom = norm(hs)*norm(ud)
    def describe(x, m=gram):
        out = dict(norm=norm(x, m))
        for key, v in dict(h=h, Hs=hs, Hk=hk, Hf=hs+hk, s=s, k=k, d=s+k).items():
            dot = float(x @ m @ v)
            scale = norm(x, m)*norm(v)
            out[key] = dict(dot=dot, cos=dot/scale if scale else None, J=dot/denom if denom else 0.)
        return out
    def equal(x, m):
        return x*(RHO*norm(ud)/norm(x, m)) if norm(x, m) else x*0
    w, p = perp(g, k, local), perp(s, k, local)
    unique = perp(w, p, local)
    scale = bounded_scale(norm(g, local), norm(w, local), norm(ud), norm(ud, local), ref, gate)
    return dict(raw=describe(g, local), projected=describe(w, local), equal=describe(equal(w, local), local),
                natural=describe(scale*w, local), unique=describe(unique, local),
                p_B=describe(perp(s, k, gram)), p_R=describe(p, local), d=describe(s+k),
                u_D=describe(ud), h=describe(h), scale=scale, local_d=norm(ud, local),
                projection=projection(float(g @ local @ k), norm2(k, local)), s_ref=ref)


@torch.no_grad()
def direct_state(params, s, k, clip, lr):
    state = {}
    for key, p in params.items():
        target = state[key] = torch.empty_like(p)
        for orig, dst, a, b in zip(tiles(p), tiles(target), tiles(s[key]), tiles(k[key]), strict=True):
            d = (a.to(p.device)+b.to(p.device))*clip
            dst.copy_(orig-lr*(d/(d.abs()+1e-8)+.01*orig))
    return state


@torch.no_grad()
def direct_geometry(params, references, lr):
    # First four basis vectors are on host. Keep one immutable D on device;
    # compute its realized parameter displacement in tiles, not a second copy.
    device = next(iter(params.values())).device
    base = cross(references, device)
    clip = min(1., 1/(math.sqrt(max(0., float(base[0, :2, :2].sum())))+1e-6))
    state = direct_state(params, *references[:2], clip, lr)
    gram = torch.zeros(2, 6, 6, dtype=torch.float64)
    gram[:, :4, :4] = base
    steps = {}
    for key, p in params.items():
        # A single parameter at a time (the tied embedding is the largest).
        u = p-state[key]
        row = cross([{key: u}, *references], device, first_only=True)[:, 0]
        gram[:, 4, 4] += row[:, 0]
        gram[:, 4, :4] += row[:, 1:]
        steps[key] = float(row[0, 0])
        del u
    gram[:, :4, 4] = gram[:, 4, :4]
    return state, gram, clip, steps


@torch.no_grad()
def proposal_gram(base, params, state, refs, grad, truth=None):
    device = next(iter(params.values())).device
    row = cross([grad, *refs]+([truth] if truth is not None else []), device, first_only=True)[:, 0]
    gram = base.clone()
    gram[:, 5, 5] = row[:, 0]
    gram[:, 5, :4] = row[:, 1:5]
    dot = torch.zeros(2, device=device, dtype=torch.float64)
    for key, g in grad.items():
        for t, orig, d in zip(tiles(g), tiles(params[key]), tiles(state[key]), strict=True):
            prod = t.double().dot((orig-d).double())
            dot[0] += prod
            if in_segment(key):
                dot[1] += prod
    gram[:, 5, 4] = dot.cpu()
    gram[:, :5, 5] = gram[:, 5, :5]
    return gram, float(row[0, -1]) if truth is not None else None


@torch.no_grad()
def make_trial(grad, k, state, coef, scale, steps):
    """Recycle detached g as the trial buffer; D and origin are never written."""
    device = next(iter(state.values())).device
    trial = state.copy()
    counts = torch.zeros(2, dtype=torch.int64, device=device)
    by_layer = defaultdict(lambda: [0., 0.])
    for key, g in grad.items():
        layer = key.split('.')[2] if key.startswith('model.layers.') else 'root'
        d = state[key]
        v2 = torch.zeros((), dtype=torch.float64, device=device)
        for t, kt, dt in zip(tiles(g), tiles(k[key]), tiles(d), strict=True):
            t.add_(kt.to(device), alpha=-coef).mul_(scale)
            v2 += t.double().square().sum()
            torch.sub(dt, t, out=t)
            counts[0] += torch.count_nonzero(t != dt)
            counts[1] += torch.count_nonzero(t.bfloat16() != dt.bfloat16())
        trial[key] = g
        by_layer[layer][0] += float(v2)
        by_layer[layer][1] += steps[key]
    total = sum(v.numel() for v in state.values())
    return trial, dict(changed_weights=float(counts[0])/total, changed_weights_bf16=float(counts[1])/total,
                       layer_step_ratios={l: math.sqrt(x/y) if y else None for l, (x, y) in by_layer.items()})


def checksum(state):
    # Exact integer checksum of all FP32 bit patterns plus storage/version identity.
    total = sum(x.detach().view(torch.int32).sum(dtype=torch.int64) for x in state.values())
    return int(total), tuple((x.data_ptr(), x._version) for x in state.values())


@contextmanager
def installed(params, state):
    """A trial has no autograd graph. Restore pointers, never subtract a perturbation."""
    if params.keys() != state.keys():
        raise ValueError('incomplete trial state')
    old = {key: p.data for key, p in params.items()}
    try:
        for key, p in params.items():
            p.data = state[key]
        yield
    finally:
        for key, p in params.items():
            p.data = old[key]


def uniform_rows(n, limit):
    if limit is None or n <= limit:
        return list(range(n))
    return [i*(n-1)//(limit-1) for i in range(limit)]


@torch.no_grad()
def tiled_kl(hidden, weights, actions, *, chunk=4096, positions=128):
    """Return per-row K(P||0), K(D||0), K(P||D), changed-logit counts.

    Inputs are triples in trial,D,S0 order. Keep no full-vocabulary cache.
    Running log-sum-exp weights merge the conditional expectations exactly.
    """
    rows = torch.as_tensor(actions, device=hidden[0].device)
    result = []
    changed = rows.new_zeros(2)
    for hs in zip(*(h.split(positions) for h in hidden), strict=True):
        z = hs[0].new_full((3, len(hs[0])), -math.inf, dtype=torch.float64)
        mean = torch.zeros_like(z)
        for tile in rows.split(chunk):
            logits = [h @ w.index_select(0, tile).to(h.dtype).T for h, w in zip(hs, weights, strict=True)]
            changed[0] += torch.count_nonzero(logits[0] != logits[1])
            changed[1] += torch.count_nonzero(logits[0].bfloat16() != logits[1].bfloat16())
            x, d, ref = [l.double() for l in logits]
            new = torch.logaddexp(z, torch.stack([l.logsumexp(1) for l in (x, d, ref)]))
            px, pd = (x-new[0, :, None]).exp(), (d-new[1, :, None]).exp()
            mean *= (z-new).exp()[[0, 1, 0]]
            mean += torch.stack([(px*(x-ref)).sum(1), (pd*(d-ref)).sum(1), (px*(x-d)).sum(1)])
            z = new
        result.append((mean+torch.stack((z[2]-z[0], z[2]-z[1], z[1]-z[0]))).T)
    return torch.cat(result), changed


@torch.no_grad()
def evaluate(models, groups, actions, alpha, limit, d_hidden, d_head, *, direct=False):
    """Only the G table is visible to the gate. H includes every valid action."""
    actor, ref = models.actor, models.reference
    reports = {}
    for side, routes in groups.items():
        question = defaultdict(list)
        for r in routes:
            h = native(actor, r.ids)[0][r.rows]
            target = r.target
            ranks = torch.cat((target.ranks, target.sampled[:, None]), dim=1)
            lp, _ = objective.chunked_log_probs(h, actor.lm_head.weight, actions, ranks=ranks)
            shift = -(lp[:, :-1].double()*target.coefficients).sum(1)
            kl = objective.low_var_kl(lp[:, -1], target.reference).double()
            ix = uniform_rows(len(r.rows), limit)
            # G's frozen loss guard uses the same fixed monitored prediction rows.
            # H always uses all actions, even when its conditional KL is subsampled.
            if side == 'G':
                shift, kl = shift[ix], kl[ix]
            key = (r.qid, r.rep)
            if direct:
                d_hidden[key] = h[ix]
            exact, counts = tiled_kl((h[ix], d_hidden[key], r.ref_h[ix]),
                                     (actor.lm_head.weight, d_head, ref.lm_head.weight), actions)
            vals = torch.stack([shift.sum(), kl.sum(), *exact.sum(0), *counts]).tolist()
            question[r.qid].append([len(shift), len(ix), *vals])
        def summarize(vals):
            n, m, loss, kl, k0, kd, move, changed, bf = map(sum, zip(*vals))
            return dict(tokens=n, kl_rows=m, shift=loss/n, sampled_kl=kl/n, full=(loss+alpha*kl)/n,
                        K=k0/m, delta_K=(k0-kd)/m, K_move=move/m, changed_logits=changed/(m*len(actions)),
                        changed_logits_bf16=bf/(m*len(actions)))
        totals = summarize([row for values in question.values() for row in values])
        by_q = {qid: summarize(values) for qid, values in question.items()}
        ordered = sorted(row['delta_K'] for row in by_q.values())
        reports[side] = dict(totals, questions=by_q, max_delta_K=ordered[-1],
                             p95_delta_K=ordered[math.ceil(.95*len(ordered))-1])
    return reports


def gate_result(geom, trial, baseline, tolerance, changed):
    g, d = trial['G'], baseline['G']
    reasons = []
    if geom['natural']['s']['dot'] <= 0:
        reasons.append('nonpositive_B_shift')
    if not changed or not g['changed_logits']:
        reasons.append('unresolved_precision')
    if g['delta_K'] > tolerance['K']:
        reasons.append('KL')
    for field in ('shift', 'full'):
        if g[field]-d[field] > tolerance[field]:
            reasons.append(field)
    return reasons


def cpu_vector(vector):
    return {key: t.cpu() for key, t in vector.items()}


def monitor_rep(qid):
    return int(fingerprint('v4-monitor', qid)[:8], 16) % 4


def memory(device):
    result = {}
    if sys.platform == 'linux':
        import resource
        result['host_peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if device.type == 'cuda':
        result.update(gpu_peak_allocated=torch.cuda.max_memory_allocated(), gpu_peak_reserved=torch.cuda.max_memory_reserved())
    return result


def shoot_block(models, batches, protocol, plan, tag, alpha, calibration, winner=None):
    """One independent matched block. No updates persist, including on exceptions."""
    started = time.monotonic()
    actor, ref, plus, base, student, _ = models.args
    params = dict(actor.named_parameters())
    device = next(actor.parameters()).device
    actions = torch.tensor(student.actions, device=device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for model in (ref, plus, base):
        model.to(device).eval().requires_grad_(False)
    ref.tie_weights()
    actor.eval()
    plan_gpu = plan.to(device)
    scored = {}
    step = 1 if tag == 'S0' else int(tag.split('@')[1])
    for side in ('B', 'H'):
        scored[side] = [r for qid, routes in batches[side].items()
                        for r in score_question(models, routes, qid, protocol, plan, step, calibration,
                                               diagnostic=side == 'B', confirm=bool(winner))]
    for model in (ref, plus, base):
        model.cpu()
    # Only the frozen readout and last residual block are used during the trials.
    for layer in (ref.lm_head, ref.model.norm, ref.model.layers[35]):
        layer.to(device)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    b, h = scored['B'], scored['H']
    groups = dict(G=[r for r in b if r.rep == monitor_rep(r.qid)], H=h)
    score_s = time.monotonic()-started
    refs = [cpu_vector(gradients(models, routes, actions, kind, alpha)[0])
            for routes in (b, h) for kind in ('s', 'k')]
    state, shared, clip, step2 = direct_geometry(params, refs, protocol.lr)
    signature = checksum(state)
    d_hidden = {}
    def evaluate_state(direct=False):
        return evaluate(models, groups, actions, alpha, None if winner else 64, d_hidden,
                        state['model.embed_tokens.weight'], direct=direct)
    with installed(params, state):
        baseline = evaluate_state(True)
        repeat = evaluate_state()
    tolerance = {side: {k: abs(repeat[side][k]-baseline[side][k]) for k in ('K', 'shift', 'full')}
                 for side in groups}
    result = dict(snapshot=tag, alpha=alpha, clip=clip, score_s=score_s, D_checksum=signature[0],
                  baseline_s=time.monotonic()-started-score_s, tolerance=tolerance, basis=['s', 'k', 'Hs', 'Hk', 'uD', 'g'],
                  B=[dict(id=r.qid, rep=r.rep, G=r.rep == monitor_rep(r.qid),
                          pairs=r.pairs, **r.aux['meta']) for r in b],
                  H=list(batches['H']), trials={'D': baseline, 'origin': evaluate_state()})
    refs_norm = calibration.setdefault('s_ref', {})
    truth = None
    truth_key = None
    for name in proposals(winner):
        t = time.monotonic()
        family, mode = family_mode(name)
        local = family in ('PATH', 'VEL')
        if family != truth_key or mode not in ('mismatch', 'noise'):
            truth = None
        g, gap = gradients(models, b, actions, name, alpha, plan_gpu)
        gram, product = proposal_gram(shared, params, state, refs, g, truth)
        if mode == 'true':
            if tag == 'S0':
                refs_norm[family] = math.sqrt(float(gram[0, 5, 5]))
            if family != '36M' and (not winner or family == winner):
                truth = {key: t.to('cpu', copy=True) for key, t in g.items()}
                truth_key = family
        common = metrics(gram[0], gram[1], refs_norm[family], gap['a'])
        geom = common if local else metrics(gram[0], gram[0], refs_norm[family], gap['a'])
        trial, changes = make_trial(g, refs[1], state, geom['projection'], geom['scale'], step2)
        with installed(params, state):
            with installed(params, trial):
                measured = evaluate_state()
            if any(p.data_ptr() != state[key].data_ptr() for key, p in params.items()) or checksum(state) != signature:
                raise ValueError('Direct state changed between proposals')
        del trial, g
        reasons = gate_result(geom, measured, baseline, tolerance['G'], changes['changed_weights'])
        for side in groups:
            for field in ('shift', 'full'):
                measured[side]['gain_'+field] = baseline[side][field]-measured[side][field]
        block = dict(**measured, geometry=geom, common_R_equal=common['equal'], gap=gap, **changes,
                     gram=gram[0].tolist(), gram_R=gram[1].tolist(), truth_dot=product, restored=True,
                     accepted=not reasons, rejected_by=reasons, elapsed_s=time.monotonic()-t)
        if product is not None:
            pos = result['trials'][family+'.true']
            diff2 = pos['gram'][5][5]+float(gram[0, 5, 5])-2*product
            block['true_minus_control'] = dict(norm=math.sqrt(max(0., diff2)),
                **{x: pos['geometry']['raw'][x]['dot']-geom['raw'][x]['dot'] for x in ('h', 'Hs', 'Hk', 'Hf')})
        block['accepted_J'] = {x: 0. if reasons else geom['natural'][x]['J'] for x in ('h', 'Hs', 'Hk', 'Hf')}
        block['accepted_H'] = {x: 0. if reasons else measured['H'][x] for x in ('gain_full', 'gain_shift', 'delta_K')}
        result['trials'][name] = block
    result.update(elapsed_s=time.monotonic()-started, **memory(device))
    return result


def summary(values):
    n = len(values)
    avg = statistics.mean(values)
    sd = statistics.stdev(values) if n >= 2 else None
    leave = [(sum(values)-v)/(n-1) for v in values] if n >= 2 else []
    out = dict(n=n, mean=avg, sd=sd, snr=avg/sd if sd else None, positive=sum(v > 0 for v in values),
               leave_one_out=[min(leave), max(leave)] if leave else None)
    if n == 12:
        rng = random.Random(20261227)
        boot = sorted(sum(rng.choices(values, k=n))/n for _ in range(5000))
        out['bootstrap_lower95'] = boot[250]
    if n in (4, 12):
        out['signflip_p_two_sided'] = sum(abs(sum(a*b for a, b in zip(signs, values))) >= abs(sum(values))
                                          for signs in itertools.product((-1, 1), repeat=n))/2**n
    return out


def statistics_by_snapshot(blocks, winner):
    data = defaultdict(list)
    for block in blocks:
        trials = block['trials']
        for name in proposals(winner):
            row = trials[name]
            for x in ('h', 'Hs', 'Hf', 'Hk'):
                for key in ('raw', 'projected', 'equal', 'natural', 'unique'):
                    data[f'{name}/{key}/{x}'].append(row['geometry'][key][x]['J'])
                data[f'{name}/accepted/{x}'].append(row['accepted_J'][x])
            for key in ('gain_shift', 'gain_full', 'delta_K'):
                data[f'{name}/H/{key}'].append(row['H'][key])
                data[f'{name}/accepted_H/{key}'].append(row['accepted_H'][key])
            data[f'{name}/acceptance'].append(int(row['accepted']))
            family, mode = family_mode(name)
            if family == '36M' and 'RC.true' in trials:
                family, mode = 'RC', 'bridge'
            if mode != 'true':
                true = trials[family+'.true']
                for kind in ('natural', 'equal', 'accepted'):
                    def value(rec):
                        return rec['accepted_J']['h'] if kind == 'accepted' else rec['geometry'][kind]['h']['J']
                    data[f'{family}.true-minus-{name}/{kind}/h'].append(value(true)-value(row))
    return {k: summary(v) for k, v in data.items()}


def load_models(cfg, spaces, device):
    from transformers import AutoModelForCausalLM
    def load(key, dtype):
        return AutoModelForCausalLM.from_pretrained(cfg['models'][key], torch_dtype=dtype,
               local_files_only=True, trust_remote_code=False, attn_implementation='sdpa').eval()
    actor = load('qwen4', torch.float32).to(device)
    actor.tie_weights()
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    ref = load('qwen4', torch.float32)
    plus = load('justrl', torch.bfloat16)
    base = load('r1_15', torch.bfloat16)
    for model in (actor, ref, plus, base):
        if (model.lm_head.weight is model.model.embed_tokens.weight) != model.config.tie_word_embeddings:
            raise ValueError('embedding alias mismatch')
        if getattr(model.config, 'attention_dropout', 0) or getattr(model.config, 'use_sliding_window', False):
            raise ValueError('expected deterministic full attention')
    return workers.Models(actor, ref, plus, base, *spaces)


def run(a):
    started = time.monotonic()
    meta, cfg, protocol, spaces, plan, rows = validate(a)
    path = a.out_dir/('dry_run.json' if a.dry_run else 'plan_c_v4_shootout_report.json')
    report = dict(schema='plan_c_v4_shootout_v1', script_sha256=rd.sha(Path(__file__)), mode=a.mode, winner=a.winner, gpu_uuid=a.gpu_uuid,
                  metadata=meta, status='validated', proposals=proposals(a.winner), snapshots={}, calibration={},
                  selection='fixed', actor_precision='fp32_no_tf32', teacher_precision='bf16', rho=RHO,
                  bf16_fractions='rounded FP32 values, not a second forward',
                  optimizer='same_state_reset_AdamW', kl_rows_per_route='all' if a.winner else 64)
    def save(status):
        report.update(status=status, elapsed_s=time.monotonic()-started)
        publish(path, report)
        print(f'{status} {path} elapsed={report["elapsed_s"]:.2f}s', flush=True)
    if a.dry_run:
        save('validated')
        return
    def capped():
        return a.max_minutes is not None and time.monotonic()-started >= a.max_minutes*60
    if capped():
        save('time_capped')
        return
    # Match the release's driver-level verification, independent of torch's UUID repr.
    import ctypes
    from uuid import UUID
    driver = ctypes.CDLL('libcuda.so.1')
    dev, uuid = ctypes.c_int(), (ctypes.c_ubyte*16)()
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(dev), 0)
            or driver.cuDeviceGetUuid(ctypes.byref(uuid), dev) or 'GPU-'+str(UUID(bytes=bytes(uuid))) != a.gpu_uuid):
        raise ValueError('visible device UUID mismatch')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    prop = torch.cuda.get_device_properties(device)
    if torch.cuda.device_count() != 1:
        raise ValueError('expected exactly one visible device')
    torch.cuda.set_per_process_memory_fraction(min(1., 68*2**30/prop.total_memory), device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = load_models(cfg, spaces, device)
    for tag in a.snapshots:
        if capped():
            save('time_capped')
            return
        if tag != 'S0':
            snap = a.r10_dir/'exports'/tag
            config = models.actor.config
            version = pe.Version(**read(snap/'manifest.json')['identity'])
            pe.refill_hf(models.actor, pe.load_fused(config, pe.read_snapshot(snap, config, version)))
        snapshot = report['snapshots'][tag] = dict(blocks=[])
        for i, block in enumerate(meta['blocks']):
            if capped():
                save('time_capped')
                return
            batches = {side: {qid: [models.route(r, protocol) for r in rows[tag][qid]] for qid in ids}
                       for side, ids in block.items()}
            calibration = report['calibration'].setdefault(str(i), {})
            if i:
                # One unlabeled calibration question for all RC rows, not one per block.
                for field in ('tau', 'tau_source'):
                    calibration[field] = report['calibration']['0'][field]
            print(f'{tag} block {i+1}/{len(meta["blocks"])}', flush=True)
            result = shoot_block(models, batches, protocol, plan, tag, meta['snapshots'][tag]['alpha'],
                                 calibration, a.winner)
            snapshot['blocks'].append(result)
            snapshot['statistics'] = statistics_by_snapshot(snapshot['blocks'], a.winner)
            save('running')
            gc.collect()
            torch.cuda.empty_cache()
    save('complete')


if __name__ == '__main__':
    run(args)
