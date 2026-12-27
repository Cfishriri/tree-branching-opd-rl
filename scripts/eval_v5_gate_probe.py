"""Blind V5 teacher-competence probe on frozen cal4 and S0.4.eval response prefixes.

No generation, grading or training. Each model makes one pass over the same
routes. questions.json is the blind handoff for a separate, post-hoc label join.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
from statistics import fmean, median
import sys
import time


ROOT = Path('/root/data2/w2s_mvp')
S0_ID = 'b08cc03ae0c299f1e020682ef31b04891980b66d79b278e467ec5286cb10135d'
LEGAL_ACTIONS = 151646
MODELS = {'S0': 'qwen4', 'W0': 'r1_15', 'Wp': 'justrl'}
ARCH = {'qwen4': ('qwen3', 36, 2560), 'r1_15': ('qwen2', 28, 1536), 'justrl': ('qwen2', 28, 1536)}
PANELS = ('aime24', 'aime25', 'aime26')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release', type=Path, default=ROOT/'releases/w2s_latent_opd_v3_r02')
    p.add_argument('--r10-dir', type=Path, default=ROOT/'runs/w2s_latent_opd_v3_m2_2gpu_20261226_r10')
    p.add_argument('--s0-eval-dir', type=Path, default=ROOT/'runs/w2s_latent_opd_v1_20261222_r06'/
                   'evaluation/S0.4.eval'/S0_ID/'generated', help='S0.4.eval generated/ directory')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--gpu-uuid', required=True)
    p.add_argument('--max-resp-tokens', type=int, default=2048)
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    if min(a.max_resp_tokens, a.batch_size, a.repeats) < 1 or a.repeats > 32:
        p.error('positive sizes and 1..32 repeats required')
    return a


@contextmanager
def gpu_lease(uuid):
    from w2s.latent_opd import leases, supervisor
    with ExitStack() as stack:
        observe = supervisor.nvml_observer()
        stack.callback(observe.close)

        def physical(u):
            if observe.index(u) != 1:
                raise ValueError('UUID does not resolve to authorized physical GPU 1')
            return u

        physical(uuid)
        lease = leases.acquire([uuid], ROOT/'locks', authorized=[uuid], mapped_uuid=physical, observe=observe)
        if lease is None:
            raise RuntimeError('GPU not idle or UUID lock busy')
        stack.callback(lease.close)
        # The existing stage scheduler also coordinates via deployment/locks.
        other = ROOT/'deployment/locks'/(uuid+'.lock')
        if not other.exists() or not other.samefile(ROOT/'locks'/(uuid+'.lock')):
            lock = leases.try_lock(other)
            if lock is None:
                raise RuntimeError('scheduler UUID lock busy')
            stack.enter_context(lock)
        yield lease


@dataclass(frozen=True)
class Route:
    panel: str
    qid: str
    rep: int
    seed: int
    prompts: tuple  # native student and native teacher prompts
    ranks: tuple    # shared legal ranks, including real control actions
    body: tuple     # unpadded response indices, excluding all controls


def route(student, prompts, panel, qid, rep, seed, ids):
    body = student.text_positions(ids)
    return Route(panel, qid, rep, seed, prompts, tuple(student.rank[i] for i in ids), body)


def inputs(a):
    from transformers import AutoConfig
    from w2s.latent_opd import assets, worker_entry, workers
    from w2s.latent_opd.eval_runner import read_json
    from w2s.latent_opd.spec import Protocol, fingerprint
    from w2s.latent_opd.tokens import render

    root = a.r10_dir
    doc = read_json(root/'frozen.json')
    cfg, protocol = doc['runtime'], Protocol(**doc['protocol'])
    paths = {k: cfg['models'][k] for k in MODELS.values()}
    contexts = []
    for key, path in paths.items():
        folder = Path(path)
        index = folder/'model.safetensors.index.json'
        files = set(read_json(index)['weight_map'].values()) if index.is_file() else {'model.safetensors'}
        if not files or not all((folder/file).is_file() for file in files):
            raise ValueError('missing frozen model files: '+key)
        c = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        contexts.append(c.max_position_embeddings)
        if (c.model_type, c.num_hidden_layers, c.hidden_size) != ARCH[key]:
            raise ValueError('wrong architecture: '+key)
    # Binds all three tokenizers, checks full byte bijection and identical teacher templates.
    spaces = worker_entry._spaces(cfg)
    if any(len(s.actions) != LEGAL_ACTIONS for s in spaces):
        raise ValueError('wrong legal action count')

    def prompts(text):
        return tuple(render(s, text, protocol=protocol).ids for s in spaces)

    cal = read_json(root/'cal4.json')
    cal_id = fingerprint('calibration', cal)
    plan = root/'plan4.json'
    if len(cal) != 256 or (plan.is_file() and read_json(plan)['calibration_id'] != cal_id):
        raise ValueError('missing or foreign cal4 calibration')
    if not plan.is_file():
        print('WARNING plan4 unavailable: calibration lineage unverified', flush=True)
    requests = workers.requests([dict(id=r['id'], text=r['text']) for r in cal], 0, protocol, calibration=True)
    workers.validate_outputs(requests, cal, spaces[0], protocol.response_cap)
    cap = a.max_resp_tokens
    routes = [route(spaces[0], prompts(r['text']), 'cal4', r['id'], r['rep'], r['seed'], r['token_ids'][:cap])
              for r in cal]

    # Project panels to the two blind fields at ingestion. Never open any graded blocks.
    def blind(obj):
        return (obj['id'], obj['text']) if 'text' in obj else {p: obj[p] for p in PANELS if p in obj}

    panels = json.loads((root/'inputs/panels.json').read_bytes(), object_hook=blind)
    questions = {(p, qid): text for p in PANELS for qid, text in panels[p]}
    if any(len(panels[p]) != 30 for p in PANELS) or len(questions) != 90:
        raise ValueError('expected 30 unique questions in each AIME panel')
    del panels
    if {assets.normalized(r['text']) for r in cal} & {assets.normalized(t) for t in questions.values()}:
        raise ValueError('calibration/evaluation overlap')
    generated = a.s0_eval_dir
    if generated.name != 'generated' or generated.parent.name != S0_ID:
        raise ValueError('not the frozen S0.4.eval generated directory')
    blocks, selected = {}, {}
    for path in sorted(generated.glob('aime*.json')):
        block = read_json(path)
        digest = fingerprint('generated', [S0_ID, path.stem, block['records']])
        if block['sha256'] != digest:
            raise ValueError('S0 block checksum mismatch: '+path.name)
        blocks[path.stem] = digest
        for row in block['records']:
            p, q, r = row['panel'], row['qid'], row['rep']
            if (p, q) not in questions or row['seed'] != assets.seed(p, q, r, root=protocol.eval_seed):
                raise ValueError('S0 question/seed mismatch')
            if r >= a.repeats:
                continue
            if (p, q, r) in selected or not row['token_ids']:
                raise ValueError('duplicate or empty S0 route')
            selected[p, q, r] = row['seed'], row['token_ids'][:cap]
    if len(blocks) != 54 or len(selected) != 90*a.repeats:
        raise ValueError('incomplete S0.4.eval blocks or fixed first repeats')
    for (p, q), text in sorted(questions.items()):
        pair = prompts(text)
        for r in range(a.repeats):
            routes.append(route(spaces[0], pair, p, q, r, *selected[p, q, r]))
    # Evaluation prompts can be longer than the training prompt budget. Never truncate them.
    if any(len(r.prompts[int(i != 0)])+len(r.ranks) > limit
           for r in routes for i, limit in enumerate(contexts)):
        raise ValueError('native prompt and prefix exceed model context')
    meta = dict(calibration_id=cal_id, plan4_matched=plan.is_file(), s0_generation_id=S0_ID, blocks=blocks,
                frozen_id=fingerprint('r10-frozen', doc), protocol=doc['protocol'],
                prompt_id=fingerprint('native-prompts', [(r.panel, r.qid, r.prompts) for r in routes]),
                actions_id=fingerprint('legal-actions', [s.actions for s in spaces]),
                git_commit_sha=os.environ.get('GIT_COMMIT_SHA', ''), max_resp_tokens=cap,
                repeats=a.repeats, batch_size=a.batch_size, legal_actions=LEGAL_ACTIONS,
                calibration_routes=len(cal), aime_questions=len(questions), aime_routes=len(selected))
    return paths, spaces, routes, meta


def tiled_stats(hidden, head, ranks, *, tile=8192):
    """Exact legal-vocab logp and entropy without materializing [positions, vocab].

    head is already in common-rank order. Merge tile normalizers and first
    moments in FP64; the projection uses FP32 (FP64 for double reference tests).
    """
    import torch
    h = hidden if hidden.dtype == torch.float64 else hidden.float()
    log_z = h.new_full((len(h),), -math.inf, dtype=torch.float64)
    expected = torch.zeros_like(log_z)
    target = torch.full_like(log_z, math.nan)
    for start in range(0, len(head), tile):
        z = h @ head[start:start+tile].T
        idx = ranks-start
        hit = (idx >= 0) & (idx < z.size(1))
        sampled = z.gather(1, idx.clamp(0, z.size(1)-1)[:, None]).squeeze(1)
        target = torch.where(hit, sampled.double(), target)
        peak = z.amax(1)
        z.sub_(peak[:, None])
        mass = z.exp()
        total = mass.sum(1, dtype=torch.float64)
        local_z = peak.double()+total.log()
        local_mean = peak.double()+z.mul_(mass).sum(1, dtype=torch.float64)/total
        merged = torch.logaddexp(log_z, local_z)
        expected = (log_z-merged).exp()*expected + (local_z-merged).exp()*local_mean
        log_z = merged
    return target-log_z, log_z-expected


def score_batch(model, space, head, routes, prompt_index):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    seq, rows, positions, sampled = [], [], [], []
    for i, r in enumerate(routes):
        prompt = r.prompts[prompt_index]
        ids = prompt+tuple(space.actions[k] for k in r.ranks)
        seq.append(torch.tensor(ids))
        rows.extend([i]*len(r.body))
        # y_t is predicted by the last visible prefix token, not by y_t itself.
        positions.extend(len(prompt)+t-1 for t in r.body)
        sampled.extend(r.ranks[t] for t in r.body)
    if not rows:
        return [[None, None] for _ in routes]
    device = head.device
    ids = pad_sequence(seq, batch_first=True, padding_value=space.model.pad)
    mask = torch.arange(ids.size(1)) < torch.tensor([len(x) for x in seq])[:, None]
    hidden = model.model(input_ids=ids.to(device), attention_mask=mask.to(device),
                         use_cache=False, return_dict=True).last_hidden_state
    h = hidden[torch.tensor(rows, device=device), torch.tensor(positions, device=device)]
    stats = torch.stack(tiled_stats(h, head, torch.tensor(sampled, device=device)), dim=1)
    if not torch.isfinite(stats).all():
        raise ValueError('non-finite legal logp/entropy or unmapped action rank')
    return [s.mean(0).tolist() if len(s) else [None, None]
            for s in stats.cpu().split([len(r.body) for r in routes])]


def load_model(path, device):
    import torch
    from transformers import AutoModelForCausalLM
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation='sdpa',
                                                local_files_only=True, trust_remote_code=False)
    return model.eval().requires_grad_(False).to(device)


def score_model(a, device, tag, path, space, groups, run_id, lease):
    import torch
    from w2s.latent_opd.eval_runner import publish_file, read_json
    from w2s.latent_opd.spec import fingerprint
    model, result = None, []
    prompt_index = int(tag != 'S0')
    for i, group in enumerate(groups):
        file = a.out_dir/tag/f'{i:03d}.json'
        identity = dict(run_id=run_id, model=tag, group=i, keys=[[r.panel, r.qid, r.rep] for r in group])
        if file.is_file():
            saved = read_json(file)
            scores = saved['scores']
            if (saved['identity'] != identity or len(scores) != len(group) or saved['sha256'] !=
                    fingerprint('v5-checkpoint', [identity, scores])):
                raise ValueError('foreign or corrupt checkpoint: '+str(file))
        else:
            if model is None:
                start = time.perf_counter()
                model = load_model(path, device)
                w = model.lm_head.weight
                emb = model.get_input_embeddings().weight
                if (model.lm_head.bias is not None or w.shape != emb.shape or len(w) != space.model.vocab_size
                        or (w.data_ptr() == emb.data_ptr()) != space.model.tied):
                    raise ValueError('model/action head mismatch')
                head = w.index_select(0, torch.tensor(space.actions, device=device)).float()
                print(f'{tag} loaded in {time.perf_counter()-start:.2f}s', flush=True)
            start = time.perf_counter()
            scores = []
            for j in range(0, len(group), a.batch_size):
                scores.extend(score_batch(model, space, head, group[j:j+a.batch_size], prompt_index))
            digest = fingerprint('v5-checkpoint', [identity, scores])
            publish_file(file, dict(identity=identity, fields=['mean_logp', 'mean_H'], scores=scores, sha256=digest))
            elapsed = time.perf_counter()-start
            tokens = sum(len(r.body) for r in group)
            peak = torch.cuda.max_memory_allocated()/2**30 if device == 'cuda' else 0.
            print(f'{tag} {i+1}/{len(groups)} {group[0].panel} {len(group)} routes '
                  f'{tokens/elapsed:.1f} body tok/s peak={peak:.2f} GiB', flush=True)
            if lease is not None:
                lease.verify(a.gpu_uuid)
                pids = lease.observe(a.gpu_uuid).compute_pids
                if pids is not None and set(pids)-{os.getpid()}:
                    print('WARNING external compute PID; continuing', flush=True)
        result.extend(scores)
    return result  # no model, head or device tensors escape this scope


def midrank(ordered, x):
    if not ordered or not math.isfinite(x):
        raise ValueError('invalid calibration or query')
    return (bisect_left(ordered, x)+bisect_right(ordered, x))/(2*len(ordered))


def signals(r, scores):
    row = dict(panel=r.panel, qid=r.qid, rep=r.rep, seed=r.seed, response_tokens=len(r.ranks),
               valid_body_tokens=len(r.body))
    for tag, (lp, entropy) in scores.items():
        row['mean_logp_'+tag], row['mean_H_'+tag] = lp, entropy
    if r.body:
        row.update(C_qr=row['mean_logp_Wp']-row['mean_logp_S0'], R_qr=row['mean_logp_Wp']-row['mean_logp_W0'],
                   dH_qr=row['mean_H_W0']-row['mean_H_Wp'])
    else:
        row.update(C_qr=None, R_qr=None, dH_qr=None)
    return row


def values(r):
    return dict(C=r['C_qr'], R=r['R_qr'], dH=r['dH_qr'], negH=-r['mean_H_Wp'])


def aggregate(rows, cdfs):
    valid = [r for r in rows if r['valid_body_tokens']]
    for r in rows:
        stats = values(r) if r['valid_body_tokens'] else None
        for key, ordered in cdfs.items():
            r['F_'+key] = midrank(ordered, stats[key]) if stats else 0.
        r['g_qr'] = r['F_C']*r['F_R']
    gains = [r['R_qr'] for r in valid]
    center = median(gains) if gains else None
    q = dict(panel=rows[0]['panel'], qid=rows[0]['qid'], routes=rows, g_q=fmean(r['g_qr'] for r in rows),
             R_mad=median(abs(x-center) for x in gains) if gains else None)
    for key in cdfs:
        q['F_'+key+'_q'] = fmean(r['F_'+key] for r in rows)
    return q


def run(a, device, lease=None):
    import torch
    from w2s.latent_opd.eval_runner import publish_file
    from w2s.latent_opd.spec import fingerprint
    paths, spaces, routes, meta = inputs(a)
    run_id = fingerprint('v5-gate-probe-r01', meta)
    n = meta['calibration_routes']
    print(f"GIT_COMMIT_SHA={meta['git_commit_sha']} calibration_id={meta['calibration_id']}", flush=True)
    print(f'{run_id}: cal4={n}, AIME=90 x {a.repeats}, cap={a.max_resp_tokens}, '
          f'legal={LEGAL_ACTIONS}, dry_run={a.dry_run}', flush=True)
    if a.dry_run:
        return
    if lease is not None:
        lease.verify(a.gpu_uuid)
        if not lease.available(a.gpu_uuid):
            raise RuntimeError('GPU no longer idle before model load')
    groups = [subset[i:i+width] for subset, width in ((routes[:n], 8), (routes[n:], 8*a.repeats))
              for i in range(0, len(subset), width)]
    scores = {}
    with torch.inference_mode():
        for tag, key in MODELS.items():
            scores[tag] = score_model(a, device, tag, paths[key], spaces[int(tag != 'S0')], groups, run_id, lease)
            gc.collect()
            if device == 'cuda':
                torch.cuda.empty_cache()
    rows = [signals(r, {k: v[i] for k, v in scores.items()}) for i, r in enumerate(routes)]
    if not all(r['valid_body_tokens'] for r in rows[:n]):
        print('WARNING unverified: cannot form 256-point CDFs from empty calibration bodies', flush=True)
        publish_file(a.out_dir/'calibration.json', dict(meta=meta, routes=rows[:n], verified=False))
        return
    sample = [values(r) for r in rows[:n]]
    cdfs = {key: sorted(s[key] for s in sample) for key in sample[0]}
    constant = [k for k, v in cdfs.items() if v[0] == v[-1]]
    if constant:
        print('WARNING unverified: constant calibration signals', constant, flush=True)
    verified = meta['plan4_matched'] and not constant
    cal_fp = fingerprint('v5-cdfs', [meta['calibration_id'], a.max_resp_tokens, cdfs])
    publish_file(a.out_dir/'calibration.json', dict(meta=meta, routes=rows[:n], cdfs=cdfs,
                 fingerprint=cal_fp, verified=verified, constant_signals=constant))
    questions = [aggregate(rows[i:i+a.repeats], cdfs) for i in range(n, len(rows), a.repeats)]
    publish_file(a.out_dir/'questions.json', dict(meta=meta, run_id=run_id, calibration_fingerprint=cal_fp,
                 calibration_verified=verified, questions=questions))
    print(f'Published {len(questions)} blind questions; calibration={cal_fp}', flush=True)


def main():
    a = parse_args()
    release = a.release.resolve(strict=True)
    if (not (release/'w2s/latent_opd/worker_entry.py').is_file() or ROOT/'tmp' not in a.out_dir.resolve().parents
            or (a.out_dir.exists() and not a.out_dir.is_dir())):
        raise ValueError('need installed release and separate output below project tmp')
    sys.path.insert(0, str(release))
    scratch = ROOT/'tmp/w2s_lat_v5_gate_probe'
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='' if a.dry_run else a.gpu_uuid,
                      TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch), HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', CUDA_CACHE_PATH=str(scratch/'cuda'))
    from w2s.latent_opd.worker_entry import title
    title('v5_gate_probe')
    with gpu_lease(a.gpu_uuid) as lease:
        print(f'Locked GPU 1 {a.gpu_uuid}', flush=True)
        run(a, 'cuda', lease)


if __name__ == '__main__':
    main()
