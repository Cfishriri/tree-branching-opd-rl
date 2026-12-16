"""Single-device W2S jobs. Model weights are never copied to a run directory."""
import math
import random
import statistics
import time

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM

from .common import BUDGET, CACHE, MODELS, RUN, atomic, log, read, stop
from .evaluation import evaluate, generate, seeded
from .objective import bridge, losses, mismatch, states
from .tokens import contract, paired


def load(name, device='cuda'):
    model = AutoModelForCausalLM.from_pretrained(str(MODELS[name]), local_files_only=True,
                use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    return model.requires_grad_(False).eval().to(device)


def adapter(model, rank=32):
    torch.manual_seed(0)
    cfg = LoraConfig(r=rank, lora_alpha=2*rank, lora_dropout=0., task_type='CAUSAL_LM',
                     target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
    model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model.train()


def blocked(model, c, name):
    allowed = set(c.actions[name])
    return sorted(set(range(model.config.vocab_size))-allowed)


def pack(samples, limit=8192):
    batch, length = [], 0
    for item in samples:
        s, w, y = item
        size = max(len(s[0]), len(w[0]))+len(y)
        if batch and max(length, size)*(len(batch)+1) > limit:
            yield batch
            batch, length = [], 0
        batch.append(item)
        length = max(length, size)
    if batch:
        yield batch


def gradnorm(loss, params):
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.stack([g.float().norm() for g in gs if g is not None]).norm().item()


def alignment(d, latent, params, weight):
    ga, gb = [torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
              for loss in (d, latent)]
    pairs = [(a.float(), b.float()) for a, b in zip(ga, gb) if a is not None and b is not None]
    dn, hn, dot = torch.stack([torch.stack([a.square().sum(), b.square().sum(), (a*b).sum()])
                               for a, b in pairs]).sum(0).tolist()
    if not all(math.isfinite(x) for x in (dn, hn, dot)):
        raise FloatingPointError('Nonfinite component gradient')
    ratio = weight*math.sqrt(hn/dn) if dn else None
    cosine = dot/math.sqrt(dn*hn) if dn*hn else None
    if ratio is None or not .25 <= ratio <= 4:
        log(level='WARNING', code='gradient_balance', ratio=ratio)
    return dict(first_microbatch_ratio=ratio, first_microbatch_cosine=cosine)


def calibrate(models, c, actions, samples):
    w, _, student = models
    features = [([], []) for _ in range(3)]
    with torch.no_grad(), student.disable_adapter():
        for batch in pack(samples):
            stop()
            ps, pw, ys = zip(*batch)
            tags = c.info['think_close_eos']
            weak = states(w, pw, [c.translate(y) for y in ys], controls=tags['W0'])
            strong = states(student, ps, ys, controls=tags['S0'])
            for a, b in zip(weak, strong):
                for (xs, zs), x, z in zip(features, a[1], b[1]):
                    idx = torch.linspace(0, len(x)-1, min(32, len(x)), device=x.device).long()
                    xs.append(x[idx])
                    zs.append(z[idx])
        maps = [bridge(torch.cat(x), torch.cat(z)) for x, z in features]
    params = [p for p in student.parameters() if p.requires_grad]
    norms = []
    for i in range(8):
        stop()
        d, a, b, _ = losses(models, c, samples[i*32:i*32+2], actions, 1., 'bridge_calib', maps)
        norms.append([gradnorm(x, params) for x in (d, a, b)])
        del d, a, b
    med = list(map(statistics.median, zip(*norms)))
    if not all(math.isfinite(v) for row in norms for v in row):
        raise FloatingPointError('Nonfinite calibration gradient')
    weights = {'CA': med[0]/med[1] if med[1] else 0., 'CR': med[0]/med[2] if med[2] else 0.}
    if not all(weights.values()):
        log(level='WARNING', code='zero_calibration_gradient', median=med)
    return maps, dict(weights=weights, norms=norms, median=med)


def bridge_calib(path, c, sha):
    model = load('S0')
    rows = read(CACHE/'calib.json')
    samples = []
    seconds = 0.
    invalid = blocked(model, c, 'S0')
    for i in range(0, len(rows), 32):
        stop()
        pairs = [paired(c, r['text']) for r in rows[i:i+32]]
        file = path/f'calibration_{i}.json'
        if not file.is_file():
            start = time.monotonic()
            out = generate(model, c.tok['S0'], [s[0] for s, _ in pairs], invalid, 2048, seeded(f'cal-{i}'))
            atomic(file, dict(outputs=out, seconds=time.monotonic()-start))
        raw = read(file)
        seconds += raw['seconds']
        samples.extend((s, w, y) for (s, w), y in zip(pairs, raw['outputs'], strict=True))
    models = (load('W0'), load('W+'), adapter(model))
    actions = tuple(torch.tensor(c.actions[k], device='cuda') for k in ('W0', 'S0'))
    maps, stats = calibrate(models, c, actions, samples)
    atomic(path/'bridge.pt', maps)
    stats.update(sha=sha, generation_tok_s=sum(len(y) for _, _, y in samples)/seconds)
    atomic(path/'complete.json', stats)


def save(path, model, opt, ledger):
    atomic(path/'latest.pt', dict(adapter=get_peft_model_state_dict(model), opt=opt.state_dict(), ledger=ledger))


def restore(path, model, opt, sha, role):
    if not (path/'latest.pt').is_file():
        return dict(step=0, tokens=0, alpha=1., seconds=0., marks=[], sha=sha, role=role)
    saved = torch.load(path/'latest.pt', map_location='cpu', weights_only=True)
    state = saved['ledger']
    if (state['sha'], state['role']) != (sha, role):
        raise ValueError('Checkpoint identity mismatch')
    if set(saved['adapter']) != set(get_peft_model_state_dict(model)):
        raise ValueError('Adapter mismatch')
    set_peft_model_state_dict(model, saved['adapter'])
    opt.load_state_dict(saved['opt'])
    return state


def update(models, c, samples, actions, role, maps, weight, ledger, opt, run=RUN, *, total_steps=None):
    params = [p for p in models[-1].parameters() if p.requires_grad]
    opt.zero_grad(set_to_none=True)
    stats = actions[0].new_zeros(5, dtype=torch.float32)
    diagnostic = {}
    pairs = stats.new_zeros((2, 3)) if role in ('B','CR','N') else None
    batches = list(pack(samples))
    mapped = None
    if role == 'N':
        mapped,diagnostic = mismatch(models,c,batches)
    offset = 0
    for index, batch in enumerate(batches):
        stop(run)
        targets = mapped[offset:offset+len(batch)] if mapped is not None else None
        offset += len(batch)
        d, a, b, info = losses(models, c, batch, actions, ledger['alpha'], role, maps, pairs, targets)
        hidden = a if a is not None else b
        if d is not None and hidden is not None and index == 0 and (role == 'N' or ledger['step'] % 8 == 0):
            diagnostic.update(alignment(d, hidden, params, weight))
        loss = hidden if d is None else (d if hidden is None or not weight else d+weight*hidden)
        fraction = len(batch)/len(samples)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite objective')
        (loss*fraction).backward()
        if hidden is not None:
            stats[1] += hidden.detach()*fraction
        if info is not None:
            stats[0] += d.detach()*fraction
            stats[2:] += torch.stack(info)*fraction
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
    d, h, r, kl, used = stats.tolist()
    if role in ('A','B'):
        d = r = kl = used = None
        if norm == 0:
            diagnostic['warning'] = 'zero_latent_gradient'
            log(level='WARNING',code=diagnostic['warning'],role=role)
    else:
        sign = int(r > 0)-int(r < 0)
        ledger['alpha'] = min(2.5, max(.5, ledger['alpha']*(1+.01*sign)))
    ratio = ((ledger['step']+1)/total_steps if total_steps is not None else
             min(1., (ledger['tokens']+sum(len(y) for _, _, y in samples))/BUDGET))
    lr = 1e-5*(ratio/.05 if ratio < .05 else .55+.45*math.cos(math.pi*(ratio-.05)/.95))
    opt.param_groups[0]['lr'] = lr
    opt.step()
    if pairs is not None:
        for label, (n, err, signal) in zip(('prompt_to_answer', 'within_answer'), pairs.tolist()):
            diagnostic[label] = dict(layer_pairs=int(n), error_rms=math.sqrt(err/n) if n else None,
                                     signal_rms=math.sqrt(signal/n) if n else None)
    return dict(output=d, hidden=h, weight=weight, reward=r, kl=kl, positions=used, grad=norm, lr=lr,
                **diagnostic)


def calibration_for(role, sha):
    if role in ('D', 'J'):
        return 0., None
    ref = RUN/'bridge_calib'
    stats = read(ref/'complete.json')
    if stats['sha'] != sha:
        raise ValueError('Wrong calibration release')
    maps = torch.load(ref/'bridge.pt', map_location='cuda', weights_only=True) if role == 'CA' else None
    return stats['weights'][role], maps


def train(path, c, role, sha, *, calibration=None, publish=None, ready=None):
    weight, maps = calibration if calibration is not None else calibration_for(role, sha)
    run = path.parent
    rows = read(CACHE/'train.json')
    if any(set(row) != {'id', 'text'} for row in rows):
        raise ValueError('Training information leak')
    random.Random(0).shuffle(rows)
    student = adapter(load('S0'))
    models = (load('W0'), load('W+'), student)
    if ready is not None:
        ready()
    invalid = blocked(student, c, 'S0')
    device = next(student.parameters()).device
    actions = tuple(torch.tensor(c.actions[k], device=device) for k in ('W0', 'S0'))
    opt = torch.optim.AdamW((p for p in student.parameters() if p.requires_grad), lr=1e-5,
                            betas=(.9, .95), weight_decay=.01)
    ledger = restore(path, student, opt, sha, role)
    try:
        while True:
            stop(run)
            for mark in (25, 50, 75):
                if ledger['tokens'] >= BUDGET*mark//100 and mark not in ledger['marks']:
                    if publish is not None:
                        ledger['marks'].append(mark)
                        atomic(path/f'ckpt_{mark}.pt',dict(adapter=get_peft_model_state_dict(student),ledger=ledger))
                        continue
                    save(path, student, opt, ledger)
                    evaluate(path/f'dev_{mark}', student, c.tok['S0'], invalid, curve=True)
                    ledger['marks'].append(mark)
                    save(path, student, opt, ledger)
            remaining = BUDGET-ledger['tokens']
            if remaining < 32:
                break
            start = time.monotonic()
            step = ledger['step']
            group = [rows[(8*step+j) % len(rows)] for j in range(8)]
            if role == 'N' and (len({r['id'] for r in group})!=8 or len({r['text'] for r in group})!=8):
                raise ValueError('N requires distinct source problems')
            pairs = [pair for row in group for pair in [paired(c, row['text'])]*4]
            ys = generate(student, c.tok['S0'], [s[0] for s, _ in pairs], invalid,
                          min(2048, remaining//32), seeded(f'train-{step}'), run=run)
            samples = [(s, w, y) for (s, w), y in zip(pairs, ys, strict=True)]
            metrics = update(models, c, samples, actions, role, maps, weight, ledger, opt, run)
            ledger['step'] += 1
            ledger['tokens'] += sum(map(len, ys))
            ledger['seconds'] += time.monotonic()-start
            metrics.update(ledger, tok_s=ledger['tokens']/ledger['seconds'],
                           max_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,
                           ids=[r['id'] for r in group],
                           eos_count=sum(y[-1] == c.tok['S0'].eos_token_id for y in ys),
                           generation_lengths=list(map(len, ys)))
            metrics['remaining_training_hours'] = (BUDGET-ledger['tokens'])/metrics['tok_s']/3600
            log(**metrics)
            atomic(path/'updates'/f'{step:06d}.json', metrics)
            if publish is None and ledger['step'] % 8 == 0:
                save(path, student, opt, ledger)
    except InterruptedError:
        save(path, student, opt, ledger)
        raise
    if publish is not None:
        ledger['unused_tokens'] = BUDGET-ledger['tokens']
        save(path, student, opt, ledger)
        publish(path, ledger, c.tok['S0'])
        return
    save(path, student, opt, ledger)
    del models, opt, maps
    torch.cuda.empty_cache()
    evaluate(path/'final', student, c.tok['S0'], invalid)
    atomic(path/'complete.json', ledger)


def execute(role, sha):
    path = RUN/role
    path.mkdir(exist_ok=True)
    c = contract()
    if role == 'bridge_calib':
        bridge_calib(path, c, sha)
    elif role.startswith('ref_'):
        key = role[4:]
        model = load(key)
        evaluate(RUN/'ref_scores'/key, model, c.tok[key], blocked(model, c, key))
        atomic(path/'complete.json', dict(sha=sha, model=key))
    else:
        train(path, c, role, sha)
