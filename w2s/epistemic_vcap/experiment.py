"""One fresh process per arm. A shared timing-only calibration selects the update count."""
import json
import math
import os
from statistics import median
import time

from scipy.integrate import trapezoid
import torch

from w2s.adopd_v6.model import STUDENT, model_fingerprint, token_contract
from .learning import Encoder, adapt, forward, update
from .report import SEEDS, atomic, baseline_summary, gate_summary, interventions, read, scored, strata
from .tasks import panel, training_batch

TRAIN_SIZE, MICRO, EVAL_SIZE = 16, 4, 12
DEV, CURVE, TEST = 16, 12, 128  # independent families, each with eight views
FRACTIONS = (.025, .10, .25, .50, .75, 1.)


def stop(run):
    if (run/'STOP').exists():
        raise InterruptedError('Cooperative STOP')


def contract():
    tokenizer, token_sha = token_contract(STUDENT)
    enc = Encoder(tokenizer)
    index = json.loads((STUDENT/'model.safetensors.index.json').read_bytes())
    shards = sorted(set(index['weight_map'].values()))
    if not shards or not all((STUDENT/s).is_file() and (STUDENT/s).stat().st_size > 0 for s in shards):
        raise ValueError('Local model shards missing')
    return enc, dict(model=str(STUDENT), model_sha=model_fingerprint(STUDENT), tokenizer_sha=token_sha,
                     letters=enc.letters, pad=enc.pad, shards=len(shards))


@torch.inference_mode()
def evaluate(run, model, encoder, cases):
    model.eval()
    rows = []
    for i in range(0, len(cases), EVAL_SIZE):
        stop(run)
        block = cases[i:i+EVAL_SIZE]
        root, terminal, _ = forward(model, encoder, block)
        root = root.softmax(-1).cpu().numpy()
        terminal = terminal.softmax(-1).cpu().numpy()
        rows.extend(scored(c, r, p) for c, r, p in zip(block, root, terminal, strict=True))
    return rows


def budget(step_seconds, eval_seconds_per_case, gate_seconds):
    # Same update count on both devices, independent of scores. Reserve loading and I/O per arm.
    per_arm = (9.4*3600 - gate_seconds) / 6
    eval_seconds = eval_seconds_per_case * 8 * (TEST + len(FRACTIONS)*CURVE)
    raw = math.floor((per_arm - 90 - eval_seconds) / step_seconds)
    steps = max(40, min(2400, raw))
    return dict(steps=steps, step_seconds=step_seconds, eval_seconds_per_case=eval_seconds_per_case,
                gate_seconds=gate_seconds, eval_seconds_per_arm=eval_seconds, raw=raw,
                warnings=[] if steps == raw else ['budget_clamped'],
                estimated_gpu0_hours=(gate_seconds+6*(steps*step_seconds+eval_seconds+90))/3600,
                estimated_gpu1_hours=6*(steps*step_seconds+eval_seconds+90)/3600)


def optimizer_for(model):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5,
                             betas=(.9, .95), weight_decay=.01)


def gate(run, model, encoder, start):
    dev = panel('dev', DEV)
    rows = evaluate(run, model, encoder, dev)
    result = gate_summary(dev, rows)
    atomic(run/'gate_dev.json', rows)
    atomic(run/'gate.json', result)
    print(json.dumps(result), flush=True)
    # Shared blind zero-shot predictions define initial gap strata. No updates or arm choices here.
    test = panel('test', TEST)
    atomic(run/'test_baselines.json', baseline_summary(test))
    start_eval = time.monotonic()
    initial = evaluate(run, model, encoder, test)
    eval_seconds = (time.monotonic()-start_eval)/len(test)
    atomic(run/'initial.json', initial)
    atomic(run/'curve0.json', strata(evaluate(run, model, encoder, panel('curve', CURVE))))
    # Disposable model and optimizer. Only timings leave this calibration process.
    opt = optimizer_for(model)
    times = []
    for i in range(1, 7):
        stop(run)
        t = time.monotonic()
        update(model, encoder, opt, training_batch(991663, i, TRAIN_SIZE), 'A', 0., MICRO)
        torch.cuda.synchronize()
        times.append(time.monotonic()-t)
    schedule = budget(median(times[1:]), eval_seconds, time.monotonic()-start)
    schedule['calibration_seconds'] = times
    atomic(run/'budget.json', schedule)
    print(json.dumps(schedule), flush=True)


def train(run, role, model, encoder, start):
    arm, seed = role[0], SEEDS[int(role[1])]
    steps = read(run/'budget.json')['steps']
    marks = {max(1, round(f*steps)) for f in FRACTIONS}
    curve = [{'update': 0, 'stats': read(run/'curve0.json')}] if (run/'curve0.json').exists() else []
    opt = optimizer_for(model)
    tokens = 0
    for i in range(1, steps+1):
        stop(run)
        before = time.monotonic()
        f = i/steps
        # Common short warmup followed by cosine decay to 10% of peak.
        opt.param_groups[0]['lr'] = 5e-5 * min(1., i/8) * (.55+.45*math.cos(math.pi*f))
        stats = update(model, encoder, opt, training_batch(seed, i, TRAIN_SIZE), arm, f, MICRO)
        tokens += stats['tokens']
        stats.update(role=role, update=i, steps=steps, train_tokens=tokens, elapsed=time.monotonic()-start,
                     step_seconds=time.monotonic()-before, lr=opt.param_groups[0]['lr'])
        print(json.dumps(stats, allow_nan=False), flush=True)
        atomic(run/f'{role}.progress.json', stats)
        if i in marks:
            metrics = strata(evaluate(run, model, encoder, panel('curve', CURVE)))
            curve.append(dict(update=i, stats=metrics))
            atomic(run/f'{role}.curve.json', curve)
            print(json.dumps(dict(update=i, curve=metrics['all'])), flush=True)
    stop(run)
    model.eval()
    # Keep only the final adapter, not optimizer/full base weights.
    from safetensors.torch import save_file
    adapter = {k: p.detach().cpu().contiguous() for k, p in model.named_parameters() if p.requires_grad}
    path = run/f'{role}.safetensors'
    save_file(adapter, str(path)+'.part')
    os.replace(str(path)+'.part', path)
    rows = evaluate(run, model, encoder, panel('test', TEST))
    auc = None
    if len(curve) > 1:
        auc = float(trapezoid([p['stats']['all']['net'] for p in curve], [p['update']/steps for p in curve]))
    atomic(run/f'{role}.json', dict(role=role, seed=seed, steps=steps, train_tokens=tokens,
                                   elapsed=time.monotonic()-start, curve=curve, curve_auc=auc,
                                   stats=strata(rows), interventions=interventions(rows), rows=rows))


def execute(run, role, cfg):
    from transformers import AutoModelForCausalLM

    start = time.monotonic()
    stop(run)
    encoder, actual = contract()
    if actual != cfg['contract'] or torch.cuda.device_count() != 1:
        raise ValueError('Model/tokenizer or visible GPU contract mismatch')
    torch.backends.cuda.matmul.allow_tf32 = False
    base = AutoModelForCausalLM.from_pretrained(STUDENT, torch_dtype=torch.bfloat16,
              attn_implementation='sdpa', device_map={'': 0}, local_files_only=True)
    model = adapt(base, 991663 if role == 'gate' else SEEDS[int(role[1])])
    if role == 'gate':
        gate(run, model, encoder, start)
    else:
        train(run, role, model, encoder, start)
