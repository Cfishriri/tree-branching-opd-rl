import hashlib
import importlib.metadata
import math
from pathlib import Path
import threading
import time

import torch

from .analyze import nearest
from .roster import file_sha, h, require, write_json

MIB = 2**20


class ResourceFailure(RuntimeError):
    pass


class Guard:
    def __init__(self, uuids, run, stop, pair=1):
        import pynvml as nvml

        nvml.nvmlInit()
        require(torch.cuda.device_count() == 2, 'two exclusive logical devices required')
        self.nvml = nvml
        self.handles = [nvml.nvmlDeviceGetHandleByUUID(uuid) for uuid in uuids]
        self.names = uuids
        self.run = run
        self.stop = stop
        self.progress = run / ('probe_progress.json' if pair == 1 else 'pair2_progress.json')
        self.last_stop_check = 0.0
        self.label = 'initialization'
        self.lengths = []
        self.peak_nvml = [0, 0]
        self.cap = [int(.90 * min(torch.cuda.get_device_properties(i).total_memory, 80 * 2**30)) for i in range(2)]
        self.totals = [nvml.nvmlDeviceGetMemoryInfo(handle).total for handle in self.handles]
        self.samples = []
        self.error = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.sample_loop, daemon=True)
        for i in range(2):
            torch.cuda.reset_peak_memory_stats(i)
        self.thread.start()
        self.phase('initialization')

    def sample_nvml(self):
        for index, handle in enumerate(self.handles):
            memory = self.nvml.nvmlDeviceGetMemoryInfo(handle)
            self.peak_nvml[index] = max(self.peak_nvml[index], memory.used)

    def sample_loop(self):
        while not self.done.is_set():
            started = time.monotonic()
            try:
                self.sample_nvml()
                self.check(raise_error=False)
            except Exception as exc:
                self.error = exc
                break
            self.done.wait(max(0, .05 - (time.monotonic() - started)))

    def check(self, *, raise_error=True):
        for index, cap in enumerate(self.cap):
            peak = torch.cuda.max_memory_reserved(index)
            if peak > cap and self.error is None:
                self.error = ResourceFailure(f'cuda:{index} {self.names[index]} {self.label} lengths={self.lengths} '
                                             f'peak reserved {peak/MIB:.1f} MiB > {cap/MIB:.1f} MiB')
        if raise_error:
            if self.error:
                raise self.error
            now = time.monotonic()
            if now - self.last_stop_check >= 1.0:
                self.stop()
                self.last_stop_check = now

    def snapshot(self):
        self.sample_nvml()
        return [dict(uuid=uuid, logical=i, ceiling_bytes=self.cap[i],
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(i), peak_allocated_bytes=torch.cuda.max_memory_allocated(i),
                    nvml_peak_used_bytes=self.peak_nvml[i], nvml_total_bytes=self.totals[i])
                for i, uuid in enumerate(self.names)]

    def phase(self, label, lengths=()):
        self.label = label
        self.lengths = list(lengths)
        devices = self.snapshot()
        self.samples.append(dict(phase=label, lengths=self.lengths, devices=devices, monotonic=time.monotonic()))
        write_json(self.progress, dict(phase=label, lengths=self.lengths, devices=devices))
        self.check()

    def stop_sampling(self):
        self.done.set()
        self.thread.join(timeout=2)

    def report(self):
        return dict(phase=self.label, lengths=self.lengths, devices=self.snapshot(), boundaries=self.samples,
                    software={key: importlib.metadata.version(key) for key in ('torch', 'transformers', 'peft', 'scipy')},
                    cuda=torch.version.cuda, driver=self.nvml.nvmlSystemGetDriverVersion(), nvml_poll_seconds=.05)


def adapter_sha(adapter):
    sha = hashlib.sha256()
    for name, p in sorted(adapter.items()):
        sha.update(name.encode())
        sha.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


def snapshot(models):
    files = {}
    for path in map(Path, models.paths):
        files[path.name] = {}
        for file in sorted(path.iterdir()):
            if file.suffix in ('.json', '.txt', '.safetensors'):
                before = file.stat()
                sha = file_sha(file)
                after = file.stat()
                require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'model snapshot changed')
                files[path.name][file.name] = dict(sha256=sha, bytes=after.st_size, mtime_ns=after.st_mtime_ns)
                models.guard.check()
    return dict(files=files, adapter=adapter_sha(models.adapter))


def synchronized(device, call):
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    value = call()
    torch.cuda.synchronize(device)
    return value, (time.perf_counter() - started) * 1000


def cycle(root, n):
    return (root * math.ceil(n / len(root)))[:n]


@torch.no_grad()
def allocation(models, root):
    guard = models.guard
    report = {}
    for label, ids in [('real_root', root), ('representative', cycle(root, 2048)), ('maximum', cycle(root, 8192))]:
        guard.phase(label, [len(ids)])
        def teacher_entry():
            return models.teacher.project(models.teacher.gather([ids], [(0, len(ids)-1)]))
        synchronized(models.teacher.device, teacher_entry)
        times = [synchronized(models.teacher.device, teacher_entry)[1] for _ in range(10)]
        report[label] = dict(length=len(ids), timed=times, p50=nearest(times,.5), p95=nearest(times,.95),
                             input_ids=11*len(ids))
        guard.check()
    guard.phase('lag_stress', [7840, 7936])
    _, report['lag_stress_ms'] = synchronized(models.teacher.device, lambda: models.compare(
        [cycle(root,7840), cycle(root,7936)], [(0,7839)] + [(1, 7839+i) for i in range(96)]))
    guard.phase('student_kv_maximum', [7840, 96])
    _, report['student_kv_ms'] = synchronized(models.student.device, lambda: models.student.cached(
        cycle(root,7840), cycle(root,96)))
    return report


def opd_backward(models, response, indices, weight, *, self_ref=False):
    if not indices:
        return []
    prompt, raw = response['prompt_ids'], response['raw_ids']
    seq = [prompt + raw]
    rows = [(0, len(prompt)+i-1) for i in indices]
    other = models.student if self_ref else models.teacher
    with torch.no_grad():
        target = other.gather(seq, rows)
    hidden = models.student.gather(seq, rows, grad_checkpoint=True)
    result = []
    hidden_gradients = []
    for start in range(0, len(rows), 8):
        end = start + 8
        with torch.no_grad():
            lq = other.project(target[start:end]).to(hidden.device)
        chunk = hidden[start:end].detach().requires_grad_(True)
        lp = models.student.project(chunk)
        kl = (lp.exp() * (lp-lq)).sum(-1)
        require(bool(torch.isfinite(kl).all() and (kl >= -1e-5).all()), 'invalid gradient KL')
        hidden_gradients.append(torch.autograd.grad(kl.sum() * weight, chunk)[0])
        result.extend(kl.detach().tolist())
        models.guard.check()
    hidden.backward(torch.cat(hidden_gradients))
    models.guard.check()
    return result


def gradients(models, fn):
    for p in models.adapter.values():
        p.grad = None
    fn()
    g = [p.grad.detach().clone().float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
         for p in models.adapter.values()]
    for p in models.adapter.values():
        p.grad = None
    require(all(bool(torch.isfinite(v).all()) for v in g), 'nonfinite gradients')
    return g


def dot(a, b):
    return float(torch.stack([(x*y).sum(dtype=torch.float64) for x, y in zip(a, b)]).sum())


def length(g):
    return math.sqrt(dot(g, g))


def self_floor(models, root):
    response = dict(prompt_ids=cycle(root, 7840), raw_ids=cycle(root,96))
    models.guard.phase('eight_row_self_backward', [7936])
    values = []
    def compute():
        values.extend(opd_backward(models, response, list(range(88, 96)), 1 / 8, self_ref=True))
    grad, ms = synchronized(models.student.device, lambda: gradients(models, compute))
    p99 = nearest(list(map(abs, values)), .99)
    norm = length(grad)
    require(p99 <= 1e-5 and norm <= 1e-5, f'self_floor p99={p99} grad_norm={norm}')
    models.guard.phase('eight_row_teacher_backward', [7936])
    _, teacher_ms = synchronized(models.student.device, lambda: gradients(models, lambda: opd_backward(
        models, response, list(range(88,96)), 1 / 8)))
    return dict(kl_p99=p99, grad_norm=norm, ms=ms, teacher_ms=teacher_ms,
                valid_tokens=8, teacher_opd_tokens_per_second=8000/teacher_ms)


@torch.no_grad()
def audit(models, response, admissible):
    actor = models.student
    prompt, raw = response['prompt_ids'], response['raw_ids']
    old = response['behavior']
    require(len(raw) > 0 and len(old) == len(raw), 'behavior score coverage')
    require(all(map(math.isfinite, old)), 'nonfinite behavior scores')
    rows = [(0,len(prompt)+i-1) for i in range(len(raw))]
    models.guard.phase('real_behavior_alignment', [len(prompt),len(raw)])
    uncached = actor.gather([prompt+raw], rows)
    measured = []
    for start in range(0, len(rows), 8):
        lp = actor.project(uncached[start:start+8], temperature=.8)
        measured.extend(lp[range(len(lp)),raw[start:start+8]].tolist())
    _, forced = actor.cached(prompt, raw)
    require(len(measured) == len(raw) and forced.shape == (len(raw),), 'replay score coverage')
    require(all(map(math.isfinite, measured)) and bool(torch.isfinite(forced).all()), 'nonfinite replay scores')
    with torch.enable_grad():
        grad_scores = actor.grad_cached(response)
    grad_enabled = grad_scores.requires_grad
    require(grad_enabled and grad_scores.shape == (len(raw),), 'gradient-bearing replay score coverage')
    require(bool(torch.isfinite(grad_scores).all()), 'nonfinite gradient replay scores')
    grad_max = max(abs(x-y) for x,y in zip(old, grad_scores.detach().tolist()))
    del grad_scores
    errors = [abs(x-y) for x,y in zip(old, measured)]
    forced_errors = [abs(x-y) for x,y in zip(old, forced.tolist())]
    tails = []
    for command in admissible:
        tail = models.tokenizer.encode(command, add_special_tokens=False)[:4]
        if tail and tail not in tails:
            tails.append(tail)
        if len(tails) == 2:
            break
    require(len(tails) == 2, 'two distinct legal alignment tails')
    causal, same = {}, {}
    for name, scorer in [('student', models.student), ('teacher', models.teacher)]:
        a, b = [scorer.gather([prompt+raw+tail], rows) for tail in tails]
        differences = []
        match = None
        for start in range(0, len(rows), 8):
            l1 = scorer.project(a[start:start+8])
            l2 = scorer.project(b[start:start+8])
            if start == 0:
                match = bool(l1[0].argmax() == l2[0].argmax())
            delta = (l1-l2).abs()[range(len(l1)),raw[start:start+8]]
            differences.extend(delta.tolist())
        worst = max(range(len(raw)), key=differences.__getitem__)
        causal[name] = dict(max=differences[worst], worst_id=raw[worst], worst_position=worst)
        same[name] = match
    worst = max(range(len(raw)), key=errors.__getitem__)
    report = dict(cachefree_mean=sum(errors)/len(errors), cachefree_p99=nearest(errors,.99),
                  cachefree_max=errors[worst], worst_id=raw[worst], worst_position=worst,
                  grad_cached_max=grad_max, grad_cached_requires_grad=grad_enabled,
                  worst_actor_logprob=old[worst], worst_cachefree_logprob=measured[worst],
                  worst_actor_p_lt_0_01=math.exp(old[worst]) < .01,
                  cachefree_token_ids=raw, behavior_tokens=len(raw), prompt_length=len(prompt),
                  forced_cached_max=max(forced_errors), causal=causal, entry_argmax_match=same,
                  tail_lengths=list(map(len,tails)), backend='sdpa', temperature=.8)
    write_json(models.guard.run / 'behavior_audit.json', report)
    require(report['cachefree_mean'] <= .05 and report['cachefree_p99'] <= .35
            and report['forced_cached_max'] == 0.0 and grad_max <= 1e-4, 'cached/uncached behavior audit')
    require(all(same.values()) and all(x['max'] <= .05 for x in causal.values()), 'causal tail audit')
    return report


def calibration(models, leaves, rewards, audit_response):
    started = time.perf_counter()
    adapter = models.adapter
    models.guard.phase('mixed_gradients')
    mean = sum(rewards) / 4
    variance = mean * (1-mean)
    require(variance > 0, 'calibration rewards are homogeneous')

    def reward_gradient():
        for leaf, reward in zip(leaves, rewards):
            advantage = (reward-mean) / math.sqrt(variance)
            for response in leaf:
                lp = models.student.grad_cached(response)
                old = lp.new_tensor(response['behavior'])
                ratio = (lp-old).exp()
                loss = -torch.minimum(ratio*advantage, ratio.clamp(.8,1.2)*advantage).sum()/19200
                require(bool(torch.isfinite(loss)), 'invalid GRPO loss')
                loss.backward()
                models.guard.check()

    def span_gradient(span):
        for leaf in leaves:
            steps = leaf[:2]
            total = sum(len(r['masks'][span]) for r in steps)
            if total:
                for response in steps:
                    opd_backward(models, response, response['masks'][span], 1 / (4 * total))

    gr = gradients(models, reward_gradient)
    gr_norm, gr_repeat = length(gr), length(gradients(models, reward_gradient))
    require(gr_norm > 0 and abs(gr_norm-gr_repeat) <= .01*gr_norm, 'GRPO gradient invalid or irreproducible')
    norms = {'GRPO': dict(norm=gr_norm, repeat=gr_repeat)}
    lambdas, chosen, g_chosen = {}, None, None
    for span in ('Action', 'Full'):
        g = gradients(models, lambda: span_gradient(span))
        g_norm, repeat = length(g), length(gradients(models, lambda: span_gradient(span)))
        require(abs(g_norm-repeat) <= .01*g_norm, f'{span} gradient irreproducible')
        inner = dot(gr, g)
        lam = .20 * gr_norm / g_norm if g_norm > 1e-5 else None
        ratio = lam * g_norm / gr_norm if lam is not None else None
        require(ratio is None or .10 <= ratio <= .30, 'calibrated gradient ratio')
        norms[span] = dict(norm=g_norm, repeat=repeat, dot=inner,
                           cosine=inner/(gr_norm*g_norm) if g_norm else None, ratio=ratio)
        lambdas[span] = lam
        if lam is not None and chosen is None:
            chosen, g_chosen = span, g
    require(chosen is not None, 'no usable OPD gradient')
    pristine = {key: p.detach().cpu().clone() for key,p in adapter.items()}
    initial_sha = adapter_sha(adapter)
    frozen = [p for model in (models.student.model, models.teacher.model) for p in model.parameters() if not p.requires_grad]
    versions = [(p.data_ptr(), p._version) for p in frozen]
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    models.guard.phase('isolated_adamw')
    with torch.no_grad():
        before = models.student.cached(audit_response['prompt_ids'], audit_response['raw_ids'])[1].clone()
    try:
        for p,r,g in zip(adapter.values(),gr,g_chosen):
            p.grad = (r + lambdas[chosen]*g).to(p.dtype)
        combined = float(torch.nn.utils.clip_grad_norm_(list(adapter.values()), 1.0, error_if_nonfinite=True))
        optimizer = torch.optim.AdamW(adapter.values(), lr=1e-5, betas=(.9,.999), eps=1e-8, weight_decay=0)
        optimizer.step()
        models.guard.check()
        changed = adapter_sha(adapter)
        require(changed != initial_sha and all(bool(torch.isfinite(p).all()) for p in adapter.values()),
                'isolated adapter update')
        require(versions == [(p.data_ptr(), p._version) for p in frozen], 'frozen model modified')
    finally:
        with torch.no_grad():
            for key,p in adapter.items():
                p.copy_(pristine[key])
                p.grad = None
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
    with torch.no_grad():
        after = models.student.cached(audit_response['prompt_ids'], audit_response['raw_ids'])[1]
    restored = adapter_sha(adapter)
    require(restored == initial_sha and torch.equal(before,after)
            and before.tolist() == audit_response['behavior'], 'pristine restore/forced-cache mismatch')
    return dict(lambda_init=lambdas, gradients=norms, chosen=chosen, combined_preclip_norm=combined,
                initial_adapter_sha=initial_sha, changed_adapter_sha=changed, restored_adapter_sha=restored,
                teacher_decode_tokens=models.teacher_decode_tokens, elapsed_seconds=time.perf_counter()-started)


def probe(experiment, roster):
    models, guard, run = experiment.models, experiment.models.guard, experiment.run
    tasks = sorted([r for r in roster['fit'] if r['depth'] == 0],
                   key=lambda row: (h('probe',row['task_id']),row['task_id']))
    require(len(tasks) == 6, 'six calibration tasks')
    report = dict(status='in_progress', order=[row['task_id'] for row in tasks], forests=[])
    def persist():
        report['resources'] = guard.report()
        write_json(run / 'probe.json', report)
    try:
        root = experiment.root_prompt(tasks[0])
        report['allocation'] = allocation(models,root)
        report['self_floor'] = self_floor(models,root)
        guard.phase('model_fingerprint')
        report['snapshot'] = snapshot(models)
        persist()
        for task in tasks:
            guard.phase('mixed_forest')
            forest, leaves = experiment.forest(task, audit_first='behavior' not in report)
            if 'behavior' not in report:
                report['behavior'] = experiment.behavior
            floors = {}
            for span in ('Action','Full','Thought'):
                values = [abs(step[span]['self_mean']) for leaf in forest.get('scores',[]) for step in leaf
                          if '3B' in step['purposes'] and step[span]['count']]
                floors[span] = nearest(values,.99)
                require(floors[span] is None or floors[span] <= 1e-5, f'{span} real self floor')
            report['forests'].append(dict(task_id=task['task_id'], K=forest.get('K'),
                   span_self_p99=floors,accounting=forest['accounting']))
            persist()
            if forest.get('K') in (1,2,3):
                report['calibration'] = calibration(models, leaves, forest['rewards'], experiment.audit_response)
                report['calibration']['task_id'] = task['task_id']
                report['calibration']['rewards'] = forest['rewards']
                guard.phase('probe_pass')
                report['status'] = 'PASS'
                persist()
                return report
        raise ValueError('no_calibratable_real_RL')
    except Exception:
        report['status'] = 'failed'
        persist()
        raise
    finally:
        guard.stop_sampling()
