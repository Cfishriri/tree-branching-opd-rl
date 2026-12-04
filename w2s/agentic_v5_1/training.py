"""V5.1 numerical audit and shared calibration/training gradient path."""
import math

import torch

from w2s.agentic_v4_opd.models import validate_teacher_compatibility
from w2s.agentic_v5_stage0.roster import write_json
from .models import PROJECTION_ROWS, deviations
from .protocol import advantages, require


def numerical_audit(model, prompts, path):
    require(len(prompts) >= 2 and len(set(map(len, prompts))) > 1, 'left-padding audit requires unequal lengths')
    keys = [('audit', i) for i in range(len(prompts))]
    single = [model.decode([p], [k])[0] for p, k in zip(prompts, keys)]
    raw = [r for r, _, _ in single]
    forced = [model.decode([p], [k], forced=[r])[0][1] for p, k, r in zip(prompts, keys, raw)]
    same_single = deviations([torch.tensor(x[1]) for x in single], [torch.tensor(x) for x in forced])
    batched = model.decode(prompts, keys)
    require(all(done for _, _, done in batched), 'incomplete batched audit')
    batch_refs = [model.decode([p], [k], forced=[r])[0][1] for p, k, (r, _, _) in zip(prompts, keys, batched)]
    batch_delta = deviations([torch.tensor(x[1]) for x in batched], [torch.tensor(x) for x in batch_refs])
    nograd = [model.response_logprobs(p, r) for p, r in zip(prompts, raw)]
    grad = [model.response_logprobs(p, r, grad=True) for p, r in zip(prompts, raw)]
    self_delta = deviations(nograd, grad)
    free_delta = deviations(nograd, [torch.tensor(x, device=model.device) for x in forced])
    single_greedy = [model.decode([p], [k], greedy=True)[0][0] for p, k in zip(prompts, keys)]
    repeated_greedy = [model.decode([p], [k], greedy=True)[0][0] for p, k in zip(prompts, keys)]
    single_greedy_deterministic = single_greedy == repeated_greedy
    report = dict(forced_cached_max=same_single['max'], cachefree=free_delta, cachefree_self=self_delta,
                  requires_grad=all(x.requires_grad for x in grad), batch_left_padding=batch_delta,
                  single_greedy_deterministic=single_greedy_deterministic,
                  prompt_lengths=list(map(len, prompts)), tokens=sum(map(len, raw)),
                  teacher_decode_tokens=0, peak_reserved_bytes=model.check_memory())
    report['pass'] = bool(same_single['max'] == 0.0 and report['requires_grad'] and self_delta['max'] <= 1e-4
                          and free_delta['mean'] <= .05 and free_delta['p99'] <= 1.0
                          and batch_delta['mean'] <= .05 and batch_delta['p99'] <= 1.0 and single_greedy_deterministic)
    write_json(path, report)
    require(report['pass'], f'BF16 SDPA batching audit: {report}')
    model.model.eval()
    return report


def parameters(model):
    return [p for p in model.model.parameters() if p.requires_grad]


def norm(values):
    require(all(x is None or bool(torch.isfinite(x).all()) for x in values), 'nonfinite gradients')
    present = [x.detach().float().norm().square() for x in values if x is not None]
    return float(torch.stack(present).sum().sqrt()) if present else 0.0


def update_plan(model, forests):
    special = set(model.tokenizer.all_special_ids) | model.eos
    rows, mixed = [], 0
    for forest in forests:
        require(forest['complete'], 'partial forest reached optimizer')
        weights = advantages([t['won'] for t in forest['terminals']])
        if not any(weights):
            continue
        mixed += 1
        for trail, weight in zip(forest['suffixes'], weights):
            for k, event in enumerate(trail):
                valid = [i for i, token in enumerate(event['raw_ids']) if token not in special]
                action = event['masks']['Action']
                opd = action if k < 2 and forest['task']['depth'] + k <= 11 else []
                rows.append((event, weight, valid, action, opd))
    return rows, mixed


def forward_kl(student, teacher, sh, th, positions):
    values = []
    for i in range(0, len(positions), PROJECTION_ROWS):
        part = positions[i:i + PROJECTION_ROWS]
        with torch.no_grad():
            lq = teacher.project(th[part], temperature=1.0).to(student.device)
        lp = student.project(sh[part], temperature=1.0)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        require(bool((torch.isfinite(kl) & (kl >= -1e-5)).all()), 'nonfinite or negative causal KL')
        values.append(kl)
    return torch.cat(values)


def loss_gradients(student, forests, teacher=None, *, stop=lambda: None):
    rows, mixed = update_plan(student, forests)
    trainable = parameters(student)
    valid_n = sum(len(valid) for _, _, valid, _, _ in rows)
    action_n = sum(len(action) for _, _, _, action, _ in rows)
    opd_n = sum(len(opd) for _, _, _, _, opd in rows) if teacher is not None else 0
    stats = dict(mixed_forests=mixed, valid_student_tokens=valid_n, valid_action_tokens=action_n,
                 opd_tokens=opd_n, grpo_loss=0., opd_loss=0., grpo_norm=0., opd_norm=0., ratio_max_error=0.)
    try:
        if not (mixed and valid_n):
            return stats, [], []
        grpo, opd_total = [None] * len(trainable), [None] * len(trainable)
        for event, advantage, valid, _, opd in rows:
            stop()
            p, r = event['prompt_ids'], event['raw_ids']
            if valid:
                old = student.response_logprobs(p, r)[valid].detach()
                current = student.response_logprobs(p, r, grad=True)[valid]
                ratio = (current - old).exp()
                stats['ratio_max_error'] = max(stats['ratio_max_error'], float((ratio.detach() - 1.0).abs().max()))
                require(current.requires_grad and bool(torch.allclose(ratio, torch.ones_like(ratio), atol=1e-4)),
                        'cache-free pre-update ratio')
                weighted = ratio * advantage
                loss = -torch.minimum(weighted, ratio.clamp(.8, 1.2) * advantage).sum() / valid_n
                gradients = torch.autograd.grad(loss, trainable, allow_unused=False)
                for i, grad in enumerate(gradients):
                    grpo[i] = grad if grpo[i] is None else grpo[i].add_(grad)
                stats['grpo_loss'] += float(loss.detach())
                del old, current, ratio, weighted, loss, gradients
            if teacher is not None and opd:
                with torch.no_grad():
                    th = teacher.hidden(p, r)
                    teacher.prefill_tokens += len(p) + len(r) - 1
                student.model.train(True)
                sh = student.hidden(p, r)
                loss = forward_kl(student, teacher, sh, th, opd).sum() / opd_n
                gradients = torch.autograd.grad(loss, trainable, allow_unused=False)
                for i, grad in enumerate(gradients):
                    opd_total[i] = grad if opd_total[i] is None else opd_total[i].add_(grad)
                stats['opd_loss'] += float(loss.detach())
                del loss, gradients, sh, th
            student.check_memory()
            if teacher is not None:
                teacher.check_memory()
        stats.update(grpo_norm=norm(grpo), opd_norm=norm(opd_total))
        require(all(math.isfinite(stats[k]) for k in ('grpo_loss', 'opd_loss', 'grpo_norm', 'opd_norm')),
                'nonfinite train loss or gradient norm')
        return stats, grpo, opd_total
    finally:
        student.model.eval()


def update(student, optimizer, forests, teacher, coefficient, stop):
    optimizer.zero_grad(set_to_none=True)
    stats, grpo, opd = loss_gradients(student, forests, teacher, stop=stop)
    stats['skipped_step'] = not grpo
    if not grpo:
        return stats
    trainable = parameters(student)
    for parameter, g, d in zip(trainable, grpo, opd):
        parameter.grad = g if d is None else g.add_(d, alpha=coefficient)
    size = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
    optimizer.step()
    require(all(bool(torch.isfinite(p).all()) for p in trainable), 'nonfinite optimizer weights')
    stats['pre_clip_norm'] = float(size)
    optimizer.zero_grad(set_to_none=True)
    return stats


def compatibility(student, teacher):
    validate_teacher_compatibility(student.model, student.tokenizer, teacher.model, teacher.tokenizer)
    require(student.eos == teacher.eos and teacher.teacher_decode_tokens == 0, 'teacher decoder integrity')


@torch.no_grad()
def causal_and_kl(student, teacher, forests, *, stop=lambda: None):
    span_sum = dict.fromkeys(('Action', 'Full', 'Thought'), 0.)
    span_n = dict.fromkeys(span_sum, 0)
    floor, causal = 0., {'student': 0., 'teacher': 0.}
    cases = 0
    for row in forests:
        for leaf in row['suffixes']:
            for event in leaf[:2]:
                stop()
                p, r = event['prompt_ids'], event['raw_ids']
                cases += 1
                sh, th = student.hidden(p, r), teacher.hidden(p, r)
                teacher.prefill_tokens += len(p) + len(r) - 1
                self_kl = forward_kl(student, student, sh, student.hidden(p, r), list(range(len(r))))
                floor = max(floor, float(self_kl.abs().max()))
                kl = forward_kl(student, teacher, sh, th, list(range(len(r))))
                for span in span_sum:
                    idx = event['masks'][span]
                    span_sum[span] += float(kl[idx].sum())
                    span_n[span] += len(idx)
                if cases <= 4:
                    for name, model in (('student', student), ('teacher', teacher)):
                        t1 = model.tokenizer.encode('look around', add_special_tokens=False)
                        t2 = model.tokenizer.encode('go north', add_special_tokens=False)
                        n = min(len(t1), len(t2))
                        require(n > 0 and t1[:n] != t2[:n], 'causal audit requires distinct equal-length tails')
                        a, b = [model.response_logprobs(p, r + tail[:n])[:len(r)] for tail in (t1, t2)]
                        causal[name] = max(causal[name], float((a - b).abs().max()))
    require(cases and floor <= 1e-5 and max(causal.values()) <= .05, 'self-floor / causal tail audit')
    return dict(self_floor=floor, causal_tail=causal, causal_cases=min(cases, 4),
                kl_mean=span_sum['Action'] / span_n['Action'] if span_n['Action'] else None,
                kl_by_span={span: dict(count=n, mean=span_sum[span] / n if n else None) for span, n in span_n.items()})


def calibrate(student, teacher, forests, stop):
    compatibility(student, teacher)
    collected = []

    def checked_roots():
        for row in forests:
            require(row['complete'] and len(collected) < 12, 'calibration roster coverage')
            collected.append(row)
            yield row

    metrics = causal_and_kl(student, teacher, checked_roots(), stop=stop)
    require(len(collected) == 12, 'calibration roster coverage')
    mixed = [f for f in collected if any(advantages([t['won'] for t in f['terminals']]))]
    usable = [f for f in mixed if any(row[-1] for row in update_plan(student, [f])[0])]
    stats = None
    if usable:
        batch = usable[:4]
        a, _, _ = loss_gradients(student, batch, teacher, stop=stop)
        b, _, _ = loss_gradients(student, batch, teacher, stop=stop)
        stats = dict(first=a, second=b, task_ids=[f['task']['task_id'] for f in batch])
        for key in ('grpo_norm', 'opd_norm'):
            require(a[key] > 0 and b[key] > 0 and abs(a[key] - b[key]) <= .01 * a[key], f'gradient calibration: {key}')
        raw = .25 * a['grpo_norm'] / a['opd_norm']
        coefficient = min(.02, max(.001, raw))
    else:
        raw, coefficient = None, .005
    require(teacher.teacher_decode_tokens == 0, 'teacher decode during calibration')
    return dict(metrics, lambda_init=coefficient, lambda_unclipped=raw, fallback=not usable,
                mixed_roots=len(mixed), usable_mixed_roots=len(usable), norm_probe=stats,
                teacher_decode_tokens=0, teacher_prefill_tokens=teacher.prefill_tokens,
                peak_reserved_bytes=[student.check_memory(), teacher.check_memory()])
