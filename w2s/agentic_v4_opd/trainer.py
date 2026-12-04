"""Single-card V4 stages, streaming on-policy AdamW and compact adapter artifacts."""
import argparse
from contextlib import contextmanager, ExitStack
import gc
import json
import os
from pathlib import Path
import shutil
import time

import torch

from .causal_memory import build_causal_summary, teacher_messages, template_ids
from .eval_runner import evaluate
from .models import (TokenLedger, attach_v4_lora, eos_ids, forced_cached_logprobs, response_logprobs, sample_action_step,
    sampled_logprobs, stabilize_output_projection, validate_teacher_compatibility)
from .opd_loss import StreamingGradients, finite, full_response_positions, gated_target, reverse_kl, rl_step_loss
from .protocol import (Config, OPD_ARMS, STAGE1_ARMS, atomic_json,
    load_manifest, stage0_subset, train_stream)
from .rollout import collect_forest


class ForestTrainer:
    def __init__(self, model, tokenizer, *, cfg=Config(), teacher=None, ledger=None, stop=None):
        self.model, self.tokenizer, self.cfg = model, tokenizer, cfg
        self.teacher = teacher
        self.ledger = ledger or TokenLedger()
        self.gradients = StreamingGradients(model)
        self.optimizer = torch.optim.AdamW(self.gradients.params, lr=cfg.lr, betas=cfg.adam_betas,
            eps=cfg.adam_eps, weight_decay=cfg.weight_decay)
        self.updates = 0
        self.max_behavior_error = 0.0
        self.behavior_mean_abs_error = 0.0
        self.forced_cached_max_abs_error = None
        self.first_behavior_diagnostic = None
        self.score_values = []
        self.paired_scores = []
        self.opd_scale_checked = False
        self.probe_scores = []
        self.score_entropies = []
        self.opd_value = 0.0
        self.rl_value = 0.0
        self.probe_external = None
        self.arm = None
        self.stop = stop

    def actor(self, public, event_id, key):
        if self.stop and self.stop():
            raise InterruptedError("STOP before actor decision")
        return sample_action_step(self.model, self.tokenizer, public, event_id, key, self.ledger, self.cfg)

    def audit(self, lp, draw):
        got = sampled_logprobs(lp.detach(), draw.raw_token_ids)
        expected = torch.tensor(draw.behavior_logprobs, device=got.device, dtype=torch.float32)
        finite(got, expected)
        errors = (got - expected).abs()
        error, mean_error = float(errors.max()), float(errors.mean())
        dtype = next(self.model.get_base_model().parameters()).dtype if hasattr(self.model, "get_base_model") else next(self.model.parameters()).dtype
        failed = (dtype == torch.bfloat16 and (mean_error > 0.05 or error > 0.50)) or (dtype != torch.bfloat16 and error > 2e-5)
        first = dtype == torch.bfloat16 and self.forced_cached_max_abs_error is None
        forced, forced_error, replay_error = None, None, None
        if first or failed:
            try:
                forced = forced_cached_logprobs(self.model, draw.prompt_ids, draw.raw_token_ids, self.ledger,
                    temperature=self.cfg.temperature)
                finite(forced)
                forced_error = float((forced-expected).abs().max())
                self.forced_cached_max_abs_error = max(self.forced_cached_max_abs_error or 0.0, forced_error)
            except Exception as exc:
                replay_error = type(exc).__name__ + ": " + str(exc)
            if first:
                self.first_behavior_diagnostic = dict(mean_abs=mean_error, p50=float(errors.median()),
                    max_abs=error, forced_cached_max_abs=forced_error, replay_error=replay_error)
                print(json.dumps(dict(event="first_behavior_diagnostic", **self.first_behavior_diagnostic)), flush=True)
        if failed or (forced_error is not None and forced_error > 1e-3) or replay_error:
            exc = FloatingPointError(f"Behavior sampled logprob audit mean={mean_error}, max={error}; forced_cached_max={forced_error}; replay_error={replay_error}")
            exc.v4_behavior_diagnostic = dict(event_id=getattr(draw, "event_id", None), arm=self.arm,
                prompt_ids=list(draw.prompt_ids), raw_token_ids=list(draw.raw_token_ids),
                behavior_logprobs=list(draw.behavior_logprobs), recomputed_logprobs=got.tolist(),
                signed_differences=(got-expected).tolist(), action_mask=list(getattr(draw, "action_mask", [])),
                forced_cached_logprobs=forced.tolist() if forced is not None and torch.isfinite(forced).all() else None,
                forced_cached_max_abs=forced_error, replay_error=replay_error,
                mean_abs=mean_error, max_abs=error, model_dtype=str(dtype), temperature=self.cfg.temperature,
                rng_seed=getattr(draw, "rng_seed", None),
                bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
            raise exc
        self.max_behavior_error = max(self.max_behavior_error, error)
        self.behavior_mean_abs_error = max(self.behavior_mean_abs_error, mean_error)

    def student_score(self, draw):
        lp = response_logprobs(self.model, draw.prompt_ids, draw.raw_token_ids, self.ledger,
            grad=True, temperature=self.cfg.temperature)
        try:
            self.audit(lp, draw)
            return lp
        except FloatingPointError as exc:
            info = getattr(exc, 'v4_behavior_diagnostic', {})
            replay_error = info.get('forced_cached_max_abs')
            if (info.get('model_dtype') != 'torch.bfloat16' or info.get('replay_error')
                    or replay_error is None or not 0 <= replay_error <= 1e-3):
                raise
            print(json.dumps(dict(event='discarded_full_score', event_id=draw.event_id,
                mean_abs=info['mean_abs'], max_abs=info['max_abs'])), flush=True)
        del lp
        cached = forced_cached_logprobs(self.model, draw.prompt_ids, draw.raw_token_ids,
            self.ledger, temperature=self.cfg.temperature, grad=True)
        self.audit(cached, draw)
        error = (sampled_logprobs(cached.detach(), draw.raw_token_ids) -
            cached.new_tensor(draw.behavior_logprobs)).abs().max().item()
        if error > 1e-3:
            raise FloatingPointError(f'Differentiable cache replay mismatch: {error}')
        return cached

    def score_scout(self, public, draw):
        positions = full_response_positions(draw.raw_token_ids, eos_ids(self.model))
        if not positions:
            self.score_values.append(None)
            if self.probe_external is not None:
                self.probe_scores.append(None)
            return None
        external = self.arm == "C1"
        if external and self.teacher is None:
            raise ValueError("C1 requires the independent frozen external teacher")
        if external:
            teacher_ids = list(draw.prompt_ids)
        else:
            summary = build_causal_summary(public, self.tokenizer, self.cfg.max_summary_tokens)
            teacher_ids = template_ids(self.tokenizer, teacher_messages(public, summary, self.tokenizer))
        if len(teacher_ids) + len(draw.raw_token_ids) > self.cfg.max_teacher_seq_tokens:
            raise ValueError("Teacher sequence cap")
        q = response_logprobs(self.teacher if external else self.model, teacher_ids, draw.raw_token_ids,
            self.ledger, teacher=True, positions=positions, purpose="shared")
        # External diagnostic uses precisely the student's prompt and no decode,
        # on the same old-policy decision as the Causal-Self signal.
        probe_q = None
        if self.probe_external is not None:
            probe_q = response_logprobs(self.probe_external, draw.prompt_ids, draw.raw_token_ids, self.ledger,
                teacher=True, positions=positions, purpose="probe")
        lp = self.student_score(draw)
        selected = lp[positions]
        old = selected.detach()
        if external:
            q = q.detach().to(old.device)
        target = gated_target(old, q)
        del q
        values = reverse_kl(selected, target)
        step_mean = values.mean()
        score = float(step_mean.detach())
        if score < -2e-6 or score > 4.00001:
            raise FloatingPointError("Old-policy gated KL bound")
        self.score_entropies.append(float(-(old.exp() * old).sum(-1).mean()))
        self.score_values.append(score)
        mask = [draw.action_mask[i] for i in positions]
        detached = values.detach()
        actions = [i for i, action in enumerate(mask) if action]
        other = [i for i, action in enumerate(mask) if not action]
        self.paired_scores.append(dict(full_response_score=score,
            action_score=float(detached[actions].mean()) if actions else None,
            non_action_score=float(detached[other].mean()) if other else None))
        if probe_q is not None:
            probe_q = probe_q.to(old.device)
            probe = reverse_kl(old, gated_target(old, probe_q))
            self.probe_scores.append(float(probe.mean()))
            del probe_q, probe
        loss = self.cfg.opd_lambda * step_mean / self.cfg.opd_step_denom
        self.opd_value += float(loss.detach())
        self.gradients.backward(loss, "opd")
        return score

    def train_rl(self, event, advantage):
        draw = event.draw
        lp = self.student_score(draw)
        selected = sampled_logprobs(lp, draw.raw_token_ids)
        old = torch.tensor(draw.behavior_logprobs, device=selected.device)
        loss = rl_step_loss(selected, old, advantage, denom=self.cfg.rl_denom, clip_eps=self.cfg.clip_eps)
        self.rl_value += float(loss.detach())
        self.gradients.backward(loss, "rl")

    def forest(self, task, arm, index, *, remaining, env_factory=None):
        self.arm = arm
        kwargs = {} if env_factory is None else dict(env_factory=env_factory)
        try:
            forest = collect_forest(task, arm, index, self.actor, self.tokenizer, self.ledger, cfg=self.cfg,
                remaining=remaining, scout_score=self.score_scout, train_rl=self.train_rl, **kwargs)
        except Exception as exc:
            # Preserve partial decode accounting even when an incomplete forest
            # aborts; no buffered gradients from it can reach optimizer.step.
            exc.v4_costs = self.ledger.snapshot()
            raise
        self.gradients.commit_forest()
        return forest

    def check_opd_scale(self, receipt):
        if self.arm not in OPD_ARMS or self.opd_scale_checked or receipt["rl_grad_norm"] == 0:
            return
        ratio = receipt["opd_to_rl_grad_ratio"]
        receipt["opd_scale_gate"] = dict(passed=0.05 <= ratio <= 2.0,
            in_target_range=0.10 <= ratio <= 0.40,
            lambda_star=0.25 * self.cfg.opd_lambda / ratio if ratio > 0 else None)
        if not receipt["opd_scale_gate"]["passed"]:
            error = FloatingPointError("First informative OPD batch outside scale gate [0.05, 2.0]: "
                + json.dumps(receipt, allow_nan=False))
            error.v4_opd_scale = receipt
            raise error
        self.opd_scale_checked = True

    def update(self):
        receipt = self.gradients.step(self.optimizer, self.cfg.grad_clip, before_step=self.check_opd_scale)
        self.updates += 1
        receipt.update(update=self.updates, behavior_max_abs_error=self.max_behavior_error,
            behavior_mean_abs_error=self.behavior_mean_abs_error, forced_cached_max_abs_error=self.forced_cached_max_abs_error,
            mean_rl=self.rl_value / receipt["forests"], mean_weighted_opd=self.opd_value / receipt["forests"],
            paired_opd_scores=self.paired_scores)
        self.paired_scores = []
        self.rl_value = self.opd_value = 0.0
        return receipt


def adapter_state(model):
    from peft import get_peft_model_state_dict
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


def restore_adapter(model, state):
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, state)
    model.zero_grad(set_to_none=True)


def save_adapter(model, output, name="latest_adapter"):
    output = Path(output)
    temporary, target = output / ("." + name + ".tmp"), output / name
    previous = output / ("." + name + ".previous")
    if temporary.exists() or previous.exists():
        raise FileExistsError("Incomplete prior adapter save; no auto-retry")
    model.save_pretrained(temporary, safe_serialization=True)
    # Preserve the previous adapter until the complete new directory exists.
    if target.exists():
        target.rename(previous)
    temporary.rename(target)
    if previous.exists():
        shutil.rmtree(previous)
    return target


def artifact_bytes(output):
    paths = [p for p in Path(output).rglob("*") if p.is_file()]
    if any(p.name == "gradients.npz" or "optimizer" in p.name.lower() or "logits" in p.name.lower() for p in paths):
        raise RuntimeError("Forbidden persistent training tensor")
    size = sum(p.stat().st_size for p in paths)
    if size > 140 * 2**20:
        raise RuntimeError("Single-arm persistent artifact budget exceeded")
    return size


def append_metrics(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def run_arm(model, tokenizer, pools, arm, output, *, cfg=Config(), teacher=None, stop=None):
    output = Path(output)
    trainer = ForestTrainer(model, tokenizer, cfg=cfg, teacher=teacher, stop=stop)
    stream = train_stream(pools["train"], cfg.data_seed)
    budget, used, batch_tokens, forests = cfg.stage1_arm_budget_tokens, 0, 0, 0
    visited = {}
    started = time.perf_counter()
    cap = cfg.c_max_b0 if arm == "B0" else cfg.c_max_tree
    while budget - used >= cap:
        if stop and stop():
            raise InterruptedError("STOP at complete forest boundary")
        epoch, task = next(stream)
        forest = trainer.forest(task, arm, forests, remaining=budget-used)
        forests += 1
        used += forest.train_gen_tokens
        batch_tokens += forest.train_gen_tokens
        visited[task["task_id"]] = visited.get(task["task_id"], 0) + 1
        append_metrics(output / "metrics.jsonl", dict(event="forest", index=forests-1, epoch=epoch,
            cumulative_tokens=used, **forest.compact()))
        del forest
        if batch_tokens >= cfg.update_batch_tokens:
            try:
                update = trainer.update()
            except FloatingPointError as exc:
                scale = getattr(exc, "v4_opd_scale", None)
                if scale is not None:
                    append_metrics(output / "metrics.jsonl", dict(event="opd_scale_gate_failed",
                        batch_tokens=batch_tokens, paired_opd_scores=trainer.paired_scores, **scale))
                    exc.v4_costs = trainer.ledger.snapshot()
                raise
            append_metrics(output / "metrics.jsonl", dict(event="update", batch_tokens=batch_tokens, **update))
            batch_tokens = 0
            save_adapter(model, output)
            artifact_bytes(output)
    # A final subthreshold batch is not an authorized 32K update. Its tokens
    # remain billed and its unused gradients are explicitly reported/discarded.
    pending_forests = trainer.gradients.forests
    model.zero_grad(set_to_none=True)
    trainer.gradients = None
    save_adapter(model, output, "final_adapter")
    latest = output / "latest_adapter"
    if latest.exists():
        shutil.rmtree(latest)
    train_elapsed = time.perf_counter() - started
    costs = trainer.ledger.snapshot()
    # Evaluation never invokes the teacher, even when C1 weights remain resident.
    trainer.teacher = None
    results = {split: evaluate(model, tokenizer, pools[split], cfg=cfg, stop=stop)
        for split in ("valid_unseen", "valid_seen")}
    atomic_json(output / "eval.json", results)
    report = dict(status="completed", arm=arm, train_gen_tokens=used, budget=budget,
        budget_shortfall=budget-used, updates=trainer.updates, forests=forests, costs=costs,
        pending_unstepped_forests=pending_forests, pending_unstepped_tokens=batch_tokens,
        train_seconds=train_elapsed, measured_tokens_per_second=used/train_elapsed,
        unique_train_tasks=len(visited), train_pool_size=len(pools["train"]),
        first_epoch_fraction=len(visited)/len(pools["train"]), task_visit_counts=visited,
        behavior_max_abs_error=trainer.max_behavior_error,
        behavior_mean_abs_error=trainer.behavior_mean_abs_error, forced_cached_max_abs_error=trainer.forced_cached_max_abs_error,
        persistent_bytes=artifact_bytes(output), auto_stage2=False)
    atomic_json(output / "status.json", report)
    artifact_bytes(output)
    return report


def signal_stats(values):
    present = [s for s in values if s is not None]
    return dict(total=len(values), present=len(present), missing=len(values)-len(present),
        nonzero=sum(s > 1e-10 for s in present),
        nonzero_fraction=sum(s > 1e-10 for s in present)/len(present) if present else 0,
        mean=sum(present)/len(present) if present else None,
        minimum=min(present) if present else None, maximum=max(present) if present else None)


def longest_sequence_probe(model, tokenizer, ledger, *, teacher=None, cfg=Config()):
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Production longest-context memory probe requires CUDA")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    prompt_length = 8096 if teacher is not None else cfg.max_student_prompt_tokens
    # Synthetic token sequence is a resource probe, never a train/eval event.
    token = tokenizer.encode("test", add_special_tokens=False)[0]
    prompt, response = [token]*prompt_length, [token]*96
    q = response_logprobs(teacher or model, prompt, response, ledger, teacher=True,
        purpose="probe", positions=range(96))
    # Ext-14B sees exactly the student's tokens, including in this conservative
    # 8K resource-only probe. Self-teacher adds up to 256 tokens of memory.
    student_prompt = prompt if teacher is not None and teacher is not model else prompt[:cfg.max_student_prompt_tokens]
    lp = response_logprobs(model, student_prompt, response, ledger, grad=True)
    loss = reverse_kl(lp, gated_target(lp.detach(), q)).mean() / cfg.opd_step_denom
    loss.backward()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, betas=cfg.adam_betas, eps=cfg.adam_eps, weight_decay=0.0)
    torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    _ = float(loss.detach())
    total = torch.cuda.get_device_properties(device).total_memory
    reserved = torch.cuda.max_memory_reserved(device)
    threshold = min(0.85 * total, total - 8 * 2**30)
    return dict(total_bytes=total, peak_reserved_bytes=reserved, threshold_bytes=threshold,
        eligible=reserved <= threshold, student_seq_tokens=len(student_prompt)+96,
        teacher_seq_tokens=prompt_length+96, actual_adamw_step=True, resource_only=True,
        conservative_student_overcap=len(student_prompt) > cfg.max_student_prompt_tokens)


def stage0_verify(model, tokenizer, pools, output, load_teacher, *, cfg=Config(), stop=None):
    output = Path(output)
    subset = stage0_subset(pools["train"], cfg.data_seed)
    initial = adapter_state(model)
    started = time.perf_counter()
    total_tokens, trainers, forests_done = 0, [], []
    teacher, teacher_tokenizer = load_teacher()
    validate_teacher_compatibility(model, tokenizer, teacher, teacher_tokenizer)
    for arm, tasks in (("M1", subset[::2]), ("M2", subset[1::2])):
        restore_adapter(model, initial)
        trainer = ForestTrainer(model, tokenizer, cfg=cfg, stop=stop)
        trainer.probe_external = teacher
        batch = 0
        updates = []
        index = 0
        while index < 6 or not updates:
            if stop and stop():
                raise InterruptedError("STOP during Stage 0")
            if time.perf_counter()-started > 4*3600:
                raise TimeoutError("Stage 0 four-hour cap")
            if cfg.stage0_budget_tokens-total_tokens < cfg.c_max_tree:
                break
            task = tasks[index % len(tasks)]
            forest = trainer.forest(task, arm, index, remaining=cfg.stage0_budget_tokens-total_tokens)
            index += 1
            total_tokens += forest.train_gen_tokens
            batch += forest.train_gen_tokens
            append_metrics(output / "metrics.jsonl", dict(event="forest", **forest.compact()))
            forests_done.append(dict(arm=arm, task_id=task["task_id"], tokens=forest.train_gen_tokens))
            if batch >= cfg.update_batch_tokens:
                updates.append(trainer.update())
                batch = 0
        # Only complete forests count, and only a registered 32K batch may step.
        trainers.append(dict(arm=arm, forests=index, updates=updates, causal_self=signal_stats(trainer.score_values),
            ext14b=signal_stats(trainer.probe_scores), entropy=signal_stats(trainer.score_entropies),
            pending_unstepped_forests=trainer.gradients.forests, pending_unstepped_tokens=batch,
            behavior_max_abs_error=trainer.max_behavior_error, costs=trainer.ledger.snapshot()))
        trainers[-1].update(behavior_mean_abs_error=trainer.behavior_mean_abs_error,
            forced_cached_max_abs_error=trainer.forced_cached_max_abs_error,
            first_behavior_diagnostic=trainer.first_behavior_diagnostic)
        del trainer
    restore_adapter(model, initial)
    probe_ledger = TokenLedger()
    try:
        # C1 runs on a single card in Stage 1: keep its resource gate single-card.
        teacher.to(next(model.parameters()).device)
        c1_probe = longest_sequence_probe(model, tokenizer, probe_ledger, teacher=teacher, cfg=cfg)
    except torch.cuda.OutOfMemoryError as exc:
        gc.collect()
        torch.cuda.empty_cache()
        c1_probe = dict(eligible=False, oom=True, error=str(exc), resource_only=True)
    restore_adapter(model, initial)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    # The self-teacher path uses the same weights and the longest teacher input.
    self_probe = longest_sequence_probe(model, tokenizer, probe_ledger, teacher=model, cfg=cfg)
    restore_adapter(model, initial)
    gc.collect()
    torch.cuda.empty_cache()
    nonzero = all(t["causal_self"]["nonzero"] > 0 for t in trainers)
    passed = (nonzero and all(t["updates"] for t in trainers) and self_probe["eligible"]
        and all(t["forests"] >= 6 for t in trainers) and total_tokens <= cfg.stage0_budget_tokens
        and time.perf_counter()-started <= 4*3600)
    report = dict(status="completed", gate_passed=passed, causal_self_nonzero=nonzero,
        c1_vram_eligible=c1_probe["eligible"], longest_self=self_probe, longest_c1=c1_probe,
        measured_tokens_per_second=total_tokens/(time.perf_counter()-started),
        elapsed_seconds=time.perf_counter()-started, train_gen_tokens=total_tokens,
        forests=forests_done, arms=trainers, resource_probe_costs=probe_ledger.snapshot(),
        teacher_decode_tokens=0, auto_stage2=False,
        behavior_mean_abs_error=max(t["behavior_mean_abs_error"] for t in trainers),
        behavior_max_abs_error=max(t["behavior_max_abs_error"] for t in trainers),
        interpretation="Engineering/signal gate only; no claim of learning or generalization benefit")
    atomic_json(output / "stage0_report.json", report)
    atomic_json(output / "status.json", dict(status="completed", gate_passed=passed))
    return report


def load_models(plan, *, external=False, device_index=0):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # Keep BF16 matmul accumulation from truncating intermediate reductions.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    path = plan["teacher_model" if external else "actor_model"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": device_index})
    stabilize_output_projection(model)
    if external:
        model.requires_grad_(False)
        model.eval()
        model.config.use_cache = False
    else:
        model = attach_v4_lora(model)
    return model, tokenizer


@contextmanager
def stage0_teacher_device(plan, root, stop):
    from scripts.agentic_v4_opd_queue import OLD_GPU0, OLD_GPU1, validate_identity
    from w2s.gate_queue import queue_lock
    from w2s.gpu_queue import is_idle, query_gpus

    uuid = plan['stage0_teacher_gpu_uuid']
    validate_identity(plan['server'], root, plan['allowed_gpu_uuids'])
    if (plan['server']['ssh_port'] != 32186 or uuid != OLD_GPU1 or torch.cuda.is_initialized()
            or os.environ.get('CUDA_VISIBLE_DEVICES') != OLD_GPU0
            or os.environ.get('W2S_QUEUE_LOCK_PROTOCOL') != 'inherited-v1'):
        raise RuntimeError('Two-card Stage 0 requires the admitted old GPU 0 before CUDA init')
    def ready():
        cards = {g['uuid']: g for g in query_gpus()}
        return all(u in cards and is_idle(cards[u]) and cards[u]['free_mib'] >= 65536
            and 'A800' in cards[u]['name'] for u in (OLD_GPU0, OLD_GPU1))
    lock = queue_lock(root / 'deployment/locks' / (uuid + '.lock'))
    if lock is None:
        raise RuntimeError('Teacher GPU is locked; no launch')
    with lock:
        if not ready() or stop():
            raise RuntimeError('Stage 0 pair unavailable; no launch')
        time.sleep(3)
        if not ready() or stop():
            raise RuntimeError('Stage 0 pair changed before admission')
        os.environ['CUDA_VISIBLE_DEVICES'] = OLD_GPU0 + ',' + uuid
        try:
            print(json.dumps(dict(event='dual_stage0', student=OLD_GPU0, external_teacher=uuid)), flush=True)
            yield 1
        finally:
            os.environ['CUDA_VISIBLE_DEVICES'] = OLD_GPU0


def execute_stage(plan, stage, arm, output):
    from w2s.gpu_admission import admit_gpu
    root = Path(plan["working_dir"]).resolve()
    output = Path(output)
    paths = [output, plan["manifest"]]
    if output.exists():
        raise FileExistsError("Stage output exists; no automatic retry")
    def stop():
        return any(Path(p).exists() for p in [str(Path(plan["run_dir"]) / "STOP"),
            str(Path(plan["state_dir"]) / "STOP"), *plan.get("stop_paths", [])])
    with admit_gpu(paths, root=root), ExitStack() as devices:
        output.mkdir(parents=True, exist_ok=False)
        try:
            dual = stage == 'stage0_verify' and plan.get('stage0_teacher_gpu_uuid')
            teacher_idx = devices.enter_context(stage0_teacher_device(plan, root, stop)) if dual else 0
            cfg = Config(**plan["config"])
            inherited = (stage == "stage1_arm" and plan.get("source_init_eval_run")
                and os.environ.get("W2S_QUEUE_LOCK_PROTOCOL") == "inherited-v1")
            pools = load_manifest(plan["manifest"], verify_game_hashes=not inherited)
            model, tokenizer = load_models(plan)
            if stage == "stage0_verify":
                return stage0_verify(model, tokenizer, pools, output,
                    lambda: load_models(plan, external=True, device_index=teacher_idx), cfg=cfg, stop=stop)
            if stage == "init_eval":
                results = {split: evaluate(model, tokenizer, pools[split], cfg=cfg, stop=stop) for split in ("valid_unseen", "valid_seen")}
                atomic_json(output / "init_eval.json", results)
                atomic_json(output / "status.json", dict(status="completed"))
                return results
            if stage != "stage1_arm" or arm not in STAGE1_ARMS + ("C1",):
                raise ValueError("Unknown stage/arm")
            teacher = None
            if arm == "C1":
                if inherited:
                    raise ValueError("C1 is deferred in this single-card arm queue")
                teacher, teacher_tokenizer = load_models(plan, external=True)
                validate_teacher_compatibility(model, tokenizer, teacher, teacher_tokenizer)
            return run_arm(model, tokenizer, pools, arm, output, cfg=cfg, teacher=teacher, stop=stop)
        except Exception as exc:
            diagnostic = getattr(exc, "v4_behavior_diagnostic", None)
            if diagnostic is not None:
                atomic_json(output / "behavior_audit_failure.json", diagnostic)
            atomic_json(output / "status.json", dict(status="stopped" if isinstance(exc, InterruptedError) else "failed",
                error=type(exc).__name__ + ": " + str(exc), retry=False,
                partial_costs=getattr(exc, "v4_costs", None)))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--stage", choices=("stage0_verify", "init_eval", "stage1_arm"), required=True)
    parser.add_argument("--arm", choices=STAGE1_ARMS+("C1",))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    execute_stage(json.loads(args.plan.read_text(encoding="utf-8")), args.stage, args.arm, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
