"""Unfiltered Qwen3 actor and response-position-only full-vocabulary scoring."""
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import time

import torch

from .causal_memory import ACTION_RE, student_messages, template_ids
from .opd_loss import finite
from .protocol import Config, digest, keyed_seed


@dataclass
class TokenLedger:
    counters: dict = field(default_factory=lambda: {k: 0 for k in (
        "actor_prefill_tokens", "actor_decode_tokens", "actor_cached_input_tokens",
        "teacher_prefill_tokens", "teacher_decode_tokens", "student_score_prefill_tokens",
        "selection_teacher_prefill", "train_teacher_prefill", "shared_teacher_prefill",
        "probe_teacher_prefill", "env_steps", "replay_steps")})
    event_ids: set = field(default_factory=set)
    event_hash: object = field(default_factory=hashlib.sha256)
    actor_seconds: float = 0.0
    teacher_seconds: float = 0.0
    student_score_seconds: float = 0.0

    def add_event(self, event_id, raw_ids):
        if event_id in self.event_ids:
            raise ValueError("Duplicate unique decode event")
        self.event_ids.add(event_id)
        self.counters["actor_decode_tokens"] += len(raw_ids)
        self.event_hash.update(digest((event_id, raw_ids)).encode("ascii"))

    def snapshot(self):
        if self.counters["teacher_decode_tokens"] != 0:
            raise RuntimeError("Teacher decoding is forbidden")
        if self.counters["teacher_prefill_tokens"] != sum(self.counters[k] for k in (
                "selection_teacher_prefill", "train_teacher_prefill", "shared_teacher_prefill", "probe_teacher_prefill")):
            raise RuntimeError("Teacher prefill purpose conservation failed")
        return dict(**self.counters, train_gen_tokens=self.counters["actor_decode_tokens"],
            unique_events=len(self.event_ids), events_sha256=self.event_hash.hexdigest(),
            actor_seconds=self.actor_seconds, teacher_seconds=self.teacher_seconds,
            student_score_seconds=self.student_score_seconds)


@dataclass
class ActionStep:
    event_id: str
    prompt_ids: list
    raw_token_ids: list
    behavior_logprobs: list
    action_mask: list
    text: str
    action: str
    truncated: bool
    rng_seed: int


def eos_ids(model):
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, (tuple, list)) else [eos]) - {None}


def action_span(text):
    match = ACTION_RE.search(text)
    if not match:
        return None
    start, end = match.span(1)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end-1].isspace():
        end -= 1
    command = text[start:end]
    # Parsing requires an explicit single command, not prose/fences/Thought.
    if not command or command.startswith(("```", "{")) or ACTION_RE.search(command) or "Thought:" in command:
        return None
    return start, end


def token_action_mask(tokenizer, raw_ids, eos):
    text = tokenizer.decode(raw_ids, skip_special_tokens=True)
    span = action_span(text)
    boundaries = [tokenizer.decode(raw_ids[:i], skip_special_tokens=True) for i in range(len(raw_ids)+1)]
    mask = []
    for i, token in enumerate(raw_ids):
        prefix, after = boundaries[i], boundaries[i+1]
        # Prefix-decode instability (e.g. partial Unicode bytes) is excluded.
        stable = text.startswith(prefix) and text.startswith(after)
        a, b = len(prefix), len(after)
        mask.append(bool(span and stable and token not in eos and span[0] <= a < b <= span[1]))
    return text, mask


@contextmanager
def evaluation_mode(model):
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class FP32OutputProjection(torch.nn.Module):
    """Keep cache and full-sequence logits out of BF16 output rounding."""
    def __init__(self, head):
        super().__init__()
        head.float()
        self.weight, self.bias = head.weight, head.bias

    def forward(self, hidden):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return torch.nn.functional.linear(hidden.float(), self.weight, self.bias)


def stabilize_output_projection(model):
    """Promote only an untied output head; transformer weights stay BF16."""
    head = model.get_output_embeddings()
    if isinstance(head, FP32OutputProjection):
        return model
    if not isinstance(head, torch.nn.Linear):
        raise TypeError("V4 output projection must be Linear")
    embedding = model.get_input_embeddings().weight
    if head.weight.untyped_storage().data_ptr() == embedding.untyped_storage().data_ptr():
        raise ValueError("FP32 output projection requires an untied lm_head")
    model.set_output_embeddings(FP32OutputProjection(head))
    return model


def _draw(model, tokenizer, c_d, event_id, key, ledger, *, greedy, cfg):
    prefix = template_ids(tokenizer, student_messages(c_d))
    if len(prefix) > cfg.max_student_prompt_tokens:
        raise ValueError("Student prompt cap")
    device = next(model.parameters()).device
    seed = keyed_seed(key)
    generator = torch.Generator(device=device).manual_seed(seed)
    eos = eos_ids(model)
    raw, lps = [], []
    ledger.counters["actor_prefill_tokens"] += len(prefix)
    _sync(device)
    started = time.perf_counter()
    try:
        with evaluation_mode(model), torch.no_grad():
            state = model(input_ids=torch.tensor([prefix], device=device), use_cache=True, logits_to_keep=1)
            for _ in range(cfg.max_new_tokens):
                lp = (state.logits[0, -1].float() / cfg.temperature).log_softmax(-1)
                finite(lp)
                token = int(lp.argmax()) if greedy else int(torch.multinomial(lp.exp(), 1, generator=generator))
                raw.append(token)
                lps.append(float(lp[token]))
                if token in eos or len(raw) == cfg.max_new_tokens:
                    break
                past = state.past_key_values
                del state, lp
                ledger.counters["actor_cached_input_tokens"] += 1
                state = model(input_ids=torch.tensor([[token]], device=device), past_key_values=past,
                    use_cache=True, logits_to_keep=1)
                del past
    finally:
        # Partial decoded tokens also count if a forward fails; exception aborts.
        ledger.add_event(event_id, raw)
        _sync(device)
        ledger.actor_seconds += time.perf_counter() - started
    text, mask = token_action_mask(tokenizer, raw, eos)
    span = action_span(text)
    return ActionStep(event_id, prefix, raw, lps, mask, text,
        text[slice(*span)] if span else "__invalid_action__",
        bool(raw and len(raw) == cfg.max_new_tokens and raw[-1] not in eos), seed)


def sample_action_step(model, tokenizer, c_d, event_id, key, ledger, cfg=Config()):
    return _draw(model, tokenizer, c_d, event_id, key, ledger, greedy=False, cfg=cfg)


def greedy_action_step(model, tokenizer, c_d, event_id, ledger, cfg=Config()):
    return _draw(model, tokenizer, c_d, event_id, ("greedy", event_id), ledger, greedy=True, cfg=cfg)


def response_logprobs(model, prompt_ids, raw_ids, ledger=None, *, teacher=False,
                      purpose="shared", grad=False, positions=None, temperature=0.8):
    if not raw_ids or not prompt_ids:
        raise ValueError("Nonempty prompt and response required")
    device = next(model.parameters()).device
    positions = list(range(len(raw_ids))) if positions is None else list(positions)
    if not positions or any(not 0 <= i < len(raw_ids) for i in positions):
        raise ValueError("Response target positions")
    inputs = list(prompt_ids) + list(raw_ids[:-1])
    targets = torch.tensor([len(prompt_ids)-1+i for i in positions], device=device)
    if ledger is not None:
        ledger.counters["teacher_prefill_tokens" if teacher else "student_score_prefill_tokens"] += len(inputs)
        if teacher:
            ledger.counters[purpose + "_teacher_prefill"] += len(inputs)
    _sync(device)
    started = time.perf_counter()
    mode = model.training
    model.train(grad)
    try:
        with torch.set_grad_enabled(grad):
            # Qwen3 projects only selected hidden-state positions through lm_head.
            # Never creates a full-history x vocabulary logits tensor.
            output = model(input_ids=torch.tensor([inputs], device=device), use_cache=False, logits_to_keep=targets)
            logits = output.logits[0]
            if logits.shape[0] != len(positions):
                raise RuntimeError("Model ignored response-only logits_to_keep")
            log_p = torch.log_softmax(logits.float() / temperature, dim=-1)
            finite(log_p)
    finally:
        model.train(mode)
        _sync(device)
        if ledger is not None:
            attr = "teacher_seconds" if teacher else "student_score_seconds"
            setattr(ledger, attr, getattr(ledger, attr) + time.perf_counter() - started)
    return log_p


def sampled_logprobs(log_p, raw_ids):
    ids = torch.tensor(raw_ids, device=log_p.device, dtype=torch.long)
    return log_p.gather(-1, ids[:, None]).squeeze(-1)


def _checkpointed_cache_scores(model, prompt_ids, raw_ids, temperature, device):
    from torch.utils.checkpoint import checkpoint
    from transformers import DynamicCache

    def segment(inputs, history):
        with evaluation_mode(model):
            cache = None
            if history:
                # Only compact deltas cross checkpoints, including their prefix gradients.
                layers = tuple(tuple(torch.cat(parts, dim=-2) for parts in zip(*layer))
                    for layer in zip(*history))
                cache = DynamicCache.from_legacy_cache(layers)
            rows = []
            for ids in inputs:
                state = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = state.past_key_values
                rows.append((state.logits[0, -1].float()/temperature).log_softmax(-1))
            n = sum(x.shape[-1] for x in inputs)
            delta = tuple(tuple(x[..., -n:, :].clone() for x in layer) for layer in cache.to_legacy_cache())
            return torch.stack(rows), delta

    inputs = [torch.tensor([prompt_ids], device=device)] + [torch.tensor([[t]], device=device) for t in raw_ids[:-1]]
    history, rows = (), []
    for group in [[inputs[0]]] + [inputs[i:i+4] for i in range(1, len(inputs), 4)]:
        values, delta = checkpoint(segment, group, history, use_reentrant=False)
        finite(values.detach())
        rows.append(values)
        history += (delta,)
    return torch.cat(rows)


def forced_cached_logprobs(model, prompt_ids, raw_ids, ledger=None, temperature=0.8, *, grad=False):
    """Replay actor token shapes; retain full distributions and KV gradients for training."""
    device = next(model.parameters()).device
    values = []
    _sync(device)
    started = time.perf_counter()
    if ledger is not None:
        ledger.counters["student_score_prefill_tokens"] += len(prompt_ids)+len(raw_ids)-1
    try:
        with evaluation_mode(model), torch.set_grad_enabled(grad):
            if grad:
                return _checkpointed_cache_scores(model, prompt_ids, raw_ids, temperature, device)
            state = model(input_ids=torch.tensor([prompt_ids], device=device), use_cache=True, logits_to_keep=1)
            for index, token in enumerate(raw_ids):
                lp = (state.logits[0, -1].float()/temperature).log_softmax(-1)
                finite(lp)
                values.append(lp[token].clone())
                if index+1 < len(raw_ids):
                    past = state.past_key_values
                    del state, lp
                    state = model(input_ids=torch.tensor([[token]], device=device), past_key_values=past,
                        use_cache=True, logits_to_keep=1)
    finally:
        _sync(device)
        if ledger is not None:
            ledger.student_score_seconds += time.perf_counter()-started
    return torch.stack(values)


def attach_v4_lora(model, cfg=Config()):
    from peft import LoraConfig, get_peft_model
    if getattr(model.config, "model_type", None) != "qwen3" or model.config.attention_dropout != 0:
        raise ValueError("Qwen3 with zero attention dropout required")
    targets = [name for name, _ in model.named_modules() if name.endswith(cfg.lora_targets)]
    if len(targets) != 2 * model.config.num_hidden_layers:
        raise ValueError("All transformer q/v projections required")
    model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout, target_modules=list(cfg.lora_targets), task_type="CAUSAL_LM"))
    for name, p in model.named_parameters():
        if "lora_B" in name and torch.count_nonzero(p).item() != 0:
            raise ValueError("Initial LoRA B must be exactly zero")
        if p.requires_grad and "lora_" not in name:
            raise ValueError("Unexpected trainable base parameter")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def validate_teacher_compatibility(student, student_tokenizer, teacher, teacher_tokenizer):
    if student.config.vocab_size != teacher.config.vocab_size:
        raise ValueError("Teacher/student vocab size mismatch")
    if student_tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError("Teacher/student token ID mismatch")
    for name in ("bos_token_id", "eos_token_id", "pad_token_id", "all_special_ids", "chat_template"):
        if getattr(student_tokenizer, name, None) != getattr(teacher_tokenizer, name, None):
            raise ValueError("Teacher/student tokenizer mismatch: " + name)
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if getattr(student.config, name, None) != getattr(teacher.config, name, None):
            raise ValueError("Teacher/student model special token mismatch")
    for p in teacher.parameters():
        if p.requires_grad:
            raise ValueError("External teacher must be frozen")
