"""Frozen local models and a deterministic CPU smoke backend."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import json
import os
from pathlib import Path
import time

from .env_adapter import ActionNormalizer, NodeView, stable_digest
from .ledger import Cost, CostRateTable


@dataclass(frozen=True)
class ProposalBatch:
    texts: tuple[str, ...]
    cost: Cost
    token_ids: tuple[tuple[int, ...], ...] = ()
    forward_tokens: int = 0
    scored_action_tokens: int = 0


class AgenticModelBackend:
    def __init__(self, executor_model=None, controller_model=None, *, smoke=False, seed=20261127):
        self.smoke, self.seed = smoke, seed
        self.models, self.tokenizers, self.generators = {}, {}, {}
        if smoke:
            return
        if not executor_model or not controller_model:
            raise ValueError("Both local model paths are required outside smoke mode")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError("Real-model BF16 execution requires CUDA")
        visible = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
        devices = torch.cuda.device_count() if not visible else len(visible)
        loaded = {}
        for i, (role, path) in enumerate((("executor", executor_model), ("controller", controller_model))):
            key = str(Path(path).resolve())
            if key not in loaded:
                device = f"cuda:{min(i, devices - 1)}"
                tokenizer = AutoTokenizer.from_pretrained(key, local_files_only=True)
                model = AutoModelForCausalLM.from_pretrained(
                    key, local_files_only=True, torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa").to(device).eval()
                loaded[key] = (model, tokenizer)
            self.models[role], self.tokenizers[role] = loaded[key]
            device = next(self.models[role].parameters()).device
            self.generators[role] = torch.Generator(device=device).manual_seed(seed + i)

    def reseed(self, seed):
        """A task's random stream must not depend on which earlier arms were run."""
        self.seed = seed
        if not self.smoke:
            for i, role in enumerate(("executor", "controller")):
                self.generators[role].manual_seed(seed + i)

    @staticmethod
    def messages(view: NodeView, controller=False):
        instruction = ('Return only JSON {"decision":"continue|fork|stop","k":2,"horizon":6}. '
                       'Plan using the observed history and remaining budget.' if controller else
                       'Choose a legal household action. Return Thought: (at most 48 tokens), then Action: command.')
        return [{"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(asdict(view), ensure_ascii=False)}]

    def _tokens(self, messages, role):
        if self.smoke:
            return list(range(max(1, len(json.dumps(messages, ensure_ascii=False).split()))))
        tokenizer = self.tokenizers[role]
        try:
            return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)

    def worst_case(self, messages, count, max_new_tokens, role="executor"):
        if count < 1 or max_new_tokens < 1:
            raise ValueError("Positive proposal count and decode cap required")
        n = len(self._tokens(messages, role))
        return Cost(**{f"{role}_prefill": n, f"{role}_cached": n * (count - 1),
                       f"{role}_decode": count * max_new_tokens})

    @staticmethod
    def _rank_actions(view):
        goal = view["goal"].lower()
        history = " ".join(content for _, content in view["history_messages"])
        process = "clean" if "clean" in goal else "heat" if "heat" in goal else "cool" if "cool" in goal else None
        def rank(action):
            if action.startswith("take "):
                return (0, action)
            if action.startswith("use lamp") and "examine" in goal:
                return (0, action)
            if process and action.startswith(process + " "):
                obj = action.split(" with ")[0].split(" ", 1)[1]
                if f"You {process} {obj}." not in history:
                    return (0, action)
            if action.startswith("put "):
                return (1, action)
            if action.startswith("open "):
                return (2, action)
            return (9, action)
        return sorted(view["admissible"], key=rank)

    def sample_proposals(self, messages, count, max_new_tokens=96, temperature=0.8, *, role="executor"):
        if count < 1 or max_new_tokens < 1 or temperature < 0:
            raise ValueError("Invalid generation parameters")
        prefix = self._tokens(messages, role)
        if self.smoke:
            view = json.loads(messages[-1]["content"])
            if role == "controller":
                if view.get("protocol") == "v2":
                    feasible = view["resources_and_draft"]["feasible_actions"]
                    decision = ("abandon_branch" if view["signals"]["consecutive_invalid"] >= 2
                                and "abandon_branch" in feasible else "fork" if "fork" in feasible else "continue")
                else:
                    decision = "fork" if len(view["admissible"]) > 1 and view["remaining_env_steps"] >= 8 else "continue"
                texts = [json.dumps({"decision": decision, "k": 2, "horizon": 6}, separators=(",", ":"))] * count
            else:
                actions = self._rank_actions(view) or ["look"]
                jitter = int(stable_digest([self.seed, view["history_digest"]])[:8], 16) % 13 == 0
                offset = int(jitter and len(actions) > 1)
                texts = ["Thought: Inspect and advance the task.\nAction: " + actions[(i + offset) % len(actions)]
                         for i in range(count)]
            tokens = [tuple(range(len(text.split()))) for text in texts]
            if any(len(ids) > max_new_tokens for ids in tokens):
                texts = [" ".join(text.split()[:max_new_tokens]) for text in texts]
                tokens = [tuple(range(len(text.split()))) for text in texts]
        else:
            import torch
            device = next(self.models[role].parameters()).device
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            texts, tokens = self._sample_hf(prefix, count, max_new_tokens, temperature, role)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
        cost = Cost(**{f"{role}_prefill": len(prefix), f"{role}_cached": len(prefix) * (count - 1),
                       f"{role}_decode": sum(map(len, tokens)),
                       f"{role}_seconds": 0.0 if self.smoke else elapsed})
        return ProposalBatch(tuple(texts), cost, tuple(tokens))

    def sample_keyed(self, messages, count, *, key, max_new_tokens=96, temperature=.8, role="executor"):
        """Each draw owns its generator; supplement/controller draws cannot advance Actor RNG."""
        draw_seed = int(stable_digest(key)[:15], 16)
        previous_seed = self.seed
        previous_generator = self.generators.get(role)
        self.seed = draw_seed
        if not self.smoke:
            import torch
            self.generators[role] = torch.Generator(device=next(self.models[role].parameters()).device).manual_seed(draw_seed)
        try:
            return self.sample_proposals(messages, count, max_new_tokens, temperature, role=role)
        finally:
            self.seed = previous_seed
            if previous_generator is not None:
                self.generators[role] = previous_generator

    def select_legal_action(self, messages, admissible, *, key):
        """Score every complete legal Action-slot continuation; no prompt-only filtering."""
        actions = tuple(sorted(set(admissible)))
        if not actions:
            raise ValueError("Constrained selection requires a nonempty action difference set")
        if self.smoke:
            action = actions[int(stable_digest(key)[:8], 16) % len(actions)]
            prefix = len(self._tokens(messages, "executor"))
            return ProposalBatch((action,), Cost(executor_prefill=prefix, executor_decode=len(action.split())))
        import torch
        model, tokenizer = self.models["executor"], self.tokenizers["executor"]
        device = next(model.parameters()).device
        prefix = list(self._tokens(messages, "executor")) + tokenizer.encode("Thought: Select a legal action.\nAction:", add_special_tokens=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        scores, completion_tokens = [], []
        with torch.inference_mode():
            state = model(input_ids=torch.tensor([prefix], device=device), use_cache=True,
                attention_mask=torch.ones((1, len(prefix)), dtype=torch.long, device=device),
                cache_position=torch.arange(len(prefix), device=device), logits_to_keep=1)
            cache, first_logits = state.past_key_values, state.logits[0, -1:]
            for action in actions:
                # The terminator is scored too; never select an unverified/truncated prefix.
                ids = tokenizer.encode(" " + action + "\n", add_special_tokens=False)
                if not ids:
                    raise RuntimeError("Tokenizer produced an empty legal action")
                # DynamicCache is mutable. Each candidate owns a clone of the original prefix.
                state = model(input_ids=torch.tensor([ids], device=device),
                    past_key_values=copy.deepcopy(cache), use_cache=True,
                    attention_mask=torch.ones((1, len(prefix)+len(ids)), dtype=torch.long, device=device),
                    cache_position=torch.arange(len(prefix), len(prefix)+len(ids), device=device))
                logits = torch.cat((first_logits, state.logits[0, :-1]), dim=0)
                log_probs = logits.float().log_softmax(-1)
                target = torch.tensor(ids, device=device)
                scores.append(float(log_probs.gather(-1, target[:, None]).sum()))
                completion_tokens.append(tuple(ids))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        index = max(range(len(actions)), key=lambda i: scores[i])
        # Teacher forcing generates no decode tokens; suffix work is recorded separately.
        scored = sum(map(len, completion_tokens))
        forwarded = len(prefix) + scored
        return ProposalBatch((actions[index],), Cost(executor_prefill=len(prefix),
            executor_cached=len(prefix)*len(actions),
            executor_seconds=elapsed), tuple(completion_tokens), forwarded, scored)

    def memory_metrics(self):
        if self.smoke:
            return {"peak_cuda_gib": 0.0, "peak_reserved_cuda_gib": 0.0}
        import torch
        devices = {next(model.parameters()).device for model in self.models.values()}
        return {"peak_cuda_gib": max(torch.cuda.max_memory_allocated(d) for d in devices) / 2**30,
                "peak_reserved_cuda_gib": max(torch.cuda.max_memory_reserved(d) for d in devices) / 2**30}

    def _sample_hf(self, prefix, count, max_new, temperature, role):
        import torch
        model, tokenizer = self.models[role], self.tokenizers[role]
        device = next(model.parameters()).device
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (tuple, list)) else [eos])
        results = [[] for _ in range(count)]
        with torch.inference_mode():
            state = model(input_ids=torch.tensor([prefix], device=device), use_cache=True, logits_to_keep=1)
            cache = state.past_key_values
            if count > 1:
                cache.batch_repeat_interleave(count)
            logits = state.logits[:, -1, :].expand(count, -1)
            rows = list(range(count))
            for step in range(max_new):
                probs = torch.softmax(logits.float() / max(temperature, 1e-8), -1)
                token = (logits.argmax(-1) if temperature == 0 else
                         torch.multinomial(probs, 1, generator=self.generators[role]).squeeze(-1))
                values = token.tolist()
                for row, value in zip(rows, values):
                    results[row].append(value)
                keep = [i for i, value in enumerate(values) if value not in eos]
                if not keep or step + 1 == max_new:
                    break
                indices = torch.tensor(keep, dtype=torch.long, device=device)
                cache.batch_select_indices(indices)
                rows = [rows[i] for i in keep]
                state = model(input_ids=token[indices, None], past_key_values=cache,
                              use_cache=True, logits_to_keep=1)
                cache, logits = state.past_key_values, state.logits[:, -1, :]
        return [tokenizer.decode(ids, skip_special_tokens=True) for ids in results], [tuple(ids) for ids in results]

    def calibrate_cost_rates(self, output=None):
        if self.smoke:
            rates = CostRateTable(source="synthetic_analytical")
        else:
            import torch
            rates_by_role, measurements = {}, []
            devices = {next(m.parameters()).device for m in self.models.values()}
            for device in devices:
                torch.cuda.reset_peak_memory_stats(device)
            for role in ("executor", "controller"):
                model, tokenizer = self.models[role], self.tokenizers[role]
                device = next(model.parameters()).device
                observed = []
                with torch.inference_mode():
                    for length in (64, 256):
                        ids = tokenizer.encode("Inspect the household and identify a legal next action. " * 100)[:length]
                        tensor = torch.tensor([ids], device=device)
                        model(input_ids=tensor, use_cache=True, logits_to_keep=1)
                        torch.cuda.synchronize(device)
                        started = time.perf_counter()
                        state = model(input_ids=tensor, use_cache=True, logits_to_keep=1)
                        torch.cuda.synchronize(device)
                        prefill = (time.perf_counter() - started) / len(ids)
                        cache = state.past_key_values
                        torch.cuda.synchronize(device)
                        started = time.perf_counter()
                        for _ in range(16):
                            state = model(input_ids=state.logits[:, -1].argmax(-1)[:, None],
                                          past_key_values=cache, use_cache=True, logits_to_keep=1)
                            cache = state.past_key_values
                        torch.cuda.synchronize(device)
                        decode = (time.perf_counter() - started) / 16
                        started = time.perf_counter()
                        cache.batch_repeat_interleave(2)
                        torch.cuda.synchronize(device)
                        cached = (time.perf_counter() - started) / cache.get_seq_length()
                        observed.append({"prefill": prefill, "decode": decode, "cached": max(cached, 1e-12)})
                        measurements.append({"role": role, "prefix_tokens": len(ids), **observed[-1]})
                rates_by_role[role] = {k: max(sample[k] for sample in observed) for k in observed[0]}
            rates = CostRateTable(**rates_by_role, source="measured_gpu_seconds", measurements=tuple(measurements),
                                  peak_cuda_gib=max(torch.cuda.max_memory_allocated(d) for d in devices) / 2**30,
                                  peak_reserved_cuda_gib=max(torch.cuda.max_memory_reserved(d) for d in devices) / 2**30)
        if output:
            rates.to_json(output)
        return rates


class SamplingKeys:
    PURPOSES = {"actor", "controller", "supplement", "root_retry"}

    def __init__(self, task, seed):
        self.task, self.seed, self.draws = task, seed, {}

    def next(self, public_prefix_hash, purpose):
        if purpose not in self.PURPOSES:
            raise ValueError("Unknown independent RNG purpose")
        stream = public_prefix_hash, purpose
        index = self.draws.get(stream, 0)
        self.draws[stream] = index + 1
        return self.task, self.seed, public_prefix_hash, purpose, index


@dataclass(frozen=True, slots=True)
class Expansion:
    actions: tuple[str, ...]
    degenerated: bool = False
    natural_failed: bool = False


def controlled_exclusion(draft, existing, admissible, natural, constrained, ledger, *, natural_only=False):
    """Shared O: reuse, <=2 natural draws, then complete legal difference selection."""
    normalizer = ActionNormalizer()
    admissible = tuple(candidate.action for candidate in normalizer.deduplicate(admissible, admissible))
    candidates = normalizer.deduplicate([draft, *existing], admissible)
    if len(candidates) >= 2:
        return Expansion(tuple(candidate.action for candidate in candidates[:2]))
    for _ in range(2):
        if candidates and not set(admissible).difference({candidates[0].action}):
            break
        ledger.count("natural_supplement_count")
        candidates = normalizer.deduplicate([candidate.action for candidate in candidates] + [natural()], admissible)
        if len(candidates) >= 2:
            return Expansion(tuple(candidate.action for candidate in candidates[:2]))
    if not candidates:
        ledger.count("natural_draft_invalid")
        return Expansion((), natural_failed=True)
    difference = tuple(sorted(set(admissible).difference({candidates[0].action})))
    if not difference:
        ledger.count("fork_degenerated")
        return Expansion((candidates[0].action,), degenerated=True)
    if natural_only:
        # The diagnostic gets the same maximum three extra natural draws, with no constraint.
        ledger.count("natural_supplement_count")
        alternative = normalizer.normalize(natural(), difference)
        if not alternative.valid:
            ledger.count("natural_fork_failed")
            return Expansion((candidates[0].action,), natural_failed=True)
    else:
        ledger.count("constrained_supplement_count")
        alternative = normalizer.normalize(constrained(difference), difference)
        if not alternative.valid:
            raise RuntimeError("Constrained action is not in the complete legal difference set")
    return Expansion((candidates[0].action, alternative.action))
