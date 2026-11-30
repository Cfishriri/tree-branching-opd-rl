"""HF causal LM backend. Identical prefixes share one prefill across siblings."""
from dataclasses import dataclass, field
import time

import torch
from transformers import DynamicCache

from .core import selected_logps


@dataclass
class Completion:
    tokens: list
    logps: list
    entropies: list
    ended: bool
    max_probs: list = field(default_factory=list)


class Backend:
    def __init__(self, model, ledger, eos_ids, seed):
        self.model = model
        self.ledger = ledger
        self.eos_ids = set(eos_ids)
        self.device = next(model.parameters()).device
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.generation_seconds = 0.0
        self.scoring_seconds = 0.0

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def sample(self, prefix, count, max_new, *, evaluation=False, greedy=False):
        if not evaluation:
            count = min(count, self.ledger.remaining)
            max_new = min(max_new, self.ledger.remaining // count) if count else 0
        if count <= 0 or max_new <= 0:
            return []
        self.model.eval()
        self.sync()
        start = time.perf_counter()
        ids = torch.tensor([prefix], device=self.device)
        state = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        self.ledger.strong_forward_tokens += len(prefix)
        legacy = state.past_key_values.to_legacy_cache()
        # Repeated tensors are independent of the source prefix cache.
        cache = DynamicCache.from_legacy_cache(tuple(
            (k.repeat(count, 1, 1, 1), v.repeat(count, 1, 1, 1)) for k, v in legacy
        ))
        logits = state.logits[:, -1, :].expand(count, -1)
        results = [Completion([], [], [], False) for _ in range(count)]
        active = torch.ones(count, dtype=torch.bool, device=self.device)
        for step in range(max_new):
            logp = torch.log_softmax(logits.float(), dim=-1)
            probs = logp.exp()
            # Sample only live rows. Finished rows receive a dummy input, not a draw.
            token = torch.zeros(count, dtype=torch.long, device=self.device)
            active_probs = probs[active]
            token[active] = active_probs.argmax(-1) if greedy else torch.multinomial(active_probs, 1, generator=self.generator).squeeze(-1)
            lp = logp.gather(-1, token[:, None]).squeeze(-1).tolist()
            entropy = (-(probs * logp).sum(-1)).tolist()
            max_probs = probs.amax(-1).tolist()
            active_list = active.tolist()
            for i, t in enumerate(token.tolist()):
                if active_list[i]:
                    results[i].tokens.append(t)
                    results[i].logps.append(lp[i])
                    results[i].entropies.append(entropy[i])
                    results[i].max_probs.append(max_probs[i])
                    results[i].ended = t in self.eos_ids
                    if results[i].ended:
                        active[i] = False
            self.ledger.charge(sum(active_list), evaluation=evaluation)
            if step + 1 == max_new or not bool(active.any()):
                break
            # Finished rows remain in the batch. Forward counters include these slots.
            state = self.model(input_ids=token[:, None], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache, logits = state.past_key_values, state.logits[:, -1, :]
            self.ledger.strong_forward_tokens += count
        self.sync()
        self.generation_seconds += time.perf_counter() - start
        return results

    @torch.no_grad()
    def greedy_batch(self, prefixes, max_new):
        """Independent left-padded greedy evaluation; no training budget consumed."""
        if not prefixes or max_new <= 0 or any(not p for p in prefixes):
            raise ValueError('Need nonempty prefixes and a positive evaluation cap')
        self.model.eval()
        self.sync()
        started = time.perf_counter()
        width = max(map(len, prefixes))
        count = len(prefixes)
        lengths = torch.tensor([len(p) for p in prefixes], device=self.device)
        pad = self.model.config.pad_token_id or 0
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in prefixes], device=self.device)
        mask = torch.arange(width, device=self.device)[None, :] >= (width - lengths[:, None])
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        state = self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                           use_cache=True, logits_to_keep=1)
        self.ledger.strong_forward_tokens += ids.numel()
        cache, logits = state.past_key_values, state.logits[:, -1]
        active = torch.ones(count, dtype=torch.bool, device=self.device)
        results = [Completion([], [], [], False) for _ in prefixes]
        for step in range(max_new):
            logp = torch.log_softmax(logits.float(), -1)
            tokens = logp.argmax(-1)
            values = logp.gather(-1, tokens[:, None]).squeeze(-1).tolist()
            live = active.tolist()
            for i, token in enumerate(tokens.tolist()):
                if live[i]:
                    results[i].tokens.append(token)
                    results[i].logps.append(values[i])
                    results[i].ended = token in self.eos_ids
                    if results[i].ended:
                        active[i] = False
            self.ledger.charge(sum(live), evaluation=True)
            if not bool(active.any()) or step + 1 == max_new:
                break
            mask = torch.cat([mask, torch.ones(count, 1, dtype=torch.bool, device=self.device)], -1)
            state = self.model(input_ids=tokens[:, None], attention_mask=mask,
                               position_ids=(lengths + step)[:, None], past_key_values=cache,
                               use_cache=True, logits_to_keep=1)
            cache, logits = state.past_key_values, state.logits[:, -1]
            self.ledger.strong_forward_tokens += count
        self.sync()
        self.generation_seconds += time.perf_counter() - started
        return results

    @torch.no_grad()
    def weak_logps(self, weak, prompt, continuation):
        self.sync()
        start = time.perf_counter()
        ids = torch.tensor([prompt + continuation], device=self.device)
        out = weak(input_ids=ids, use_cache=False, logits_to_keep=len(continuation) + 1)
        logits = out.logits[0, :-1]
        targets = torch.tensor(continuation, device=self.device)
        logps = selected_logps(logits, targets).cpu().tolist()
        self.ledger.weak_forward_tokens += ids.numel()
        self.sync()
        self.scoring_seconds += time.perf_counter() - start
        return logps
