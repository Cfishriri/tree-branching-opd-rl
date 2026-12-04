"""BF16 Qwen execution with a bounded FP32 vocabulary projection."""
import math

import numpy as np
import torch

from w2s.agentic_v4_opd.models import FP32OutputProjection, attach_v4_lora, eos_ids
from .protocol import MODEL_ROOT, h, require

TEMP = 0.8
MAX_PROMPT = 7840
MAX_RESPONSE = 96
MAX_BATCH = 16
PROJECTION_ROWS = 8


def load_model(size, device, *, training=False, adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = MODEL_ROOT / f'Qwen3-{size}B'
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.bfloat16,
                                                attn_implementation='sdpa', device_map={'': device})
    head = model.get_output_embeddings()
    embedding = model.get_input_embeddings().weight
    if head.weight.untyped_storage().data_ptr() == embedding.untyped_storage().data_ptr():
        head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    model.set_output_embeddings(FP32OutputProjection(head))
    require(embedding.dtype == torch.bfloat16 and model.get_output_embeddings().weight.dtype == torch.float32,
            'model projection dtype')
    model.requires_grad_(False)
    if training:
        model = attach_v4_lora(model)
    elif adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    return Model(model, tokenizer, device)


class Model:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.base = model.get_base_model() if hasattr(model, 'peft_config') else model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.eos = eos_ids(model)
        self.teacher_decode_tokens = 0
        self.prefill_tokens = 0
        require(self.eos and tokenizer.pad_token_id is not None, 'missing EOS or padding ID')

    def check_memory(self):
        total = torch.cuda.get_device_properties(self.device).total_memory
        peak = torch.cuda.max_memory_reserved(self.device)
        require(peak <= 0.9 * total, f'VRAM peak {peak} on {self.device}, capacity {total}')
        return peak

    def project(self, hidden, temperature=TEMP):
        require(0 < len(hidden) <= PROJECTION_ROWS, 'projection row cap')
        logits = self.base.get_output_embeddings()(hidden)
        return torch.log_softmax(logits / temperature, dim=-1)

    def padded(self, sequences):
        width = max(map(len, sequences))
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([[pad] * (width - len(row)) + row for row in sequences], device=self.device)
        mask = torch.arange(width, device=self.device)[None, :] >= torch.tensor(
            [width - len(row) for row in sequences], device=self.device)[:, None]
        return ids, mask.long()

    @torch.no_grad()
    def decode(self, prompts, keys, *, greedy=False, forced=None, budget=None):
        require(0 < len(prompts) == len(keys) <= MAX_BATCH and all(0 < len(p) <= MAX_PROMPT for p in prompts),
                'decode batch/prompt bounds')
        self.model.eval()
        raw = [[] for _ in prompts]
        lps = [[] for _ in prompts]
        if budget is not None and budget.remaining == 0:
            return [(r, p, False) for r, p in zip(raw, lps)]
        if forced is not None:
            require(len(forced) == len(prompts) and all(0 < len(r) <= MAX_RESPONSE for r in forced),
                    'forced decode lengths')
        seeds = [int(h('decode', key)[:16], 16) for key in keys]
        rngs = [] if greedy or forced is not None else [torch.Generator(device=self.device).manual_seed(seed)
                                                       for seed in seeds]
        ids, mask = self.padded(prompts)
        positions = mask.cumsum(-1).sub(1).clamp_min(0)
        past = None
        active = list(range(len(prompts)))
        done = [False] * len(prompts)
        pad = self.tokenizer.pad_token_id
        self.prefill_tokens += sum(map(len, prompts))
        for step in range(MAX_RESPONSE):
            if budget is not None and len(active) > budget.remaining:
                active = active[:budget.remaining]
            if not active:
                break
            state = self.base.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                    past_key_values=past, use_cache=True)
            past = state.past_key_values
            tokens, scores = [], []
            for chunk in range(0, len(active), PROJECTION_ROWS):
                lanes = active[chunk:chunk + PROJECTION_ROWS]
                lp = self.project(state.last_hidden_state[lanes, -1])
                if greedy:
                    selected = lp.argmax(dim=-1, keepdim=True)
                elif forced is not None:
                    selected = torch.tensor([[forced[i][step]] for i in lanes], device=self.device)
                else:
                    selected = torch.stack([torch.multinomial(row.exp(), 1, generator=rngs[i])
                                            for row, i in zip(lp, lanes)])
                tokens.extend(selected.squeeze(-1).tolist())
                scores.extend(lp.gather(-1, selected).squeeze(-1).tolist())
            del state, lp
            require(all(map(math.isfinite, scores)), 'nonfinite sampled logprob')
            if budget is not None:
                require(budget.take(len(tokens)) == len(tokens), 'decode budget accounting')
            next_tokens, next_mask, remaining = [pad] * len(prompts), [0] * len(prompts), []
            for lane, token, score in zip(active, tokens, scores):
                raw[lane].append(token)
                lps[lane].append(score)
                done[lane] = (step + 1 == len(forced[lane])) if forced is not None else (
                    token in self.eos or step + 1 == MAX_RESPONSE)
                if not done[lane]:
                    next_tokens[lane], next_mask[lane] = token, 1
                    remaining.append(lane)
            active = remaining
            ids = torch.tensor(next_tokens, device=self.device)[:, None]
            mask = torch.cat((mask, torch.tensor(next_mask, device=self.device)[:, None]), dim=1)
            positions = mask.cumsum(-1).sub(1).clamp_min(0)[:, -1:]
        del past
        self.check_memory()
        torch.cuda.empty_cache()
        return list(zip(raw, lps, done))

    def hidden(self, prompt, raw):
        ids = torch.tensor([prompt + raw[:-1]], device=self.device)
        output = self.base.model(input_ids=ids, use_cache=False)
        return output.last_hidden_state[0, len(prompt) - 1:]

    def response_logprobs(self, prompt, raw, *, grad=False):
        self.model.train(any(p.requires_grad for p in self.model.parameters()))
        with torch.set_grad_enabled(grad):
            hidden = self.hidden(prompt, raw)
            ids = torch.tensor(raw, device=self.device)[:, None]
            chunks = []
            for i in range(0, len(raw), PROJECTION_ROWS):
                rows = hidden[i:i + PROJECTION_ROWS]
                targets = ids[i:i + PROJECTION_ROWS]
                if grad:
                    from torch.utils.checkpoint import checkpoint
                    selected = checkpoint(self._selected, rows, targets, use_reentrant=False)
                else:
                    selected = self._selected(rows, targets)
                chunks.append(selected)
            return torch.cat(chunks)

    def _selected(self, rows, targets, temperature=TEMP):
        return self.project(rows, temperature=temperature).gather(-1, targets).squeeze(-1)

    @torch.no_grad()
    def score(self, events):
        prompts = [e['prompt_ids'] for e in events]
        raws = [e['raw_ids'] for e in events]
        sequences = [p + r[:-1] for p, r in zip(prompts, raws)]
        ids, mask = self.padded(sequences)
        positions = mask.cumsum(-1).sub(1).clamp_min(0)
        self.prefill_tokens += sum(map(len, sequences))
        state = self.base.model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False)
        rows = [state.last_hidden_state[i, -len(raw):] for i, raw in enumerate(raws)]
        hidden = torch.cat(rows)
        targets = torch.tensor([x for r in raws for x in r], device=self.device)[:, None]
        scores = torch.cat([self._selected(hidden[i:i + PROJECTION_ROWS], targets[i:i + PROJECTION_ROWS], temperature=1.0)
                            for i in range(0, len(hidden), PROJECTION_ROWS)])
        require(bool(torch.isfinite(scores).all()), 'nonfinite scores')
        self.check_memory()
        return [x.tolist() for x in scores.split([len(r) for r in raws])]


def deviations(left, right):
    values = torch.cat([(a.detach() - b.detach()).abs().float().flatten().cpu() for a, b in zip(left, right)]).numpy()
    require(values.size and np.isfinite(values).all(), 'nonfinite numerical audit')
    return dict(mean=float(values.mean()), p99=float(np.quantile(values, .99)), max=float(values.max()))
