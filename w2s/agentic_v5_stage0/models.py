import copy
import json
import time

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, Qwen3ForCausalLM

from w2s.agentic_v4_opd.causal_memory import student_messages, template_ids
from w2s.agentic_v4_opd.models import FP32OutputProjection, action_span, eos_ids, validate_teacher_compatibility
from .features import input_plan, response_masks
from .roster import SEED, h, require


class Scorer:
    def __init__(self, model, device, guard):
        self.model = model
        self.device = torch.device(device)
        self.guard = guard

    def backbone(self, sequences, cache=None, *, cached=False, grad_checkpoint=False):
        width = max(map(len, sequences))
        require(width <= 8192, 'context limit')
        ids = torch.tensor([seq + [0]*(width-len(seq)) for seq in sequences], device=self.device)
        kwargs = dict(input_ids=ids, use_cache=cached, past_key_values=cache)
        if not cached:
            mask = torch.arange(width, device=self.device)[None, :] < torch.tensor(list(map(len, sequences)), device=self.device)[:, None]
            positions = torch.arange(width, device=self.device)[None, :].expand(len(sequences), -1)
            kwargs.update(attention_mask=mask.long(), position_ids=positions)
        if grad_checkpoint:
            self.model.model.train()
            try:
                return self.model.model(**kwargs)
            finally:
                self.model.model.eval()
        return self.model.model(**kwargs)

    def project(self, hidden, *, temperature=1.0):
        require(hidden.ndim == 2 and 0 < len(hidden) <= 8, 'projection row ceiling')
        return (self.model.lm_head(hidden).float() / temperature).log_softmax(-1)

    def gather(self, sequences, rows, *, grad_checkpoint=False):
        out = self.backbone(sequences, grad_checkpoint=grad_checkpoint)
        hidden = out.last_hidden_state
        require(all(0 <= batch < len(sequences) and 0 <= row < len(sequences[batch]) for batch, row in rows),
                'causal row range')
        return hidden[[r[0] for r in rows], [r[1] for r in rows]]

    def cached(self, prompt, raw=None, *, greedy=False, seed=0, eos=()):
        output, scores = [], []
        generator = torch.Generator(device=self.device).manual_seed(seed)
        state = self.backbone([prompt], cached=True)
        for index in range(len(raw) if raw is not None else 96):
            lp = self.project(state.last_hidden_state[0, -1:], temperature=.8)[0]
            require(bool(torch.isfinite(lp).all()), 'nonfinite cached distribution')
            token = (int(raw[index]) if raw is not None else int(lp.argmax()) if greedy
                     else int(torch.multinomial(lp.exp(), 1, generator=generator)))
            output.append(token)
            scores.append(lp[token].clone())
            self.guard.check()
            if (raw is None and token in eos) or index + 1 == (len(raw) if raw is not None else 96):
                break
            cache = state.past_key_values
            del state
            state = self.backbone([[token]], cache, cached=True)
        return output, torch.stack(scores)

    def grad_cached(self, response):
        from transformers import DynamicCache

        def segment(inputs, history):
            cache = None
            if history:
                merged = [(torch.cat(keys, dim=-2), torch.cat(values, dim=-2))
                          for keys, values in (zip(*pieces) for pieces in zip(*history))]
                cache = DynamicCache(merged, config=self.model.config)
            scores = []
            for ids, target in inputs:
                state = self.backbone([ids], cache, cached=True)
                cache = state.past_key_values
                scores.append(self.project(state.last_hidden_state[0, -1:], temperature=.8)[0, target])
            count = sum(len(ids) for ids, _ in inputs)
            deltas = tuple((layer.keys[..., -count:, :].clone(), layer.values[..., -count:, :].clone())
                           for layer in cache.layers)
            return torch.stack(scores), deltas

        raw = response['raw_ids']
        inputs = [(response['prompt_ids'], raw[0])] + [([prev], token) for prev, token in zip(raw, raw[1:])]
        history, scores = (), []
        for group in [inputs[:1]] + [inputs[i:i+4] for i in range(1, len(inputs), 4)]:
            values, delta = checkpoint(segment, group, history, use_reentrant=False)
            history += (delta,)
            scores.append(values)
            self.guard.check()
        return torch.cat(scores)


def prepare_models(paths):
    import accelerate

    configs, generations, tokenizers = [], [], []
    for path in paths:
        require(path.is_dir(), f'missing model directory {path}')
        index = json.loads((path/'model.safetensors.index.json').read_bytes())['weight_map']
        require(index, f'empty checkpoint index {path}')
        for shard in set(index.values()):
            require((path/shard).parent == path, f'invalid checkpoint shard {shard}')
            with (path/shard).open('rb'):
                pass
        configs.append(AutoConfig.from_pretrained(path, local_files_only=True))
        generations.append(GenerationConfig.from_pretrained(path, local_files_only=True))
        tokenizers.append(AutoTokenizer.from_pretrained(path, local_files_only=True))
    a, b = tokenizers
    require(a.get_vocab() == b.get_vocab() and all(getattr(a,k) == getattr(b,k) for k in
            ('bos_token_id','eos_token_id','pad_token_id','all_special_ids','chat_template')), 'tokenizer alignment')
    a, b = configs
    require(a.model_type == b.model_type == 'qwen3' and all(getattr(a,k) == getattr(b,k) for k in
            ('vocab_size','bos_token_id','eos_token_id','pad_token_id')), 'model vocabulary/special token alignment')
    require(generations[0].eos_token_id and generations[0].eos_token_id == generations[1].eos_token_id,
            'generation EOS alignment')
    return paths, tokenizers


class Models:
    def __init__(self, guard, prepared):
        torch.manual_seed(SEED)
        self.paths, (self.tokenizer, self.teacher_tokenizer) = prepared
        models = []
        for index, path in enumerate(self.paths):
            guard.phase(f'load_{index}')
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                        device_map={'': index}, attn_implementation='sdpa', local_files_only=True)
            model.requires_grad_(False).eval()
            models.append(model)
            guard.check()
        student, teacher = models
        head = student.get_output_embeddings()
        if head.weight.untyped_storage().data_ptr() == student.get_input_embeddings().weight.untyped_storage().data_ptr():
            head = copy.deepcopy(head)
        student.set_output_embeddings(FP32OutputProjection(head).requires_grad_(False))
        require(student.get_input_embeddings().weight.dtype == torch.bfloat16, 'student input precision')
        wrapped = get_peft_model(student, LoraConfig(r=16, lora_alpha=32, lora_dropout=0,
                                 target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        student.eval()
        self.adapter = {name: p for name, p in wrapped.named_parameters() if p.requires_grad}
        require(len(self.adapter) == 4 * student.config.num_hidden_layers
                and all('lora_' in key for key in self.adapter) and all(not int(torch.count_nonzero(p))
                        for name, p in self.adapter.items() if 'lora_B' in name), 'LoRA initialization')
        validate_teacher_compatibility(student, self.tokenizer, teacher, self.teacher_tokenizer)
        self.eos = eos_ids(student)
        require(self.eos and self.eos == eos_ids(teacher), 'generation EOS mismatch')
        self.student, self.teacher = Scorer(student, 'cuda:0', guard), Scorer(teacher, 'cuda:1', guard)
        self.guard = guard
        self.teacher_decode_tokens = 0

    def prompt(self, public):
        messages = student_messages(public)
        prompt = template_ids(self.tokenizer, messages)
        require(prompt == template_ids(self.teacher_tokenizer, messages), 'serialized context IDs mismatch')
        return prompt

    @torch.no_grad()
    def draw(self, prompt, parts, *, greedy=False):
        seed = int(h(*parts)[:15], 16)
        raw, scores = self.student.cached(prompt, greedy=greedy, seed=seed, eos=self.eos)
        text, masks, audit = response_masks(self.tokenizer, raw, self.eos, action_span)
        teacher_text, teacher_masks, teacher_audit = response_masks(self.teacher_tokenizer, raw, self.eos, action_span)
        require((text, masks, audit) == (teacher_text, teacher_masks, teacher_audit), 'response token offsets mismatch')
        span = action_span(text)
        return dict(prompt_ids=prompt, raw_ids=raw, positions=list(range(len(prompt)+len(raw))),
                    behavior=scores.tolist(), masks=masks, mask_audit=audit, text=text, parsed=span is not None,
                    action=text[slice(*span)] if span else '__invalid_action__', seed=seed,
                    truncated=len(raw) == 96 and raw[-1] not in self.eos)

    @torch.no_grad()
    def compare(self, sequences, rows, target=None, *, teacher=True, self_ref=False):
        require(self.teacher_decode_tokens == 0, 'teacher decode invariant')
        sh = self.student.gather(sequences, rows)
        reference = self.student.gather(sequences, rows) if self_ref else None
        if teacher:
            started = time.perf_counter()
            events = []
            def tick(call):
                before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                stream = torch.cuda.current_stream(self.teacher.device)
                before.record(stream)
                out = call()
                after.record(stream)
                events.append((before, after))
                return out
            th = tick(lambda: self.teacher.gather(sequences, rows))
        records = []
        for start in range(0, len(rows), 8):
            end = start + 8
            lp = self.student.project(sh[start:end])
            prob = lp.exp()
            columns = [-(prob * lp).sum(-1), prob.amax(-1)]
            if teacher:
                lq = tick(lambda: self.teacher.project(th[start:end])).to(lp.device)
                kl = (prob * (lp-lq)).sum(-1)
                require(bool(torch.isfinite(kl).all() and (kl >= -1e-5).all()), 'invalid teacher KL')
                columns.extend([-(lq.exp()*lq).sum(-1), kl])
                if target is not None:
                    idx = torch.tensor(target[start:end], device=lp.device)[:, None]
                    columns.append((lq-lp).gather(1, idx).squeeze(1))
            if reference is not None:
                ref_lp = self.student.project(reference[start:end])
                floor = (prob * (lp-ref_lp)).sum(-1)
                require(bool(torch.isfinite(floor).all() and (floor >= -1e-5).all()), 'invalid self KL')
                columns.append(floor)
            stats = torch.stack(columns, dim=1)
            require(bool(torch.isfinite(stats).all()), 'nonfinite score summaries')
            records.extend(stats.tolist())
            self.guard.check()
        timing = dict(calls=0, sequences=0, ids=0, padded_ids=0, cached=0, ms=0.0)
        if teacher:
            torch.cuda.synchronize(self.teacher.device)
            lens = list(map(len, sequences))
            timing.update(calls=1, sequences=len(lens), ids=sum(lens), padded_ids=max(lens)*len(lens),
                          row_lengths=lens, teacher_gpu_ms=sum(a.elapsed_time(b) for a,b in events), ms=(time.perf_counter()-started)*1000)
        return records, timing

    def node(self, prompt, previous, *, teacher=True):
        sequences, rows, lag = input_plan(prompt, previous)
        result, timing = self.compare(sequences, rows, teacher=teacher)
        entry = result[0]
        mapped = dict(zip(lag, result[1:]))
        features = {'H_S_entry': entry[0]}
        if teacher:
            features.update(H_T_entry=entry[2], D_entry=entry[3])
        for name in ('Action', 'Full'):
            items = [mapped[i] for i in previous['masks'][name] if i in mapped] if previous else []
            stats = [('H_S', 0), ('H_T', 2), ('D', 3)] if teacher else [('H_S', 0)]
            for key, index in stats:
                features[f'{key}_{name.lower()}_lag'] = sum(row[index] for row in items)/len(items) if items else None
        missing_reason = None if lag else 'root' if previous is None else 'unparsed' if not previous['parsed'] else 'empty_span'
        return features, dict(timing, saturation=entry[1] >= .99, lag_missing_reason=missing_reason)

    def response(self, response):
        prompt, raw = response['prompt_ids'], response['raw_ids']
        values, timing = self.compare([prompt + raw], [(0, len(prompt)+i-1) for i in range(len(raw))],
                                      target=raw, self_ref=True)
        result = dict(score_response=sum(r[4] for r in values) / len(values), timing=timing,
                      mask_audit=response['mask_audit'])
        for span, idx in response['masks'].items():
            count = len(idx)
            stats = {key: sum(values[i][col] for i in idx) for key, col in
                     [('kl', 3), ('student_entropy', 0), ('teacher_entropy', 2), ('self', 5), ('direction', 4)]}
            result[span] = dict(count=count, sum=stats['kl'], mean=stats['kl']/count if count else None,
                                **{f'{key}_sum': value for key, value in stats.items() if key != 'kl'},
                                **{f'{key}_mean': value/count if count else None for key, value in stats.items()
                                   if key not in ('kl', 'direction')},
                                direction=stats['direction']/count if count else None)
        return result
