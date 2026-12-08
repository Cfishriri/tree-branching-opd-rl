"""Blind rollout and cache-free, chunked next-token scoring."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as nnf
from torch.utils.checkpoint import checkpoint

from .bm25 import terms
from .data import digest, normalize
from .v2_config import MODEL as V2_MODEL

INSTRUCTION = 'Answer the question using search as needed. Use <search>query</search> for a lookup and <answer>short answer</answer> to finish.'
V2_INSTRUCTION = ('Answer using search as needed. For each action, write one brief plain reasoning sentence, '
                  'then immediately write either <search>query</search> or <answer>short answer</answer>. '
                  'Keep each search query to at most 12 tokens.')
TEACHER_QUESTION = 'Would this query retrieve one of the next evidence passages? Answer Yes or No.'
CLOSE = '</search>'
ACTOR_CAP, CALL_CAP, CONTEXT_CAP, QUERY_CAP, LOGIT_ROWS = 512, 6, 8192, 12, 8
STEP_CAP = 256


@dataclass(frozen=True)
class Query:
    sampled: tuple
    body: tuple
    text: str
    closed: bool
    eos: bool

    @property
    def valid(self):
        return not self.eos and bool(terms(self.text)) and not any(x in self.text for x in '<>')


@dataclass(frozen=True)
class State:
    ids: tuple
    targets: tuple = ()
    seen: frozenset = frozenset()
    calls: int = 0

    def insert(self, ids, actor=False, keys=()):
        ids = tuple(ids)
        pos = tuple(range(len(self.ids), len(self.ids) + len(ids))) if actor else ()
        return State(self.ids + ids, self.targets + pos, self.seen.union(keys), self.calls + bool(keys))


@dataclass(frozen=True)
class Decision:
    prefix: State
    proposals: tuple
    hits: tuple


@dataclass(frozen=True)
class Leaf:
    state: State
    answer: str | None
    stop: str
    anchors: tuple
    decisions: tuple


def generator(device, *domain):
    return torch.Generator(device=device).manual_seed(int(digest(*domain)[:16], 16))


def tensor_sha(named):
    h = sha256()
    for name, tensor in sorted(named):
        h.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        h.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


class Policy:
    def __init__(self, model_path, *, adapters, seed, capture_identity=True):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.v2 = Path(model_path) == Path(V2_MODEL)
        self.instruction = V2_INSTRUCTION if self.v2 else INSTRUCTION
        self.device = torch.device('cuda:0')
        torch.manual_seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.90, self.device)
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
                                                    torch_dtype=torch.bfloat16, device_map={'': 0},
                                                    attn_implementation='sdpa')
        self.eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
                       else [model.generation_config.eos_token_id])
        self.head = model.get_output_embeddings().weight.detach().to(torch.float32).clone().requires_grad_(False)
        model.requires_grad_(False)
        self.decoder = model.model
        self.model = model
        if adapters:
            from peft import LoraConfig, get_peft_model

            torch.manual_seed(seed)
            self.model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0, bias='none',
                target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
        self.model.eval()
        self.params = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        if adapters and (not self.params or not all(p.dtype == torch.float32 for _, p in self.params)):
            raise RuntimeError('LoRA needs FP32 master parameters')
        self.stats = dict(physical_decode=0, prefill_tokens=0, policy_forwards=0, teacher_forwards=0,
                          teacher_tokens=0, backward_calls=0)
        self._display = {}
        self.close_ids = self.encode(CLOSE)
        self.identity = dict(head=tensor_sha([('fp32_lm_head', self.head)]), adapter=tensor_sha(self.params),
                             tokenizer=digest(self.tok.backend_tokenizer.to_str(), self.tok.special_tokens_map),
                             chat_template=digest(self.tok.chat_template), instruction=digest(self.instruction),
                             teacher_prompt=digest(TEACHER_QUESTION),
                             actors=[p.shape.numel() for _, p in self.params]) if capture_identity else None

    def encode(self, text):
        return tuple(self.tok.encode(text, add_special_tokens=False))

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def chat(self, messages, *, tokenize=True):
        options = {'enable_thinking': False} if self.v2 else {}
        result = self.tok.apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=True, **options)
        return tuple(result) if tokenize else result

    def initial(self, question):
        return self.initial_text(question.question)

    def initial_text(self, text):
        return State(self.chat([{'role': 'system', 'content': self.instruction}, {'role': 'user', 'content': text}]))

    def display(self, key, index):
        if key not in self._display:
            title, body = index.documents[key]
            self._display[key] = self.decode(self.encode(f'{escape(title)}\n{escape(body)}')[:128])
        return self._display[key]

    def observation(self, hits, index):
        return self.encode('\n<information>\n' + '\n'.join(self.display(k, index) for k in hits) + '\n</information>\n')

    @contextmanager
    def disabled(self):
        with self.model.disable_adapter() if self.params else nullcontext():
            yield

    def input_tensor(self, ids):
        return torch.tensor(ids, device=self.device, dtype=torch.long)

    def hidden(self, ids, *, teacher=False):
        if not 0 < len(ids) <= CONTEXT_CAP:
            raise RuntimeError(f'context length invalid: {len(ids)}')
        kind = 'teacher' if teacher else 'policy'
        self.stats[kind + '_forwards'] += 1
        self.stats['teacher_tokens' if teacher else 'prefill_tokens'] += len(ids)
        with self.disabled() if teacher else nullcontext():
            return self.decoder(input_ids=self.input_tensor([ids]), use_cache=False).last_hidden_state[0]

    def logits(self, hidden):
        if hidden.ndim != 2 or len(hidden) > LOGIT_ROWS:
            raise RuntimeError('vocabulary chunks must contain at most eight token rows')
        return nnf.linear(hidden.float(), self.head)

    def response_logprobs(self, ids, targets):
        if not targets:
            return self.head.new_empty(0)
        hidden = self.hidden(ids)
        values = []
        for lo in range(0, len(targets), LOGIT_ROWS):
            pos = targets[lo:lo + LOGIT_ROWS]
            hist = hidden[self.input_tensor([p - 1 for p in pos])]
            tokens = self.input_tensor([ids[p] for p in pos])

            def selected(h, y):
                logits = self.logits(h)
                return logits.gather(1, y[:, None]).squeeze(1) - logits.logsumexp(dim=1)

            values.append(checkpoint(selected, hist, tokens, use_reentrant=False) if torch.is_grad_enabled()
                          else selected(hist, tokens))
        return torch.cat(values)

    def opsd(self, student_ids, targets, teacher_ids):
        with torch.no_grad():
            private = self.hidden(teacher_ids, teacher=True)
        public = self.hidden(student_ids)
        shift = len(teacher_ids) - len(student_ids)
        total = self.head.new_zeros(())
        for i in range(0, len(targets), LOGIT_ROWS):
            rows = self.input_tensor([p - 1 for p in targets[i:i + LOGIT_ROWS]])

            def term(student_h, teacher_h):
                s = self.logits(student_h).log_softmax(dim=-1)
                t = self.logits(teacher_h).log_softmax(dim=-1)
                return (t.exp() * (t - s)).sum()

            total = total + checkpoint(term, public[rows], private[rows + shift], use_reentrant=False)
        return total

    def teacher_prompt(self, prefix, passages, candidate, instruction, evidence_label):
        public = self.decode(prefix.ids)
        if self.v2:
            public = public.replace('<|im_start|>', '\n').replace('<|im_end|>', '\n')
        fields = json.dumps({'public prefix': public, evidence_label: passages,
                             'query': candidate}, ensure_ascii=True)
        prompt = fields + '\n' + instruction
        if self.v2:
            prompt = self.chat([{'role': 'user', 'content': prompt}], tokenize=False)
        ids = self.encode(prompt)
        out = []
        # Check the exact boundary, including the Qwen3 empty think block.
        for word in ('Yes', 'No') if self.v2 else (' Yes', ' No'):
            full = self.encode(prompt + word)
            if full[:-1] != ids or len(full) != len(ids) + 1:
                raise RuntimeError(f'not a single token at exact teacher boundary: {word!r}')
            out.append(full[-1])
        if out[0] == out[1]:
            raise RuntimeError('teacher verbalizers alias')
        return ids, tuple(out)

    @torch.no_grad()
    def verbalizer(self, prefix, passages, candidate, *, instruction=TEACHER_QUESTION, evidence_label='frontier passages'):
        ids, out = self.teacher_prompt(prefix, passages, candidate, instruction, evidence_label)
        hidden = self.hidden(ids, teacher=True)
        return float(self.logits(hidden[-1:])[0, out].softmax(dim=0)[0])

    def memory(self):
        peak = torch.cuda.max_memory_reserved(self.device)
        total = torch.cuda.get_device_properties(self.device).total_memory
        if peak > .90 * total:
            raise RuntimeError(f'peak reserved VRAM above 90%: {peak}/{total}')
        return peak


class Decode:
    """A live KV session; only fresh actions count as decode on the ledger."""
    def __init__(self, policy, prefix, batch):
        self.policy = policy
        p = policy
        result = p.decoder(input_ids=p.input_tensor([prefix]).expand(batch, -1), use_cache=True)
        p.stats['prefill_tokens'] += len(prefix) * batch
        p.stats['policy_forwards'] += 1
        self.cache, self.next = result.past_key_values, result.last_hidden_state[:, -1, :]

    def feed(self, ids):
        p = self.policy
        result = p.decoder(input_ids=p.input_tensor(ids), past_key_values=self.cache, use_cache=True)
        self.cache, self.next = result.past_key_values, result.last_hidden_state[:, -1, :]
        p.stats['policy_forwards'] += 1

    def choose(self, rngs):
        p = self.policy
        logits = p.logits(self.next)
        if len(rngs) != len(logits):
            raise RuntimeError('sampling stream/batch mismatch')
        result = [torch.argmax(row) if rng is None else torch.multinomial(row.softmax(0), 1, generator=rng)[0]
                  for row, rng in zip(logits, rngs)]
        return torch.stack(result).tolist()


def parse_query(policy, sampled):
    sampled = tuple(sampled)
    eos = bool(sampled) and sampled[-1] in policy.eos
    text = policy.decode(sampled[:-1] if eos else sampled)
    closed = text.endswith(CLOSE)
    if not closed:
        # At cap, any already sampled partial delimiter is still charged, but not a query target.
        for n in range(len(CLOSE) - 1, 0, -1):
            if text.endswith(CLOSE[:n]):
                text = text[:-n]
                break
    else:
        text = text[:-len(CLOSE)]
    usable = sampled[:-1] if eos else sampled
    end = len(usable)
    while end and not text.startswith(policy.decode(usable[:end])):
        end -= 1
    body = usable[:end]
    # A tokenizer token spanning the body/closer boundary has no pure body-token ID.
    if policy.decode(body).strip() != text.strip() or CLOSE in text:
        return Query(sampled, (), '', closed, eos)
    return Query(sampled, body, text.strip(), closed, eos)


def proposals(policy, prefix, domain, count, forced_cost=0, greedy=False, step_remaining=QUERY_CAP):
    if count not in (1, 3, 4):
        raise ValueError('proposal batch must be one, three, or four')
    rngs = [None if greedy else generator(policy.device, *domain, j) for j in range(count)]
    state = Decode(policy, prefix.ids, count)
    sequences, done = [[] for _ in rngs], [False] * count
    steps = min(QUERY_CAP, step_remaining, ACTOR_CAP - len(prefix.targets) - forced_cost, CONTEXT_CAP - len(prefix.ids))
    for i in range(steps):
        tokens = state.choose([None if done[j] else rng for j, rng in enumerate(rngs)])
        for j, token in enumerate(tokens):
            if not done[j]:
                sequences[j].append(token)
                policy.stats['physical_decode'] += 1
                done[j] = token in policy.eos or policy.decode(sequences[j]).endswith(CLOSE)
        if all(done) or i + 1 == steps:
            break
        state.feed([[t] for t in tokens])
    return tuple(parse_query(policy, ids) for ids in sequences)


def apply_query(policy, prefix, query, index, *, assisted=False):
    if assisted:
        state = prefix.insert(query.body)
        state = state.insert(policy.close_ids[:CONTEXT_CAP - len(state.ids)])
        # Forced body tokens consume the trajectory allowance, but are not actor loss targets.
    else:
        state = prefix.insert(query.sampled, actor=True)
        if query.valid and not query.closed:
            text = policy.decode(query.sampled)
            partial = max((i for i in range(1, len(CLOSE)) if text.endswith(CLOSE[:i])), default=0)
            state = state.insert(policy.encode(CLOSE[partial:])[:CONTEXT_CAP - len(state.ids)])
    if not query.valid or prefix.calls >= CALL_CAP:
        return state, ()
    hits = index.top3(query.text)
    return state.insert(policy.observation(hits, index)[:CONTEXT_CAP - len(state.ids)], keys=hits), hits


@torch.no_grad()
def rollout(policy, index, root, domain, *, greedy=False, proposal_count=1, forced_cost=0,
            starts_query=False, stop_check=lambda: None):
    rng = None if greedy else generator(policy.device, *domain, 'blind')
    state, anchors, decisions = root, [], []
    answer, stop = None, 'actor_cap'
    segment = []
    next_query = starts_query
    model = None
    step_start = len(root.targets)
    v2 = getattr(policy, 'v2', False)
    while len(state.targets) + forced_cost < ACTOR_CAP:
        step_remaining = STEP_CAP - (len(state.targets) - step_start) if v2 else ACTOR_CAP
        if step_remaining <= 0:
            stop = 'step_cap'
            break
        if len(state.ids) >= CONTEXT_CAP:
            stop = 'context_cap'
            break
        if len(state.targets) % 32 == 0:
            stop_check()
        if next_query:
            if state.calls >= CALL_CAP:
                stop = 'call_cap'
                break
            model = None
            anchors.append(state)
            options = {'step_remaining': step_remaining} if v2 else {}
            qs = proposals(policy, state, (*domain, len(decisions), 'proposal'), proposal_count, forced_cost, greedy,
                           **options)
            prefix = state
            state, hits = apply_query(policy, prefix, qs[0], index)
            decisions.append(Decision(prefix, qs, hits))
            if not qs[0].valid:
                stop = 'invalid_query'
                break
            next_query = False
            segment = []
            step_start = len(state.targets)
            continue
        if model is None:
            model = Decode(policy, state.ids, 1)
        tok = model.choose([rng])[0]
        policy.stats['physical_decode'] += 1
        state = state.insert((tok,), actor=True)
        if tok in policy.eos:
            stop = 'eos'
            break
        segment.append(tok)
        text = policy.decode(segment)
        match = re.search(r'<answer>([^<>]*)</answer>', text, flags=re.S)
        if '</answer>' in text:
            answer = match[1].strip() if match and match[1].strip() else None
            stop = 'answer' if answer is not None else 'invalid_answer'
            break
        if text.endswith('<search>'):
            next_query = True
        elif len(state.ids) < CONTEXT_CAP and len(state.targets) + forced_cost < ACTOR_CAP:
            model.feed([[tok]])
    return Leaf(state, answer, stop, tuple(anchors), tuple(decisions))


def distinct(proposals_):
    result, seen = [], set()
    for q in proposals_:
        if q.valid and (key := normalize(q.text)) not in seen:
            result.append(q)
            seen.add(key)
    return tuple(result)
