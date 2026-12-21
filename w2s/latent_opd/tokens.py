"""Checked, model-local actions, native chat templates and byte-aligned anchors."""
from dataclasses import dataclass
import json
from types import MappingProxyType
from typing import Mapping

from .spec import Model, Protocol


# Direct-OPD 5205aba, scripts/prepare_skywork_math.py:17-22 (DAPO protocol).
_FORMATS = {
    'dapo_answer': (
        'Solve the following math problem step by step. The last line of your response '
        'should be of the form Answer: $Answer (without quotes) where $Answer is the '
        'answer to the problem.\n\n',
        '\n\nRemember to put your answer on its own line after "Answer:".'),
    'boxed': ('Solve the following math problem step by step. Put the final answer in \\boxed{}.\n\n', ''),
}


def _byte_tokens(tokenizer):
    # ByteLevel BPE's printable, reversible byte alphabet. decode([id]) is lossy
    # for a token ending in the middle of a multi-byte Unicode code point.
    kept = [*range(33, 127), *range(161, 173), *range(174, 256)]
    alphabet = {chr(x): x for x in kept}
    missing = (x for x in range(256) if x not in kept)
    alphabet.update((chr(256+i), x) for i, x in enumerate(missing))
    vocab = json.loads(tokenizer.backend_tokenizer.to_str())['model']['vocab']
    try:
        return {bytes(alphabet[ch] for ch in piece): idx for piece, idx in vocab.items()}
    except KeyError as ex:
        raise ValueError('not a ByteLevel vocabulary') from ex


def validate_actions(model, actions, expected):
    ids = tuple(actions)
    if len(ids) != model.ordinary+3 or len(set(ids)) != len(ids):
        raise ValueError('duplicate or missing action')
    if any(type(i) is not int or not 0 <= i < model.vocab_size for i in ids):
        raise ValueError('action out of bounds')
    if model.pad != model.eos and model.pad in ids:
        raise ValueError('PAD is not a legal action')
    if ids[-3:] != model.controls or ids != tuple(expected):
        raise ValueError('wrong model, action order or control IDs')


@dataclass(frozen=True)
class ActionSpace:
    model: Model
    tokenizer: object
    by_id: Mapping[int, bytes]
    actions: tuple[int, ...]  # lexical byte order followed by think, close, EOS
    rank: Mapping[int, int]
    tokenizer_rows: int | None = None  # Freeze once: HF len(tokenizer) can rebuild the entire vocabulary.

    @classmethod
    def bind(cls, model, tokenizer, *, embedding_rows, head_rows, tied):
        if (embedding_rows, head_rows, tied) != (model.vocab_size, model.vocab_size, model.tied):
            raise ValueError('embedding/head rows or tied weights disagree')
        controls = model.controls
        labels = ['<think>', '</think>']
        if (tuple(tokenizer.convert_tokens_to_ids(labels)) != controls[:2]
                or tokenizer.convert_ids_to_tokens(list(controls[:2])) != labels
                or (tokenizer.eos_token_id, tokenizer.pad_token_id) != (model.eos, model.pad)):
            raise ValueError('tokenizer control/PAD mismatch')
        table = _byte_tokens(tokenizer)
        if not all(table) or len(table) != model.ordinary:
            raise ValueError('ordinary byte vocabulary mismatch')
        actions = tuple(table[b] for b in sorted(table)) + controls
        validate_actions(model, actions, actions)
        rows = len(tokenizer)
        if max(actions) >= rows or not 0 <= model.pad < rows:
            raise ValueError('tokenizer action out of bounds')
        by_id = {idx: b for b, idx in table.items()}
        return cls(model, tokenizer, MappingProxyType(by_id), actions,
                   MappingProxyType({token: i for i, token in enumerate(actions)}), rows)

    def mapping_to(self, other):
        if tuple(self.by_id[i] for i in self.actions[:-3]) != tuple(
                other.by_id[i] for i in other.actions[:-3]):
            raise ValueError('no byte bijection between model vocabularies')
        return MappingProxyType(dict(zip(self.actions, other.actions, strict=True)))

    def text_positions(self, ids, *, valid_length=None):
        """Unpadded rollout by default. Padded batches must pass their true length."""
        n = len(ids) if valid_length is None else valid_length
        if type(n) is not int or not 0 <= n <= len(ids) or any(i != self.model.pad for i in ids[n:]):
            raise ValueError('invalid padding span')
        content = []
        for t, idx in enumerate(ids[:n]):
            if type(idx) is not int or idx not in self.rank:
                raise ValueError('forbidden or unmapped action')
            if idx == self.model.eos and t != n-1:
                raise ValueError('token after EOS')
            if idx in self.by_id:
                content.append(t)
        return tuple(content)


@dataclass(frozen=True)
class Prompt:
    text: str
    ids: tuple[int, ...]
    question: str
    ends: Mapping[int, int]  # question-local UTF-8 byte offset -> absolute token position


def render(space, question, *, protocol=Protocol(), actions=None):
    """Only render after binding and (if supplied) checking the caller's action order."""
    if actions is not None:
        validate_actions(space.model, actions, space.actions)
    tok = space.tokenizer
    if (tok.eos_token_id, tok.pad_token_id) != (space.model.eos, space.model.pad):
        raise ValueError('tokenizer changed after binding')
    question = question.strip()
    if not question or any(tag in question for tag in ('<think>', '</think>', '<|', '<｜')):
        raise ValueError('invalid question or embedded control marker')
    prefix, suffix = _FORMATS[protocol.answer]
    body = prefix+question+suffix
    kwargs = {}
    if space.model.family == 'qwen3' and protocol.thinking != 'model_default':
        kwargs['enable_thinking'] = protocol.thinking == 'thinking'
    text = tok.apply_chat_template([{'role': 'user', 'content': body}], tokenize=False,
                                   add_generation_prompt=True, **kwargs)
    if text.count(body) != 1:
        raise ValueError('template changed or duplicated question')
    if space.model.family == 'r1' and not text.endswith('<think>\n'):
        raise ValueError('missing native R1 thinking prefix')
    if space.model.family == 'qwen3' and (text.endswith('<think>\n\n</think>\n\n')
                                         != (protocol.thinking == 'nonthinking')):
        raise ValueError('Qwen3 template mode mismatch')
    start = len((text[:text.index(body)]+prefix).encode())
    boundaries = set()
    offset = 0
    for c in question:
        offset += len(c.encode())
        boundaries.add(offset)
    ids = tuple(tok.encode(text, add_special_tokens=False))
    raw = text.encode()
    cursor, ends = 0, {}
    rows = min(space.model.vocab_size, space.tokenizer_rows or len(tok))
    for pos, idx in enumerate(ids):
        if not 0 <= idx < rows:
            raise ValueError('prompt token out of bounds')
        piece = space.by_id.get(idx)
        if piece is None:
            piece = tok.convert_ids_to_tokens(idx).encode()
        if not raw.startswith(piece, cursor):
            raise ValueError('template byte round trip failed')
        end = cursor + len(piece)
        if cursor >= start and end-start in boundaries and idx in space.by_id:
            ends[end-start] = pos
        cursor = end
    if cursor != len(raw):
        raise ValueError('truncated template')
    return Prompt(text, ids, question, MappingProxyType(ends))


def common_boundaries(student, teacher, limit=8):
    if student.question != teacher.question or not 1 <= limit <= 8:
        raise ValueError('unaligned question or invalid budget')
    shared = sorted(student.ends.keys() & teacher.ends.keys())
    if not shared:
        raise ValueError('no common UTF-8 question end')
    if len(shared) > limit:
        shared = sorted({min(shared, key=lambda b: abs(limit*b-j*shared[-1]))
                         for j in range(1, limit+1)})
    return tuple((b, student.ends[b], teacher.ends[b]) for b in shared)
