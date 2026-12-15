"""A shared action is a byte sequence, not an embedding index."""
import json
from dataclasses import dataclass

from .common import MODELS


def byte_vocab(tok):
    # Invert the reversible byte-to-Unicode alphabet used by Qwen ByteLevel BPE.
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    rest = [v for v in range(256) if v not in keep]
    inv = {chr(u): b for u, b in zip(keep + list(range(256, 256+len(rest))), keep + rest)}
    vocab = json.loads(tok.backend_tokenizer.to_str())['model']['vocab']
    table = {bytes(inv[c] for c in text): idx for text, idx in vocab.items()}
    if len(table) != len(vocab) or len(set(table.values())) != len(table):
        raise ValueError('Ambiguous byte tokens')
    return table


@dataclass
class Contract:
    tok: dict
    actions: dict
    mapping: dict
    info: dict

    def translate(self, ids):
        try:
            return [self.mapping[i] for i in ids]
        except KeyError as e:
            raise ValueError('Unmapped or forbidden action') from e


def contract(paths=MODELS):
    from transformers import AutoTokenizer
    tok = {k: AutoTokenizer.from_pretrained(str(p), local_files_only=True) for k, p in paths.items()}
    tables = {k: byte_vocab(t) for k, t in tok.items()}
    base = tables['S0']
    if any(t.keys() != base.keys() for t in tables.values()):
        raise ValueError('Not a bijective ByteLevel action space')
    actions, controls = {}, {}
    order = sorted(base, key=base.get)
    for k, t in tok.items():
        tags = [t.convert_tokens_to_ids(x) for x in ('<think>', '</think>')] + [t.eos_token_id]
        if any(v is None for v in tags) or t.convert_ids_to_tokens(tags[:2]) != ['<think>', '</think>']:
            raise ValueError('Missing thinking tokens')
        ids = [tables[k][b] for b in order] + tags
        if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(t):
            raise ValueError('Control/action collision')
        controls[k], actions[k] = tags, ids
        t.padding_side = 'left'
        if t.pad_token_id is None:
            t.pad_token = t.eos_token
    if actions['W0'] != actions['W+']:
        raise ValueError('Teacher pair vocabulary mismatch')
    mapping = dict(zip(actions['S0'], actions['W0']))
    return Contract(tok, actions, mapping, dict(byte_tokens=len(order), actions=len(mapping),
                    coverage=len(mapping)/(len(base)+3), think_close_eos=controls,
                    remapped=sum(i != v for i, v in mapping.items())))


def prompt(tok, text, code=False):
    lead = ('Complete the Python function. Return the entire function in a Python code block.\n'
            if code else 'Solve the following math problem step by step. Put the final answer in \\boxed{}.\n')
    body = lead + text
    template = tok.apply_chat_template([dict(role='user', content=body)], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
    if not template.endswith('<think>\n'):
        template += '<think>\n'
    if body not in template:
        raise ValueError('Template changed the question')
    start = template.index(body) + len(lead)
    enc = tok(template, add_special_tokens=False, return_offsets_mapping=True)
    ends = {b-start: i for i, (a, b) in enumerate(enc.offset_mapping)
            if a >= start and start < b <= start+len(text)}
    return enc.input_ids, ends


def paired(c, text):
    s, se = prompt(c.tok['S0'], text)
    w, we = prompt(c.tok['W0'], text)
    common = sorted(se.keys() & we.keys())
    if not common:
        raise ValueError('No shared question boundary')
    lengths = {i: len(text[:i].encode()) for i in common}
    selected = sorted({min(common, key=lambda i: abs(lengths[i] - j*lengths[common[-1]]/8))
                       for j in range(1, 9)})
    return (s, [se[i] for i in selected]), (w, [we[i] for i in selected])
