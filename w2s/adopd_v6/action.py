"""The executable payload mask and private-passage disclosure gate."""
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata

ACTION = re.compile(r'(?im)^[ \t]*Action[ \t]*:[ \t]*([^\r\n]+)')
LABEL = re.compile(r'(?i)\b(?:Action|Thought|Observation)\s*:')
FAKE = re.compile(r'(?im)^\s*Observation\b|\bObservation\s*:|<\s*/?\s*(?:information|think)\b')
TAG = re.compile(r'(?i)<(search|answer)>([^<>\r\n]+)</\1>')


@dataclass(frozen=True)
class Action:
    command: str | tuple
    rows: tuple = ()
    valid: bool = False


def parse_action(tokenizer, raw, eos, *, benchmark, legal=(), calls=0):
    search = benchmark == 'musique'
    invalid = Action(('invalid', '') if search else '__invalid_action__')
    text = tokenizer.decode(raw, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if FAKE.search(text):
        return invalid
    matches = list((TAG if search else ACTION).finditer(text))
    if len(matches) != 1:
        return invalid
    match = matches[0]
    begin, end = match.span(2 if search else 1)
    value = text[begin:end].strip()
    if search:
        kind = match[1].lower()
        if not value or re.search(r'[<>]', text[:match.start()] + text[match.end():]):
            return invalid
        if kind == 'search' and (calls >= 6 or len(tokenizer.encode(value, add_special_tokens=False)) > 12):
            return invalid
        command = kind, value
    else:
        if LABEL.search(value) or re.search(r'[<>]', value):
            return invalid
        normalized = ' '.join(value.casefold().split())
        command = next((item for item in legal if ' '.join(item.casefold().split()) == normalized), None)
        if command is None:
            return invalid
    while begin < end and text[begin].isspace():
        begin += 1
    while end > begin and (text[end - 1].isspace() or unicodedata.category(text[end - 1]).startswith('P')):
        end -= 1
    special = set(tokenizer.all_special_ids) | set(eos)
    prefixes = [tokenizer.decode(raw[:i], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                for i in range(len(raw))] + [text]
    rows = []
    for i, (piece, left, right) in enumerate(zip(raw, prefixes, prefixes[1:])):
        a, b = len(left), len(right)
        if (piece not in special and text.startswith(left) and text.startswith(right)
                and a < b <= end and begin < b and text[a:b].strip()
                and (a >= begin or all(c == ' ' for c in text[a:begin]))):
            rows.append(i)
    return Action(command, tuple(rows), True)


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def alias_patterns(aliases):
    keys = {normalized(alias) for alias in aliases} - {''}
    return tuple(re.compile(r'(?<!\w)' + re.escape(key) + r'(?!\w)')
                 for key in sorted(keys, key=lambda key: (-len(key), key)))


def normalize_with_offsets(text):
    pieces = [unicodedata.normalize('NFKC', c).casefold() for c in text]
    offsets = [(i, i + 1) for i, piece in enumerate(pieces) for _ in piece]
    linear = ''.join(pieces)
    canonical = unicodedata.normalize('NFKC', text).casefold()
    if linear != canonical:
        aligned = []
        for op, start, end, a, b in SequenceMatcher(None, linear, canonical, autojunk=False).get_opcodes():
            if op == 'equal':
                aligned.extend(offsets[start:end])
            elif b > a:
                if start == end:
                    raise ValueError('Cannot align Unicode normalization to private passage')
                aligned.extend([(offsets[start][0], offsets[end - 1][1])] * (b - a))
        offsets = aligned
    mapped, characters = [], []
    for match in re.finditer(r'\S+|\s+', canonical):
        a, b = match.span()
        if match[0].isspace():
            if a and b < len(canonical):
                characters.append(' ')
                mapped.append((offsets[a][0], offsets[b - 1][1]))
        else:
            characters.append(match[0])
            mapped.extend(offsets[a:b])
    return ''.join(characters), mapped


def reject_leak(text, patterns):
    canonical = normalized(text)
    if any(pattern.search(canonical) for pattern in patterns):
        raise ValueError('Residual gold answer or alias in private passages')


def scrub_passage(text, tokenizer, patterns):
    clean, offsets = normalize_with_offsets(text)
    covered = [False] * len(text)
    for pattern in patterns:
        for match in pattern.finditer(clean):
            start, end = match.span()
            a, b = offsets[start][0], offsets[end - 1][1]
            covered[a:b] = [True] * (b - a)
    scrubbed = ''.join(' ' if hide else char for char, hide in zip(text, covered))
    ids = tokenizer.encode(scrubbed, add_special_tokens=False)[:128]
    result = tokenizer.decode(ids, skip_special_tokens=True)
    reject_leak(result, patterns)
    return result
