"""Deterministic original-token candidates shared by all hard-math selectors."""
import re

VERSION = 'step_gap32_v1'


def step_candidates(tokens, tokenizer, *, ended=False, first=64, gap=32, tail=64, maximum=16):
    if min(first, gap, tail, maximum) <= 0:
        raise ValueError('Candidate limits must be positive')
    length = len(tokens) - int(ended)
    last = length - tail
    full_text = tokenizer.decode(tokens[:length], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    marker = re.search(r'####|\\(?:boxed|fbox)\b', full_text)
    selected = []
    for n in range(first, last + 1):
        text = tokenizer.decode(tokens[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if marker and len(text) > marker.start():
            last = n - 1
            break
        if text.endswith('\n') and (not selected or n - selected[-1]['node'] >= gap):
            selected.append(dict(node=n, kind='boundary'))
    for n in range(first, last + 1, gap):
        if all(abs(n - item['node']) >= gap for item in selected):
            selected.append(dict(node=n, kind='grid'))
    selected.sort(key=lambda item: item['node'])
    if len(selected) > maximum:
        indices = [i * (len(selected) - 1) // (maximum - 1) for i in range(maximum)] if maximum > 1 else [0]
        selected = [selected[i] for i in indices]
    return selected
