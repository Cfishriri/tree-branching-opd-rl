"""V5.1 response masks, with delimiter-aware Action token boundaries."""
from w2s.agentic_v5_stage0.features import ACTION, THOUGHT


def response_masks(tokenizer, raw, eos, action_span):
    prefixes = [tokenizer.decode(raw[:i], skip_special_tokens=True) for i in range(len(raw) + 1)]
    text = prefixes[-1]
    action = action_span(text)
    marker = THOUGHT.search(text)
    action_marker = ACTION.search(text, marker.end()) if marker else None
    thought = None
    if marker:
        a, b = marker.end(), action_marker.start() if action_marker else len(text)
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            thought = (a, b)
    masks = dict(Action=[], Full=[], Thought=[])
    flags = dict(special=0, unstable=0, crossing=0, format=0)
    specials = set(tokenizer.all_special_ids) | set(eos)
    for index, (token, before, after) in enumerate(zip(raw, prefixes, prefixes[1:])):
        a, b = len(before), len(after)
        if token in specials:
            flags['special'] += 1
        elif not (text.startswith(before) and text.startswith(after) and b >= a):
            flags['unstable'] += 1
        elif (action and a < b <= action[1] and b > action[0]
              and (a >= action[0] or text[a:action[0]].isspace()) and text[a:b].strip()):
            masks['Action'].append(index)
        elif thought and thought[0] <= a < b <= thought[1]:
            masks['Thought'].append(index)
        else:
            crossing = a < b and any(span and a < span[1] and span[0] < b for span in (action, thought))
            flags['crossing' if crossing else 'format'] += 1
    masks['Full'] = sorted(set(masks['Action']) | set(masks['Thought']))
    strict = bool(marker and action and action_marker and not text[:marker.start()].strip())
    return text, masks, dict(flags, strict_format=strict, missing={key: not bool(value) for key, value in masks.items()})
