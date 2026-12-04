import re

from .roster import require

THOUGHT = re.compile(r'(?:^|\n)[ \t]*Thought[ \t]*:', re.I)
ACTION = re.compile(r'(?:^|\n)[ \t]*Action[ \t]*:', re.I)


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
        while b > a and text[b-1].isspace():
            b -= 1
        if a < b:
            thought = (a, b)
    masks = {key: [] for key in ('Action', 'Full', 'Thought')}
    flags = dict(special=0, unstable=0, crossing=0, format=0)
    specials = set(tokenizer.all_special_ids) | set(eos)
    for index, (token, before, after) in enumerate(zip(raw, prefixes, prefixes[1:])):
        a, b = len(before), len(after)
        if token in specials:
            flags['special'] += 1
        elif not (text.startswith(before) and text.startswith(after) and b >= a):
            flags['unstable'] += 1
        elif b > a:
            fields = [('Action', action), ('Thought', thought)]
            for name, span in fields:
                if span and span[0] <= a < b <= span[1]:
                    masks[name].append(index)
                    masks['Full'].append(index)
                    break
            else:
                flags['crossing' if any(span and a < span[1] and span[0] < b for _, span in fields) else 'format'] += 1
        else:
            flags['format'] += 1
    strict = bool(marker and action and action_marker and not text[:marker.start()].strip())
    return text, masks, dict(flags, strict_format=strict, missing={key: not bool(value) for key, value in masks.items()})


def input_plan(prompt, previous=None, *, strict_previous=True):
    require(bool(prompt) and len(prompt) <= 7840, 'prompt length')
    seq = [prompt]
    rows = [(0, len(prompt)-1)]
    lag = []
    if previous and (previous['parsed'] or not strict_previous):
        prior, raw = previous['prompt_ids'], previous['raw_ids']
        history = prior + raw
        require(previous['positions'] == list(range(len(history))), 'historical positions')
        require(bool(prior) and len(history) <= 7936, 'historical sequence length')
        lag = sorted(set(previous['masks']['Full']))
        if lag:
            seq.append(history)
            rows.extend((1, len(prior)+i-1) for i in lag)
    return seq, rows, lag


def norm(value):
    return ' '.join(value.casefold().split())


def flags_for(pre, action, post, valid, parsed, observations, triples):
    pre, post = norm(pre), norm(post)
    triple = (pre, norm(action), post)
    no_effect = post.startswith('nothing happens')
    flags = dict(parse_failures=int(not parsed), invalid_or_no_effect=int(not valid or no_effect),
                 obs_repeats=int(post in observations), action_obs_cycles=int(triple in triples),
                 progress=bool(valid and pre != post and not no_effect), valid=bool(valid), no_effect=no_effect)
    observations.add(post)
    triples.add(triple)
    return flags


def z_features(t, flags):
    require(len(flags) == t, 'causal transition count')
    return dict(d=t, remaining=50-t, is_root=int(t == 0), **{key: sum(f[key] for f in flags)
                for key in ('parse_failures', 'invalid_or_no_effect', 'obs_repeats', 'action_obs_cycles')})

