"""Parse public actions and identify the only rows used by OPD."""
import re

from colab.alfworld_disagreement_opd import OBSERVATION, action_span, actor_rows, response_masks


SEARCH = re.compile(r'<search>([^<>\r\n]+)</search>', re.I)
ANSWER = re.compile(r'<answer>([^<>\r\n]+)</answer>', re.I)
INFO = re.compile(r'<\s*/?\s*(?:information|think)\b', re.I)


def response(tokenizer, raw, eos, *, search):
    def span(text):
        before = INFO.search(text)
        public = text[:before.start()] if before else text
        if not search:
            bounds = action_span(public)
            return bounds if bounds and not re.search(r'[<>]', public[slice(*bounds)]) else None
        match = SEARCH.search(public)
        answer = ANSWER.search(public)
        return match.span(1) if match and all(
            marker is None or marker.start() > match.start()
            for marker in (OBSERVATION.search(public), answer)) else None

    decoded, masks, _ = response_masks(tokenizer, raw, eos, span)
    forbidden = INFO.search(decoded)
    actor = [i for i in actor_rows(tokenizer, raw, eos, decoded) if forbidden is None or len(
        tokenizer.decode(raw[:i + 1], skip_special_tokens=True)) <= forbidden.start()]
    if search:
        bounds = span(decoded)
        if bounds:
            start, end = bounds
            masks['Action'] = [row for row in masks['Action'] if start <= len(
                tokenizer.decode(raw[:row], skip_special_tokens=True)) < len(
                tokenizer.decode(raw[:row + 1], skip_special_tokens=True)) <= end]
        content = decoded[:forbidden.start()] if forbidden else decoded
        answer = ANSWER.search(content)
        command = ('search', decoded[slice(*bounds)].strip()) if bounds else (
            ('answer', answer.group(1).strip()) if answer else ('invalid', ''))
    else:
        bounds = span(decoded)
        command = ' '.join(decoded[slice(*bounds)].casefold().split()) if bounds else '__invalid_action__'
    assert set(masks['Action']).issubset(actor)
    assert set(masks['Action']).isdisjoint(masks['Thought'])
    return command, actor, masks['Action'], masks['Thought']
