"""Strict final-answer extraction and exact scalar-rational contract A."""
from dataclasses import dataclass
from fractions import Fraction
import re

VERSION = 'scalar_rational_v2'
MAX_ANSWER = 512
MAX_DIGITS = 64


@dataclass(frozen=True)
class Verification:
    status: str
    reason: str = ''
    prediction: str | None = None
    gold: str | None = None

    @property
    def reward(self):
        if self.status in ('verifier_error', 'timeout', 'unknown'):
            raise RuntimeError('Unresolved verifier result: ' + self.status)
        return float(self.status == 'correct')


def final_region(text):
    """Malformed final markers never fall back to earlier answers."""
    markers = list(re.finditer(r'####|\\(?:boxed|fbox)\b', text))
    if not markers:
        raise ValueError('missing_final_marker')
    marker = markers[-1]
    tail = text[marker.end():].lstrip()
    if marker.group() == '####':
        raw = tail.splitlines()[0].strip() if tail else ''
    else:
        if not tail.startswith('{'):
            raise ValueError('malformed_final_box')
        depth, end = 0, None
        for i, char in enumerate(tail):
            before = i - 1
            while before >= 0 and tail[before] == '\\':
                before -= 1
            escaped = (i - 1 - before) % 2
            if not escaped and char in '{}':
                depth += 1 if char == '{' else -1
                if depth > 16:
                    raise ValueError('nesting_limit')
                if depth == 0:
                    end = i
                    break
        if end is None:
            raise ValueError('malformed_final_box')
        raw = tail[1:end].strip()
    if not raw:
        raise ValueError('empty_final_answer')
    if len(raw) > MAX_ANSWER:
        raise ValueError('answer_length_limit')
    return raw


def literal_fraction(raw, *, legacy_hash=False):
    value = raw.strip().replace('−', '-')
    if legacy_hash:
        if value.startswith('$') and value.endswith('$'):
            value = value[1:-1].strip()
        elif value.startswith('$'):
            value = value[1:].strip()
        if value.endswith('.') and not value.endswith('..'):
            value = value[:-1]
    if len(value) > MAX_ANSWER or any(sum(c.isdigit() for c in x) > MAX_DIGITS
                                    for x in re.findall(r'[0-9][0-9,.]*', value)):
        raise ValueError('complexity_limit')
    integer = r'[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)'
    latex = re.fullmatch(r'([+-]?)\\(?:dfrac|tfrac|frac)\s*\{\s*(' + integer + r')\s*\}\s*\{\s*(' + integer + r')\s*\}', value)
    slash = re.fullmatch(r'(' + integer + r')\s*/\s*(' + integer + r')', value)
    if latex:
        sign, numerator, denominator = latex.groups()
        n, d = int(numerator.replace(',', '')), int(denominator.replace(',', ''))
        if not d:
            raise ValueError('zero_denominator')
        result = (-1 if sign == '-' else 1) * Fraction(n, d)
    elif slash:
        n, d = (int(x.replace(',', '')) for x in slash.groups())
        if not d:
            raise ValueError('zero_denominator')
        result = Fraction(n, d)
    elif re.fullmatch(r'[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+)', value):
        result = Fraction(value.replace(',', ''))
    else:
        raise ValueError('outside_scalar_rational_grammar')
    if any(len(str(abs(x))) > MAX_DIGITS for x in (result.numerator, result.denominator)):
        raise ValueError('normalized_digit_limit')
    return result


def parse_answer(text):
    raw = final_region(text)
    markers = list(re.finditer(r'####|\\(?:boxed|fbox)\b', text))
    return literal_fraction(raw, legacy_hash=markers[-1].group() == '####')


def verify_rational(prediction, gold):
    try:
        expected = parse_answer(gold)
    except ValueError as error:
        return Verification('verifier_error', 'invalid_gold:' + str(error))
    try:
        actual = parse_answer(prediction)
    except ValueError as error:
        return Verification('format_invalid', str(error), gold=str(expected))
    except Exception as error:
        return Verification('verifier_error', type(error).__name__)
    return Verification('correct' if actual == expected else 'incorrect',
                        prediction=str(actual), gold=str(expected))
