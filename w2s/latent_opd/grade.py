"""Strict final-answer format and exact, process-isolated scalar grading.

No answer search using the target, string-equality fallback or executable math input.
A long-lived SymbolicJudge can serve one CPU scoring worker serially.
"""
from dataclasses import dataclass
import multiprocessing as mp
import re
from time import monotonic

from w2s.sympy_verifier import Parser
from .assets import PANEL_SIZES
from .spec import MODELS, Protocol


@dataclass(frozen=True)
class Grade:
    strict_score: bool
    format_error: bool = False
    parse_error: bool = False
    truncated: bool = False
    reason: str = ''
    answers: tuple[str, ...] = ()


_LABEL = re.compile(r'(?i)\b(?:final\s+)?answer\s*(?:\*\*)?\s*[:：]\s*(?:\*\*)?')
_OTHER_FINAL = re.compile(r'(?i)\b(?:final\s+)?answer\s*(?:is\b|=)\s*')
_BOX = re.compile(r'\\boxed\b\s*')
_DELIMS = ((r'\[', r'\]'), (r'\(', r'\)'), ('$$', '$$'), ('$', '$'))


def _unframe(s):
    s = s.strip().removesuffix('.').strip()
    if s.startswith('**') and s.endswith('**'):
        s = s[2:-2].strip()
    for opening, closing in _DELIMS:
        if s.startswith(opening) and s.endswith(closing):
            s = s[len(opening):-len(closing)].strip()
            break
    return s


def _box(s):
    if not s.startswith('{'):
        raise ValueError('missing_box_brace')
    depth = 0
    for i, char in enumerate(s[:2049]):
        depth += (char == '{') - (char == '}')
        if not depth:
            return s[1:i], s[i+1:]
    raise ValueError('unterminated_box')


def _answer_line(s):
    """Read one balanced display or one line, never a stray later integer."""
    s = s.strip()
    for left, right in _DELIMS:
        if s.startswith(left):
            end = s.find(right, len(left))
            if end < 0:
                raise ValueError('incomplete_display')
            pos = end+len(right)
            return s[:pos], s[pos:]
    lines = s.splitlines(keepends=True)
    value = ''
    for line in lines:
        value += line
        if value.count('{') == value.count('}') and not value.rstrip().endswith(('+', '-', '/', '*', r'\frac')):
            break
    return value, s[len(value):]


def extract(text, *, protocol, model):
    """Return all explicit candidates without seeing gold; require the chosen format."""
    if text.count('</think>') > 1 or text.count('<think>') > 1:
        raise ValueError('malformed_thinking')
    if '</think>' in text:
        text = text.split('</think>', 1)[1]
    elif protocol.requires_close(model):
        raise ValueError('unclosed_thinking')
    if '<think>' in text:
        raise ValueError('unclosed_thinking')
    labels, boxes = list(_LABEL.finditer(text)), list(_BOX.finditer(text))
    if not (labels if protocol.answer == 'dapo_answer' else boxes):
        raise ValueError('missing_required_format')
    if protocol.answer == 'boxed':
        # In boxed mode, prose phrases like "the final answer is:\n$$\n\boxed{721}\n$$"
        # introduce the boxed container and must not be parsed as separate answers.
        answers = []
        cursor = 0
        for mark in boxes:
            if mark.start() < cursor:
                continue  # already consumed inside an outer \boxed{...}
            raw_part = text[mark.end():]
            lead = len(raw_part) - len(raw_part.lstrip())
            value, tail = _box(raw_part[lead:])
            cursor = mark.end() + lead + len(value) + 2
            # Unwrap nested \boxed{... = \boxed{ans}} to the innermost boxed value.
            while '\\boxed' in value:
                inner = list(_BOX.finditer(value))
                if not inner:
                    break
                value, _ = _box(value[inner[-1].end():].strip())
            value = _unframe(value)
            if not value or len(value) > 2048:
                raise ValueError('empty_or_oversized_final')
            # Strip closing math delimiters, Markdown rules, and trailing \text{unit} wrappers.
            tail = re.sub(r'^(?:\s|[.$*]|\\[\])]|(?<=\n)[ \t]*(?:-{3,}|_{3,})[ \t]*(?=\n|$))+', '', tail)
            unit_tex = re.match(r'^\\(?:text|mathrm)\s*\{\s*([a-zA-Z ]+)\s*\}', tail)
            if unit_tex and _UNIT.fullmatch(unit_tex.group(1).strip()):
                value += ' ' + unit_tex.group(1).strip()
                tail = re.sub(r'^(?:\s|[.$*]|\\[\])]|(?<=\n)[ \t]*(?:-{3,}|_{3,})[ \t]*(?=\n|$))+', '', tail[unit_tex.end():])
            trailing = tail.splitlines()[0].strip().rstrip('.') if tail else ''
            if trailing and _UNIT.fullmatch(trailing):
                value += ' ' + trailing
            elif re.match(r'(?i)(?:or|and)\b', tail):
                raise ValueError('ambiguous_final')
            if re.search(r'(?i)\b(?:or|and)\b|;', value):
                raise ValueError('ambiguous_final')
            answers.append((value, tail))
        # Enforce strict trailing-token rejection on the final \boxed{...} only
        # (intermediate boxes may be followed by continuation prose or a restated final box).
        final_value, final_tail = answers[-1]
        if re.match(r'(?i)(?:or\b|and\b|[,;/=+\-{}^]|[0-9]|\\|\$)', final_tail):
            raise ValueError('ambiguous_final')
        return (final_value,)
    # Alternate markers cannot satisfy the format requirement, but may contradict it.
    marks = sorted(labels+boxes+list(_OTHER_FINAL.finditer(text)), key=lambda m: m.start())
    if len(marks) > 8:
        raise ValueError('too_many_final_markers')
    answers = []
    for i, mark in enumerate(marks):
        nxt = marks[i+1] if i+1 < len(marks) else None
        part = text[mark.end():nxt.start() if nxt else None].strip()
        if mark.re is _BOX:
            value, tail = _box(part)
        elif nxt and nxt.re is _BOX and part in ('', '$', '$$', r'\[', r'\('):
            continue  # Answer: \[ \boxed{...} \] marks one answer, not two
        else:
            value, tail = _answer_line(part)
        value = _unframe(value)
        if not value or len(value) > 2048:
            raise ValueError('empty_or_oversized_final')
        # A delimiter-only line (including standalone Markdown rules like ---) or prose is not another answer.
        tail = re.sub(r'^(?:\s|[.$*]|\\[\])]|(?<=\n)[ \t]*(?:-{3,}|_{3,})[ \t]*(?=\n|$))+', '', tail)
        trailing = tail.splitlines()[0].strip().rstrip('.') if tail else ''
        if trailing and _UNIT.fullmatch(trailing):
            value += ' '+trailing
        elif re.match(r'(?i)(?:or\b|and\b|[,;/=+\-{}^]|[0-9]|\\|\$)', tail):
            raise ValueError('ambiguous_final')
        if re.search(r'(?i)\b(?:or|and)\b|;', value):
            raise ValueError('ambiguous_final')
        answers.append(value)
    return tuple(answers)


# Extend the repository's bounded arithmetic grammar only for HMMT real powers.
class _RealParser(Parser):
    def unary(self, depth):
        if depth > 16:
            raise ValueError('nesting_limit')
        if self.peek() in ('+', '-'):
            sign = self.take()
            arg = self.unary(depth+1)
            return self.node('neg', arg) if sign == '-' else arg
        value = self.atom(depth)
        if self.peek() != '^':
            return value
        self.take('^')
        group = self.take() if self.peek() in ('{', '(') else None
        sign = self.take() if self.peek() in ('+', '-') else '+'
        p, q = self.take(), '1'
        if group and self.peek() == '/':
            self.take('/')
            q = self.take()
        if group:
            self.take('}' if group == '{' else ')')
        if not p.isdigit() or not q.isdigit() or not 1 <= int(q) <= 16 or int(p) > 4096:
            raise ValueError('power_limit')
        if int(p) > 16 and (value[0] != 'rational' or max(value[1:]) > 100 or q != '1'):
            raise ValueError('large_power_requires_small_literal')
        return self.node('power', value, int(sign+p), int(q))


_UNIT = re.compile(r'(?i)(?:\^?\{?\\circ\}?|°|degrees?|(?:square\s+|cubic\s+)?'
                   r'(?:mm|cm|km|m|units?|meters?|metres?|dollars?|seconds?|minutes?|hours?|days?|kg|inches|feet)(?:\^?\{?[23]\}?)?)$')


def _normalize(value):
    s = _unframe(value).replace('−', '-').replace('π', 'pi').replace('×', '*')
    s = re.sub(r'\\(?:left|right|displaystyle)\b|\\[,;! ]', ' ', s)
    s = re.sub(r'\\(?:text|mathrm)\s*\{\s*([a-zA-Z ]+)\s*\}', r' \1', s).strip()
    unit = _UNIT.search(s)
    suffix = ''
    if unit:
        suffix = unit.group().lower()
        suffix = 'degree' if re.search(r'circ|degree|°', suffix) else re.sub(r'[\s^{}]', '', suffix)
        s = _unframe(s[:unit.start()])
    s = re.sub(r'(?<![\w.])((?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))[eE]([+-]?[0-9]+)\b',
               r'(\1*10^{\2})', s)
    s = re.sub(r'\\sqrt\s*([0-9])(?![0-9])', r'\\sqrt{\1}', s)
    s = re.sub(r'\\(?:d|t)?frac\s*([0-9])\s*([0-9])(?![0-9])', r'\\frac{\1}{\2}', s)
    s = re.sub(r'\^\{(-?)\\frac\{([0-9]+)\}\{([0-9]+)\}\}', r'^{\1\2/\3}', s)
    return s.strip(), suffix


def _construct(node, sp, growth=1):
    op, *args = node
    if op == 'rational':
        return sp.Rational(*args)
    if op == 'pi':
        return sp.pi
    if op in ('power', 'root'):
        growth *= max(1, *map(abs, args[1:]))
        if growth > 4096:
            raise ValueError('nested_power_limit')
    a = _construct(args[0], sp, growth)
    if op == 'neg':
        return -a
    if op in ('power', 'root'):
        p, q = (1, args[1]) if op == 'root' else args[1:]
        if (q % 2 == 0 and a.is_nonnegative is not True) or (p <= 0 and a.is_zero is not False):
            raise ValueError('invalid_real_power')
        return (a if q == 1 else sp.real_root(a, q)) ** p
    b = _construct(args[1], sp, growth)
    if op == '/' and b.is_zero is not False:
        raise ValueError('invalid_denominator')
    return {'+': lambda: a+b, '-': lambda: a-b, '*': lambda: a*b, '/': lambda: a/b}[op]()


def _parse(s, sp):
    s, unit = _normalize(s)
    if re.fullmatch(r'[+-]?[0-9]{1,2048}', s):
        return sp.Integer(int(s)), unit
    value = _construct(_RealParser(s).parse(), sp)
    if value.is_real is not True or value.is_finite is not True:
        raise ValueError('invalid_real')
    return value, unit


def _same(a, b, sp):
    if a[1] and b[1] and a[1] != b[1]:
        return False
    diff = sp.simplify(a[0]-b[0])
    if diff.is_zero is None:
        raise ValueError('unresolved_equivalence')
    return bool(diff.is_zero)


def _worker(pipe):
    import sympy as sp
    pipe.send('ready')
    while True:
        item = pipe.recv()
        if item is None:
            return
        answers, gold = item
        try:
            expected = _parse(gold, sp)
        except (ValueError, ArithmeticError, RecursionError):
            pipe.send('invalid_gold')
            continue
        try:
            values = [_parse(s, sp) for s in answers]
            if len({u for _, u in values if u}) > 1 or any(not _same(values[0], v, sp) for v in values[1:]):
                result = 'conflict'
            else:
                result = 'correct' if all(_same(v, expected, sp) for v in values) else 'wrong'
        except (ValueError, ArithmeticError, RecursionError):
            result = 'unparsed'
        pipe.send(result)


class SymbolicJudge:
    """One isolated CPU process. A timeout invalidates only that request and worker."""
    def __init__(self, timeout=4.0):
        if not 0 < timeout <= 10:
            raise ValueError('invalid timeout')
        self.timeout = timeout
        self.proc = None

    def compare(self, answers, gold):
        if self.proc is None:
            ctx = mp.get_context('spawn')
            self.pipe, child = ctx.Pipe()
            self.proc = ctx.Process(target=_worker, args=(child,), daemon=True)
            self.proc.start()
            child.close()
            if not self.pipe.poll(20) or self.pipe.recv() != 'ready':
                self.close()
                raise RuntimeError('symbolic scorer failed to initialize')
        end = monotonic()+self.timeout
        self.pipe.send((answers, gold))
        if not self.pipe.poll(max(0, end-monotonic())) or monotonic() > end:
            self.close(kill=True)
            return 'timeout'
        return self.pipe.recv()

    def close(self, kill=False):
        if self.proc is not None:
            if self.proc.is_alive() and not kill:
                self.pipe.send(None)
                self.proc.join(1)
            if self.proc.is_alive():
                self.proc.kill()
            self.proc.join()
            self.pipe.close()
            self.proc.close()
            self.proc = None

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()


def grade(text, gold, *, contest, protocol=Protocol(), model=None, student_key='qwen4', truncated=False, judge=None):
    if model is None:
        model = MODELS[student_key]
    if contest not in ('aime', 'hmmt'):
        raise ValueError('unsupported contest')
    if truncated:
        return Grade(False, truncated=True, reason='truncated')
    try:
        answers = extract(text, protocol=protocol, model=model)
    except ValueError as exc:
        return Grade(False, format_error=True, reason=str(exc))
    target = str(gold).strip()
    if contest == 'aime':
        if not re.fullmatch(r'0*[0-9]{1,3}', target):
            raise ValueError('invalid AIME gold')
        if not all(re.fullmatch(r'0*[0-9]{1,3}', v) for v in answers):
            return Grade(False, format_error=True, reason='not_aime_integer', answers=answers)
        values = {int(v) for v in answers}
        status = 'conflict' if len(values) != 1 else ('correct' if int(target) in values else 'wrong')
    elif judge is None:
        with SymbolicJudge() as once:
            status = once.compare(answers, target)
    else:
        status = judge.compare(answers, target)
    if status == 'invalid_gold':
        raise ValueError('invalid HMMT gold')
    return Grade(status == 'correct', format_error=status == 'conflict',
                 parse_error=status in ('unparsed', 'timeout'), reason=status, answers=answers)


def audit_gold_panels(golds):
    """Evaluation-only. Self-grade both formats for every gold; return counts, not labels."""
    if golds.keys() != PANEL_SIZES.keys():
        raise ValueError('expected all five gold panels')
    counts = {}
    with SymbolicJudge() as judge:
        for name, n in PANEL_SIZES.items():
            if len(golds[name]) != n:
                raise ValueError('wrong gold count: '+name)
            contest = 'aime' if name.startswith('aime') else 'hmmt'
            for index, gold in enumerate(golds[name]):
                for fmt, text in (('dapo_answer', f'Answer: {gold}'), ('boxed', r'\boxed{'+str(gold)+'}')):
                    result = grade('</think>\n'+text, gold, contest=contest, protocol=Protocol(answer=fmt), judge=judge)
                    if not result.strict_score:
                        raise ValueError(f'gold check failed: {name}/{index}/{fmt}: {result.reason}')
            counts[name] = n
    return counts
