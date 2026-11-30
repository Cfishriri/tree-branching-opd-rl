"""Contract B: bounded whitelist grammar; no eval, sympify or string CAS parser."""
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time

from .answers import Verification, final_region, literal_fraction

VERSION = 'controlled_real_v1'


class Parser:
    def __init__(self, text):
        if len(text) > 512:
            raise ValueError('answer_length_limit')
        self.tokens = []
        pattern = re.compile(r'\s*(\\(?:dfrac|tfrac|frac|sqrt|pi|cdot|times)|pi|sqrt|[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|\.[0-9]+|[+*/^(){}\[\]-])')
        position = 0
        while position < len(text):
            if not text[position:].strip():
                break
            match = pattern.match(text, position)
            if not match:
                raise ValueError('nonwhitelisted_token')
            token = match.group(1)
            if token[0].isdigit() or token.startswith('.'):
                if sum(c.isdigit() for c in token) > 64:
                    raise ValueError('digit_limit')
                literal_fraction(token)
            self.tokens.append(token)
            position = match.end()
        self.index, self.count = 0, 0

    def peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self, expected=None):
        token = self.peek()
        if token is None or (expected is not None and token != expected):
            raise ValueError('unexpected_token')
        self.index += 1
        return token

    def node(self, kind, *children):
        self.count += 1
        if self.count > 128:
            raise ValueError('ast_node_limit')
        return (kind, *children)

    def expression(self, depth=0):
        if depth > 16:
            raise ValueError('nesting_limit')
        result = self.term(depth)
        while self.peek() in ('+', '-'):
            operator = self.take()
            result = self.node(operator, result, self.term(depth))
        return result

    def term(self, depth):
        result = self.unary(depth)
        while True:
            token = self.peek()
            if token in ('*', '/', r'\cdot', r'\times'):
                operator = self.take()
                result = self.node('/' if operator == '/' else '*', result, self.unary(depth))
            elif token is not None and (token in ('(', '{', 'pi', r'\pi', 'sqrt', r'\sqrt', r'\frac', r'\dfrac', r'\tfrac')
                                        or token[0].isdigit() or token.startswith('.')):
                # LaTeX juxtaposition (2\sqrt{2}, 3\pi), not arbitrary identifiers.
                if token[0].isdigit() or token.startswith('.'):
                    raise ValueError('adjacent_numbers')
                result = self.node('*', result, self.unary(depth))
            else:
                return result

    def unary(self, depth):
        if depth > 16:
            raise ValueError('nesting_limit')
        if self.peek() in ('+', '-'):
            sign = self.take()
            return self.node('neg', self.unary(depth + 1)) if sign == '-' else self.unary(depth + 1)
        result = self.atom(depth)
        if self.peek() == '^':
            self.take()
            wrapped = self.peek() == '{'
            if wrapped:
                self.take()
            sign = -1 if self.peek() == '-' else 1
            if self.peek() in ('-', '+'):
                self.take()
            power = self.take()
            if not re.fullmatch(r'[0-9]+', power) or len(power) > 2 or abs(sign * int(power)) > 16:
                raise ValueError('integer_power_limit')
            if wrapped:
                self.take('}')
            result = self.node('pow', result, sign * int(power))
        return result

    def atom(self, depth):
        if depth > 16:
            raise ValueError('nesting_limit')
        token = self.take()
        if token in ('(', '{'):
            result = self.expression(depth + 1)
            self.take(')' if token == '(' else '}')
            return result
        if token in ('pi', r'\pi'):
            return self.node('pi')
        if token in (r'\frac', r'\dfrac', r'\tfrac'):
            self.take('{')
            numerator = self.expression(depth + 1)
            self.take('}')
            self.take('{')
            denominator = self.expression(depth + 1)
            self.take('}')
            return self.node('/', numerator, denominator)
        if token in ('sqrt', r'\sqrt'):
            degree = 2
            if self.peek() == '[':
                self.take()
                degree_text = self.take()
                if not re.fullmatch('[0-9]{1,2}', degree_text) or not 2 <= int(degree_text) <= 16:
                    raise ValueError('root_degree_limit')
                degree = int(degree_text)
                self.take(']')
            opening = self.take()
            if opening not in ('{', '('):
                raise ValueError('root_requires_group')
            value = self.expression(depth + 1)
            self.take('}' if opening == '{' else ')')
            return self.node('root', value, degree)
        if token[0].isdigit() or token.startswith('.'):
            value = literal_fraction(token)
            return self.node('rational', value.numerator, value.denominator)
        raise ValueError('expected_real_constant')

    def parse(self):
        result = self.expression()
        if self.peek() is not None:
            raise ValueError('trailing_token')
        check_ast(result)
        return result


def check_ast(tree, depth=1):
    if depth > 16:
        raise ValueError('ast_depth_limit')
    return 1 + sum(check_ast(child, depth + 1) for child in tree[1:] if isinstance(child, tuple))


def construct(tree, sp):
    kind, args = tree[0], tree[1:]
    if kind == 'rational':
        result = sp.Rational(*args)
    elif kind == 'pi':
        result = sp.pi
    else:
        left = construct(args[0], sp)
        if kind == 'neg':
            result = -left
        elif kind == 'pow':
            if left.is_zero and args[1] <= 0:
                raise ValueError('zero_nonpositive_power')
            result = sp.Pow(left, args[1])
        elif kind == 'root':
            if left.is_real is not True or (args[1] % 2 == 0 and left.is_nonnegative is not True):
                raise ValueError('nonreal_or_undetermined_root')
            result = sp.real_root(left, args[1])
        else:
            right = construct(args[1], sp)
            if kind == '/' and right.is_zero is not False:
                raise ValueError('zero_or_undetermined_denominator')
            result = {'+': lambda: sp.Add(left, right), '-': lambda: sp.Add(left, -right),
                      '*': lambda: sp.Mul(left, right), '/': lambda: sp.Mul(left, sp.Pow(right, -1))}[kind]()
    validate_expression(result, sp)
    return result


def validate_expression(value, sp):
    pending = [(value, 1)]
    while pending:
        node, depth = pending.pop()
        if depth > 16:
            raise ValueError('normalized_depth_limit')
        pending.extend((child, depth + 1) for child in node.args)
    nodes = list(sp.preorder_traversal(value))
    if len(nodes) > 128 or value.is_real is not True or value.is_finite is not True or value.free_symbols:
        raise ValueError('nonfinite_nonreal_or_complexity')
    for node in nodes:
        if isinstance(node, sp.Rational) and max(len(str(abs(node.p))), len(str(node.q))) > 64:
            raise ValueError('normalized_digit_limit')
        if isinstance(node, sp.Pow):
            power = node.exp
            if not isinstance(power, sp.Rational) or abs(power.p) > 16 or power.q > 16:
                raise ValueError('normalized_power_limit')


def compare_trees(prediction, gold, sp):
    expected = construct(gold, sp)
    actual = construct(prediction, sp)
    if actual == expected:
        return 'correct', str(actual), str(expected)
    if actual.is_Rational and expected.is_Rational:
        return 'incorrect', str(actual), str(expected)
    delta = actual - expected
    try:
        validate_expression(delta, sp)
    except ValueError:
        return 'unknown', str(actual), str(expected)
    if delta.is_zero is True:
        return 'correct', str(actual), str(expected)
    if actual.is_algebraic is True and expected.is_algebraic is True:
        reduced = sp.simplify(delta)
    else:
        reduced = sp.cancel(delta)
    try:
        validate_expression(reduced, sp)
    except ValueError:
        return 'unknown', str(actual), str(expected)
    if reduced == 0 or reduced.is_zero is True:
        state = 'correct'
    elif reduced.is_zero is False:
        state = 'incorrect'
    else:
        state = 'unknown'
    return state, str(actual), str(expected)


class SymbolicVerifier:
    """One reusable, serial worker; each request has an independent 2-second deadline."""
    def __init__(self, *, seconds=2., memory_mib=512):
        if not 0 < seconds <= 2 or not 32 <= memory_mib <= 512:
            raise ValueError('Sandbox limits cannot exceed 2 seconds / 512 MiB')
        self.seconds, self.memory_mib = seconds, memory_mib
        self.process, self.output, self.capabilities = None, None, None

    def start(self):
        self.output = queue.Queue()
        worker = Path(__file__).with_name('sympy_worker.py')
        self.process = subprocess.Popen([sys.executable, '-I', '-u', str(worker), str(self.memory_mib)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, encoding='utf-8', env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        process, output = self.process, self.output
        def reader():
            for line in process.stdout:
                output.put(line)
            output.put(None)
        threading.Thread(target=reader, daemon=True).start()
        try:
            ready = json.loads(self.output.get(timeout=20))
        except Exception:
            self.close()
            raise RuntimeError('Symbolic worker initialization failed')
        if ready.get('ready') is not True:
            self.close()
            raise RuntimeError('Symbolic worker sandbox initialization failed: ' + str(ready))
        self.capabilities = ready['sandbox']

    def verify(self, prediction, gold):
        try:
            expected = Parser(final_region(gold)).parse()
        except ValueError as error:
            return Verification('verifier_error', 'invalid_gold:' + str(error))
        try:
            actual = Parser(final_region(prediction)).parse()
        except ValueError as error:
            return Verification('format_invalid', str(error))
        try:
            if self.process is None:
                self.start()
            started = time.perf_counter_ns()
            self.process.stdin.write(json.dumps(dict(prediction=actual, gold=expected)) + '\n')
            self.process.stdin.flush()
            line = self.output.get(timeout=self.seconds)
            if (time.perf_counter_ns() - started) / 1e9 > self.seconds:
                raise queue.Empty()
            if line is None:
                raise RuntimeError('Worker exited')
            result = json.loads(line)
            return Verification(**result)
        except queue.Empty:
            self.close()
            return Verification('timeout', 'symbolic_wall_clock_limit')
        except Exception as error:
            self.close()
            return Verification('verifier_error', str(error))

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.communicate(timeout=5)
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
