import pytest
import json
from pathlib import Path
import subprocess
import sys
from w2s.sympy_verifier import Parser, SymbolicVerifier


@pytest.mark.parametrize('text', [
    '__import__("os")', 'x', 'x=1', '{1,2}', '[1,2]', r'\begin{matrix}1\end{matrix}',
    '1 or 2', r'1\text{cm}', 'i', 'sin(0)', '2^17', '2^-17', '2^{2^3}',
    '1' * 65, '1+2 ' * 100, '(' * 17 + '1' + ')' * 17, '1,2',
])
def test_whitelist_rejects_adversarial_inputs(text):
    with pytest.raises(ValueError):
        Parser(text).parse()


@pytest.fixture(scope='module')
def verifier():
    with SymbolicVerifier() as engine:
        yield engine


@pytest.mark.parametrize('prediction,gold,state', [
    (r'\sqrt{8}', r'2\sqrt{2}', 'correct'),
    (r'\frac{1}{2}', '.5', 'correct'),
    (r'\sqrt[3]{-8}', '-2', 'correct'),
    (r'\pi+1', r'1+\pi', 'correct'),
    (r'\sqrt{2}', r'\sqrt{3}', 'incorrect'),
    ('1.00000000000001', '1', 'incorrect'),
    (r'\sqrt{-1}', '1', 'format_invalid'),
    ('1/0', '1', 'format_invalid'),
    ('0^0', '1', 'format_invalid'),
    ('9' * 64 + '^16', '1', 'format_invalid'),
    ('9' * 64, '-' + '9' * 64, 'incorrect'),
])
def test_exact_symbolic_results(verifier, prediction, gold, state):
    result = verifier.verify(r'\boxed{' + prediction + '}', r'\boxed{' + gold + '}')
    assert result.status == state, result


def test_bad_gold_is_not_silently_scored_wrong(verifier):
    assert verifier.verify(r'\boxed{1}', r'\boxed{x}').status == 'verifier_error'
    assert verifier.verify(r'\boxed{1}', r'\boxed{1/0}').status == 'verifier_error'


def test_postconstruction_depth_limit():
    import sympy as sp
    from w2s.sympy_verifier import validate_expression
    value = sp.Integer(1)
    for _ in range(17):
        value = sp.Pow(value, 1, evaluate=False)
    with pytest.raises(ValueError, match='depth_limit'):
        validate_expression(value, sp)


def test_hard_timeout_kills_real_worker():
    with SymbolicVerifier(seconds=1e-9) as engine:
        engine.start()
        process = engine.process
        result = engine.verify(r'\boxed{\sqrt{2}}', r'\boxed{\sqrt{2}}')
        assert result.status == 'timeout'
        assert process.poll() is not None


def test_worker_reports_real_isolation_capabilities(verifier):
    verifier.verify(r'\boxed{1}', r'\boxed{1}')
    assert verifier.capabilities['memory_limit_mib'] == 512
    assert verifier.capabilities['network_files'] in ('python_audit_policy', 'linux_seccomp_default_deny')


def test_real_worker_denies_python_file_network_and_kernel_memory():
    worker = Path(__file__).resolve().parents[1] / 'w2s/sympy_worker.py'
    result = subprocess.run([sys.executable, '-I', '-u', str(worker), '512', '--self-test'],
                            capture_output=True, text=True, timeout=20, check=True)
    ready, checks = [json.loads(line) for line in result.stdout.splitlines()]
    assert ready['ready'] is True
    expected = dict(file_read='denied', file_write='denied', network='denied', memory='denied')
    if sys.platform == 'linux':
        expected.update(os_file_read='denied', os_network='denied')
        assert ready['sandbox']['os_io_isolation'] is True
    assert checks == expected
