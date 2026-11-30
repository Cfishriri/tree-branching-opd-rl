from fractions import Fraction
import pytest
from w2s.answers import final_region, literal_fraction, parse_answer, verify_rational


@pytest.mark.parametrize('text,value', [
    (r'old \boxed{1}; final \boxed{\frac{1}{2}}', Fraction(1, 2)),
    (r'\fbox{-\dfrac{1}{-2}}', Fraction(1, 2)),
    (r'\boxed{\tfrac{-2}{4}}', Fraction(-1, 2)),
    ('#### 1,234,567.25', Fraction(4938269, 4)),
    ('#### .5', Fraction(1, 2)), ('#### 42.', Fraction(42)),
    ('#### $1,250', Fraction(1250)), ('#### 2/-4', Fraction(-1, 2)),
])
def test_valid_answers(text, value):
    assert parse_answer(text) == value


@pytest.mark.parametrize('answer', [
    r'\boxed{1} then \boxed{', r'\boxed{1} then \fbox{}',
    r'\boxed{1} then \boxed 2', r'\boxed{1} then ####',
    '#### 1,2', '#### 12,34', '#### 1,2345', '#### 1,000,00',
    '#### 1 2', '#### 1/0', '#### 1.2/3', '#### 2 or 3',
    r'\boxed{\sqrt{4}}', r'\boxed{1,2}', r'\boxed{1\text{ cm}}',
    '#### 1%', '#### 1e2', '#### 1..', '#### ' + '9' * 65,
    r'\boxed{' + '{' * 17 + '1' + '}' * 18,
])
def test_invalid_answers_never_fall_back(answer):
    with pytest.raises(ValueError):
        parse_answer(answer)


def test_structured_states_and_nonapproximate_equality():
    assert verify_rational('#### .5', r'\boxed{\frac{1}{2}}').status == 'correct'
    assert verify_rational('#### 1.000001', '#### 1').status == 'incorrect'
    assert verify_rational('missing', '#### 1').status == 'format_invalid'
    result = verify_rational('#### 1', 'missing')
    assert result.status == 'verifier_error'
    with pytest.raises(RuntimeError):
        _ = result.reward


def test_brace_escape_and_final_marker_precedence():
    assert final_region(r'\boxed{\{1\}}') == r'\{1\}'
    assert parse_answer(r'#### 1' + '\n' + r'\boxed{2}') == 2
    with pytest.raises(ValueError):
        literal_fraction('1' * 64 + ',' + '1' * 3)
    grouped = '1,' + ','.join(['111'] * 22)
    with pytest.raises(ValueError, match='complexity_limit'):
        literal_fraction(grouped + '/' + grouped)
