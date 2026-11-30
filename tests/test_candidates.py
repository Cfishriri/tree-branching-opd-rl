from w2s.candidates import step_candidates


class Tokenizer:
    def __init__(self, boundaries=()):
        self.boundaries = boundaries

    def decode(self, tokens, **kwargs):
        return 'step\n' if len(tokens) in self.boundaries else 'step'


def test_boundaries_precede_grid_and_never_reencode():
    result = step_candidates(list(range(300)), Tokenizer([65, 66, 100, 132, 180]))
    assert [r['node'] for r in result] == [65, 100, 132, 180, 224]
    assert [r['kind'] for r in result] == ['boundary'] * 4 + ['grid']


def test_limits_eos_and_determinism():
    assert step_candidates(list(range(128)), Tokenizer()) == [dict(node=64, kind='grid')]
    assert step_candidates(list(range(128)), Tokenizer(), ended=True) == []
    rows = step_candidates(list(range(2048)), Tokenizer())
    assert len(rows) == 16 and rows[0]['node'] == 64 and rows[-1]['node'] == 1984
    assert min(b['node'] - a['node'] for a, b in zip(rows, rows[1:])) >= 32


def test_candidates_never_include_final_answer_region():
    class Characters:
        def decode(self, tokens, **kwargs):
            return ''.join(tokens)
    text = 'x' * 90 + r'\boxed{1}' + '\n' + 'z' * 240
    assert [r['node'] for r in step_candidates(list(text), Characters())] == [64]
