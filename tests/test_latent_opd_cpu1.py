"""Minimal CPU-1 acceptance. No network, model weights, training or CUDA imports."""
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from w2s.latent_opd import assets, spec, tokens
from w2s.latent_opd.grade import SymbolicJudge, audit_gold_panels, grade


P = spec.Protocol(answer='dapo_answer')  # Keep the original Answer: grading fixtures explicit.
NT = replace(P, thinking='nonthinking')


def test_freeze_and_fingerprint_domains():
    pin = dict(split_id='split-1', implementation='commit-a', revisions={'qwen4': 'a', 'justrl': 'b'})
    with pytest.raises(FrozenInstanceError):
        P.answer = 'boxed'
    with pytest.raises(ValueError):
        replace(P, thinking='automatic')
    with pytest.raises(ValueError):
        replace(P, answer='last_number')
    a = P.science_id(**pin)
    assert a == P.science_id(**{**pin, 'revisions': {'justrl': 'b', 'qwen4': 'a'}})
    assert len({a, NT.science_id(**pin), replace(P, answer='boxed').science_id(**pin),
                P.science_id(**{**pin, 'split_id': 'split-2'})}) == 4
    opts = dict(student='qwen4', teacher='justrl', method='D', seed=7, steps=300, order_id='idx')
    d = spec.arm_id(a, **opts)
    assert d != spec.arm_id(a, **{**opts, 'seed': 8})
    with pytest.raises(ValueError, match='frozen plan'):
        spec.arm_id(a, **{**opts, 'method': 'L'})
    l = spec.arm_id(a, **{**opts, 'method': 'L'}, plan_id='plan', scale_id='scale')
    envs = [spec.environment_id(release='r1', runtime={'python': '3.11'}, topology=g) for g in ('0,1', '2,3')]
    assert len({a, d, l, *envs}) == 5
    assert d == spec.arm_id(a, **opts)


def test_stage_barriers_priorities_and_costs():
    tasks = {t.key: t for t in spec.TASKS}
    assert len(tasks) == len(spec.TASKS) and not any('lora' in k.lower() for k in tasks)
    assert list(dict.fromkeys(t.stage for t in spec.TASKS)) == ['1a', '1b', '2', '3']
    receipts = {r for t in spec.TASKS for r in t.requires if r not in tasks}
    assert [t.key for t in spec.ready_tasks(1, receipts)][:2] == ['cal4', 'D0.early']
    cold = {'base4', 'cal_questions', 'panels', 'pair4', 'w0', 'bases4', 'order0'}
    assert [t.key for t in spec.ready_tasks(1, cold)] == ['cal4', 'S0.4.eval']
    assert [t.key for t in spec.ready_tasks(1, cold | {'cal4'})] == ['plan4', 'S0.4.eval']
    assert [t.key for t in spec.ready_tasks(1, cold | {'cal4', 'plan4'})] == ['S0.4.eval']
    assert not spec.ready_tasks(1, cold | {'cal4', 'plan4', 'S0.4.eval'})
    assert 'D0' in {t.key for t in spec.ready_tasks(2, cold)}
    assert [t.key for t in spec.ready_tasks(4, cold | {'plan4', 'cal4', 'scale4'})][:2] == ['D0', 'L0']
    assert spec.ready_tasks(1, cold | {'cal4', 'plan4', 'D0@100', 'aime'})[0].key == 'D0.early'
    assert not spec.ready_tasks(4, receipts, stage='1b')
    assert not spec.ready_tasks(4, receipts | {'approved:2'}, stage='2')
    assert not spec.ready_tasks(4, receipts | {'approved:1b', 'approved:2'}, stage='3')
    for stage in ('1a', '1b'):
        assert all(t.key not in ('justrl.eval', 'r1_15.eval') and not t.key.startswith(('J17', 'J7', 'Q', 'questa'))
                   for t in spec.TASKS if t.stage == stage)
    gates = {'approved:1b', 'approved:2'}
    assert {t.key for t in spec.ready_tasks(4, {'justrl', 'r1_15', 'panels'} | gates, stage='2')} == {
        'justrl.eval', 'r1_15.eval'}
    assert tasks['J7.L'].min_gpus == 4 and tasks['J17.D'].min_gpus == 1
    assert tasks['D1'].stage == tasks['L2'].stage == '1b'
    assert sum(t.steps4 == 100 for t in tasks.values()) == 8
    assert sum(t.key.endswith('.early') for t in tasks.values()) == 11
    assert all(tasks[k].stage == '3' for k in ('questa_contract', 'Q17.D', 'Q7.L', 'sequential.JQ'))
    assert spec.stage_hours() == pytest.approx({'1a': 260.8, '1b': 691+11/15, '2': 478.7, '3': 541.8})
    assert sum(spec.stage_hours(60).values()) == pytest.approx(1799.7)
    assert sum(spec.stage_hours(100).values()) == pytest.approx(2146+11/30)


class TinyTokenizer:
    """Byte-split Unicode plus native-style control markers for deterministic fixtures."""
    def __init__(self, model, reverse=False):
        self.model, self.reverse, self.calls = model, reverse, 0
        self.eos_token_id, self.pad_token_id = model.eos, model.pad
        self.tags = dict(zip(('<think>', '</think>'), model.think))
        keep = {*range(33, 127), *range(161, 173), *range(174, 256)}
        extra = iter(range(256, 512))
        vocab = {chr(i if i in keep else next(extra)): self.idx(i) for i in range(256)}
        self.backend_tokenizer = SimpleNamespace(to_str=lambda: json.dumps({'model': {'vocab': vocab}}))

    def idx(self, n):
        return 255-n if self.reverse else n

    def __len__(self):
        return self.model.vocab_size

    def convert_tokens_to_ids(self, tokens):
        return [self.tags[t] for t in tokens]

    def convert_ids_to_tokens(self, ids):
        inv = {i: t for t, i in self.tags.items()}
        return [inv[i] for i in ids]

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [self.idx(x) for x in text.encode()]

    def apply_chat_template(self, messages, **kwargs):
        self.calls += 1
        assert kwargs['tokenize'] is False and kwargs['add_generation_prompt'] is True
        if self.model.family == 'r1':
            assert 'enable_thinking' not in kwargs
            tail = '<think>\n'
        else:
            tail = '' if kwargs.get('enable_thinking', True) else '<think>\n\n</think>\n\n'
        return 'USER:'+messages[0]['content']+'\nASSISTANT:'+tail


def tiny(r1=False):
    model = (spec.Model('teacher', 'r1', 260, False, 256, 256, (257, 258), 256) if r1 else
             spec.Model('student', 'qwen3', 260, True, 259, 258, (256, 257), 256))
    return tokens.ActionSpace.bind(model, TinyTokenizer(model, r1), embedding_rows=260, head_rows=260, tied=model.tied)


@pytest.mark.parametrize('mode,tail', [('model_default', ''), ('nonthinking', '<think>\n\n</think>\n\n')])
@pytest.mark.parametrize('fmt', ['dapo_answer', 'boxed'])
def test_golden_template_and_grading(mode, tail, fmt):
    p = spec.Protocol(thinking=mode, answer=fmt)
    prompt = tokens.render(tiny(), '求 π/2', protocol=p)
    if fmt == 'dapo_answer':
        expected = ('Solve the following math problem step by step. The last line of your response should be '
                    'of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.'
                    '\n\n求 π/2\n\nRemember to put your answer on its own line after "Answer:".')
        final = 'Answer: 007'
    else:
        expected = 'Solve the following math problem step by step. Put the final answer in \\boxed{}.\n\n求 π/2'
        final = r'\boxed{007}'
    assert prompt.text == 'USER:'+expected+'\nASSISTANT:'+tail
    assert 'integer' not in prompt.text.lower()
    assert tokens.render(tiny(True), '求 π/2', protocol=p).text.endswith('ASSISTANT:<think>\n')
    text = final if tail else '<think>Answer: 8</think>\n'+final
    assert grade(text, '7', contest='aime', protocol=p).strict_score
    assert not grade(text, '7', contest='aime', protocol=replace(p, answer='boxed' if fmt != 'boxed' else 'dapo_answer')).strict_score


def test_contract_first_utf8_and_masked_pad():
    s, w = tiny(), tiny(True)
    a = list(s.actions)
    for bad in ([a[0], *a[:-1]], [260, *a[1:]], [-1, *a[1:]], [258, *a[1:]], w.actions,
                [a[1], a[0], *a[2:]]):
        with pytest.raises(ValueError):
            tokens.render(s, '', actions=bad)
    assert s.tokenizer.calls == 0
    with pytest.raises(ValueError):
        tokens.render(s, 'x <think>')
    assert [s.mapping_to(w)[i] for i in (65, 256, 257, 259)] == [190, 257, 258, 256]
    assert s.text_positions([259]) == ()
    assert s.text_positions([256, 5, 9, 257, 259]) == (1, 2)
    assert w.text_positions([1, 256, 256], valid_length=2) == (0,)
    with pytest.raises(ValueError, match='after EOS'):
        w.text_positions([1, 256, 256])
    with pytest.raises(ValueError, match='forbidden'):
        s.text_positions([258])
    with pytest.raises(ValueError, match='padding span'):
        s.text_positions([1, 259], valid_length=1)
    with pytest.raises(ValueError, match='BLOCKED_CONTRACT'):
        _ = spec.MODELS['questa'].controls
    with pytest.raises(ValueError, match='tied'):
        tokens.ActionSpace.bind(s.model, s.tokenizer, embedding_rows=260, head_rows=260, tied=False)
    s.tokenizer.eos_token_id = 256
    with pytest.raises(ValueError, match='control'):
        tokens.ActionSpace.bind(s.model, s.tokenizer, embedding_rows=260, head_rows=260, tied=True)
    with pytest.raises(ValueError, match='changed after binding'):
        tokens.render(s, '42')
    text = '汉🙂e\u0301π'
    p, q = tokens.render(tiny(), text), tokens.render(w, text)
    assert [b for b, _, _ in tokens.common_boundaries(p, q)] == [3, 7, 8, 10, 12]
    assert len(tokens.common_boundaries(tokens.render(tiny(), text*5), tokens.render(w, text*5))) == 8
    with pytest.raises(ValueError):
        tokens.common_boundaries(p, tokens.render(w, 'different'))


def test_actual_local_tokenizers(monkeypatch):
    paths = {'qwen4': Path('tmp/wdelta_fixtures/S0'), 'r1_15': Path('tmp/wdelta_fixtures/W0'),
             'justrl': Path('tmp/aime_colab/JustRL')}
    if not all((path/'tokenizer.json').is_file() for path in paths.values()):
        pytest.skip('optional local public tokenizer fixtures unavailable')
    for key in ('USE_TORCH', 'USE_TF', 'USE_FLAX'):
        monkeypatch.setenv(key, '0')
    from transformers import AutoTokenizer
    spaces = []
    for name, root in paths.items():
        cfg = json.loads((root/'config.json').read_text(encoding='utf8'))
        tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        spaces.append(tokens.ActionSpace.bind(spec.MODELS[name], tok, embedding_rows=cfg['vocab_size'],
                      head_rows=cfg['vocab_size'], tied=cfg['tie_word_embeddings']))
    s, w, trained = spaces
    assert w.actions == trained.actions and len(s.actions) == 151646
    mapping = s.mapping_to(w)
    assert [mapping[i] for i in (151667, 151668, 151645)] == [151648, 151649, 151643]
    with pytest.raises(ValueError):
        tokens.render(s, 'x', actions=w.actions)
    for p in (P, NT, replace(P, answer='boxed'), replace(NT, answer='boxed')):
        text = '中文数学题 α + β = 7.\nWhat is π?🙂'
        a, b = (tokens.render(x, text, protocol=p) for x in (s, w))
        assert a.text.endswith('<|im_start|>assistant\n'+('' if p.thinking == 'model_default' else '<think>\n\n</think>\n\n'))
        assert b.text.endswith('<｜Assistant｜><think>\n') and b.text.count('<think>') == 1
        for byte, i, j in tokens.common_boundaries(a, b):
            value = text.encode()[:byte].decode()
            assert s.tokenizer.decode(a.ids[:i+1]).endswith(value)
            assert w.tokenizer.decode(b.ids[:j+1]).endswith(value)


def test_aime_strict_errors_and_true_conflicts():
    def score(s, **opts):
        return grade(s, '003', contest='aime', protocol=NT, **opts)
    assert score('Final Answer:\n\\[\n003\n\\]\nThis follows from the computation.').strict_score
    assert score('Answer: 3\nAnswer: 003').strict_score
    boxed = replace(NT, answer='boxed')
    assert grade('$$\n1 + 2 = \\boxed{3}\n$$\n\n---\n\n### Final Answer\n\n$$\n\\boxed{3}\n$$',
                 '003', contest='aime', protocol=boxed).strict_score
    assert grade('Therefore, the final answer is:\n\n$$\nm + n = 1 + 2 = \\boxed{3}\n$$',
                 '003', contest='aime', protocol=boxed).strict_score
    assert grade('$$\n\\boxed{204}\\text{ minutes}\n$$\n\n---\n\n### Final Answer\n\n$$\n\\boxed{204}\n$$',
                 '204', contest='aime', protocol=boxed).strict_score
    assert grade('First $p = \\boxed{17}$.\n\nTherefore, the final answer is:\n\n$$\n\\boxed{110}\n$$',
                 '110', contest='aime', protocol=boxed).strict_score
    assert grade('Thus $\\boxed{m + n = 192 + 5 = \\boxed{197}}$.',
                 '197', contest='aime', protocol=boxed).strict_score
    assert grade('So $657 + 64 = \\boxed{721}$\n\n---\n\n$$\n\\boxed{721}\n$$',
                 '721', contest='aime', protocol=boxed).strict_score
    assert grade('First $p = \\boxed{17}$, so $m = \\boxed{110}$.',
                 '110', contest='aime', protocol=boxed).strict_score
    assert grade('\\boxed{3} or \\boxed{4}', '3', contest='aime', protocol=boxed).format_error
    for bad in ('3', 'Answer: 3 or 4', 'Answer: 4\nAnswer: 3', 'Answer: 3.0', 'Answer: 3\n4',
                'Answer: 3\n-4', 'Answer: 3\n---\n4', 'Answer: 3 - 4',
                'Answer: 3/1', 'Answer: 3 and 4', r'\boxed{4} Answer: 3', 'Answer: 3\nAnswer:'):
        assert score(bad).format_error, bad
    assert score('Answer: 7').reason == 'wrong'
    assert grade('Answer: 3', '3', contest='aime').reason == 'unclosed_thinking'
    assert not grade('Answer: 3', '3', contest='aime', model=spec.MODELS['r1_7'], protocol=NT).strict_score
    cut = score('Answer: 3', truncated=True)
    assert not cut.strict_score and cut.truncated and not cut.parse_error
    with pytest.raises(ValueError, match='gold'):
        grade('Answer: 3', '3.0', contest='aime', protocol=NT)


@pytest.fixture(scope='module')
def judge():
    with SymbolicJudge() as worker:
        yield worker


@pytest.mark.parametrize('candidate,gold', [
    (r'\frac{3}{6}', '0.5'), (r'\sqrt{8}', r'2\sqrt{2}'), ('3π/6', r'\frac{\pi}{2}'),
    ('1.25e-3', r'\frac{1}{800}'), (r'1.2\times 10^{3}', '1200'),
    (r'5\,\text{cm}^2', '5'), ('60°', r'60^\circ'), (r'\sqrt[3]{27}', '3'),
    (r'\frac{1}{\sqrt{3}+1}', r'(\sqrt{3}-1)/2'), (r'3^{2025}', str(3**2025)),
    (r'\frac{1}{\sqrt[3]{2}}', '2^{-1/3}'), (r'3\sqrt{5+2\sqrt{5}}', r'\sqrt{45+18\sqrt{5}}'),
    ('\\[\n \\frac{1}\n{2} \n\\]\nThis is a length.', '1/2'),
])
def test_hmmt_expressions(candidate, gold, judge):
    result = grade('Final Answer:\n'+candidate, gold, contest='hmmt', protocol=NT, judge=judge)
    assert result.strict_score, result
    assert not grade('Answer: '+candidate, '999', contest='hmmt', protocol=NT, judge=judge).strict_score


def test_hmmt_rejection_and_isolation(judge):
    def score(text, target='1/2', p=NT, **kwargs):
        return grade(text, target, contest='hmmt', protocol=p, judge=judge, **kwargs)
    boxed = replace(NT, answer='boxed')
    assert score(r'\boxed{\frac{1}{2}}', p=boxed).strict_score
    assert score(r'Answer: \boxed{\frac{1}{2}}').strict_score
    assert score('Answer: 0.5\nAnswer: 1/2').strict_score
    assert score('Answer: 0.5\nAnswer: 2/3').format_error
    assert score('Answer: 0.5\nThe final answer is 1.').format_error
    assert not score(r'\boxed{5} m', '5 cm', p=boxed).strict_score
    assert score('Answer: (3^{4096})^{16}').parse_error
    assert score(r'\boxed{0.5} or \boxed{1}', p=boxed).format_error
    assert score(r'\boxed{0.5} \boxed{', p=boxed).format_error
    assert not score('Answer: 5 m', '5 cm').strict_score
    for bad in ('8/0', '0.500000001', 'sqrt(-1)', '1/2 or 2', '1+2i', '2; 1/2', 'not math',
                '1/2 elephants', 'float(0.5)', '2^{100000000}', 'x+1/2'):
        assert not score('Answer: '+bad).strict_score, bad
    assert score('Answer: sqrt(-1)').parse_error
    assert score('Answer: 1/2', truncated=True).truncated
    with pytest.raises(ValueError, match='gold'):
        score('Answer: 2', '???')
    with SymbolicJudge(timeout=1e-9) as short:
        out = grade('Answer: 1/2', '0.5', contest='hmmt', protocol=NT, judge=short)
        assert out.parse_error and out.reason == 'timeout' and short.proc is None
    assert score('Answer: 1/2').strict_score


def test_ledger_deterministic_panels_and_prefixes():
    ids = {panel: [f'{i:02}' for i in range(n)] for panel, n in assets.PANEL_SIZES.items()}
    ledger = assets.panel_ledger(ids)
    main, ext = set(ledger.main), set(ledger.extension)
    assert (len(main), len(ext), len(main & ext), len(ledger.generation)) == (2880, 1488, 480, 3888)
    assert set(ledger.generation) == main | ext
    assert all(r.panel == 'aime26' and r.rep < 16 for r in main & ext)
    assert [len({(r.panel, r.qid) for r in rows}) for rows in (main, ext, main | ext)] == [90, 93, 153]
    digest = hashlib.sha256(b'20261216:aime26:07:15').hexdigest()
    assert assets.seed('aime26', '07', 15) == int(digest[:8], 16)
    for invalid in (-1, 32, True):
        with pytest.raises(ValueError):
            assets.seed('aime26', '07', invalid)
    with pytest.raises(ValueError):
        assets.panel_ledger({**ids, 'aime26': ['01']*30})
    with pytest.raises(ValueError):
        assets.panel_ledger({'aime24': ids['aime24']})


def test_manifest_fail_closed_and_optional_cleaning():
    held = 'Find the sum of all positive integers x less than 123 such that x squared is a perfect cube.'
    eval_row = {'id': 'aime26:7', 'text': held}
    assert assets.normalized('1. '+held+' Give only the answer.') == assets.normalized(held)
    rows = [dict(id='t1', text='1. '+held.upper()), dict(id='t2', text=held.replace('123', '124')),
            dict(id='t3', text='Find the area of a triangle with sides 3, 4, 5.')]
    kwargs = dict(train=rows, calibration=[dict(id='c1', text='Compute the volume of this sphere.')],
                  evaluation=[eval_row], revisions={'sky': 'sha-a', 'aime': 'sha-b'})
    with pytest.raises(ValueError, match='exact duplicate'):
        assets.split_manifest(**kwargs)
    with pytest.raises(ValueError, match='near duplicate'):
        assets.split_manifest(**{**kwargs, 'train': rows[1:]})
    m = assets.split_manifest(**kwargs, clean_train=True)
    assert m['train'] == [rows[2]] and all(set(r) == {'id', 'text'} for r in m['train'])
    assert [row['kind'] for row in m['collisions']] == ['exact', 'near']
    assert m['split_id'] == assets.split_manifest(**kwargs, clean_train=True)['split_id']
    for bad in ({**rows[2], 'gold': '6'}, {**rows[2], 'solution': '6'},
                {'id': 'bad', 'text': 'Question\nAnswer: 3'}, dict(id='c1', text='secret'),
                dict(id='bad', text=r'Find x. \boxed{42}'),
                dict(id='bad', text=kwargs['calibration'][0]['text'])):
        with pytest.raises(ValueError):
            assets.split_manifest(**{**kwargs, 'train': [bad]})
    with pytest.raises(ValueError, match='leakage'):
        assets.split_manifest(**{**kwargs, 'calibration': [rows[0]]}, clean_train=True)
    exposure = assets.audit_exposure([eval_row], actual=[], planned=[], unused=rows, pilot=[eval_row])
    assert not exposure['actual'] and not exposure['planned']
    assert len(exposure['unused']) == 2 and len(exposure['pilot']) == 1


def test_all_panels_both_formats():
    # Public labels are never packaged with training code. Optionally inject the
    # three MathArena answer columns in memory and read local public 24/25 files.
    if 'LATENT_OPD_MATHARENA_GOLDS' in os.environ:
        import pyarrow.parquet as pq
        golds = json.loads(os.environ.pop('LATENT_OPD_MATHARENA_GOLDS'))
        for panel in ('aime24', 'aime25'):
            path, = (Path('tmp/aime_colab')/panel).glob('*.parquet')
            table = pq.read_table(path)
            golds[panel] = table['Answer' if 'Answer' in table.column_names else 'answer'].to_pylist()
        assert sum(str(x).isdigit() for p in golds if p.startswith('hmmt') for x in golds[p]) == 37
    else:
        # Offline CI exercises the identical cardinality and validation paths.
        golds = {p: list(range(n)) for p, n in assets.PANEL_SIZES.items()}
        golds['hmmt_feb26'][0] = r'(3+\sqrt{6})^{-1/3}'
        golds['hmmt_nov25'][0] = r'5\pi+6\sqrt{3}'
    assert audit_gold_panels(golds) == dict(assets.PANEL_SIZES)
    with pytest.raises(ValueError, match='count'):
        audit_gold_panels({**golds, 'aime24': []})


def test_render_uses_frozen_vocab_bound(monkeypatch):
    space = tiny()
    monkeypatch.setattr(TinyTokenizer, '__len__', lambda self: pytest.fail('recounted tokenizer vocabulary'))
    assert tokens.render(space, 'Sum 1 and 2').ids
    monkeypatch.setattr(space.tokenizer, 'encode', lambda *args, **kwargs: [space.tokenizer_rows])
    with pytest.raises(ValueError, match='out of bounds'):
        tokens.render(space, 'Sum 1 and 2')
