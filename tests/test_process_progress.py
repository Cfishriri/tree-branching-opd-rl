import builtins
import os
import sys
from types import SimpleNamespace

import pytest

from w2s.process_progress import ProcessProgress


def test_training_title_deduplicates_without_mutating_state_or_argv():
    titles = []
    original = tuple(sys.argv)
    progress = ProcessProgress('utility', 524288, setter=titles.append)
    state = dict(status='running', phase='training', rollout_tokens=123000, updates=3)
    progress.update(state)
    progress.update(state)
    assert titles == ['W2S:utility 123000/524288']
    assert progress.original_argv == original == tuple(sys.argv)
    assert state == dict(status='running', phase='training', rollout_tokens=123000, updates=3)


@pytest.mark.parametrize('tokens,phase', [
    (0, 'development_evaluation'),
    (4, 'development_evaluation'),
    (8, 'development_evaluation'),
    (8, 'final_sealed_test'),
])
def test_evaluation_reports_only_question_counts(tokens, phase):
    titles = []
    progress = ProcessProgress('grpo', 8, setter=titles.append)
    progress.update(dict(status='running', phase=phase, rollout_tokens=tokens,
                         evaluation_processed=16, evaluation_target=256))
    assert titles == ['W2S:grpo 16/256']


@pytest.mark.parametrize('status,expected', [('loading', 'load'), ('completed', 'done'), ('failed', 'failed')])
def test_loading_and_terminal_statuses_do_not_expose_error_details(status, expected):
    titles = []
    progress = ProcessProgress('random', 8, setter=titles.append)
    progress.update(dict(status=status, rollout_tokens=8, phase='final_sealed_test',
        evaluation_processed=1, evaluation_target=2, error='private error'))
    assert titles == ['W2S:random ' + expected + ' 8/8']


def test_optional_import_preserves_environment_before_import(monkeypatch):
    titles = []
    monkeypatch.setenv('SPT_NOENV', '0')
    original_import = builtins.__import__
    def import_package(name, *args, **kwargs):
        if name == 'setproctitle':
            assert os.environ['SPT_NOENV'] == '1'
            return SimpleNamespace(setproctitle=titles.append)
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', import_package)
    progress = ProcessProgress('entropy', 8)
    progress.update(dict(rollout_tokens=2, phase='training'))
    assert progress.enabled and titles == ['W2S:entropy 2/8']


def test_missing_dependency_is_noop(monkeypatch):
    original_import = builtins.__import__
    def import_package(name, *args, **kwargs):
        if name == 'setproctitle':
            raise ImportError('not installed')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', import_package)
    progress = ProcessProgress('grpo', 8)
    progress.update(dict(rollout_tokens=4, phase='training'))
    assert not progress.enabled and progress.last_title is None


def test_failing_display_disables_itself_without_interrupting():
    calls = []
    def setter(title):
        calls.append(title)
        raise OSError('display unavailable')
    progress = ProcessProgress('utility', 8, setter=setter)
    progress.update(dict(rollout_tokens=4))
    progress.update(dict(rollout_tokens=5))
    assert len(calls) == 1 and not progress.enabled


@pytest.mark.parametrize('tokens,budget', [(True, 8), ('4', 8), (-1, 8), (9, 8), (0, 0), (0, False)])
def test_invalid_counts_do_not_set_a_misleading_title(tokens, budget):
    titles = []
    progress = ProcessProgress('grpo', budget, setter=titles.append)
    progress.update(dict(rollout_tokens=tokens))
    assert titles == []


def test_titles_are_bounded_ascii_and_method_is_whitelisted():
    titles = []
    progress = ProcessProgress('secret-秘密', 10**100, setter=titles.append)
    progress.update(dict(rollout_tokens=1, updates=2))
    assert titles[0].startswith('W2S:rl ') and titles[0].isascii() and len(titles[0]) <= 100
