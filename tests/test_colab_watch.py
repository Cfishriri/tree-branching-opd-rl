import pytest

from monitor.colab_watch import RetryPolicy, choose_notebook, classify, colab_url, notebook_url


@pytest.mark.parametrize('observation, expected', [
    ({'state': 'connected', 'actual': 'A100'}, 'connected'),
    ({'state': 'connected', 'actual': 'T4', 'selected': 'A100'}, 'connected'),
    ({'state': 'disconnected', 'disabled': False}, 'disconnected'),
    ({'state': 'disconnected', 'disabled': True}, 'unknown'),
    ({'state': 'connecting'}, 'connecting'),
    ({'state': 'restarting'}, 'connecting'),
    ({'connect': 'A100'}, 'unknown'),
    ({'dialogs': ['Failed to assign a backend. Sorry, no backends available. Please try again later.']}, 'busy'),
    ({'dialogs': ['No backend with GPU available. Would you like to use a runtime with no accelerator?']}, 'busy'),
    ({'dialogs': ['You cannot currently connect to a GPU due to usage limits in Colab.']}, 'quota'),
    ({'dialogs': ['Cannot connect to GPU backend. This may be due to a restriction in your location.']}, 'dialog'),
    ({'dialogs': ['GPU 繁忙']}, 'busy'),
    ({'dialogs': ['无法连接到 GPU，已达到使用量限制']}, 'quota'),
    ({'state': 'connected', 'dialogs': ['Unknown confirmation']}, 'dialog'),
])
def test_connection_states(observation, expected):
    assert classify(observation) == expected


def test_retry_cooldown_limit_and_success_stop():
    policy = RetryPolicy(interval=180, max_attempts=2)
    assert policy.due(0)
    policy.record(0)
    assert policy.remaining(179.5) == 1
    assert not policy.due(179.5)
    assert policy.due(180)
    policy.record(180)
    assert not policy.due(10000)
    policy = RetryPolicy()
    policy.finished = True
    assert not policy.due(0)


@pytest.mark.parametrize('url, expected', [
    ('https://colab.research.google.com/drive/test', True),
    ('https://colab.research.google.com/github/test', True),
    ('https://colab.research.google.com/', False),
    ('https://accounts.google.com/', False),
    ('https://colab.research.google.com.evil.test/drive/test', False),
    ('http://colab.research.google.com/drive/test', False),
])
def test_only_colab_notebooks_are_targets(url, expected):
    assert notebook_url(url) is expected


def test_notebook_selection_uses_visibility_and_keeps_target():
    first, second = object(), object()
    home = dict(page=object(), notebook=False, visible=True)
    first_entry = dict(page=first, notebook=True, visible=False)
    second_entry = dict(page=second, notebook=True, visible=True)
    assert choose_notebook([home]) is None
    assert choose_notebook([home, first_entry]) is first_entry
    assert choose_notebook([first_entry, second_entry]) is second_entry
    assert choose_notebook([first_entry, second_entry], first) is first_entry
    assert choose_notebook([second_entry], first) is None
    assert choose_notebook([dict(first_entry, visible=True), second_entry]) is None
    assert colab_url('https://colab.research.google.com/any-new-notebook-path')
    assert not colab_url('https://colab.research.google.com.evil.test/drive/test')


def test_login_browser_uses_normal_edge_and_separate_profile(tmp_path, monkeypatch):
    from monitor import colab_watch
    edge = tmp_path / 'Microsoft/Edge/Application/msedge.exe'
    edge.parent.mkdir(parents=True)
    edge.touch()
    monkeypatch.setenv('PROGRAMFILES(X86)', str(tmp_path))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    calls = []
    monkeypatch.setattr(colab_watch.subprocess, 'Popen', lambda args: calls.append(args))
    colab_watch.launch_login_browser()
    args = calls[0]
    assert args[0] == str(edge)
    assert '--user-data-dir=' + str(colab_watch.browser_profile()) in args
    assert not any('automation' in arg or 'remote-debugging' in arg for arg in args)
    assert colab_watch.browser_profile().name == 'LoginProfile'
