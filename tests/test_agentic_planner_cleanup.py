"""Regression coverage for bounded PDDL interpreter reuse."""
from types import SimpleNamespace

import pytest

from w2s.agentic import env_adapter
from w2s.agentic.env_adapter import AlfworldAdapter


@pytest.fixture(autouse=True)
def isolated_pool(monkeypatch):
    monkeypatch.setattr(env_adapter, "_IDLE_PDDL_ENVS", [])


def test_closed_interpreter_reloads_new_game_and_seed_once():
    calls = []
    env = SimpleNamespace(close=lambda: calls.append("close"),
                          load=lambda path: calls.append(("load", path)),
                          seed=lambda seed: calls.append(("seed", seed)))
    first = AlfworldAdapter("first.tw-pddl", seed=11)
    first._env = env
    first.close()
    first.close()
    assert first._env is None
    assert env_adapter._IDLE_PDDL_ENVS == [env]
    second = AlfworldAdapter("second.tw-pddl", seed=22)
    second._load()
    assert second._env is env
    assert env_adapter._IDLE_PDDL_ENVS == []
    assert calls == ["close", ("load", "second.tw-pddl"), ("seed", 22)]
    second.close()
    assert len(env_adapter._IDLE_PDDL_ENVS) == 1


def test_active_peer_is_not_recycled_and_failed_close_is_not_pooled():
    active = SimpleNamespace(close=lambda: None)
    a = AlfworldAdapter("a.tw-pddl")
    a._env = active
    assert not env_adapter._IDLE_PDDL_ENVS

    def fail():
        raise RuntimeError("close failed")

    b = AlfworldAdapter("b.tw-pddl")
    b._env = SimpleNamespace(close=fail)
    with pytest.raises(RuntimeError, match="close failed"):
        b.close()
    b.close()
    assert not env_adapter._IDLE_PDDL_ENVS
    assert a._env is active
    a.close()
    assert env_adapter._IDLE_PDDL_ENVS == [active]


def test_synthetic_close_can_reopen_without_pooling():
    adapter = AlfworldAdapter("synthetic://pick_and_place_simple/0")
    first = adapter.reset()
    adapter.close()
    adapter.close()
    assert adapter._env is None
    assert not env_adapter._IDLE_PDDL_ENVS
    assert adapter.reset() == first
    adapter.close()
