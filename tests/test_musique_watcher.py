import json
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import musique_frontier_pi_watcher as w


UUIDS = ('gpu0', 'gpu1', 'gpu2', 'gpu3')
OWNER = (51, 42, (b'python3', b'-u', w.HOLDER))
HOLDER = w.App(51, 'python3', 1484, OWNER)
RAY = w.App(52, 'ray::WorkerDict.actor', 60, (52, 43, (b'ray::WorkerDict.actor', w.HOLDER)))


def rows(*apps, util=0, memory=32):
    return [w.GPU(0, UUIDS[0], util, memory, apps)] + [w.GPU(i, u, 0, 32, ()) for i, u in enumerate(UUIDS[1:], 1)]


def read(run, name='watcher_status'):
    return json.loads((run / f'{name}.json').read_text())


@pytest.fixture
def clock(monkeypatch):
    t = SimpleNamespace(now=0)
    monkeypatch.setattr(w.time, 'monotonic', lambda: t.now)
    monkeypatch.setattr(w.time, 'sleep', lambda seconds: setattr(t, 'now', t.now + seconds))
    return t


@pytest.fixture(autouse=True)
def fresh_config(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps(dict(retry=False, release=str(w.release_for(tmp_path)),
                                                        run=str(tmp_path), protected_ray={})))


def test_protected_ray_context_gap_is_still_busy(monkeypatch, tmp_path, clock):
    monkeypatch.setattr(w, 'snapshot', lambda *_: rows(HOLDER, memory=1516))
    monkeypatch.setattr(w, 'ray_active', lambda _: True)
    monkeypatch.setattr(w, 'clear', lambda *_: pytest.fail('holder cleared before Ray exited'))
    monkeypatch.setattr(w, 'WAIT_SECONDS', 31)
    assert w.watch(tmp_path, UUIDS) == 0
    assert read(tmp_path)['consecutive_clean_polls'] == 0


@pytest.mark.parametrize('busy', [rows(HOLDER, RAY), rows(HOLDER, util=1), rows(memory=4097)])
def test_busy_poll_resets_counter_without_signaling(monkeypatch, tmp_path, clock, busy):
    observed = []
    samples = iter([rows(HOLDER), busy, rows(HOLDER)])

    def snapshot(*_):
        if observed:
            observed.append(read(tmp_path)['consecutive_clean_polls'])
        else:
            observed.append(None)
        if len(observed) == 3:
            (tmp_path / 'STOP').touch()
        return next(samples)

    def unexpected(*_):
        pytest.fail('must not signal or launch')

    monkeypatch.setattr(w, 'snapshot', snapshot)
    monkeypatch.setattr(w, 'clear', unexpected)
    monkeypatch.setattr(w, 'launch', unexpected)
    assert w.watch(tmp_path, UUIDS) == 0
    assert observed == [None, 1, 0]
    assert read(tmp_path)['status'] == 'stopped_by_user'
    assert not (tmp_path / 'first_failure.json').exists()


def test_holder_requires_two_timed_polls_and_fresh_check(monkeypatch, tmp_path, clock):
    events = []
    stale = w.App(51, 'python3', 1484, None)
    monkeypatch.setattr(w, 'snapshot', lambda *_: (
        rows(HOLDER, memory=1516) if not events else rows(stale) if clock.now == 15 else rows()))
    monkeypatch.setattr(w, 'locked', lambda _: nullcontext())
    monkeypatch.setattr(w, 'terminate', lambda proc: events.append(('signal', clock.now, proc)))

    def launch(_):
        events.append(('launch', clock.now))
        return SimpleNamespace(pid=100, wait=lambda: 0)

    monkeypatch.setattr(w, 'launch', launch)
    assert w.watch(tmp_path, UUIDS) == 0
    assert events == [('signal', 15, OWNER), ('launch', 15.25)]
    assert read(tmp_path)['signaled_pids'] == [OWNER[0]]
    assert read(tmp_path)['status'] == 'supervisor_completed'


def test_reused_pid_in_handoff_fails_closed(monkeypatch, tmp_path, clock):
    reused = w.App(51, 'python3', 1484, (51, 99, OWNER[2]))
    samples = iter([rows(HOLDER), rows(HOLDER), rows(reused)])
    monkeypatch.setattr(w, 'snapshot', lambda *_: next(samples))
    monkeypatch.setattr(w, 'locked', lambda _: nullcontext())
    monkeypatch.setattr(w, 'terminate', lambda _: pytest.fail('reused PID signaled'))
    assert w.watch(tmp_path, UUIDS) == 1
    assert read(tmp_path, 'first_failure')['signaled_pids'] == []


def test_stop_or_timeout_without_launch(monkeypatch, tmp_path, clock):
    monkeypatch.setattr(w, 'snapshot', lambda *_: rows(RAY))
    monkeypatch.setattr(w, 'launch', lambda _: pytest.fail('unexpected launch'))
    monkeypatch.setattr(w, 'WAIT_SECONDS', 16)
    assert w.watch(tmp_path, UUIDS) == 0
    assert clock.now == 16
    assert read(tmp_path)['status'] == 'wait_timeout'
    (tmp_path / 'STOP').touch()
    assert w.watch(tmp_path, UUIDS) == 0
    assert read(tmp_path)['status'] == 'stopped_by_user'
    assert not (tmp_path / 'first_failure.json').exists()


@pytest.mark.parametrize('child_exit', [False, True])
def test_launch_failure_no_retry(monkeypatch, tmp_path, clock, child_exit):
    launches = []
    monkeypatch.setattr(w, 'snapshot', lambda *_: rows())
    monkeypatch.setattr(w, 'locked', lambda _: nullcontext())

    def launch(run):
        launches.append(run)
        if child_exit:
            return SimpleNamespace(pid=100, wait=lambda: 9)
        raise OSError('launch failed')

    monkeypatch.setattr(w, 'launch', launch)
    assert w.watch(tmp_path, UUIDS) == 1
    assert launches == [tmp_path]
    assert read(tmp_path, 'first_failure')['retry'] is False
