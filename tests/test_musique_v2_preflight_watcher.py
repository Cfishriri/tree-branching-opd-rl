import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from musique_frontier_pi_watcher import App, GPU, HOLDER
import musique_v2_preflight_watcher as watcher


def test_two_clean_polls_admit_only_one_verified_gpu(tmp_path, monkeypatch):
    holder = (200, 10, (b'python3', b'-u', HOLDER))
    apps = (App(200, 'python3', 1484, holder),)
    busy = (App(101, 'VLLM::EngineCore', 5000, None),)
    rows = [GPU(0, '0', 0, 5000, busy), GPU(1, '1', 0, 1500, apps),
            GPU(2, '2', 1, 0, ()), GPU(3, '3', 0, 1500, (App(201, 'python3', 1484, None),))]
    times = [100.]
    calls = []
    monkeypatch.setattr(watcher.time, 'monotonic', lambda: times[0])
    monkeypatch.setattr(watcher.time, 'sleep', lambda delay: times.__setitem__(0, times[0] + delay))
    monkeypatch.setattr(watcher, 'snapshot', lambda *_: rows)
    monkeypatch.setattr(watcher, 'lock_gpu', lambda uuid: calls.append(('lock', uuid)) or 12)
    monkeypatch.setattr(watcher, 'recheck', lambda *args: calls.append(('recheck', args[2])) or True)
    monkeypatch.setattr(watcher, 'launch', lambda run, release, uuid, fd, notify: calls.append(('launch', uuid)) or 22)
    monkeypatch.setattr(watcher.os, 'close', lambda fd: calls.append(('closed', fd)))
    assert watcher.watch(tmp_path, tmp_path, ('0', '1', '2', '3')) == 0
    assert calls == [('lock', '1'), ('recheck', '1'), ('launch', '1'), ('closed', 12)]
    assert times == [110.]
    assert 'preflight_completed' in (tmp_path / 'watcher_status.json').read_text()
    assert watcher.verified_holder(rows[:2] + [GPU(2, '2', 0, 1500, apps)] + rows[3:], '1') is None
    prior = {}
    assert watcher.eligible(rows, prior, 0) == []
    replacement = App(222, 'python3', 1484, (222, 25, holder[2]))
    rows[1] = GPU(1, '1', 0, 1500, (replacement,))
    assert watcher.eligible(rows, prior, 10) == []
    assert watcher.eligible(rows, prior, 20) == [('1', {('1', 222): replacement.identity})]
