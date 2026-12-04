#!/root/data2/w2s_mvp/.venv-agentic/bin/python-agentic-v4-opd
"""Adapt the frozen no-retry watcher and its holder to Stage 0 NVML admission."""
import importlib.util
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pynvml
from w2s.agentic_v5_stage0.handoff import idle, inventory


def main():
    base = Path(__file__).with_name('gpu_reservation.py')
    if sys.argv[1:3] != ['-u', str(base)]:
        raise ValueError('Expected the frozen reservation engine argument')
    del sys.argv[1:3]
    mode = sys.argv[sys.argv.index('--mode') + 1]
    spec = importlib.util.spec_from_file_location('gpu_reservation', base)
    reservation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reservation)
    pynvml.nvmlInit()
    stability = {}

    def candidates(rows, allowed, attempted):
        rows = [row for row in rows if row['uuid'] in allowed and row['uuid'] not in attempted and idle(row)]
        if mode == 'holder':
            return rows
        clock = time.monotonic()
        current = {}
        for row in rows:
            uuid = row['uuid']
            count, first = stability.get(uuid, (0, clock))
            current[uuid] = (count + 1, first)
        stability.clear()
        stability.update(current)
        return [row for row in rows if current[row['uuid']][0] >= 3 and clock-current[row['uuid']][1] >= 10]

    reservation.inventory = inventory
    reservation.idle_candidates = candidates
    return reservation.main()


if __name__ == '__main__':
    raise SystemExit(main())
