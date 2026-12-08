"""Dispatch four Qwen3-32B/8B arms alongside verified idle holders."""
import os
import re
import time

from unified_3bench_queue import CLEAR, Queue, gpu_row, holder_set, main, snapshot
from musique_frontier_pi_watcher import identity, query


ARMS = (
    ('musique', 'disagreement_opd_grpo'),
    ('musique', 'root_grpo'),
    ('alfworld', 'disagreement_opd_grpo'),
    ('alfworld', 'root_grpo'),
)
RELEASE = re.compile(r'unified_2bench_32b8b_\d{8}_\d{6}')
TEACHER = '/public/huggingface-models/Qwen/Qwen3-32B'
IDLE_SECONDS = 30
GPU_INDICES = (2, 3)
MAX_IDLE_MIB = 5120


def admissible_holders(rows, gpu):
    if gpu.index not in GPU_INDICES or gpu.mib > MAX_IDLE_MIB:
        return None
    holders = holder_set(rows, gpu)
    if holders is None or sum(app.mib for app in gpu.apps) > MAX_IDLE_MIB:
        return None
    return holders


class EmptyGPUQueue(Queue):
    arms = ARMS
    wait_seconds = 36 * 3600
    worker_args = ('--teacher-model', TEACHER, '--teacher-quantization', 'nf4')
    allow_signals = False

    def __init__(self, run, release):
        super().__init__(run, release)
        self.observed_holders = {}

    def may_admit(self):
        return not self.failures and super().may_admit()

    def launch(self, uuid, fd):
        launched = super().launch(uuid, fd)
        if launched and not self.pending:
            # Each running worker keeps its inherited lock until exit.
            for active in self.active.values():
                os.close(active.fd)
                active.fd = None
        return launched

    def candidates(self, rows, low, observed):
        ready = []
        for gpu in rows:
            holders = admissible_holders(rows, gpu)
            if gpu.uuid in self.active or holders is None:
                low[gpu.uuid] = None
                self.observed_holders.pop(gpu.uuid, None)
                continue
            if low.get(gpu.uuid) is None or self.observed_holders.get(gpu.uuid) != holders:
                low[gpu.uuid] = observed
                self.observed_holders[gpu.uuid] = holders
            if observed - low[gpu.uuid] >= IDLE_SECONDS:
                ready.append((gpu.uuid, holders))
        return ready

    def recheck(self, uuids, uuid, expected, *, new_lock):
        if not new_lock or not self.may_admit():
            return False
        deadline = min(self.until, time.monotonic() + CLEAR)
        rows = snapshot(uuids, deadline)
        if admissible_holders(rows, gpu_row(rows, uuid)) != expected:
            return False
        apps = query('--query-compute-apps=gpu_uuid,pid', deadline)
        return ({int(pid): identity(int(pid)) for app_uuid, pid in apps if app_uuid == uuid} == expected
                and self.may_admit())


if __name__ == '__main__':
    main(EmptyGPUQueue, RELEASE, description=__doc__)
