"""Focused fake-process checks for the V4.1 continuation scheduler."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts import agentic_v4_opd_parallel_queue as queue
from w2s.agentic_v4_opd.protocol import Config, PROTOCOL_VERSION, STAGE1_ARMS, atomic_json, digest, file_sha
from w2s.gate_queue import queue_lock


UUIDS = ['GPU-00000000-0000-0000-0000-00000000000' + str(i) for i in range(4)]


def plan_fixture(tmp_path, *, gate=True, causal=True, c1=True, reuse_init=False):
    source_code, code = tmp_path / 'releases/source', tmp_path / 'releases/parallel'
    source_code.mkdir(parents=True)
    (code / 'scripts').mkdir(parents=True)
    module = code / 'scripts/agentic_v4_opd_parallel_queue.py'
    module.write_text('# pinned scheduler fixture\n')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('{}')
    source_run = tmp_path / 'runs/source'
    source = dict(schema_version=1, protocol=PROTOCOL_VERSION, auto_stage2=False, local_test=True,
        config=Config().to_dict(), stage1_arms=list(STAGE1_ARMS), working_dir=str(tmp_path),
        code_dir=str(source_code), run_dir=str(source_run), state_dir=str(source_run / 'state'),
        python=sys.executable, manifest=str(manifest), assets=[dict(path=str(manifest), sha256=file_sha(manifest))],
        allowed_gpu_uuids=UUIDS, iteration_no_idle_wait=True, confirm_delay_seconds=0)
    # Match production JSON round-tripping (dataclass tuple fields become lists).
    source = json.loads(json.dumps(source))
    atomic_json(source_run / 'frozen_plan.json', source)
    atomic_json(source_run / 'stage0_verify/status.json', dict(status='completed'))
    atomic_json(source_run / 'stage0_verify/stage0_report.json', dict(gate_passed=gate, causal_self_nonzero=causal,
        c1_vram_eligible=c1, measured_tokens_per_second=15))
    atomic_json(source_run / 'state/status.json', dict(status='stopped', plan_sha256=digest(source),
        jobs=[dict(stage='stage0_verify', status='completed')]))
    run = tmp_path / 'runs/parallel'
    plan = dict(source, code_dir=str(code), run_dir=str(run), state_dir=str(run / 'state'),
        assets=source['assets'] + [dict(path=str(module), sha256=file_sha(module))],
        source_run=str(source_run), source_plan_sha256=file_sha(source_run / 'frozen_plan.json'),
        source_stage0_status_sha256=file_sha(source_run / 'stage0_verify/status.json'),
        source_stage0_report_sha256=file_sha(source_run / 'stage0_verify/stage0_report.json'),
        predecessor_pid=9001, max_parallel_gpus=4, holders=[],
        stop_paths=[str(source_run / 'STOP'), str(source_run / 'state/STOP')])
    if reuse_init:
        atomic_json(source_run / 'init_eval/status.json', dict(status='completed'))
        atomic_json(source_run / 'init_eval/init_eval.json', dict(valid_seen={}, valid_unseen={}))
        plan.update(source_init_eval_status_sha256=file_sha(source_run / 'init_eval/status.json'),
            source_init_eval_sha256=file_sha(source_run / 'init_eval/init_eval.json'))
    return plan


class Simulation:
    def __init__(self, plan, *, failure=False):
        self.plan, self.failure, self.tick = plan, failure, 0
        self.children, self.calls, self.locks, self.max_active = [], [], {}, 0
        self.processes = {}

    def lock(self, path):
        handle = queue_lock(path)
        if handle is not None:
            self.locks[str(path)] = handle
        return handle

    def process_info(self, pid):
        item = self.processes.get(pid)
        if item and not Path(item['marker']).exists():
            return item['command']
        return None

    def query(self):
        gpus = []
        for uuid in UUIDS:
            busy = [dict(pid=child.pid) for child in self.children if child.uuid == uuid and child.poll() is None]
            for row in self.plan['holders']:
                if row['uuid'] == uuid and self.process_info(row['pid']):
                    busy.append(dict(pid=row['pid']))
            gpus.append(dict(uuid=uuid, name='A800', used_mib=16000 if busy else 0,
                free_mib=64000 if busy else 80000, util_percent=100 if busy else 0, processes_known=True, processes=busy))
        return gpus

    def popen(self, argv, **kwargs):
        stage = argv[argv.index('--stage') + 1]
        arm = argv[argv.index('--arm') + 1] if '--arm' in argv else None
        assert stage != 'stage0_verify'
        env = kwargs['env']
        assert env['W2S_QUEUE_LOCK_PROTOCOL'] == 'inherited-v1'
        assert env['W2S_QUEUE_PARENT_PID'] == str(queue.os.getpid())
        if queue.os.name == 'posix':
            assert kwargs['pass_fds'] == (int(env['W2S_QUEUE_HELD_QUEUE_LOCK_FD']), int(env['W2S_QUEUE_HELD_GPU_LOCK_FD']))
            assert len(set(kwargs['pass_fds'])) == 2
        uuid = env['CUDA_VISIBLE_DEVICES']
        assert all(child.uuid != uuid or child.poll() is not None for child in self.children)
        output = Path(argv[argv.index('--output') + 1])
        output.mkdir()
        fail = self.failure and arm == 'B0'
        atomic_json(output / 'status.json', dict(status='failed' if fail else 'completed'))
        if stage == 'init_eval':
            atomic_json(output / 'init_eval.json', dict(valid_seen={}, valid_unseen={}))
        finish = self.tick + (1 if fail or not self.failure or stage == 'init_eval' else 3)
        sim = self
        class Child:
            pid = 100 + len(sim.children)
            def poll(self):
                return (1 if fail else 0) if sim.tick >= finish else None
        child = Child()
        child.uuid, child.arm = uuid, arm
        self.children.append(child)
        self.calls.append((stage, arm))
        self.max_active = max(self.max_active, sum(child.poll() is None for child in self.children))
        return child

    def sleep(self, seconds):
        if not seconds:
            return
        # A live child must retain both lock descriptors even after a peer fails.
        for child in self.children:
            if child.poll() is None:
                assert not self.locks[str(Path(self.plan['working_dir']) / 'deployment/locks' / (child.uuid + '.lock'))].closed
                assert not self.locks[str(Path(self.plan['working_dir']) / 'deployment/locks/queue.lock')].closed
        self.tick += 1
        assert self.tick < 30, 'scheduler stalled'

    def run(self):
        return queue.run_queue(self.plan, local_test=True, query=self.query, sleep=self.sleep, popen=self.popen,
            process_info=self.process_info, lock=self.lock, disk_usage=lambda _: SimpleNamespace(free=10 * 2**30),
            summarizer=lambda *_: None, poll_seconds=1)

    def holder(self, uuid, pid, *, own=True):
        run = Path(self.plan['working_dir']) / 'runs/holders' / str(pid)
        marker = run / 'RELEASE'
        atomic_json(run / 'status.json', dict(pid=pid if own else pid+1, gpu_uuid=uuid, release_marker=str(marker)))
        self.plan['holders'].append(dict(uuid=uuid, pid=pid, run_dir=str(run), release_marker=str(marker)))
        self.processes[pid] = dict(marker=str(marker), command=['python', '/release/gpu_reservation.py', '--run', str(run)])
        return marker


def test_four_way_arms_once_with_init_dependency(tmp_path):
    plan = plan_fixture(tmp_path)
    sim = Simulation(plan)
    assert sim.run() == 0
    assert sim.calls == [('init_eval', None)] + [('stage1_arm', arm) for arm in (*STAGE1_ARMS, 'C1')]
    assert sim.max_active == 4
    assert all(child.poll() is not None for child in sim.children)
    assert all(handle.closed for handle in sim.locks.values())
    state = queue.serial.read(Path(plan['state_dir']) / 'status.json')
    assert state['status'] == 'completed_screening' and state['auto_stage2'] is False


def test_failed_source_gate_spawns_nothing_and_keeps_own_holder(tmp_path):
    plan = plan_fixture(tmp_path, causal=False)
    sim = Simulation(plan)
    marker = sim.holder(UUIDS[0], 501)
    assert sim.run() == 1
    assert sim.calls == [] and not marker.exists()
    assert queue.serial.read(Path(plan['state_dir']) / 'status.json')['status'] == 'halted_stage0'


def test_failure_never_retries_and_drains_peer_locks(tmp_path):
    plan = plan_fixture(tmp_path, reuse_init=True)
    sim = Simulation(plan, failure=True)
    assert sim.run() == 1
    assert sim.calls == [('stage1_arm', arm) for arm in STAGE1_ARMS[:4]]
    assert sim.tick == 3
    assert all(child.poll() is not None for child in sim.children)
    assert all(handle.closed for handle in sim.locks.values())
    state = queue.serial.read(Path(plan['state_dir']) / 'status.json')
    assert state['status'] == 'failed' and state['retry'] is False
    assert [job['status'] for job in state['jobs']] == ['failed', 'completed', 'completed', 'completed']
    assert (Path(plan['run_dir']) / 'init_eval/source_reference.json').is_file()


def test_only_identified_project_holders_are_released(tmp_path):
    plan = plan_fixture(tmp_path, reuse_init=True)
    sim = Simulation(plan)
    own = sim.holder(UUIDS[0], 501)
    external = sim.holder(UUIDS[1], 502, own=False)
    assert sim.run() == 0
    assert own.exists() and not external.exists()
    assert all(child.uuid != UUIDS[1] for child in sim.children)
    assert queue.serial.read(Path(plan['state_dir']) / 'status.json')['holder_identity_mismatch'] == [UUIDS[1]]


def test_source_pin_tamper_prevents_spawn(tmp_path):
    plan = plan_fixture(tmp_path)
    (Path(plan['source_run']) / 'stage0_verify/stage0_report.json').write_text('{}')
    sim = Simulation(plan)
    with pytest.raises(ValueError, match='evidence changed'):
        sim.run()
    assert not sim.calls


def test_module_predecessor_blocks_takeover_even_if_lock_is_free(tmp_path):
    plan = plan_fixture(tmp_path)
    with pytest.raises(RuntimeError, match='still alive'):
        queue.run_queue(plan, local_test=True, process_info=lambda _: ['python', '-m', 'scripts.agentic_v4_opd_queue', '--plan', '/deployment/source_plan.json'])
    assert not Path(plan['state_dir']).exists()
