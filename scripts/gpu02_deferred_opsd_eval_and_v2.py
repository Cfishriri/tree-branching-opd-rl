"""Take over the r01 follow-on queue after its live ALFWorld workers exit."""
import argparse
import ctypes
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.gpu02_root_opd_and_v2_chain import (
    BIN, CHECKPOINT, GPUS, HANDOFF, HISTORY, POLL, ROOT, ROOT_RUN, idle, lock_path,
)
from scripts.gpu02_root_opd_and_v2_chain import FOLLOWUP as OLD_FOLLOWUP
from scripts.musique_frontier_pi_watcher import stat_start
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, now, require

RUN = ROOT / 'runs/musique_v2_gpu02_r02_20261208'
OPSD = ROOT / 'runs/opsd_8b_priv_alfworld_20261208/alfworld'
OUTPUT = OPSD / 'adopd_grpo_deferred_eval'
OPSD_SHA = 'e96e97f3d505ecda437f3a1d052bec6cd0cf450857e76b8d3c51d39193990322'
STUDENT, TEACHER, SUPERVISOR = 30709, 32880, 30704
STAGE1 = {STUDENT: 312357623, TEACHER: 312446493, SUPERVISOR: 312357598}
ROLES = {'opsd_8b_eval': (0, 'opsd-8b-eval'), 'G1_PR': (0, 'msqv2-g1pr'), 'G3_C': (2, 'msqv2-g3c')}


def stopped():
    return (RUN / 'STOP').exists()


def alive(pid):
    try:
        start = stat_start(Path(f'/proc/{pid}/stat'))
    except FileNotFoundError:
        return False
    require(start is None or start == STAGE1[pid], f'Unexpected PID identity for {pid}')
    return start is not None


def wait_for_student():
    if not alive(STUDENT):
        return
    pidfd_open = getattr(ctypes.CDLL(None, use_errno=True), 'pidfd_open', None)
    fd = -1
    if pidfd_open is not None:
        pidfd_open.argtypes, pidfd_open.restype = (ctypes.c_int, ctypes.c_uint), ctypes.c_int
        fd = pidfd_open(STUDENT, 0)
    try:
        while not stopped() and alive(STUDENT):
            if fd < 0:
                time.sleep(.1)
            elif select.select([fd], [], [], .1)[0]:
                return
    finally:
        if fd >= 0:
            os.close(fd)


def handoff(write):
    import fcntl

    write('waiting_stage1_student')
    wait_for_student()
    if stopped():
        return False
    require(not alive(STUDENT), 'The original student is still running')
    marker = OLD_FOLLOWUP / 'STOP'
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        require(marker.is_file() and not marker.is_symlink(), 'Unsafe old follow-on STOP')
    write('waiting_stage1_owner')
    while alive(SUPERVISOR) or alive(TEACHER):
        if stopped():
            return False
        time.sleep(.1)
    with (ROOT_RUN / 'supervisor.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = read(ROOT_RUN / 'status.json')
        require(status['pid'] == SUPERVISOR and status['phase'] == 'stopped' and
                status['workers']['alfworld']['pid'] == STUDENT and status['workers']['teacher']['pid'] == TEACHER and
                not any(role in status['workers'] or (OLD_FOLLOWUP / f'{role}.log').exists()
                        for role in ('G1_PR', 'G3_C')), 'r01 follow-on did not stop before dispatch')
    return True


def launch(nv, role):
    import fcntl

    gpu, alias = ROLES[role]
    uuid = GPUS[gpu]
    if stopped() or not idle(nv, gpu):
        return None
    fd = os.open(lock_path(uuid), os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        if stopped() or not idle(nv, gpu):
            return None
        executable = str(BIN / alias)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, GPU02_LOCK_FD=str(fd), __PYVENV_LAUNCHER__=executable)
        with (RUN / f'{role}.log').open('xb') as log:
            return subprocess.Popen([alias, '-B', '-u', __file__, '--worker', role], executable=executable,
                                    env=env, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
    finally:
        os.close(fd)


def worker(role, cfg):
    import fcntl

    gpu, alias = ROLES[role]
    process_title(alias, alias)
    uuid = GPUS[gpu]
    fd = int(os.environ['GPU02_LOCK_FD'])
    require(os.environ['CUDA_VISIBLE_DEVICES'] == uuid and os.path.samestat(os.fstat(fd), lock_path(uuid).stat()),
            f'Wrong CUDA UUID or inherited lock for {role}')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if stopped():
        raise InterruptedError('STOP')
    if role == 'opsd_8b_eval':
        from w2s.adopd_v6.student import eval_checkpoint
        eval_checkpoint(ROOT, RUN, OUTPUT, OPSD, cfg['contract'], OPSD_SHA)
    else:
        from w2s.musique_frontier_pi import v2
        protocol = read(RUN / 'config.json')
        slot, = [slot for slot in protocol['slots'] if slot['slot_id'] == role]
        resume = dict(resume_checkpoint=RUN / CHECKPOINT, resume_history=HISTORY) if role == 'G1_PR' else {}
        v2.train(RUN, protocol, **slot, **resume)


def run_queue(nv, status, write):
    deadline = time.monotonic() + HANDOFF
    pending = {'opsd_8b_eval': deadline, 'G3_C': deadline}
    active, results, workers = {}, status['results'], status['workers']
    write('dispatching')
    while pending or active:
        for role, child in list(active.items()):
            if (rc := child.poll()) is None:
                continue
            del active[role]
            marker = OUTPUT / 'summary.json' if role == 'opsd_8b_eval' else RUN / f'{role}_eval.json'
            gated = role == 'G3_C' and (RUN / f'{role}_delivery_gate_failed.json').is_file()
            result = results[role] = dict(exit_code=rc, at=now(), gated=gated)
            if rc or not (marker.is_file() or gated):
                result['error'] = f'{role} exited {rc} without successful delivery'
            if role == 'opsd_8b_eval':
                pending['G1_PR'] = time.monotonic() + HANDOFF
            write('running')
        if stopped():
            pending.clear()
        for role, deadline in list(pending.items()):
            gpu, alias = ROLES[role]
            error = 'No eligible GPU in the 10-second handoff window'
            child = None
            try:
                if time.monotonic() < deadline:
                    child = launch(nv, role)
                    if child is None:
                        continue
            except (OSError, RuntimeError) as exc:
                error = repr(exc)
            del pending[role]
            if child is None:
                results[role] = dict(error=error, at=now())
                if role == 'opsd_8b_eval':
                    pending['G1_PR'] = time.monotonic() + HANDOFF
            else:
                active[role] = child
                workers[role] = dict(pid=child.pid, gpu=gpu, uuid=GPUS[gpu], alias=alias, started_beijing=now())
            write('running')
        if pending or active:
            time.sleep(POLL if pending or 'opsd_8b_eval' in active else 1)
    write('stopped' if stopped() else 'finished_with_failures' if any(r.get('error') for r in results.values())
          else 'finished_with_gates' if any(r['gated'] for r in results.values()) else 'completed')


def supervise(cfg):
    import pynvml as nv

    status = dict(pid=os.getpid(), git_commit_sha=cfg['git_commit_sha'], retry=False, workers={}, results={})

    def write(phase):
        dump(RUN / 'status.json', dict(status, phase=phase, at=now()))

    try:
        if not handoff(write):
            write('stopped')
            return
        nv.nvmlInit()
        try:
            run_queue(nv, status, write)
        finally:
            nv.nvmlShutdown()
    except BaseException as exc:
        status['error'] = repr(exc)
        write('supervisor_failed')
        raise


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=ROLES)
    args = parser.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases/gpu02_root_opd_v2_20261208_r02'
            and all(path.resolve() == path for path in (RUN, ROOT_RUN, OLD_FOLLOWUP, OUTPUT)),
            'Wrong host or release/run path')
    cfg = read(RUN / 'launch.json')
    if args.worker:
        worker(args.worker, cfg)
        return
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Supervisor must be CPU-only')
    with (RUN / 'supervisor.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not stopped() and not (RUN / 'status.json').exists() and cfg['retry'] is False,
                'Run is stopped, already used, or not staged')
        supervise(cfg)


if __name__ == '__main__':
    main()
