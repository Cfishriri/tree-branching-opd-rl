"""Resume the approved s0 arm alongside live s1, then stagger Stage 2 on GPUs 2 and 0."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.gpu02_alfworld_640k_2seed import gpu_apps, verify as verify_original
from scripts.gpu02_root_opd_and_v2_chain import BIN, GPUS, idle, lock_path
from scripts.musique_frontier_pi_watcher import stat_start
from w2s.adopd_v6.ipc import Client
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

RUN = ROOT / 'runs/alfworld_640k_2seed_20261209'
RESUME = 'adopd_s0_resumed'
ROOT0, ROOT1 = 'root_grpo_s0', 'root_grpo_s1'
TEACHER, STUDENT, SUPERVISOR = 19156, 17803, 17632
STARTS = {17632: 314699089, 19156: 314708634, 17803: 314699493,
          12091: 318868771, 12092: 318868772}
ROLES = {
    RESUME: (2, 'alf640k-opd-s0', 'adopd_8b_s0_full_long_gpu02'),
    ROOT0: (0, 'alf640k-rl-s0', 'grpo_8b_s0_full_long_gpu02'),
    ROOT1: (2, 'alf640k-rl-s1', 'grpo_8b_s1_full_long_gpu02'),
}
POLL = .1


def alive(pid):
    try:
        start = stat_start(Path(f'/proc/{pid}/stat'))
    except FileNotFoundError:
        return False
    require(start is None or start == STARTS[pid], f'Protected PID {pid} changed identity')
    return start is not None


def check_stop():
    if (RUN / 'STOP').exists() or (RUN / 'resume_s0.STOP').exists():
        raise InterruptedError('STOP')


def wait_until(predicate, timeout=None):
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        check_stop()
        value = predicate()
        if value:
            return value
        require(deadline is None or time.monotonic() < deadline, 'Timed out waiting for handoff condition')
        time.sleep(POLL)


def no_prior_stage2():
    workers = read(RUN / 'status.json').get('workers', {})
    require(not any(role in workers for role in (ROOT0, ROOT1)), 'Original supervisor already started Stage 2')
    require(not any((RUN / role / name).exists() for role in (ROOT0, ROOT1)
                    for name in ('model.ready', 'forests.jsonl', 'summary.json')),
            'Stage 2 output already exists')


def verify(role):
    verify_original(role)
    if role == ROOT0:
        expected = read(RUN / RESUME / 'summary.json')['task_ids']
        actual = read(RUN / ROOT0 / 'summary.json')['task_ids']
        n = min(len(expected), len(actual))
        require(expected[:n] == actual[:n], 'Resumed s0 and root s0 task streams differ')


def colocate_ready(nv):
    require(alive(TEACHER) and gpu_apps(nv, 0)[1].keys() == {TEACHER}, 'Live teacher ownership changed')
    handle, apps = gpu_apps(nv, 2)
    expected = {STUDENT} if alive(STUDENT) else set()
    require(apps.keys() == expected, 'Foreign compute process on GPU 2 before resume')
    require(nv.nvmlDeviceGetMemoryInfo(handle).free // 2**20 >= 40_000, 'GPU 2 lacks resume headroom')


@contextmanager
def lease(nv, role):
    import fcntl

    gpu = ROLES[role][0]
    path = RUN / 'locks/adopd_s0_resumed.lock' if role == RESUME else lock_path(GPUS[gpu])
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
    try:
        if role == RESUME:
            colocate_ready(nv)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            colocate_ready(nv)
        else:
            def acquire():
                if not idle(nv, gpu):
                    return False
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
                if idle(nv, gpu):
                    return True
                fcntl.flock(fd, fcntl.LOCK_UN)
                return False
            wait_until(acquire, 10)
        check_stop()
        yield fd
    finally:
        os.close(fd)


def launch(role, fd):
    gpu, alias, title = ROLES[role]
    require(gpu in {0, 2}, 'GPU outside the approved set')
    executable = str(BIN / alias)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPUS[gpu], GPU02_LOCK_FD=str(fd), __PYVENV_LAUNCHER__=executable)
    logfile = 'adopd_s0_resumed.log' if role == RESUME else f'resume_s0_{role}.log'
    with (RUN / logfile).open('xb') as log:
        return subprocess.Popen([title, '-B', '-u', __file__, '--worker', role], executable=executable,
            env=env, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def worker(role, cfg):
    import fcntl

    gpu, alias, title = ROLES[role]
    process_title(alias, title)
    fd = int(os.environ['GPU02_LOCK_FD'])
    path = RUN / 'locks/adopd_s0_resumed.lock' if role == RESUME else lock_path(GPUS[gpu])
    require(os.environ['CUDA_VISIBLE_DEVICES'] == GPUS[gpu] and os.path.samestat(os.fstat(fd), path.stat()),
            'Worker GPU UUID or inherited lock mismatch')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check_stop()
    import w2s.adopd_v6.student as student

    # The new stop file applies only to workers owned by this supervisor.
    original_stop = student.stop
    def cooperative_stop(run):
        check_stop()
        original_stop(run)
    student.stop = cooperative_stop
    output = RUN / role
    output.mkdir(exist_ok=role != RESUME)
    student.run_full_alfworld(ROOT, RUN, output, cfg['contract'],
        cfg['seeds'][0 if role in (RESUME, ROOT0) else 1],
        client_name='alfworld_s0' if role == RESUME else None,
        heavy_lock_path=RUN / 'locks/gpu2_heavy.lock' if role == RESUME else None,
        resume_from=RUN / 'adopd_s0' if role == RESUME else None)


def loaded(nv, role, child):
    require(child.poll() is None, f'{role} exited before loading')
    _, apps = gpu_apps(nv, ROLES[role][0])
    expected = {child.pid}
    if role == RESUME and alive(STUDENT):
        expected.add(STUDENT)
    require(apps.keys() <= expected, 'Foreign compute process appeared during worker loading')
    return apps.get(child.pid, 0) >= 15_000 and (RUN / role / 'model.ready').is_file()


def supervise(nv, cfg):
    status = dict(pid=os.getpid(), retry=False, git_commit_sha=cfg['git_commit_sha'],
                  workers={}, results={}, handoffs={}, protected_start_ticks=STARTS)
    processes = {}
    def write(phase):
        dump(RUN / 'resume_s0_status.json', dict(status, phase=phase, at=now()))

    def start(role):
        observed = time.monotonic()
        with lease(nv, role) as fd:
            eligible = time.monotonic()
            child = processes[role] = launch(role, fd)
        status['workers'][role] = dict(pid=child.pid, gpu=ROLES[role][0], uuid=GPUS[ROLES[role][0]],
                                      title=ROLES[role][2], started_beijing=now())
        status['handoffs'][role] = dict(exit_observed_to_spawn_ms=round((time.monotonic() - observed) * 1000, 2),
                                       eligible_to_spawn_ms=round((time.monotonic() - eligible) * 1000, 2))
        write(f'loading_{role}')
        return child

    def reap(role):
        child = processes[role]
        rc = child.poll()
        if rc is None:
            return False
        if role not in status['results']:
            result = status['results'][role] = dict(exit_code=rc, at=now())
            try:
                require(rc == 0, f'{role} exited {rc}')
                verify(role)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                result['error'] = str(exc)
            write('waiting_stage1_exit')
        return True

    write('checking_colocation')
    try:
        require(all(alive(pid) for pid in STARTS if pid != STUDENT), 'Protected process exited before launch')
        no_prior_stage2()
        child = start(RESUME)
        wait_until(lambda: loaded(nv, RESUME, child), 600)
        write('stage1_resumed')
        def stage1_exited():
            no_prior_stage2()
            require(alive(TEACHER), 'Teacher exited before resumed arm completed')
            settled = reap(RESUME)
            return settled and not alive(STUDENT) and not alive(SUPERVISOR)
        wait_until(stage1_exited)
        require('error' not in status['results'][RESUME], 'Resume failed, retry=false')
        verify('adopd_s1')
        no_prior_stage2()
        child = start(ROOT1)
        wait_until(lambda: loaded(nv, ROOT1, child), 600)
        require(alive(TEACHER) and gpu_apps(nv, 0)[1].keys() == {TEACHER}, 'Teacher changed before Stage 2 DONE')
        write('releasing_stage2_gpu0')
        Client(RUN / 'ipc/t.sock', cfg['contract'], 'supervisor').done()
        wait_until(lambda: not alive(TEACHER), 15)
        start(ROOT0)
        write('stage2_training')
        wait_until(lambda: all([reap(ROOT0), reap(ROOT1)]))
        write('finished_with_failures' if any('error' in result for result in status['results'].values()) else 'completed')
    except InterruptedError:
        write('stopped')
    except BaseException as exc:
        status['error'] = repr(exc)
        write('failed')
        raise


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=ROLES)
    args = parser.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases/alfworld_640k_2seed_20261209_r02'
            and RUN.resolve() == RUN and set(GPUS) == {0, 2}, 'Wrong host, release, GPU set or run path')
    cfg = read(RELEASE / 'resume_s0_launch.json')
    require(cfg['retry'] is False and cfg['protected_start_ticks'] == {str(k): v for k, v in STARTS.items()},
            'Resume configuration or protected identities changed')
    if args.worker:
        worker(args.worker, cfg)
        return
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Supervisor must be CPU-only')
    with (RUN / 'locks/resume_s0_supervisor.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (RUN / 'resume_s0_status.json').exists(), 'Resume already launched, retry=false')
        check_stop()
        import pynvml as nv

        nv.nvmlInit()
        try:
            supervise(nv, cfg)
        finally:
            nv.nvmlShutdown()


if __name__ == '__main__':
    main()
