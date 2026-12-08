"""Run the approved staggered ALFWorld two-seed experiment on GPUs 0 and 2."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.adopd_v6_chain import health
from scripts.gpu02_root_opd_and_v2_chain import BIN, GPUS, HANDOFF, POLL, idle, lock_path
from scripts.musique_frontier_pi_watcher import pidfd_api, stat_start
from w2s.adopd_v6.ipc import Client, SEED_CLIENTS
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

RUN = ROOT / 'runs/alfworld_640k_2seed_20261209'
OLD = ROOT / 'runs/gpu02_3bench_ablations_20261208'
OLD_DISPATCHER, OLD_TEACHER, OLD_STUDENT = 5092, 22059, 38053
OLD_STARTS = {OLD_DISPATCHER: 313856639, OLD_TEACHER: 314067266, OLD_STUDENT: 314273675}
TEACHER = 'teacher'
DUAL = ('adopd_s0', 'adopd_s1')
ROOT0, ROOT1 = 'root_grpo_s0', 'root_grpo_s1'
ROLES = {
    TEACHER: (0, 'alf640k-tchr', 'adopd_32b_tchr_full_long_gpu02'),
    DUAL[0]: (2, 'alf640k-opd-s0', 'adopd_8b_s0_full_long_gpu02'),
    DUAL[1]: (2, 'alf640k-opd-s1', 'adopd_8b_s1_full_long_gpu02'),
    ROOT0: (0, 'alf640k-rl-s0', 'grpo_8b_s0_full_long_gpu02'),
    ROOT1: (2, 'alf640k-rl-s1', 'grpo_8b_s1_full_long_gpu02'),
}
DUAL_MIB, ROOT_MIB = 30_000, 15_000


def old_alive(pid):
    try:
        start = stat_start(Path(f'/proc/{pid}/stat'))
    except FileNotFoundError:
        return False
    require(start is None or start == OLD_STARTS[pid], f'Original PID {pid} changed identity')
    return start is not None


def check_stop():
    if (RUN / 'STOP').exists():
        raise InterruptedError('STOP')


def gpu_apps(nv, gpu):
    handle = nv.nvmlDeviceGetHandleByUUID(GPUS[gpu])
    require(nv.nvmlDeviceGetIndex(handle) == gpu, 'GPU UUID/index mismatch')
    return handle, {app.pid: app.usedGpuMemory // 2**20 for app in nv.nvmlDeviceGetComputeRunningProcesses(handle)}


def wait_until(predicate, timeout=None):
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        check_stop()
        value = predicate()
        if value:
            return value
        require(deadline is None or time.monotonic() < deadline, 'Timed out waiting for handoff condition')
        time.sleep(POLL)


def freeze_old(nv):
    open_fd, send = pidfd_api()
    require(open_fd is not None and send is not None, 'Linux pidfd signaling unavailable')
    old_status = read(OLD / 'status.json')
    require(old_status['pid'] == OLD_DISPATCHER and old_status['workers']['teacher32b']['pid'] == OLD_TEACHER and
            old_status['workers']['scienceworld_32b_nopriv']['pid'] == OLD_STUDENT and
            gpu_apps(nv, 0)[1].keys() == {OLD_TEACHER} and gpu_apps(nv, 2)[1].keys() == {OLD_STUDENT},
            'Prior queue ownership or GPU assignments changed')
    old_stop = OLD / 'STOP'
    arm_stop = OLD / 'scienceworld_32b_nopriv/STOP'
    backup = arm_stop.with_name('STOP.r01-parent-link')
    require(not os.path.lexists(old_stop) and not os.path.lexists(backup) and
            arm_stop.is_symlink() and os.readlink(arm_stop) == '../STOP', 'Prior STOP layout changed')
    require(old_alive(OLD_DISPATCHER), 'Prior dispatcher already exited')
    fd = open_fd(OLD_DISPATCHER)
    paused = False
    try:
        require(old_alive(OLD_DISPATCHER), 'Prior dispatcher exited during PID pinning')
        send(fd, signal.SIGSTOP)
        paused = True
        def dispatcher_paused():
            fields = Path(f'/proc/{OLD_DISPATCHER}/stat').read_bytes().rsplit(b')', 1)[1].split()
            return fields[0] in (b'T', b't')
        wait_until(dispatcher_paused, 3)
        # Detach the arm's linked STOP before setting the old queue-wide STOP.
        arm_stop.rename(backup)
        old_stop.touch(exist_ok=False)
        send(fd, signal.SIGTERM)
        send(fd, signal.SIGCONT)
        paused = False
        wait_until(lambda: not old_alive(OLD_DISPATCHER), 5)
    finally:
        if paused:
            if old_stop.exists():
                send(fd, signal.SIGTERM)
            elif backup.is_symlink() and not os.path.lexists(arm_stop):
                backup.rename(arm_stop)
            send(fd, signal.SIGCONT)
        os.close(fd)
    require(old_alive(OLD_TEACHER) and old_alive(OLD_STUDENT) and
            gpu_apps(nv, 0)[1].keys() == {OLD_TEACHER} and gpu_apps(nv, 2)[1].keys() == {OLD_STUDENT},
            'Both old GPU workers must survive dispatcher freeze')
    dump(RUN / 'prior_frozen.json', dict(at=now(), gpu0_pid=OLD_TEACHER, gpu2_pid=OLD_STUDENT,
         old_supervisor_pid=OLD_DISPATCHER, preserved_stop_link=str(backup)))


@contextmanager
def gpu_lease(nv, gpu):
    import fcntl

    path = lock_path(GPUS[gpu])
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
    try:
        def acquire_idle():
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
        wait_until(acquire_idle, HANDOFF)
        yield fd
    finally:
        os.close(fd)


def launch(role, fd):
    gpu, alias, title = ROLES[role]
    executable = str(BIN / alias)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPUS[gpu], GPU02_LOCK_FD=str(fd), __PYVENV_LAUNCHER__=executable)
    with (RUN / f'{role}.log').open('xb') as log:
        return subprocess.Popen([title, '-B', '-u', __file__, '--worker', role], executable=executable,
                                env=env, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)


def worker(role, cfg):
    import fcntl

    gpu, alias, title = ROLES[role]
    process_title(alias, title)
    uuid = GPUS[gpu]
    fd = int(os.environ['GPU02_LOCK_FD'])
    require(os.environ['CUDA_VISIBLE_DEVICES'] == uuid and os.path.samestat(os.fstat(fd), lock_path(uuid).stat()),
            f'Unexpected GPU or lock for {role}')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check_stop()
    if role == TEACHER:
        from w2s.adopd_v6.teacher import run_teacher
        run_teacher(RUN, cfg['contract'], expected_clients=('supervisor',), forward_clients=SEED_CLIENTS)
        return
    from w2s.adopd_v6.student import run_full_alfworld
    index = int(role[-1])
    dual = role in DUAL
    run_full_alfworld(ROOT, RUN, RUN / role, cfg['contract'], cfg['seeds'][index],
                      client_name=SEED_CLIENTS[index] if dual else None,
                      heavy_lock_path=RUN / 'locks/gpu2_heavy.lock' if dual else None)


def loaded(nv, roles, processes, threshold):
    expected = {processes[role].pid for role in roles}
    require(all(processes[role].poll() is None for role in roles), 'GPU 2 successor exited before loading gate')
    handle, apps = gpu_apps(nv, 2)
    require(apps.keys() <= expected, 'Foreign compute process on GPU 2 during successor loading')
    if (apps.keys() == expected and sum(apps.values()) >= threshold and
            all((RUN / role / 'model.ready').is_file() for role in roles)):
        mem = nv.nvmlDeviceGetMemoryInfo(handle)
        return dict(process_mib=apps, used_mib=mem.used // 2**20,
                    util=nv.nvmlDeviceGetUtilizationRates(handle).gpu, at=now())
    return None


def verify(role):
    summary = read(RUN / role / 'summary.json')
    require(summary['train_gen_tokens'] == 640_000 and summary['completed_milestones'] == [160000, 320000, 480000, 640000]
            and summary['final_counts'] == {'valid_seen': 140, 'valid_unseen': 134}, f'{role} delivery incomplete')
    other = RUN / (f'adopd_s{role[-1]}' if role.startswith('root_grpo') else f'root_grpo_s{role[-1]}') / 'summary.json'
    if other.is_file():
        paired = read(other)['task_ids']
        n = min(len(paired), len(summary['task_ids']))
        require(paired[:n] == summary['task_ids'][:n], f'{role} diverged from the paired seed task stream')


def supervise(nv, cfg):
    processes = {}
    workers, results, handoffs = {}, {}, {}
    status = dict(pid=os.getpid(), workers=workers, results=results, handoffs=handoffs, teacher_healthy=False,
                  retry=False, git_commit_sha=cfg['git_commit_sha'])

    def write(phase):
        dump(RUN / 'status.json', dict(status, phase=phase, at=now()))

    def start(gpu, roles, label):
        detected = time.monotonic()
        with gpu_lease(nv, gpu) as fd:
            eligible = time.monotonic()
            for role in roles:
                require(ROLES[role][0] == gpu, 'Role is outside the GPU lease')
                try:
                    child = processes[role] = launch(role, fd)
                except OSError as exc:
                    results[role] = dict(error=repr(exc), at=now())
                    continue
                workers[role] = dict(pid=child.pid, gpu=gpu, uuid=GPUS[gpu], title=ROLES[role][2], started_beijing=now())
                handoffs[role] = dict(step=label, exit_observed_to_spawn_ms=round((time.monotonic() - detected) * 1000, 2),
                                     eligible_to_spawn_ms=round((time.monotonic() - eligible) * 1000, 2))
        write(label)

    def reap(roles):
        for role in roles:
            if role in results:
                continue
            child = processes[role]
            if (rc := child.poll()) is None:
                continue
            result = results[role] = dict(exit_code=rc, at=now())
            try:
                require(rc == 0, f'{role} exited {rc}')
                verify(role)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                result['error'] = str(exc)
        return all(role in results for role in roles)

    def drain_teacher(path, contract):
        Client(path / 'ipc/t.sock', contract, 'supervisor').done()

    write('waiting_old_gpu2')
    try:
        require((RUN / 'prior_frozen.json').is_file() and not old_alive(OLD_DISPATCHER) and
                old_alive(OLD_TEACHER) and old_alive(OLD_STUDENT), 'Prior dispatcher freeze is incomplete')
        check_stop()
        (OLD / 'scienceworld_32b_nopriv/STOP').touch(exist_ok=False)
        wait_until(lambda: not old_alive(OLD_STUDENT), 360)
        require(old_alive(OLD_TEACHER), 'Old GPU 0 teacher exited ahead of GPU 2 loading')
        start(2, DUAL, 'loading_dual_students')
        require(all(role in processes for role in DUAL), 'Could not start both GPU 2 students')
        handoffs['initial_gpu2_load'] = wait_until(lambda: loaded(nv, DUAL, processes, DUAL_MIB), 600)
        require(old_alive(OLD_TEACHER) and gpu_apps(nv, 0)[1].keys() == {OLD_TEACHER},
                'Old GPU 0 teacher changed before DONE')
        write('releasing_old_gpu0')
        drain_teacher(OLD / 'teacher32b', read(OLD / 'launch.json')['contract'])
        wait_until(lambda: not old_alive(OLD_TEACHER), 15)
        start(0, (TEACHER,), 'loading_teacher')
        require(TEACHER in processes, 'Could not start the new GPU 0 teacher')

        def teacher_ready():
            require(processes[TEACHER].poll() is None, 'Teacher exited during loading')
            return (RUN / 'teacher.ready').is_file()

        wait_until(teacher_ready, 600)
        health(RUN, cfg)
        status['teacher_healthy'] = True
        write('stage1_training')

        def stage1_settled():
            require(processes[TEACHER].poll() is None, 'Teacher exited during Stage 1')
            return reap(DUAL)

        wait_until(stage1_settled)
        start(2, (ROOT1,), 'loading_root_s1')
        require(ROOT1 in processes, 'Could not start the GPU 2 control')
        handoffs['stage2_gpu2_load'] = wait_until(lambda: loaded(nv, (ROOT1,), processes, ROOT_MIB), 600)
        require(processes[TEACHER].poll() is None and gpu_apps(nv, 0)[1].keys() == {processes[TEACHER].pid},
                'New GPU 0 teacher changed before DONE')
        write('releasing_stage2_gpu0')
        drain_teacher(RUN, cfg['contract'])
        wait_until(lambda: processes[TEACHER].poll() is not None, 15)
        status['teacher_healthy'] = False
        results[TEACHER] = dict(exit_code=processes[TEACHER].returncode, at=now())
        start(0, (ROOT0,), 'stage2_training')
        wait_until(lambda: reap((ROOT0, ROOT1)))
        write('finished_with_failures' if any('error' in result for result in results.values()) else 'completed')
    except InterruptedError:
        # The run STOP is cooperative for students; the newly owned teacher exits after they drain.
        for role, child in processes.items():
            if role != TEACHER:
                child.wait()
        if TEACHER in processes and processes[TEACHER].poll() is None:
            if (RUN / 'ipc/t.sock').is_socket():
                drain_teacher(RUN, cfg['contract'])
            else:
                processes[TEACHER].terminate()
        write('stopped')
    except BaseException as exc:
        status['error'] = repr(exc)
        write('failed')
        raise


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--freeze-old', action='store_true')
    group.add_argument('--worker', choices=ROLES)
    args = parser.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases/alfworld_640k_2seed_20261209_r01'
            and RUN.resolve() == RUN and OLD.resolve() == OLD and set(GPUS) == {0, 2}, 'Wrong host or run paths')
    cfg = read(RUN / 'launch.json')
    if args.worker:
        worker(args.worker, cfg)
        return
    import pynvml as nv

    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Supervisor must be CPU-only')
    with (RUN / 'supervisor.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (RUN / 'status.json').exists() and cfg['retry'] is False, 'Run already launched')
        check_stop()
        nv.nvmlInit()
        try:
            if args.freeze_old:
                freeze_old(nv)
            else:
                supervise(nv, cfg)
        finally:
            nv.nvmlShutdown()


if __name__ == '__main__':
    main()
