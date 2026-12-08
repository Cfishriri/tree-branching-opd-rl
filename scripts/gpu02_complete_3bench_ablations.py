"""Complete the ADOPD-V6 matrix using only physical GPUs 0 and 2."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.adopd_v6_chain import health
from scripts.gpu02_root_opd_and_v2_chain import BIN, GPUS, HANDOFF, POLL, REFERENCE, idle, lock_path
from scripts.musique_frontier_pi_watcher import stat_start
from w2s.adopd_v6.ipc import Client
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

RUN = ROOT / 'runs/gpu02_3bench_ablations_20261208'
PRIOR_RUN = ROOT / 'runs/musique_v2_gpu02_r02_20261208'
PRIOR_PIDS = {62105: 313758991, 46084: 312790314}
TEACHER = 'teacher32b'
FIRST = 'musique_opsd_8b_priv'
LAST = 'scienceworld_opsd_8b_priv'
ARMS = {
    FIRST: ('musique', 'self_frozen', True, 'disagreement'),
    'scienceworld_32b_nopriv': ('scienceworld', 'remote', False, 'disagreement'),
    'scienceworld_root_opd': ('scienceworld', 'remote', True, 'root'),
    'musique_root_opd': ('musique', 'remote', True, 'root'),
    LAST: ('scienceworld', 'self_frozen', True, 'disagreement'),
}
REMOTE = tuple(role for role, cfg in ARMS.items() if cfg[1] == 'remote')
ALIASES = dict(zip(ARMS, ('opsd-8b-msq', 'adopd-np-sci', 'root-opd-sci', 'root-opd-msq', 'opsd-8b-sci')),
               teacher32b='adopd-32b-tchr')


def stopped():
    return (RUN / 'STOP').exists()


def prior_exited():
    for pid, expected in PRIOR_PIDS.items():
        try:
            if stat_start(Path(f'/proc/{pid}/stat')) == expected:
                return False
        except FileNotFoundError:
            continue
    status = read(PRIOR_RUN / 'status.json')
    require(status['pid'] == 46084 and status['phase'] in ('completed', 'finished_with_gates') and
            status['workers']['G1_PR']['pid'] == 62105 and status['results']['G1_PR']['exit_code'] == 0 and
            not status['results']['G1_PR'].get('error'), 'r02 G1_PR did not finish cleanly')
    return True


def allowed_gpus(role):
    return (0,) if role == TEACHER else (0, 2) if role == LAST else (2,)


def launch(nv, role, gpu):
    import fcntl

    require(gpu in allowed_gpus(role), f'Unexpected GPU {gpu} for {role}')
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
        alias = ALIASES[role]
        executable = str(BIN / alias)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, GPU02_LOCK_FD=str(fd), __PYVENV_LAUNCHER__=executable)
        with (RUN / f'{role}.log').open('xb') as log:
            return subprocess.Popen([alias, '-B', '-u', __file__, '--worker', role], executable=executable,
                                    env=env, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
    finally:
        os.close(fd)


def worker(role, contract):
    import fcntl

    alias = ALIASES[role]
    process_title(alias, 'adopd_32b_tchr_gpu02' if role == TEACHER else role)
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    fd = int(os.environ['GPU02_LOCK_FD'])
    require(uuid in {GPUS[gpu] for gpu in allowed_gpus(role)} and
            os.path.samestat(os.fstat(fd), lock_path(uuid).stat()), f'Wrong CUDA UUID or inherited lock for {role}')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if stopped():
        raise InterruptedError('STOP')
    if role == TEACHER:
        from w2s.adopd_v6.teacher import run_teacher
        run_teacher(RUN / TEACHER, contract, expected_clients=('supervisor',))
        return
    from w2s.adopd_v6.student import run_student
    name, mode, privileged, fork_mode = ARMS[role]
    run_student(ROOT, RUN / role, name, contract, privileged=privileged, arms=('adopd_grpo',),
                initial_from=REFERENCE / name, teacher_mode=mode, fork_mode=fork_mode,
                notify_teacher_done=False, teacher_run=RUN / TEACHER if mode == 'remote' else None)


def verify(role):
    name = ARMS[role][0]
    run = RUN / role / name
    output = run / 'adopd_grpo'
    summary = read(output / 'summary.json')
    with (output / 'final.jsonl').open(encoding='utf-8') as lines:
        rows = [json.loads(line) for line in lines]
    panel = read(run / 'panels.json')['final']
    count = 400 if name == 'musique' else 100
    require((run / 'complete.json').is_file() and read(output / 'update8.json')['pass_gate'] and
            summary['train_gen_tokens'] == 160_000 and summary['final_count'] == len(rows) == count and
            [row['task_id'] for row in rows] == panel and all(row['mark'] == 160_000 for row in rows),
            f'{role} budget, Update-8, or blind evaluation incomplete')


def supervise(nv, cfg):
    workers, results, active, deadlines = {}, {}, {}, {}
    teacher_run = RUN / TEACHER
    teacher_healthy, sent_done, stop_teacher_at = False, False, None

    def write(phase):
        dump(RUN / 'status.json', dict(pid=os.getpid(), phase=phase, at=now(), workers=workers, results=results,
             teacher_healthy=teacher_healthy, git_commit_sha=cfg['git_commit_sha'], retry=False))

    def start(role):
        deadline = deadlines.setdefault(role, time.monotonic() + HANDOFF)
        try:
            for gpu in allowed_gpus(role):
                if any(workers[other]['gpu'] == gpu for other in active):
                    continue
                if child := launch(nv, role, gpu):
                    active[role] = child
                    workers[role] = dict(pid=child.pid, gpu=gpu, uuid=GPUS[gpu], started_beijing=now())
                    write('running')
                    return
            if time.monotonic() < deadline:
                return
            error = 'No eligible GPU in the 10-second admission window'
        except (OSError, RuntimeError) as exc:
            error = repr(exc)
        results[role] = dict(error=error, at=now())
        write('running')

    write('starting')
    while True:
        for role, child in list(active.items()):
            if (rc := child.poll()) is None:
                continue
            del active[role]
            result = results.setdefault(role, dict(at=now()))
            result['exit_code'] = rc
            try:
                require(rc == 0, f'{role} exited {rc}')
                if role == TEACHER:
                    require(sent_done, 'Teacher exited before supervisor DONE')
                else:
                    verify(role)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                result.setdefault('error', str(exc))
            write('running')

        pending_remote = next((role for role in REMOTE if role not in results), None)
        if not stopped():
            if FIRST not in workers and FIRST not in results:
                start(FIRST)
            if TEACHER not in workers and TEACHER not in results:
                try:
                    if prior_exited():
                        start(TEACHER)
                except (OSError, ValueError, KeyError, RuntimeError) as exc:
                    results[TEACHER] = dict(error=str(exc), at=now())
                    write('running')
            if FIRST in results and teacher_healthy and TEACHER in active and pending_remote and pending_remote not in active:
                start(pending_remote)

        if TEACHER in active and not sent_done and stop_teacher_at is None:
            child = active[TEACHER]
            try:
                if stopped() or pending_remote is None:
                    if not any(role in active for role in REMOTE):
                        if (teacher_run / 'ipc/t.sock').is_socket():
                            Client(teacher_run / 'ipc/t.sock', cfg['contract'], 'supervisor').done()
                            sent_done = True
                        else:
                            child.terminate()
                        stop_teacher_at = time.monotonic() + HANDOFF
                elif not teacher_healthy and (teacher_run / 'teacher.ready').is_file():
                    health(teacher_run, cfg)
                    teacher_healthy = True
                    write('running')
            except (EOFError, OSError, RuntimeError, ValueError) as exc:
                results[TEACHER] = dict(error=repr(exc), at=now())
                child.terminate()
                stop_teacher_at = time.monotonic() + HANDOFF
                write('running')
        if TEACHER in active and stop_teacher_at is not None and time.monotonic() >= stop_teacher_at:
            active[TEACHER].kill()

        if TEACHER in results and TEACHER not in active:
            for role in REMOTE:
                if role not in active:
                    results.setdefault(role, dict(error='Shared teacher is unavailable', at=now()))
            if not stopped() and FIRST in results and not any(role in active for role in REMOTE) and LAST not in workers and LAST not in results:
                start(LAST)
        if not active and (stopped() or LAST in results):
            break
        time.sleep(POLL)
    write('stopped' if stopped() else 'finished_with_failures' if any('error' in row for row in results.values()) else 'completed')


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=ALIASES)
    args = parser.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases/gpu02_3bench_ablations_20261208_r01'
            and RUN.resolve() == RUN and set(GPUS) == {0, 2}, 'Wrong host, topology, or release/run path')
    cfg = read(RUN / 'launch.json')
    if args.worker:
        worker(args.worker, cfg['contract'])
        return
    import pynvml as nv

    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Supervisor must be CPU-only')
    with (RUN / 'supervisor.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not stopped() and not (RUN / 'status.json').exists() and cfg['retry'] is False,
                'Run is stopped, already used, or not staged')
        nv.nvmlInit()
        try:
            supervise(nv, cfg)
        finally:
            nv.nvmlShutdown()


if __name__ == '__main__':
    main()
