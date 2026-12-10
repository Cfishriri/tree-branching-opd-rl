"""Finish the 4 remaining ADOPD-V6 3-benchmark ablations on two idle physical GPUs (default GPU 1 teacher, GPU 3 student)."""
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
from w2s.adopd_v6.ipc import Client
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

RUN = ROOT / 'runs/gpu13_3bench_ablations_20261210_r02'
RELEASE_NAME = 'gpu13_3bench_ablations_20261210_r02'
TMP = ROOT / 'tmp' / RUN.name
BIN = ROOT / '.venv-agentic/bin'
REFERENCE = ROOT / 'runs/adopd_v6_qwen3_32b_bf16_to_8b_3bench'
HANDOFF = 15.0
POLL = 0.25
IDLE_MAX_USED_BYTES = 2048 * 2**20

TEACHER = 'teacher32b'
LAST = 'scienceworld_opsd_8b_priv'
ARMS = {
    'scienceworld_32b_nopriv': ('scienceworld', 'remote', False, 'disagreement'),
    'scienceworld_root_opd': ('scienceworld', 'remote', True, 'root'),
    'musique_root_opd': ('musique', 'remote', True, 'root'),
    LAST: ('scienceworld', 'self_frozen', True, 'disagreement'),
}
REMOTE = tuple(role for role, cfg in ARMS.items() if cfg[1] == 'remote')
ALIASES = {
    'teacher32b': 'adopd-32b-tchr',
    'scienceworld_32b_nopriv': 'adopd-np-sci',
    'scienceworld_root_opd': 'root-opd-sci',
    'musique_root_opd': 'root-opd-msq',
    'scienceworld_opsd_8b_priv': 'opsd-8b-sci',
}


def stopped():
    return (RUN / 'STOP').exists()


def lock_path(uuid):
    return ROOT / 'deployment/locks' / f'{uuid}.lock'


def gpu_snapshot(nv, gpu):
    handle = nv.nvmlDeviceGetHandleByIndex(gpu)
    uuid = nv.nvmlDeviceGetUUID(handle)
    uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
    require(nv.nvmlDeviceGetIndex(handle) == gpu and uuid.startswith('GPU-'), 'GPU identity mismatch')
    pids = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)]
    used = nv.nvmlDeviceGetMemoryInfo(handle).used
    return dict(gpu=gpu, uuid=uuid, pids=pids, used=used)


def is_idle(nv, gpu):
    snap = gpu_snapshot(nv, gpu)
    return (not snap['pids']) and snap['used'] <= IDLE_MAX_USED_BYTES, snap


def launch(nv, role, gpu, uuid):
    import fcntl

    ok, snap = is_idle(nv, gpu)
    if stopped() or not ok or snap['uuid'] != uuid:
        return None
    lpath = lock_path(uuid)
    lpath.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lpath, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        ok2, snap2 = is_idle(nv, gpu)
        if stopped() or not ok2 or snap2['uuid'] != uuid:
            return None
        scratch = TMP / role
        scratch.mkdir(parents=True, exist_ok=True)
        alias = ALIASES[role]
        cand = BIN / alias
        executable = str(cand if cand.exists() else Path(sys.executable))
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=uuid,
            GPU_LOCK_FD=str(fd),
            ABLATION_GPU=str(gpu),
            TMPDIR=str(scratch),
            TMP=str(scratch),
            TEMP=str(scratch),
            HF_HOME=str(ROOT / 'cache/huggingface'),
            XDG_CACHE_HOME=str(ROOT / 'cache'),
            TORCH_HOME=str(ROOT / 'cache/torch'),
            __PYVENV_LAUNCHER__=executable,
        )
        with (RUN / f'{role}.log').open('xb') as log:
            return subprocess.Popen(
                [alias, '-B', '-u', str(Path(__file__).resolve()), '--worker', role],
                executable=executable,
                env=env,
                pass_fds=(fd,),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    finally:
        os.close(fd)


def worker(role, cfg):
    import fcntl

    alias = ALIASES[role]
    process_title(alias, 'adopd_32b_tchr_rem' if role == TEACHER else role)
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    gpu = int(os.environ['ABLATION_GPU'])
    fd = int(os.environ['GPU_LOCK_FD'])
    require(cfg['uuids'].get(str(gpu)) == uuid and
            os.path.samestat(os.fstat(fd), lock_path(uuid).stat()),
            f'Wrong CUDA UUID or inherited lock for {role}')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if stopped():
        raise InterruptedError('STOP')
    contract = cfg['contract']
    if role == TEACHER:
        from w2s.adopd_v6.teacher import run_teacher
        (RUN / TEACHER).mkdir(parents=True, exist_ok=True)
        run_teacher(RUN / TEACHER, contract, expected_clients=('supervisor',))
        return
    from w2s.adopd_v6.student import run_student
    name, mode, privileged, fork_mode = ARMS[role]
    (RUN / role).mkdir(parents=True, exist_ok=True)
    run_student(
        ROOT,
        RUN / role,
        name,
        contract,
        privileged=privileged,
        arms=('adopd_grpo',),
        initial_from=REFERENCE / name,
        teacher_mode=mode,
        fork_mode=fork_mode,
        notify_teacher_done=False,
        teacher_run=RUN / TEACHER if mode == 'remote' else None,
    )


def verify(role):
    name = ARMS[role][0]
    run_dir = RUN / role / name
    output = run_dir / 'adopd_grpo'
    summary = read(output / 'summary.json')
    with (output / 'final.jsonl').open(encoding='utf-8') as lines:
        rows = [json.loads(line) for line in lines]
    panel = read(run_dir / 'panels.json')['final']
    count = 400 if name == 'musique' else 100
    require(
        (run_dir / 'complete.json').is_file()
        and summary['train_gen_tokens'] == 160_000
        and summary['final_count'] == len(rows) == count
        and [row['task_id'] for row in rows] == panel
        and all(row['mark'] == 160_000 for row in rows),
        f'{role} budget or blind evaluation incomplete',
    )


def supervise(nv, cfg):
    teacher_gpu = int(cfg['teacher_gpu'])
    student_gpu = int(cfg['student_gpu'])
    uuids = {int(k): v for k, v in cfg['uuids'].items()}
    workers, results, active, deadlines = {}, {}, {}, {}
    teacher_run = RUN / TEACHER
    teacher_healthy, sent_done, stop_teacher_at = False, False, None

    def write(phase):
        dump(RUN / 'status.json', dict(
            pid=os.getpid(), phase=phase, at=now(),
            teacher_gpu=teacher_gpu, student_gpu=student_gpu, uuids=cfg['uuids'],
            workers=workers, results=results, teacher_healthy=teacher_healthy,
            git_commit_sha=cfg['git_commit_sha'], retry=False,
        ))

    def start(role):
        deadline = deadlines.setdefault(role, time.monotonic() + HANDOFF)
        candidates = (teacher_gpu,) if role == TEACHER else (student_gpu, teacher_gpu) if role == LAST else (student_gpu,)
        try:
            for gpu in candidates:
                if any(workers[other]['gpu'] == gpu for other in active):
                    continue
                if child := launch(nv, role, gpu, uuids[gpu]):
                    active[role] = child
                    workers[role] = dict(pid=child.pid, gpu=gpu, uuid=uuids[gpu], started_beijing=now())
                    write('running')
                    return
            if time.monotonic() < deadline:
                return
            error = 'No eligible GPU in the 15-second admission window'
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
            if TEACHER not in workers and TEACHER not in results:
                start(TEACHER)
            # Start the first student immediately on student_gpu while teacher boots on teacher_gpu
            # (student waits cleanly on teacher.healthy while keeping student_gpu claimed!)
            if TEACHER in active and pending_remote and pending_remote not in active:
                if teacher_healthy or pending_remote == REMOTE[0]:
                    start(pending_remote)

        if stopped():
            for role in list(active):
                if role != TEACHER:
                    (RUN / role / 'STOP').touch(exist_ok=True)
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
            if not stopped() and not any(role in active for role in REMOTE) and LAST not in workers and LAST not in results:
                start(LAST)
        if not active and (stopped() or LAST in results):
            break
        time.sleep(POLL)
    write('stopped' if stopped() else 'finished_with_failures' if any('error' in row for row in results.values()) else 'completed')


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=tuple(ALIASES))
    args = parser.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / RELEASE_NAME,
            'Wrong host or release path')
    cfg = read(RUN / 'launch.json')
    if args.worker:
        worker(args.worker, cfg)
        return
    import pynvml as nv

    require(os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Supervisor must be CPU-only')
    RUN.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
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
