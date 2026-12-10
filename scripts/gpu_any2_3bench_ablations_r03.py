"""CPU-only dual-GPU fallback queue for the 4 remaining ADOPD-V6 3-benchmark ablations (r03)."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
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

RUN = ROOT / 'runs/3bench_ablations_20261210_r05'
RELEASE_NAME = '3bench_ablations_20261210_r05'
TMP = ROOT / 'tmp' / RUN.name
BIN = ROOT / '.venv-agentic/bin'
JDK_HOME = ROOT / 'tools/jdk'
REFERENCE = ROOT / 'runs/adopd_v6_qwen3_32b_bf16_to_8b_3bench/20261208_run06'
MANIFEST_SOURCE = REFERENCE / 'scienceworld_manifest.json'
EXPECTED_MANIFEST_SHA256 = 'd638395af674b23830129a5035659ab4a66d138ad0d41b880e053b73300d9d9a'
HANDOFF = 15.0
POLL = 0.25
IDLE_MAX_USED_BYTES = 2048 * 2**20
TERMINAL_PHASES = {'completed', 'failed', 'stopped', 'incomplete', 'finished_with_failures'}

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


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock_path(uuid):
    return ROOT / 'deployment/locks' / f'{uuid}.lock'


def proc_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        stat = Path(f'/proc/{pid}/stat').read_text(encoding='utf-8', errors='replace')
    except OSError:
        return False
    rparen = stat.rfind(')')
    if rparen < 0:
        return False
    fields = stat[rparen + 2:].split()
    return bool(fields) and fields[0] != 'Z'


def guarded_uuids(guard_run):
    if guard_run is None:
        return set()
    guard = Path(guard_run)
    status_path = guard / 'status.json'
    if not status_path.is_file():
        return set()
    try:
        st = read(status_path)
    except (OSError, json.JSONDecodeError):
        return set()
    if st.get('phase') in TERMINAL_PHASES:
        return set()
    if not proc_alive(st.get('pid')):
        return set()
    uuids = set()
    plan_path = guard / 'gpu_plan.json'
    if plan_path.is_file():
        try:
            plan = read(plan_path)
            uuids.update(plan.get('uuids', {}).values())
        except (OSError, json.JSONDecodeError):
            pass
    for worker_info in (st.get('workers') or {}).values():
        if isinstance(worker_info, dict) and worker_info.get('uuid'):
            uuids.add(worker_info['uuid'])
    return uuids


def snapshot(nv, gpu):
    handle = nv.nvmlDeviceGetHandleByIndex(gpu)
    uuid = nv.nvmlDeviceGetUUID(handle)
    uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
    require(nv.nvmlDeviceGetIndex(handle) == gpu and uuid.startswith('GPU-'), 'GPU identity mismatch')
    pids = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)]
    used = nv.nvmlDeviceGetMemoryInfo(handle).used
    return dict(gpu=gpu, uuid=uuid, pids=pids, used=used)


def idle(row):
    # A800 80GB NVML memory.used reports ~767 MiB driver/ECC baseline even when 0 compute PIDs exist.
    return (not row['pids']) and row['used'] <= IDLE_MAX_USED_BYTES


@contextmanager
def uuid_lock(uuid):
    import fcntl
    path = lock_path(uuid)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


@contextmanager
def admit(nv, requested, wait, guard_run=None):
    devices = list(range(nv.nvmlDeviceGetCount()))
    if requested:
        require(len(requested) == 2 and len(set(requested)) == 2 and all(i in devices for i in requested),
                'Requested two distinct valid GPU indices')
    while True:
        if stopped():
            raise InterruptedError('STOP')
        excluded = guarded_uuids(guard_run)
        first = {i: snapshot(nv, i) for i in devices}
        eligible = [i for i in devices if idle(first[i]) and first[i]['uuid'] not in excluded]
        pairs = [tuple(requested)] if requested else list(itertools.combinations(eligible, 2))
        for pair in pairs:
            if not all(idle(first[i]) and first[i]['uuid'] not in excluded for i in pair):
                continue
            with ExitStack() as locks:
                try:
                    fds = {i: locks.enter_context(uuid_lock(first[i]['uuid'])) for i in sorted(pair)}
                except BlockingIOError:
                    continue
                second = {i: snapshot(nv, i) for i in pair}
                if all(idle(second[i]) and second[i]['uuid'] == first[i]['uuid'] for i in pair):
                    yield pair, {i: (second[i]['uuid'], fds[i]) for i in pair}
                    return
        if not wait or not (RUN / 'admission.json').exists():
            dump(RUN / 'admission.json', dict(at=now(), requested=list(requested) if requested else None,
                                             guarded=sorted(excluded), observations=first))
        require(wait, f'Two idle unlocked GPUs unavailable: {first}')
        time.sleep(POLL)


def ensure_assets(run_dir=RUN, manifest_src=MANIFEST_SOURCE, ref_dir=REFERENCE):
    (run_dir / TEACHER / 'ipc').mkdir(parents=True, exist_ok=True)
    for role, (bench_name, _, _, _) in ARMS.items():
        role_dir = run_dir / role
        role_dir.mkdir(parents=True, exist_ok=True)
        if bench_name == 'scienceworld':
            dst = role_dir / 'scienceworld_manifest.json'
            if not dst.is_file():
                require(Path(manifest_src).is_file(), f'Missing source manifest: {manifest_src}')
                shutil.copy2(manifest_src, dst)
            actual = sha256_file(dst)
            require(actual == EXPECTED_MANIFEST_SHA256, f'Manifest SHA mismatch for {role}: {actual}')
        ref_bench = Path(ref_dir) / bench_name
        require((ref_bench / 'panels.json').is_file() and (ref_bench / 'initial.jsonl').is_file(),
                f'Missing reference panels/initial for {bench_name}: {ref_bench}')


def launch(role, gpu, uuid, fd):
    scratch = TMP / role
    scratch.mkdir(parents=True, exist_ok=True)
    alias = ALIASES[role]
    cand = BIN / alias
    executable = str(cand if cand.exists() else Path(sys.executable))
    java_bin = str(JDK_HOME / 'bin')
    cur_path = os.environ.get('PATH', '')
    merged_path = f'{java_bin}:{cur_path}' if java_bin not in cur_path.split(':') else cur_path
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        GPU_LOCK_FD=str(fd),
        ABLATION_GPU=str(gpu),
        JAVA_HOME=str(JDK_HOME),
        PATH=merged_path,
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


def worker(role, cfg):
    import fcntl

    alias = ALIASES[role]
    process_title(alias, 'adopd_32b_tchr_r03' if role == TEACHER else f'{role}_r03')
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    gpu = int(os.environ['ABLATION_GPU'])
    fd = int(os.environ['GPU_LOCK_FD'])
    plan = read(RUN / 'gpu_plan.json')
    require(plan['uuids'].get(str(gpu)) == uuid and
            os.path.samestat(os.fstat(fd), lock_path(uuid).stat()),
            f'Wrong CUDA UUID or inherited lock for {role}')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if stopped():
        raise InterruptedError('STOP')
    contract = cfg['contract']
    if role == TEACHER:
        from w2s.adopd_v6.teacher import run_teacher
        (RUN / TEACHER / 'ipc').mkdir(parents=True, exist_ok=True)
        run_teacher(RUN / TEACHER, contract, expected_clients=('supervisor',))
        return
    from w2s.adopd_v6.student import run_student
    name, mode, privileged, fork_mode = ARMS[role]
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


def supervise(nv, cfg, requested, wait, guard_run):
    workers, results, active = {}, {}, {}
    teacher_run = RUN / TEACHER
    teacher_healthy, sent_done, stop_teacher_at = False, False, None
    teacher_gpu = student_gpu = None
    uuids_map = {}

    def write(phase):
        dump(RUN / 'status.json', dict(
            pid=os.getpid(), phase=phase, at=now(),
            teacher_gpu=teacher_gpu, student_gpu=student_gpu, uuids=uuids_map,
            guard_run=str(guard_run) if guard_run else None,
            workers=workers, results=results, teacher_healthy=teacher_healthy,
            git_commit_sha=cfg['git_commit_sha'], retry=False,
        ))

    write('waiting_for_2_gpus' if wait else 'admitting')
    try:
        with admit(nv, requested, wait, guard_run=guard_run) as (pair, leases):
            teacher_gpu, student_gpu = pair
            uuids_map = {str(gpu): leases[gpu][0] for gpu in pair}
            dump(RUN / 'gpu_plan.json', dict(teacher_gpu=teacher_gpu, student_gpu=student_gpu,
                                             uuids=uuids_map, at=now()))
            ensure_assets()

            def start(role):
                candidates = (teacher_gpu,) if role == TEACHER else (student_gpu, teacher_gpu) if role == LAST else (student_gpu,)
                for gpu in candidates:
                    if any(workers[other]['gpu'] == gpu for other in active):
                        continue
                    uuid, fd = leases[gpu]
                    child = launch(role, gpu, uuid, fd)
                    active[role] = child
                    workers[role] = dict(pid=child.pid, gpu=gpu, uuid=uuid, started_beijing=now())
                    write('running')
                    return
                results[role] = dict(error='No free leased GPU available', at=now())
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
    except InterruptedError:
        write('stopped')
        return
    write('stopped' if stopped() else 'finished_with_failures' if any('error' in row for row in results.values()) else 'completed')


def parse_gpus(text):
    if not text or text == 'auto':
        return None
    parts = [int(x.strip()) for x in text.split(',') if x.strip()]
    require(len(parts) == 2 and parts[0] != parts[1], 'Expected two distinct GPU indices')
    return tuple(parts)


def dry_run(cfg, requested, wait, guard_run):
    require(os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Dry-run must be CPU-only')
    tmp_dir = Path(os.environ.get('TMPDIR', str(TMP / 'supervisor')))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    probe = tmp_dir / '.preflight_probe'
    probe.write_text('ok', encoding='utf-8')
    probe.unlink()
    ensure_assets()
    java_path = shutil.which('java') or (str(JDK_HOME / 'bin/java') if (JDK_HOME / 'bin/java').is_file() else None)
    require(bool(java_path), f'Java binary missing for ScienceWorld (checked PATH and {JDK_HOME}/bin/java)')
    from w2s.adopd_v6 import benchmarks, student, teacher
    _ = (student, teacher)
    sci = benchmarks.load('scienceworld', ROOT, RUN / 'scienceworld_32b_nopriv', None, 20261207)
    msq = benchmarks.load('musique', ROOT, RUN / 'musique_root_opd', None, 20261207)
    require(len(sci.final) == 100 and len(msq.final) == 400, 'Unexpected benchmark panel sizes')
    import pynvml as nv
    nv.nvmlInit()
    try:
        count = nv.nvmlDeviceGetCount()
        excluded = guarded_uuids(guard_run)
        snaps = {i: snapshot(nv, i) for i in range(count)}
    finally:
        nv.nvmlShutdown()
    mode = f'wait-2 (guard={guard_run})' if wait else f'gpus={requested or "auto"}'
    print(f'CPU preflight passed; {mode}; sci_final={len(sci.final)} msq_final={len(msq.final)}; '
          f'guarded={len(excluded)}; gpus={len(snaps)}; TMPDIR={tmp_dir}')


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=tuple(ALIASES))
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--wait-for-gpus', type=int, default=0)
    parser.add_argument('--guard-run', default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / RELEASE_NAME,
            'Wrong host or release path')
    cfg = read(RELEASE / 'launch.json')
    if args.worker:
        worker(args.worker, cfg)
        return
    requested = parse_gpus(args.gpus)
    wait = args.wait_for_gpus == 2
    if args.dry_run:
        dry_run(cfg, requested, wait, args.guard_run)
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
            supervise(nv, cfg, requested, wait, args.guard_run)
        finally:
            nv.nvmlShutdown()


if __name__ == '__main__':
    main()
