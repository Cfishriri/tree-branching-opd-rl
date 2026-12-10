"""CPU-only r05 admission and E -> A/F supervisor on two physical GPUs."""
import argparse
from contextlib import ExitStack, contextmanager
import itertools
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from w2s.adopd_v6 import eaf_records as records, eaf_wave2
from w2s.adopd_v6.ipc import Client, SUPERVISOR
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

RUN = ROOT / 'runs/eaf_val_20261210_r06'
RELEASE_NAME = 'eaf_val_wave1_20261210_r06'
TMP = ROOT / 'tmp' / RUN.name
SMOKE_A, SMOKE_B = 'smoke_lr_1e4', 'smoke_lr_5e5'
E0, E1 = 'E_s0', 'E_s1'
EVAL_E0, EVAL_E1 = 'eval_E_s0', 'eval_E_s1'
ROLES = (SMOKE_A, SMOKE_B, E1, EVAL_E0, EVAL_E1, 'eval_smoke', 'teacher', *eaf_wave2.WAVE2_CHAIN)


def check_stop():
    if (RUN / 'STOP').exists():
        raise InterruptedError('STOP')


def snapshot(nv, gpu):
    handle = nv.nvmlDeviceGetHandleByIndex(gpu)
    uuid = nv.nvmlDeviceGetUUID(handle)
    uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
    require(nv.nvmlDeviceGetIndex(handle) == gpu and uuid.startswith('GPU-'), 'GPU identity mismatch')
    return dict(uuid=uuid, pids=[p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)],
                used=nv.nvmlDeviceGetMemoryInfo(handle).used, utilization=nv.nvmlDeviceGetUtilizationRates(handle).gpu)


def idle(row):
    # A800 80GB NVML memory.used reports ~767 MiB driver/ECC baseline even when 0 compute PIDs exist.
    return not row['pids'] and row['used'] <= 2048 * 2**20


def lock_path(uuid):
    return ROOT / 'deployment/locks' / f'{uuid}.lock'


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
def admit(nv, requested, wait):
    devices = range(nv.nvmlDeviceGetCount())
    if requested:
        eaf_wave2.validate_gpu_plan(requested)
        require(all(i in devices for i in requested), 'GPU index unavailable')
    while True:
        check_stop()
        first = {i: snapshot(nv, i) for i in devices}
        pairs = [requested] if requested else itertools.combinations((i for i in devices if idle(first[i])), 2)
        for pair in pairs:
            if not all(idle(first[i]) for i in pair):
                continue
            with ExitStack() as locks:
                try:
                    fds = {i: locks.enter_context(uuid_lock(first[i]['uuid'])) for i in sorted(pair)}
                except BlockingIOError:
                    continue
                second = {i: snapshot(nv, i) for i in pair}
                if all(idle(second[i]) and second[i]['uuid'] == first[i]['uuid'] for i in pair):
                    yield tuple(pair), {i: (second[i]['uuid'], fds[i]) for i in pair}, {
                        i: row for i, row in first.items() if i not in pair}
                    return
        if not wait or not (RUN / 'admission.json').exists():
            dump(RUN / 'admission.json', dict(at=now(), observations=first))
        require(wait, f'Two idle unlocked GPUs unavailable: {first}')
        time.sleep(.25)


def launch(role, gpu, uuid, fd, scratch):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, EAF_GPU=str(gpu), GPU02_LOCK_FD=str(fd),
               EAF_ROLE_TMP=str(scratch), TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    with (RUN / f'{role}.log').open('xb') as log:
        return subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--worker', role],
            pass_fds=(fd,), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def worker(role, cfg):
    import fcntl
    gpu = int(os.environ['EAF_GPU'])
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    selection = read(RUN / 'gpu_plan.json')
    require(selection['uuids'].get(str(gpu)) == uuid, 'Unexpected worker GPU')
    fd = int(os.environ['GPU02_LOCK_FD'])
    require(os.path.samestat(os.fstat(fd), lock_path(uuid).stat()), 'Worker lock mismatch')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(Path(os.environ['TMPDIR']).resolve() == (TMP / role).resolve(), 'Wrong worker scratch')
    import pynvml as nv
    nv.nvmlInit()
    try:
        snap = snapshot(nv, gpu)
        require(snap['uuid'] == uuid and not (set(snap['pids']) - {os.getpid()}), 'Worker GPU collision')
    finally:
        nv.nvmlShutdown()
    process_title('sorry-' + role, 'sorry_02oom_freed_eaf_' + role)
    check_stop()
    if role == 'teacher':
        from w2s.adopd_v6.teacher import run_teacher
        run_teacher(RUN, cfg['contract'], expected_clients=(SUPERVISOR,), forward_clients=('alfworld',),
                    warn_low_headroom=True)
        return
    import torch
    from w2s.adopd_v6 import student
    from w2s.adopd_v6.eaf_runtime import pooled_benchmark
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    seed = cfg['seeds'][int(role.endswith('s1'))]
    policy = student.Student('alfworld', cfg['contract'], seed=seed)
    bench, panels = student.load_alfworld_full(ROOT, policy.tokenizer, seed)
    with pooled_benchmark(bench, os.environ['TMPDIR']) as bench:
        student_work(role, gpu, cfg, policy, bench, panels, seed)


def student_work(role, gpu, cfg, policy, bench, panels, seed):
    from w2s.adopd_v6 import eaf_wave1
    import torch
    out = RUN / role
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'model.ready', dict(pid=os.getpid()))
    if role in eaf_wave2.WAVE2_CHAIN:
        eaf_wave2.train(RUN, policy, bench, panels, role, cfg)
        return
    smoke = role in (SMOKE_A, SMOKE_B)
    if smoke:
        eaf_wave1.evaluate(RUN, policy, bench, RUN / f'gpu{gpu}_base', panels, label='0k', base_model=True, reuse=True)
        dump(out / 'baseline.ready', dict(gpu=gpu))
        # Both cards verify the full panel before either begins its smoke.
        while not (RUN / 'determinism_check.json').exists():
            check_stop()
            time.sleep(.25)
        lr, target, match = (1e-4 if role == SMOKE_A else 5e-5), 96, None
    else:
        decision = read(RUN / 'lr_decision.json')
        lr, target, match = float(decision['selected_lr']), decision['target_forests'], decision['n_match']
    def evaluate(output, forests):
        if records.evaluation_gpu_allowed(RUN, gpu):
            eaf_wave1.evaluate(RUN, policy, bench, output, panels, label=f'{output.name}@{forests}',
                               observed_forests=forests)
    if role.startswith('eval_'):
        if role == 'eval_smoke':
            plan = read(RUN / 'gpu_plan.json')
            arm = SMOKE_B if plan['gpus'][0] == gpu else SMOKE_A
            marks = [96]
        else:
            arm, marks = role.removeprefix('eval_'), (match, target)
        out = RUN / arm
        named = [(n, p) for n, p in policy.model.named_parameters() if p.requires_grad]
        opt = torch.optim.AdamW([p for _, p in named], lr=lr, weight_decay=0)
        for forests in marks:
            if (out / f'eval_{arm}@{forests}.jsonl').exists():
                records.checkpoint_rows(RUN, arm, forests)
                continue
            checkpoint = 'latest_checkpoint.pt' if forests == target else f'checkpoint_{forests}.pt'
            state = eaf_wave1.load_eaf_checkpoint(out / checkpoint, policy, named, opt, expected_seed=seed)
            require(state['forests'] == forests, 'Wrong evaluation checkpoint')
            evaluate(out, forests)
        return
    policy.eaf_evaluate = evaluate
    result = eaf_wave1.train_arm(RUN, policy, bench, out, seed=seed, learning_rate=lr, target_forests=target,
        smoke=smoke, decision_dir=RUN, shared_probe=None if smoke else RUN / 'probe_64.json', n_match=match)
    if result:
        dump(result / 'complete.json', dict(role=result.name, retry=False))


def stage2_summary(gpu, run=None):
    run = RUN if run is None else run
    decision = read(run / 'lr_decision.json')
    base = records.baseline(run, gpu)
    arms = {}
    for role in (E0, E1):
        records.checkpoint_rows(run, role, decision['n_match'])
        rows = records.checkpoint_rows(run, role, decision['target_forests'])
        result = records.paired(rows, base)
        arms[role] = dict(**result, plus_6pp_gate='INFO' if result['delta_pp'] >= 6 else 'WARNING')
    dump(run / 'wave1_summary.json', dict(arms=arms, baseline=dict(count=len(base), won=sum(r['won'] for r in base))))
    dump(run / 'wave1_complete.json', dict(completed=True, **{k: decision[k] for k in ('selected_lr','n_match','target_forests')}))



def supervise(nv, cfg, requested=(0, 2), wait=False):
    status = dict(pid=os.getpid(), retry=False, workers={}, warnings=[])
    def write(phase):
        dump(RUN / 'status.json', dict(status, phase=phase, at=now()))
    try:
        write('waiting_for_2_gpus')
        with admit(nv, requested, wait) as (gpus, leases, protected):
            plan = dict(gpus=gpus, uuids={i: leases[i][0] for i in gpus}, non_target_start=protected)
            dump(RUN / 'gpu_plan.json', plan)
            queue(nv, cfg, gpus, leases, protected, status, write)
        write('completed')
    except InterruptedError:
        write('stopped')
    except BaseException as exc:
        status['error'] = repr(exc)
        write('failed')
        raise


def queue(nv, cfg, gpus, leases, protected, status, write):
    import shutil
    a, b = gpus
    children = {}
    scratch = {}

    def reap(role):
        child = children[role]
        rc = child.poll()
        if rc is not None and 'exit_code' not in status['workers'][role]:
            status['workers'][role]['exit_code'] = rc
            dump(RUN / f'{role}.exit.json', dict(exit_code=rc, retry=False))
            folder = scratch[role]
            require(folder.resolve() == folder.absolute() and folder.parent == TMP, 'Unsafe scratch cleanup')
            shutil.rmtree(folder)
        return rc

    def check_devices():
        active = {child.pid: status['workers'][role]['gpu'] for role, child in children.items() if reap(role) is None}
        for gpu in (*gpus, *protected):
            snap = snapshot(nv, gpu)
            if gpu in leases:
                require(snap['uuid'] == leases[gpu][0], 'Target UUID changed')
                known = {pid for pid, target in active.items() if target == gpu}
                # NVML may briefly retain an exited PID; never admit until it clears.
                known.update(child.pid for role, child in children.items()
                             if status['workers'][role]['gpu'] == gpu and not Path(f'/proc/{child.pid}').exists())
                unexpected = [pid for pid in snap['pids'] if pid not in known]
                require(not unexpected, f'Foreign compute on GPU {gpu}: {unexpected}')
            else:
                require(not set(active).intersection(snap['pids']), 'EAF worker on non-target GPU')

    def until(predicate, guarding=()):
        while True:
            check_stop()
            check_devices()
            for role in guarding:
                require(reap(role) is None, f'{role} exited before dependency was ready')
            if predicate():
                return
            time.sleep(.25)

    def start(role, gpu):
        uuid, fd = leases[gpu]
        until(lambda: idle(snapshot(nv, gpu)))
        check_stop()
        folder = TMP / role
        require(TMP.resolve() == TMP.absolute() and folder.parent == TMP, 'Unsafe scratch root')
        folder.mkdir(parents=True, exist_ok=False, mode=0o700)
        scratch[role] = folder
        child = launch(role, gpu, uuid, fd, folder)
        children[role] = child
        status['workers'][role] = dict(pid=child.pid, gpu=gpu, uuid=uuid, started=now())
        write(f'running_{role}')

    def finish(role, guarding=()):
        until(lambda: reap(role) is not None, guarding)
        require(reap(role) == 0, f'{role} failed with exit {reap(role)}')

    try:
        start(SMOKE_A, a)
        start(SMOKE_B, b)
        until(lambda: all((RUN / role / 'baseline.ready').is_file() for role in (SMOKE_A, SMOKE_B)), (SMOKE_A, SMOKE_B))
        left, right = (records.baseline(RUN, i) for i in gpus)
        require([r['task_id'] for r in left] == [r['task_id'] for r in right], 'Cross-GPU roster mismatch')
        different = [l['task_id'] for l, r in zip(left, right)
                     if (l['token_sha256'], l['won'], l['reward']) != (r['token_sha256'], r['won'], r['reward'])]
        if different:
            status['warnings'].append(dict(level='WARNING', code='cross_gpu_eval_nondeterminism', gpu=a))
            dump(RUN / 'evaluation_gpu_only.json', dict(gpu=a))
        dump(RUN / 'determinism_check.json', dict(gpus=gpus, count=len(left), identical=not different, differing_tasks=different))
        until(lambda: all((RUN / role / 'smoke_ready.json').is_file() or reap(role) is not None for role in (SMOKE_A, SMOKE_B)))
        for role in (SMOKE_A, SMOKE_B):
            if reap(role) is not None:
                (RUN / role).mkdir(exist_ok=True)
                dump(RUN / role / 'exit.json', dict(exit_code=reap(role), retry=False))
        decision = records.compare_smokes(RUN)
        winner = decision['winner_role']
        loser = SMOKE_A if winner == SMOKE_B else SMOKE_B
        if reap(winner) is not None:
            winner, loser = loser, winner
            decision.update(winner_role=winner, selected_lr='1e-4' if winner == SMOKE_A else '5e-5')
            decision['warnings'].append(dict(level='WARNING', code='selected_smoke_exited'))
        require(reap(winner) is None, 'Both smoke processes exited')
        dump(RUN / 'probe_64.json', read(RUN / winner / 'probe_64.json'))
        dump(RUN / 'lr_decision.json', decision)
        for role in (winner, loser):
            dump(RUN / f'{role}.decision.json', dict(decision, role=role, action='continue' if role == winner else 'stop'))
        until(lambda: reap(loser) is not None)
        start(E1, status['workers'][loser]['gpu'])
        finish(winner)
        finish(E1)
        if different:
            roles = [EVAL_E0, EVAL_E1]
            if (RUN / SMOKE_B / 'checkpoint_96.pt').is_file():
                roles.insert(0, 'eval_smoke')
            for role in roles:
                start(role, a)
                finish(role)
        stage2_summary(a)
        (RUN / 'ipc').mkdir()
        start('teacher', b)
        until(lambda: (RUN / 'teacher.ready').is_file(), ('teacher',))
        failures = []
        for role in eaf_wave2.WAVE2_CHAIN:
            start(role, a)
            until(lambda: reap(role) is not None, ('teacher',))
            if reap(role) != 0:
                failures.append(role)
        Client(RUN / 'ipc/t.sock', cfg['contract'], SUPERVISOR).done()
        finish('teacher')
        require(not failures, f'Incomplete Wave 2 arms: {failures}')
        records.final_report(RUN, a)
    finally:
        if any(reap(role) is None for role in children):
            (RUN / 'STOP').touch(exist_ok=True)
            for role, child in children.items():
                child.wait()
                reap(role)


def parse_gpus(value):
    if value == 'auto':
        return None
    pair = tuple(int(i) for i in value.split(','))
    eaf_wave2.validate_gpu_plan(pair)
    return pair


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--gpus', type=parse_gpus, default=(0, 2))
    group.add_argument('--wait-for-gpus', type=int, choices=[2])
    parser.add_argument('--worker', choices=ROLES)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--reuse-0k', action='store_true', help='Verified same-GPU baseline reuse is automatic.')
    args = parser.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / RELEASE_NAME, 'Wrong host or release')
    cfg = read(RELEASE / 'eaf_launch.json')
    require(cfg['retry'] is False and len(set(cfg['seeds'])) == 2 and cfg['contract']['tokenizer_sha']
            and cfg['contract']['model_sha'] and cfg['contract']['run_id'], 'Invalid frozen launch configuration')
    if args.worker:
        worker(args.worker, cfg)
        return
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Supervisor must be CPU-only')
    dest = TMP / 'supervisor'
    dest.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(dest), TEMP=str(dest), TMP=str(dest))
    tempfile.tempdir = str(dest)
    if args.dry_run:
        from importlib.util import find_spec
        for name in ('torch', 'textworld', 'alfworld', 'pynvml', 'fast_downward', 'w2s.adopd_v6.teacher'):
            require(find_spec(name) is not None, f'Missing staged dependency {name}')
        with tempfile.TemporaryFile(dir=dest) as f:
            f.write(b'r05')
        print('CPU preflight passed; E -> A_s0 -> F_s0 -> A_s1 -> F_s1; writable TMPDIR', dest, flush=True)
        return
    import fcntl
    import pynvml as nv
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'supervisor.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (RUN / 'status.json').exists(), 'Run already started; retry=false')
        check_stop()
        def stop_requested(signum, frame):
            (RUN / 'STOP').touch(exist_ok=True)
        signal.signal(signal.SIGTERM, stop_requested)
        nv.nvmlInit()
        try:
            supervise(nv, cfg, None if args.wait_for_gpus else args.gpus, bool(args.wait_for_gpus))
        finally:
            nv.nvmlShutdown()


if __name__ == '__main__':
    main()

