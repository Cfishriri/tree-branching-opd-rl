"""Seed-zero ALFWorld N then O. Only N holds a remote teacher lease."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import sys
import time
from types import SimpleNamespace

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.gpu13_eaf_fork_grpo_ablation import ipc_check, launch_worker, verified_baseline, verify_worker
from scripts.gpu3_eaf_wave2_first_r07 import FROZEN, SOURCE, acquire, copy_file, frozen, idle, snapshot, pid_token
from w2s.adopd_v6 import eaf_records, eaf_wave2
from w2s.adopd_v6.ipc import Client, NOPRIV_CLIENT, SUPERVISOR
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require, stop

NAME = 'eaf_nopriv_opsd_20261210_r01'
RUN = ROOT / 'runs' / NAME
TMP = ROOT / 'tmp' / NAME
N, O = NOPRIV_CLIENT, eaf_wave2.OPSD_ROLE
GPUS = {'teacher': 0, N: 2, O: 2}
TITLES = {'teacher': 'GPU0_free_0530_N_t', N: 'GPU2_free_1030_N', O: 'GPU2_free_1030_O'}


def check_stop():
    if (RUN / 'STOP').exists():
        raise InterruptedError('STOP')


def worker(role, nv, cfg):
    verify_worker(RUN, nv, GPUS[role])
    process_title(f'GPU{GPUS[role]}_{role}', TITLES[role])
    check_stop()
    if role == 'teacher':
        from w2s.adopd_v6.teacher import run_teacher
        run_teacher(RUN, cfg['contract'], expected_clients=(SUPERVISOR,), forward_clients=(N,), warn_low_headroom=True)
        return
    train_student(RUN, role, cfg)


def train_student(run, role, cfg):
    import torch
    from w2s.adopd_v6 import student
    from w2s.adopd_v6.eaf_runtime import pooled_benchmark
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    seed = cfg['seeds'][0]
    policy = student.Student('alfworld', cfg['contract'], seed=seed)
    bench, panels = student.load_alfworld_full(ROOT, policy.tokenizer, seed)
    (run / role).mkdir()
    dump(run / role / 'model.ready', dict(pid=os.getpid()))
    if role == N:
        while not (run / 'teacher.ready').is_file():
            stop(run)
            time.sleep(.25)
    with pooled_benchmark(bench, os.environ['TMPDIR']) as bench:
        eaf_wave2.train(run, policy, bench, panels, role, cfg)


def supervise(nv, cfg):
    children, leases = {}, {}
    state = dict(pid=os.getpid(), retry=False, workers={}, results={})

    def phase(name):
        dump(RUN / 'status.json', dict(state, phase=name, held_gpus=sorted(leases), at=now()))

    def guard():
        check_stop()
        for gpu, (uuid, _) in leases.items():
            snap = snapshot(nv, gpu)
            known = {p.pid for r, p in children.items() if GPUS[r] == gpu and
                     (p.poll() is None or pid_token(p.pid) is None)}
            require(snap['uuid'] == uuid and not (set(snap['pids']) - known), f'Foreign compute or changed GPU {gpu}')

    def start(role):
        guard()
        gpu = GPUS[role]
        uuid, fd = leases[gpu]
        child = launch_worker(RUN, TMP, Path(__file__).resolve(), role, TITLES[role], uuid, fd)
        children[role] = child
        state['workers'][role] = dict(pid=child.pid, gpu=gpu, uuid=uuid)
        phase('running_' + role)

    def finish(role, *, require_teacher=False):
        child = children[role]
        while True:
            guard()
            if require_teacher:
                require(children['teacher'].poll() is None, 'Teacher exited before N_s0 completed')
            rc = child.poll()
            if rc is not None:
                break
            time.sleep(.25)
        require(rc == 0, f'{role} exited with code {rc}')
        if role != 'teacher':
            require(read(RUN / role / 'complete.json')['forests'] == 128 and
                    (RUN / role / 'latest_checkpoint.pt').is_file(), f'{role} missing final checkpoint or completion')
            rows = eaf_records.checkpoint_rows(RUN, role, 128)
            eaf_records.mcnemar(rows, baseline)
            state['results'][role] = dict(count=len(rows), won=sum(r['won'] for r in rows))
        record_exit(role)

    def record_exit(role):
        rc = children[role].wait()
        state['workers'][role]['exit_code'] = rc
        dump(RUN / f'{role}.exit.json', dict(exit_code=rc, retry=False))
        scratch = TMP / role
        if scratch.is_dir() and scratch.resolve() == scratch.absolute():
            shutil.rmtree(scratch)

    try:
        phase('preparing')
        frozen(SOURCE, cfg)
        for name in FROZEN:
            copy_file(SOURCE / name, RUN / name)
        frozen(RUN, cfg)
        baseline = eaf_records.baseline(RUN, 1)  # r06 artifact identity, no device query.
        (RUN / 'ipc').mkdir()
        check_stop()
        with ExitStack() as held:
            teacher_lock = held.enter_context(ExitStack())
            leases.update(teacher_lock.enter_context(acquire(nv, (0,))))
            leases.update(held.enter_context(acquire(nv, (2,))))
            plan = dict(assignments=GPUS, uuids={g: lease[0] for g, lease in leases.items()})
            dump(RUN / 'gpu_plan.json', plan)
            try:
                start('teacher')
                start(N)
                finish(N, require_teacher=True)
                phase('releasing_teacher')
                Client(RUN / 'ipc/t.sock', cfg['contract'], SUPERVISOR).done()
                finish('teacher')
                teacher_lock.close()
                del leases[0]
                phase('teacher_released')
                # A departing CUDA context can outlive the worker briefly in NVML.
                while not idle(snapshot(nv, 2)):
                    guard()
                    time.sleep(.25)
                start(O)
                finish(O)
            finally:
                if any(p.poll() is None for p in children.values()):
                    (RUN / 'STOP').touch(exist_ok=True)
                for role in children:
                    if 'exit_code' not in state['workers'][role]:
                        record_exit(role)
        leases.clear()
        phase('completed')
    except InterruptedError:
        leases.clear()
        phase('stopped')
    except BaseException as exc:
        leases.clear()
        state['error'] = repr(exc)
        phase('failed')
        raise


def local_teacher_check(cfg, run=RUN):
    import torch
    from w2s.adopd_v6.student import Turn
    model = torch.nn.Linear(1, 2, bias=False)
    seen = []
    @contextmanager
    def disabled():
        require(not model.training and torch.is_inference_mode_enabled(), 'Local teacher evaluation mode')
        seen.append('adapter_disabled')
        yield
    model.disable_adapter = disabled
    def hidden(prompt, raw, rows):
        require(prompt == [2, 3], 'Local teacher requires the privileged prompt')
        return torch.ones(len(rows), 1)
    policy = SimpleNamespace(model=model, hidden=hidden, project=model)
    client, query = eaf_wave2.training_teacher(run, policy, O, cfg['contract'])
    turn = Turn([1], [2, 3], [0], [], (0,), True, 'look', None, 0, 0, 0, False, True)
    target, = list(query(turn, .8))
    require(client is None and seen == ['adapter_disabled'] and model.training and
            target[1].shape == (1, 2) and not target[1].requires_grad, 'OPSD CPU target contract failed')


def preflight(cfg):
    import torch
    baseline = verified_baseline(cfg)
    ipc_check(cfg['contract'], role=N, turn=173)
    local_teacher_check(cfg)
    require(not torch.cuda.is_initialized(), 'CPU preflight initialized CUDA')
    print(json.dumps(dict(cpu_preflight='passed', cuda_initialized=False, cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                          commit=cfg['git_commit_sha'], r06_sha256=cfg['r06_sha256'], baseline_rows=len(baseline),
                          baseline_won=sum(row['won'] for row in baseline), n_ipc='forward turn 173, proposal denied, DONE',
                          o_teacher='synchronous frozen privileged CPU target, no IPC', scratch=os.environ['TMPDIR'],
                          run_started=(RUN / 'status.json').exists())), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-gpu', type=int, default=0, choices=[0])
    parser.add_argument('--student-gpu', type=int, default=2, choices=[2])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--worker', choices=GPUS)
    args = parser.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / NAME, 'Wrong host or release')
    cfg = read(RELEASE / 'eaf_launch.json')
    require(cfg['release'] == cfg['contract']['run_id'] == NAME and cfg['git_commit_sha'] == cfg['GIT_COMMIT_SHA'] and
            cfg['seeds'] == [20261207] and cfg['retry'] is False, 'Wrong frozen launch configuration')
    scratch = TMP / (args.worker or 'supervisor')
    require(scratch.resolve() == scratch and all(Path(os.environ[k]) == scratch for k in ('TMPDIR', 'TMP', 'TEMP')),
            'Wrong role scratch directory')
    if not args.worker:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU supervisor requires empty CUDA_VISIBLE_DEVICES')
        if args.dry_run:
            preflight(cfg)
            return
    import fcntl
    import pynvml as nv
    nv.nvmlInit()
    try:
        if args.worker:
            worker(args.worker, nv, cfg)
            return
        RUN.mkdir(parents=True, exist_ok=True)
        with (RUN / 'supervisor.lock').open('ab') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(not (RUN / 'status.json').exists(), 'Run already used, retry=false')
            check_stop()
            signal.signal(signal.SIGTERM, lambda *_: (RUN / 'STOP').touch(exist_ok=True))
            supervise(nv, cfg)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
