"""Single-card ALFWorld O_s0 using the privileged frozen student as its teacher."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.gpu02_eaf_nopriv_and_opsd_ablation import O, local_teacher_check, train_student
from scripts.gpu13_eaf_fork_grpo_ablation import launch_worker, verified_baseline, verify_worker
from scripts.gpu3_eaf_wave2_first_r07 import FROZEN, SOURCE, acquire, copy_file, frozen, snapshot
from w2s.adopd_v6 import eaf_records
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require, stop

NAME = 'eaf_opsd_gpu1_20261212_r01'
RUN = ROOT / 'runs' / NAME
TMP = ROOT / 'tmp' / NAME
GPUS = (1, 3)


def worker(nv, cfg, *, role=O, run=None, gpus=GPUS, title=None):
    run = RUN if run is None else run
    gpu = read(run / 'gpu_plan.json')['assignments'][role]
    require(gpu in gpus, f'Invalid {role} GPU assignment')
    verify_worker(run, nv, gpu)
    process_title(title or f'GPU{gpu}_1700_O_s0', title or f'GPU{gpu}_free_1700_O_s0')
    stop(run)
    train_student(run, role, cfg)


def supervise(nv, cfg, gpu, *, role=O, run=None, tmp=None, gpus=GPUS, title=None, entry=None):
    require(gpu in gpus, f'Invalid {role} GPU assignment')
    run = RUN if run is None else run
    tmp = TMP if tmp is None else tmp
    state = dict(pid=os.getpid(), student_gpu=gpu, retry=False)

    def phase(name):
        dump(run / 'status.json', dict(state, phase=name, at=now()))

    try:
        phase('preparing')
        frozen(SOURCE, cfg)
        for name in FROZEN:
            copy_file(SOURCE / name, run / name)
        frozen(run, cfg)
        stop(run)
        with acquire(nv, (gpu,)) as leases:
            uuid, fd = leases[gpu]
            dump(run / 'gpu_plan.json', dict(assignments={role: gpu}, uuids={gpu: uuid}))
            child = launch_worker(run, tmp, entry or Path(__file__).resolve(), role,
                                  title or f'GPU{gpu}_free_1700_O_s0', uuid, fd)
            try:
                state.update(worker_pid=child.pid, uuid=uuid)
                phase('running_' + role)
                while child.poll() is None:
                    stop(run)
                    row = snapshot(nv, gpu)
                    require(row['uuid'] == uuid and set(row['pids']) <= {child.pid},
                            f'GPU {gpu} UUID changed or foreign compute process appeared')
                    time.sleep(.25)
            finally:
                if child.poll() is None:
                    (run / 'STOP').touch(exist_ok=True)
                state['exit_code'] = child.wait()
                scratch = tmp / role
                if scratch.is_dir() and scratch.resolve() == scratch.absolute():
                    shutil.rmtree(scratch)
            stop(run)
            require(state['exit_code'] == 0, f"{role} exited with code {state['exit_code']}")
            out = run / role
            require(read(out / 'complete.json')['forests'] == 128 and (out / 'latest_checkpoint.pt').is_file(),
                    f'Missing {role} final checkpoint or completion')
            rows = eaf_records.checkpoint_rows(run, role, 128)
            baseline = eaf_records.baseline(run, 1)  # Frozen r06 baseline directory, independent of the leased GPU.
            state.update(won=sum(r['won'] for r in rows), versus_0k=eaf_records.paired(rows, baseline))
        phase('completed')
    except InterruptedError:
        phase('stopped')
    except Exception as exc:
        state['error'] = repr(exc)
        phase('failed')
        raise


def preflight(cfg, gpu):
    import torch
    rows = verified_baseline(cfg)
    local_teacher_check(cfg, RUN)
    require(not torch.cuda.is_initialized(), 'CPU preflight initialized CUDA')
    print(json.dumps(dict(cpu_preflight='passed', cuda_initialized=False, cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                          commit=cfg['git_commit_sha'], student_gpu=gpu, r06_sha256=cfg['r06_sha256'],
                          baseline_rows=len(rows), baseline_won=sum(r['won'] for r in rows),
                          o_teacher='synchronous frozen privileged CPU target, no IPC', scratch=os.environ['TMPDIR'],
                          run_started=(RUN / 'status.json').exists())), flush=True)


def parse_args(argv=None, *, role=O, gpus=GPUS):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--student-gpu', type=int, default=gpus[0], choices=gpus)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--worker', choices=[role])
    return parser.parse_args(argv)


def main(*, name=NAME, role=O, gpus=GPUS, title=None, entry=None, check=preflight):
    args = parse_args(role=role, gpus=gpus)
    run, tmp = ROOT / 'runs' / name, ROOT / 'tmp' / name
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / name, 'Wrong host or release')
    cfg = read(RELEASE / 'eaf_launch.json')
    require(cfg['release'] == cfg['contract']['run_id'] == name and cfg['retry'] is False and
            cfg['roles'] == [role] and args.student_gpu in cfg['allowed_student_gpus'] and
            cfg['git_commit_sha'] == cfg['GIT_COMMIT_SHA'] and cfg['seeds'] == [20261207], 'Wrong launch configuration')
    scratch = tmp / (args.worker or 'supervisor')
    require(scratch.resolve() == scratch and scratch.is_dir() and os.access(scratch, os.W_OK) and
            all(Path(os.environ[k]) == scratch for k in ('TMPDIR', 'TEMP', 'TMP')), 'Invalid role scratch')
    if not args.worker:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU supervisor requires empty CUDA_VISIBLE_DEVICES')
        if args.dry_run:
            check(cfg, args.student_gpu)
            return
    import fcntl
    import pynvml as nv
    nv.nvmlInit()
    try:
        if args.worker:
            worker(nv, cfg, role=role, run=run, gpus=gpus, title=title)
            return
        run.mkdir(parents=True, exist_ok=True)
        with (run / 'supervisor.lock').open('ab') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(not (run / 'status.json').exists(), 'Run already used, retry=false')
            stop(run)
            signal.signal(signal.SIGTERM, lambda *_: (run / 'STOP').touch(exist_ok=True))
            supervise(nv, cfg, args.student_gpu, role=role, run=run, tmp=tmp, gpus=gpus, title=title, entry=entry)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
