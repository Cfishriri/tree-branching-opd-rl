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


def worker(nv, cfg):
    gpu = read(RUN / 'gpu_plan.json')['assignments'][O]
    require(gpu in GPUS, 'Invalid O_s0 GPU assignment')
    verify_worker(RUN, nv, gpu)
    process_title(f'GPU{gpu}_1700_O_s0', f'GPU{gpu}_free_1700_O_s0')
    stop(RUN)
    train_student(RUN, O, cfg)


def supervise(nv, cfg, gpu):
    require(gpu in GPUS, 'O_s0 requires GPU 1 or 3')
    state = dict(pid=os.getpid(), student_gpu=gpu, retry=False)

    def phase(name):
        dump(RUN / 'status.json', dict(state, phase=name, at=now()))

    try:
        phase('preparing')
        frozen(SOURCE, cfg)
        for name in FROZEN:
            copy_file(SOURCE / name, RUN / name)
        frozen(RUN, cfg)
        stop(RUN)
        with acquire(nv, (gpu,)) as leases:
            uuid, fd = leases[gpu]
            dump(RUN / 'gpu_plan.json', dict(assignments={O: gpu}, uuids={gpu: uuid}))
            child = launch_worker(RUN, TMP, Path(__file__).resolve(), O, f'GPU{gpu}_free_1700_O_s0', uuid, fd)
            try:
                state.update(worker_pid=child.pid, uuid=uuid)
                phase('running_O_s0')
                while child.poll() is None:
                    stop(RUN)
                    row = snapshot(nv, gpu)
                    require(row['uuid'] == uuid and set(row['pids']) <= {child.pid},
                            f'GPU {gpu} UUID changed or foreign compute process appeared')
                    time.sleep(.25)
            finally:
                if child.poll() is None:
                    (RUN / 'STOP').touch(exist_ok=True)
                state['exit_code'] = child.wait()
                scratch = TMP / O
                if scratch.is_dir() and scratch.resolve() == scratch.absolute():
                    shutil.rmtree(scratch)
        stop(RUN)
        require(state['exit_code'] == 0, f"O_s0 exited with code {state['exit_code']}")
        out = RUN / O
        require(read(out / 'complete.json')['forests'] == 128 and (out / 'latest_checkpoint.pt').is_file(),
                'Missing O_s0 final checkpoint or completion')
        rows = eaf_records.checkpoint_rows(RUN, O, 128)
        baseline = eaf_records.baseline(RUN, 1)  # Frozen r06 baseline directory, independent of the leased GPU.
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--student-gpu', type=int, default=1, choices=GPUS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--worker', choices=[O])
    return parser.parse_args(argv)


def main():
    args = parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / NAME, 'Wrong host or release')
    cfg = read(RELEASE / 'eaf_launch.json')
    require(cfg['release'] == cfg['contract']['run_id'] == NAME and cfg['retry'] is False and
            cfg['git_commit_sha'] == cfg['GIT_COMMIT_SHA'] and cfg['seeds'] == [20261207], 'Wrong launch configuration')
    scratch = TMP / (args.worker or 'supervisor')
    require(scratch.resolve() == scratch and scratch.is_dir() and os.access(scratch, os.W_OK) and
            all(Path(os.environ[k]) == scratch for k in ('TMPDIR', 'TEMP', 'TMP')), 'Invalid role scratch')
    if not args.worker:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU supervisor requires empty CUDA_VISIBLE_DEVICES')
        if args.dry_run:
            preflight(cfg, args.student_gpu)
            return
    import fcntl
    import pynvml as nv
    nv.nvmlInit()
    try:
        if args.worker:
            worker(nv, cfg)
            return
        RUN.mkdir(parents=True, exist_ok=True)
        with (RUN / 'supervisor.lock').open('ab') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(not (RUN / 'status.json').exists(), 'Run already used, retry=false')
            stop(RUN)
            signal.signal(signal.SIGTERM, lambda *_: (RUN / 'STOP').touch(exist_ok=True))
            supervise(nv, cfg, args.student_gpu)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
