"""Hand off GPU 3 to the frozen 8B privileged ALFWorld ablation."""
import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime
import fcntl
import os
from pathlib import Path
import select
import socket
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.musique_frontier_pi_watcher import identity, pidfd_api
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import BJ, HOST, ROOT, require, stop

REFERENCE = ROOT / 'runs/adopd_v6_qwen3_32b_bf16_to_8b_3bench/20261208_run06'
GPU = 'GPU-ae212387-94cc-b493-b854-9d73b3d55476'
ALIAS = 'opsd-8b-alf'
TITLE = 'opsd_8b_priv_alfworld_8b'
POLL = .25


def wait_for_exit(run, pid, expected, armed):
    current = identity(pid)
    if current is None:
        require(not Path(f'/proc/{pid}').exists(), 'Cannot verify predecessor identity')
        return
    require(current[1:] == expected, 'Predecessor PID identity changed')
    # Use libc pidfd or fall back to the pinned /proc start time.
    libc = ctypes.CDLL(None)
    if not all(hasattr(libc, name) for name in ('pidfd_open', 'pidfd_send_signal')):
        armed()
        while (current := identity(pid)) is not None and current[1] == expected[0]:
            stop(run)
            time.sleep(POLL)
        return
    open_fd, _ = pidfd_api()
    try:
        fd = open_fd(pid)
    except ProcessLookupError:
        return
    try:
        current = identity(pid)
        if current is not None:
            require(current[1] == expected[0], 'Predecessor changed while opening pidfd')
        armed()
        while not select.select([fd], [], [], POLL)[0]:
            stop(run)
    finally:
        os.close(fd)


@contextmanager
def idle_gpu(run, nv):
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID(GPU)
        require(nv.nvmlDeviceGetIndex(handle) == 3, 'Target UUID no longer belongs to GPU 3')

        def snapshot():
            return dict(apps=[p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)],
                        free_mib=nv.nvmlDeviceGetMemoryInfo(handle).free // 2**20,
                        util=nv.nvmlDeviceGetUtilizationRates(handle).gpu)

        def eligible(row):
            return not row['apps'] and row['free_mib'] >= 65_536 and row['util'] < 3

        deadline = time.monotonic() + 12
        while True:
            stop(run)
            row = snapshot()
            if eligible(row):
                path = run / 'locks' / f'{GPU}.lock'
                fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if eligible(row := snapshot()):
                        stop(run)
                        yield row
                        return
                finally:
                    os.close(fd)
            remaining = deadline - time.monotonic()
            require(remaining > 0, f'GPU 3 did not become eligible within 12 seconds: {row}')
            time.sleep(min(POLL, remaining))
    finally:
        nv.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--wait-pid', type=int, required=True)
    args = parser.parse_args()
    run, pid = args.run, args.wait_pid
    require(socket.gethostname() == HOST and run.resolve() == run and run.parent == ROOT / 'runs',
            'Wrong host or run directory')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == GPU, 'GPU 3 UUID must be the only visible CUDA device')
    config = read(run / 'launch.json')
    require(pid == config['wait_pid'] and pid > 1, 'Unexpected predecessor PID')
    contract_path = REFERENCE / 'contract.json'
    contract = read(contract_path) if contract_path.is_file() else read(REFERENCE / 'config.json')['contract']
    stop(run)
    with (run / 'worker.pid').open('x') as stream:
        print(os.getpid(), file=stream)
    process_title(ALIAS, TITLE)
    (run / 'locks').mkdir(exist_ok=True)

    def status(phase, **details):
        dump(run / 'status.json', dict(phase=phase, pid=os.getpid(), wait_pid=pid, gpu_uuid=GPU,
             git_commit_sha=config['git_commit_sha'], at=datetime.now(BJ).isoformat(timespec='milliseconds'),
             retry=False, **details))

    try:
        import pynvml as nv
        from w2s.adopd_v6.student import run_student

        expected = (int(config['wait_start']), (b'msqv2-g1pr',))
        wait_for_exit(run, pid, expected, lambda: status('waiting'))
        exited = time.monotonic()
        with idle_gpu(run, nv) as row:
            status('loading', gpu_at_admission=row, exit_observed_to_admission_s=time.monotonic() - exited)
            run_student(ROOT, run, 'alfworld', contract, privileged=True, teacher_mode='self_frozen',
                        arms=('adopd_grpo',), initial_from=REFERENCE / 'alfworld')
        status('complete')
    except InterruptedError:
        if not (run / 'STOP').exists():
            raise
        status('stopped')
    except Exception as exc:
        status('failed', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
