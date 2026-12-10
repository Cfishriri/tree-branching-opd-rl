"""ALFWorld D_s0. The privileged teacher scores forks, and all four leaves train by GRPO."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from threading import Event
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.gpu3_eaf_wave2_first_r07 import FROZEN, SOURCE, acquire, copy_file, frozen, idle, lock_path, snapshot
from w2s.adopd_v6 import eaf_records, eaf_wave2
from w2s.adopd_v6.ipc import Client, FORK_GRPO_CLIENT, SUPERVISOR, serve
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

NAME = 'eaf_fork_grpo_20261210_r01'
RUN = ROOT / 'runs' / NAME
TMP = ROOT / 'tmp' / NAME
D = FORK_GRPO_CLIENT
GPUS = {'teacher': 1, D: 3}
TITLES = {'teacher': 'GPU13_free_by_0245_t', D: 'GPU13_free_by_0245_D'}


def stop_check():
    if (RUN / 'STOP').exists():
        raise InterruptedError('STOP')


def launch(role, uuid, fd):
    return launch_worker(RUN, TMP, Path(__file__).resolve(), role, TITLES[role], uuid, fd)


def launch_worker(run, tmp, entry, role, title, uuid, fd):
    scratch = tmp / role
    scratch.mkdir(mode=0o700, parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, EAF_LOCK_FD=str(fd), __PYVENV_LAUNCHER__=sys.executable,
               TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch), EAF_ROLE_TMP=str(scratch))
    with (run / f'{role}.log').open('xb') as log:
        return subprocess.Popen([title, '-B', '-u', str(entry), '--worker', role],
                                executable=sys.executable, env=env, pass_fds=(fd,), stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)


def verify_worker(run, nv, gpu):
    import fcntl
    uuid, fd = os.environ['CUDA_VISIBLE_DEVICES'], int(os.environ['EAF_LOCK_FD'])
    require(read(run / 'gpu_plan.json')['uuids'][str(gpu)] == uuid and
            os.path.samestat(os.fstat(fd), lock_path(uuid).stat()), 'GPU UUID/lock mismatch')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    row = snapshot(nv, gpu)
    require(row['uuid'] == uuid and idle(row), 'Target GPU changed or acquired a compute process')


def worker(role, nv, cfg):
    verify_worker(RUN, nv, GPUS[role])
    process_title('GPU13_0245_' + ('t' if role == 'teacher' else 'D'), TITLES[role])
    stop_check()
    if role == 'teacher':
        from w2s.adopd_v6.teacher import run_teacher
        run_teacher(RUN, cfg['contract'], expected_clients=(SUPERVISOR,), forward_clients=(D,), warn_low_headroom=True)
        return
    import torch
    from w2s.adopd_v6 import student
    from w2s.adopd_v6.eaf_runtime import pooled_benchmark
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    policy = student.Student('alfworld', cfg['contract'], seed=cfg['seeds'][0])
    bench, panels = student.load_alfworld_full(ROOT, policy.tokenizer, cfg['seeds'][0])
    (RUN / D).mkdir()
    dump(RUN / D / 'model.ready', dict(pid=os.getpid()))
    while not (RUN / 'teacher.ready').is_file():
        stop_check()
        time.sleep(.25)
    with pooled_benchmark(bench, os.environ['TMPDIR']) as bench:
        eaf_wave2.train(RUN, policy, bench, panels, D, cfg)


def supervise(nv, cfg):
    children = {}
    state = dict(pid=os.getpid(), retry=False, workers={})
    def phase(name):
        dump(RUN / 'status.json', dict(state, phase=name, at=now()))
    def guard(leases):
        stop_check()
        for role, gpu in GPUS.items():
            row = snapshot(nv, gpu)
            allowed = {children[role].pid} if role in children else set()
            require(row['uuid'] == leases[gpu][0] and not (set(row['pids']) - allowed),
                    f'GPU {gpu} UUID changed or foreign compute process appeared')
    try:
        phase('preparing')
        frozen(SOURCE, cfg)
        for name in FROZEN:
            copy_file(SOURCE / name, RUN / name)
        frozen(RUN, cfg)
        (RUN / 'ipc').mkdir()
        stop_check()
        with acquire(nv, tuple(GPUS.values())) as leases:
            dump(RUN / 'gpu_plan.json', dict(gpus=list(GPUS.values()), assignments=GPUS,
                                             uuids={gpu: lease[0] for gpu, lease in leases.items()}))
            try:
                for role, gpu in GPUS.items():
                    guard(leases)
                    child = launch(role, *leases[gpu])
                    children[role] = child
                    state['workers'][role] = dict(pid=child.pid, gpu=gpu, uuid=leases[gpu][0])
                    phase('loading')
                ready = False
                while True:
                    guard(leases)
                    require(children['teacher'].poll() is None, 'Teacher exited before supervisor DONE')
                    if not ready and (RUN / 'teacher.ready').is_file() and (RUN / D / 'model.ready').is_file():
                        ready = True
                        phase('running_D_s0')
                    rc = children[D].poll()
                    if rc is not None:
                        require(rc == 0 and read(RUN / D / 'complete.json')['forests'] == 128,
                                f'D_s0 incomplete, exit code {rc}')
                        break
                    time.sleep(.25)
                evaluated = eaf_records.checkpoint_rows(RUN, D, 128)
                baseline = eaf_records.baseline(RUN, 1)
                eaf_records.mcnemar(evaluated, baseline)  # Verify the identical ordered 274-task roster.
                state.update(evaluated=len(evaluated), won=sum(row['won'] for row in evaluated))
                phase('releasing_teacher')
                Client(RUN / 'ipc/t.sock', cfg['contract'], SUPERVISOR).done()
                while children['teacher'].poll() is None:
                    guard(leases)
                    time.sleep(.25)
                require(children['teacher'].returncode == 0, 'Teacher exited unsuccessfully after DONE')
            finally:
                if any(child.poll() is None for child in children.values()):
                    (RUN / 'STOP').touch(exist_ok=True)
                for role, child in children.items():
                    rc = child.wait()
                    state['workers'][role]['exit_code'] = rc
                    dump(RUN / f'{role}.exit.json', dict(exit_code=rc, retry=False))
                    scratch = TMP / role
                    if scratch.is_dir() and scratch.resolve() == scratch.absolute():
                        shutil.rmtree(scratch)
        phase('completed')
    except InterruptedError:
        phase('stopped')
    except BaseException as exc:
        state['error'] = repr(exc)
        phase('failed')
        raise


def ipc_check(contract, role=D, turn=7):
    import numpy as np
    ready, stopped = Event(), Event()
    served = []
    def score(req):
        served.append((req['benchmark'], req['forest'], req['turn']))
        yield req['rows'], np.ones((1, 4), dtype='<f4')
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as tmp, ThreadPoolExecutor(max_workers=1) as pool:
        path = Path(tmp) / 't.sock'
        server = pool.submit(serve, path, contract, score, vocab=4, ready=ready.set, stopped=stopped.is_set,
                             expected_clients=(SUPERVISOR,), forward_clients=(role,))
        try:
            require(ready.wait(5), 'CPU IPC preflight failed to bind')
            client = Client(path, contract, role, vocab=4)
            reply = list(client.request('forward', 0, turn, prompt=[1], raw=[2], rows=[0], temperature=.8))
            require((reply[0][1] == 1).all() and served == [(role, 0, turn)], f'{role} forward IPC failed')
            try:
                client.propose_action(0, 7, prompt=[1], thought_prefix=[], legal_commands=['look'], excluded_command='look')
            except ValueError:
                pass
            else:
                raise AssertionError(f'{role} teacher action request succeeded')
            Client(path, contract, SUPERVISOR).done()
            server.result(timeout=5)
        finally:
            stopped.set()


def verified_baseline(cfg):
    from w2s.adopd_v6 import eaf_wave1, student, teacher
    from w2s.adopd_v6.model import STUDENT, TEACHER, model_fingerprint, token_contract
    frozen(SOURCE, cfg)
    tokenizer, student_sha = token_contract(STUDENT)
    _, teacher_sha = token_contract(TEACHER)
    require(student_sha == teacher_sha == cfg['contract']['tokenizer_sha'] and
            model_fingerprint(TEACHER) == cfg['contract']['model_sha'], 'Model/tokenizer contract mismatch')
    _, panels = student.load_alfworld_full(ROOT, tokenizer, cfg['seeds'][0])
    tasks = eaf_records.fixed_tasks(panels)
    baseline = eaf_records.eval_rows(SOURCE / 'gpu1_base/eval_0k.jsonl', '0k', tasks=tasks)
    require((student.DEPTH['alfworld'], eaf_wave1.TRAIN_TURNS, eaf_wave1.EVAL_TURNS, eaf_wave1.NEW_TOKENS,
             eaf_wave1.EVAL_BATCH_SIZE, eaf_wave1.ROLLOUT_BATCH, eaf_wave1.FORESTS_PER_UPDATE) == (8,35,50,96,32,8,4),
            'Frozen ALFWorld protocol changed')
    return baseline


def preflight(cfg):
    import torch
    baseline = verified_baseline(cfg)
    ipc_check(cfg['contract'])
    require(not torch.cuda.is_initialized(), 'CPU preflight initialized CUDA')
    print(json.dumps(dict(cpu_preflight='passed', cuda_initialized=False, cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                          git_commit_sha=cfg['git_commit_sha'], r06_sha256=cfg['r06_sha256'], baseline_rows=len(baseline),
                          baseline_won=sum(r['won'] for r in baseline), ipc='D_s0 forward OK, proposal denied, supervisor DONE',
                          seeds=cfg['seeds'], selected_lr=1e-4, scheduled_updates=32, forests=128,
                          scratch=os.environ['TMPDIR'], run_started=(RUN / 'status.json').exists())), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher-gpu', type=int, default=1, choices=[1])
    p.add_argument('--student-gpu', type=int, default=3, choices=[3])
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--worker', choices=GPUS)
    args = p.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / NAME, 'Wrong host or release')
    cfg = read(RELEASE / 'eaf_launch.json')
    require(cfg['release'] == cfg['contract']['run_id'] == NAME and cfg['retry'] is False and cfg['seeds'] == [20261207]
            and cfg['git_commit_sha'] == cfg['GIT_COMMIT_SHA'], 'Invalid launch configuration')
    scratch = TMP / (args.worker or 'supervisor')
    require(scratch.resolve() == scratch and all(Path(os.environ[k]) == scratch for k in ('TMPDIR','TEMP','TMP')),
            'Launch through the role-specific scratch environment')
    if not args.worker:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Supervisor requires empty CUDA_VISIBLE_DEVICES')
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
            require(not (RUN / 'status.json').exists(), 'Run already started, retry=false')
            stop_check()
            signal.signal(signal.SIGTERM, lambda *_: (RUN / 'STOP').touch(exist_ok=True))
            supervise(nv, cfg)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
