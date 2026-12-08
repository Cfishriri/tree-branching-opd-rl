"""Run the authorized ALFWorld and MuSiQue workers on physical GPUs 0 and 2."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from w2s.adopd_v6.ipc import Client
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

BIN = ROOT / '.venv-agentic/bin'
ROOT_RUN = ROOT / 'runs/root_opd_alfworld_32b_priv_20261208'
FOLLOWUP = ROOT / 'runs/musique_v2_gpu02_followup_20261208'
REFERENCE = ROOT / 'runs/adopd_v6_qwen3_32b_bf16_to_8b_3bench/20261208_run06'
HISTORY = ROOT / 'runs/musique_v2_qwen3_plan_a_20261208'
CHECKPOINT = 'G1_PR_block21_checkpoint.pt'
GPUS = {0: 'GPU-9e08ee9d-2b89-e226-f49a-f6bd96dd7cb7', 2: 'GPU-34c88f6b-c903-1130-23d0-91735daf479c'}
PREDECESSORS = {0: (34778, 311123469), 2: (34010, 308982917)}
TITLES = {'teacher': ('adopd-32b-tchr', 'adopd_32b_tchr_gpu13_free_by_2000'),
          'alfworld': ('root-opd-alf', 'root_opd_alf_8b_gpu13_free_by_2000'),
          'G1_PR': ('msqv2-g1pr', 'msqv2-g1pr'), 'G3_C': ('msqv2-g3c', 'msqv2-g3c')}
POLL, HANDOFF = .25, 10


def stopped():
    return any((run / 'STOP').exists() for run in (ROOT_RUN, FOLLOWUP))


def predecessor_alive(gpu):
    pid, start = PREDECESSORS[gpu]
    try:
        fields = Path(f'/proc/{pid}/stat').read_bytes().rsplit(b')', 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[0] not in (b'Z', b'X') and int(fields[19]) == start


def idle(nv, gpu):
    handle = nv.nvmlDeviceGetHandleByUUID(GPUS[gpu])
    require(nv.nvmlDeviceGetIndex(handle) == gpu, 'GPU UUID/index mismatch')
    return (not nv.nvmlDeviceGetComputeRunningProcesses(handle)
            and nv.nvmlDeviceGetMemoryInfo(handle).free // 2**20 >= 65_536
            and nv.nvmlDeviceGetUtilizationRates(handle).gpu < 3)


def lock_path(uuid):
    return ROOT / 'deployment/locks' / f'{uuid}.lock'


def launch(nv, role, gpu):
    import fcntl

    uuid = GPUS[gpu]
    if stopped() or predecessor_alive(gpu) or not idle(nv, gpu):
        return None
    path = lock_path(uuid)
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        if not idle(nv, gpu) or stopped():
            return None
        alias, title = TITLES[role]
        executable = str(BIN / alias)
        run = ROOT_RUN if role in ('teacher', 'alfworld') else FOLLOWUP
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, GPU02_LOCK_FD=str(fd),
                   __PYVENV_LAUNCHER__=executable, TMPDIR=str(ROOT_RUN / 'tmp'),
                   HF_HOME=str(ROOT_RUN / 'cache'))
        with (run / f'{role}.log').open('xb') as log:
            return subprocess.Popen([title, '-B', '-u', str(Path(__file__).resolve()), '--worker', role],
                                    executable=executable, env=env, pass_fds=(fd,), stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        os.close(fd)


def worker(role, cfg):
    import fcntl

    process_title(*TITLES[role])
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    allowed = {'teacher': (GPUS[0],), 'alfworld': (GPUS[2],)}.get(role, tuple(GPUS.values()))
    require(uuid in allowed, f'Unexpected CUDA UUID for {role}')
    fd = int(os.environ['GPU02_LOCK_FD'])
    require(os.path.samestat(os.fstat(fd), lock_path(uuid).stat()), 'Wrong inherited GPU lock')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if stopped():
        raise InterruptedError('STOP')
    if role == 'teacher':
        from w2s.adopd_v6.teacher import run_teacher
        run_teacher(ROOT_RUN, cfg['contract'], expected_clients=('alfworld',))
    elif role == 'alfworld':
        from w2s.adopd_v6.student import run_student
        run_student(ROOT, ROOT_RUN, 'alfworld', cfg['contract'], arms=('adopd_grpo',), fork_mode='root',
                    initial_from=REFERENCE / 'alfworld', notify_teacher_done=False)
    else:
        from w2s.musique_frontier_pi import v2
        protocol = read(FOLLOWUP / 'config.json')
        slot, = [slot for slot in protocol['slots'] if slot['slot_id'] == role]
        resume = dict(resume_checkpoint=FOLLOWUP / CHECKPOINT, resume_history=HISTORY) if role == 'G1_PR' else {}
        v2.train(FOLLOWUP, protocol, **slot, **resume)


def verify_alfworld():
    out = ROOT_RUN / 'alfworld/adopd_grpo'
    summary = read(out / 'summary.json')
    with (out / 'final.jsonl').open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    panel = read(ROOT_RUN / 'alfworld/panels.json')['final']
    require((ROOT_RUN / 'alfworld/complete.json').exists() and read(out / 'update8.json')['pass_gate']
            and summary['train_gen_tokens'] == 160_000 and summary['final_count'] == 134
            and len(rows) == 134 and [row['task_id'] for row in rows] == panel
            and all(row['mark'] == 160_000 for row in rows), 'Root-OPD ALFWorld delivery incomplete')


@contextmanager
def report(cfg):
    status = dict(pid=os.getpid(), git_commit_sha=cfg['git_commit_sha'], retry=False,
                  workers={}, results={})

    def write(phase):
        dump(ROOT_RUN / 'status.json', dict(status, phase=phase, at=now()))

    try:
        yield status, write
    except BaseException as exc:
        status['error'] = repr(exc)
        write('supervisor_failed')
        raise


def supervise(nv, cfg):
    active = {}
    with report(cfg) as (status, write):
        results, workers = status['results'], status['workers']

        def record(role, gpu):
            child = launch(nv, role, gpu)
            if child is None:
                return False
            active[role] = child
            workers[role] = dict(pid=child.pid, gpu=gpu, uuid=GPUS[gpu], started_beijing=now())
            return True

        def reap(phase):
            for role, child in list(active.items()):
                if child.poll() is None:
                    continue
                del active[role]
                result = dict(exit_code=child.returncode, at=now())
                if child.returncode == 0:
                    try:
                        if role == 'alfworld':
                            verify_alfworld()
                        elif role in ('G1_PR', 'G3_C'):
                            result['gated'] = (FOLLOWUP / f'{role}_delivery_gate_failed.json').exists()
                            require((FOLLOWUP / f'{role}_eval.json').is_file() or result['gated'],
                                    f'{role} has no evaluation or delivery gate result')
                    except (OSError, KeyError, ValueError, RuntimeError) as exc:
                        result['error'] = str(exc)
                else:
                    result['error'] = f'{role} exited {child.returncode}'
                results[role] = result
                write(phase)

        try:
            stage1(nv, cfg, active, results, record, reap, write)
            stage2(active, results, record, reap, write)
        finally:
            # Only children launched by this supervisor are eligible for cleanup.
            for child in active.values():
                if child.poll() is None:
                    child.terminate()
            for child in active.values():
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def stage1(nv, cfg, active, results, record, reap, write):
    from scripts.adopd_v6_chain import health

    pending = {'teacher': 0, 'alfworld': 2}
    warmed, sent_done, failure, settle_until = False, False, None, None
    terminating = {}

    def terminate(role):
        child = active[role]
        if role not in terminating:
            child.terminate()
            terminating[role] = time.monotonic() + HANDOFF
        elif time.monotonic() >= terminating[role] and child.poll() is None:
            child.kill()

    write('stage1_waiting')
    while pending or active:
        reap('stage1')
        if 'teacher' in results and not sent_done:
            failure = 'Teacher exited before supervisor DONE'
        stopping = stopped()
        if stopping or failure or any(r.get('error') for r in results.values()):
            pending.clear()
        for role, gpu in list(pending.items()):
            try:
                if record(role, gpu):
                    del pending[role]
                    write('stage1')
            except (OSError, RuntimeError) as exc:
                failure = repr(exc)
                pending.clear()
                break
        try:
            if 'teacher' in active and (ROOT_RUN / 'teacher.ready').exists():
                if stopping or failure or 'alfworld' in results:
                    if not sent_done:
                        Client(ROOT_RUN / 'ipc/t.sock', cfg['contract'], 'alfworld').done()
                        sent_done = True
                        settle_until = time.monotonic() + HANDOFF
                elif not warmed:
                    health(ROOT_RUN, cfg)
                    warmed = True
                    write('stage1_healthy')
        except (OSError, EOFError, ValueError, RuntimeError) as exc:
            failure = repr(exc)
        if (failure or stopping) and 'alfworld' in active and active['alfworld'].poll() is None:
            if failure or not (ROOT_RUN / 'STOP').exists():
                terminate('alfworld')
        if (failure or stopping) and 'teacher' in active and not sent_done:
            terminate('teacher')
        if sent_done and 'teacher' in active and time.monotonic() >= settle_until:
            failure = 'Teacher did not exit after DONE'
            terminate('teacher')
        if pending or active:
            time.sleep(POLL)
    if failure:
        results['stage1'] = dict(error=failure, at=now())
    write('stage1_settled')


def stage2(active, results, record, reap, write):
    pending = ['G1_PR', 'G3_C']
    available = set(GPUS)
    deadline = time.monotonic() + HANDOFF
    write('stage2_waiting')
    while pending or active:
        reap('stage2')
        if stopped():
            pending.clear()
        if pending and time.monotonic() >= deadline:
            for role in pending:
                results[role] = dict(error='No eligible GPU in the 10-second handoff window', at=now())
            pending.clear()
        for gpu in sorted(available):
            if not pending:
                break
            role = pending[0]
            try:
                if not record(role, gpu):
                    continue
            except (OSError, RuntimeError) as exc:
                results[role] = dict(error=repr(exc), at=now())
            pending.pop(0)
            available.remove(gpu)
            write('stage2')
        if pending or active:
            time.sleep(POLL if pending else 1)
    write('stopped' if stopped() else 'finished_with_failures' if any(r.get('error') for r in results.values())
          else 'finished_with_gates' if any(r.get('gated') for r in results.values()) else 'completed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=TITLES)
    args = parser.parse_args()
    require(socket.gethostname() == HOST and ROOT_RUN.resolve() == ROOT_RUN and FOLLOWUP.resolve() == FOLLOWUP
            and RELEASE == ROOT / 'releases/gpu02_root_opd_v2_20261208_r01', 'Wrong host or release/run path')
    cfg = read(ROOT_RUN / 'launch.json')
    if args.worker:
        worker(args.worker, cfg)
        return
    import fcntl
    import pynvml as nv

    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Supervisor must be CPU-only')
    with (ROOT_RUN / 'supervisor.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not stopped() and not (ROOT_RUN / 'status.json').exists() and cfg['retry'] is False,
                'Run is stopped, already used, or not staged')
        nv.nvmlInit()
        try:
            supervise(nv, cfg)
        finally:
            nv.nvmlShutdown()


if __name__ == '__main__':
    main()
