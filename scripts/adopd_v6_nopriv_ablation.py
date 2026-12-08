"""Run the public-only 32B ablation against a separately managed teacher."""
import argparse
import fcntl
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.adopd_v6_chain import BIN, health
from scripts.musique_frontier_pi_watcher import identity, is_holder, pidfd_api, query
from w2s.adopd_v6.ipc import Client
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

RUN = ROOT / 'runs/adopd_v6_nopriv_ablation_20261208'
REFERENCE = ROOT / 'runs/adopd_v6_qwen3_32b_bf16_to_8b_3bench/20261208_run06'
OLD_STAGE2_STOP = ROOT / 'runs/musique_v2_qwen3_20261208_run06/STOP'
SCIENCE_PID = 34010
ALIAS = {'alfworld': 'adopd-8b-alf', 'musique': 'adopd-8b-msq'}
FINAL = {'musique': 400, 'alfworld': 134}
HOLDERS = {1: 28280, 2: 27912, 3: 27913}


def inventory():
    until = time.monotonic() + 8
    rows = {}
    for index, uuid, util, used, free in query(
            '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free', until):
        rows[uuid] = dict(index=int(index), uuid=uuid, util=int(util), used_mib=int(used),
                          free_mib=int(free), apps=[])
    for uuid, pid, name, mib in query('--query-compute-apps=gpu_uuid,pid,process_name,used_memory', until):
        rows[uuid]['apps'].append(dict(pid=int(pid), name=name, mib=int(mib) if mib.isdecimal() else None))
    return {row['index']: row for row in rows.values()}


def eligible(row):
    return (row['free_mib'] >= 65_536 and row['util'] < 3 and all(
        app['pid'] == HOLDERS[row['index']] and app['mib'] is not None and app['mib'] <= 8192
        and is_holder(identity(app['pid'])) for app in row['apps']))


def dispatch(run, name, row):
    uuid, alias = row['uuid'], ALIAS[name]
    path = run / 'locks' / f'{uuid}.lock'
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None, False
        current = inventory()[row['index']]
        if current['uuid'] != uuid or not eligible(current) or (run / 'STOP').exists():
            return None, True
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, ADOPD_LOCK_FD=str(fd),
                   __PYVENV_LAUNCHER__=str(BIN / alias))
        with (run / f'{name}.log').open('xb') as log:
            process = subprocess.Popen([alias, '-B', '-u', __file__, str(run), '--worker', name],
                executable=str(BIN / alias), env=env, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT)
        return process, False
    finally:
        os.close(fd)


def worker(run, contract, name):
    process_title(ALIAS[name], f'adopd_v6_nopriv_{name}_8b')
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    lock = os.fstat(int(os.environ['ADOPD_LOCK_FD']))
    canonical = (run / 'locks' / f'{uuid}.lock').stat()
    require((lock.st_dev, lock.st_ino) == (canonical.st_dev, canonical.st_ino), 'GPU lock mismatch')
    from w2s.adopd_v6.student import run_student
    run_student(ROOT, run, name, contract, privileged=False, arms=('adopd_grpo',), initial_from=REFERENCE / name)


def verify(run, name):
    out = run / name / 'adopd_grpo'
    summary = read(out / 'summary.json')
    require((run / name / 'complete.json').is_file() and read(out / 'update8.json')['pass_gate'],
            f'{name} failed Update-8 or lacks completion')
    with (out / 'final.jsonl').open(encoding='utf-8') as rows:
        require(summary['train_gen_tokens'] == 160_000 and summary['final_count'] == FINAL[name]
                and sum(1 for _ in rows) == FINAL[name], f'{name} budget or blind evaluation is incomplete')


def supervise(run, contract, cfg):
    process_title('adopd-v6-chain', 'adopd-v6-chain')
    with (run / 'dispatcher.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (run / 'status.json').exists() and not (run / 'STOP').exists(), 'Run already used or stopped')
        # The old supervisor keeps all canonical locks through ScienceWorld; its STOP prevents a second dispatch.
        require(OLD_STAGE2_STOP.is_file(), 'Run06 follow-on is not stopped')
        (run / 'locks').mkdir(mode=0o700, exist_ok=False)
        manage(run, contract, cfg)


def manage(run, contract, cfg):
    pending, active, results = list(ALIAS), {}, {}
    g3_since, healthy, settled, failure = None, False, False, None
    launch_info = {}

    def status(phase, **more):
        dump(run / 'status.json', dict(phase=phase, dispatcher_pid=os.getpid(), at=now(),
             git_commit_sha=cfg['git_commit_sha'], teacher_healthy=healthy, pending=pending,
             arms=launch_info, results=results, retry=False, **more))

    status('waiting_teacher')
    last_signature = None
    science_fd = None
    try:
        open_fd, _ = pidfd_api()
        require(open_fd is not None, 'Linux pidfd is unavailable')
        try:
            science_fd = open_fd(SCIENCE_PID)
        except ProcessLookupError:
            pass
        while True:
            stopping = (run / 'STOP').exists()
            ready = (run / 'teacher.ready').is_file()
            if ready and not healthy:
                if not (run / 'teacher.healthy').exists():
                    health(run, dict(contract=contract))
                healthy = True
            for name, (process, gpu) in list(active.items()):
                if process.poll() is None:
                    continue
                error = None
                try:
                    require(process.returncode == 0, f'{name} exited {process.returncode}')
                    verify(run, name)
                except (OSError, ValueError, RuntimeError, KeyError) as exc:
                    error = str(exc)
                results[name] = dict(exit_code=process.returncode, error=error, at=now())
                del active[name]
                failure = failure or error
            if not active and (stopping or failure or not pending):
                break
            if healthy and not (run / 'ipc/t.sock').is_socket():
                raise RuntimeError('Teacher socket disappeared before experiment completion')
            phase = 'waiting_teacher'
            if healthy and not stopping and not failure:
                rows = inventory()
                require([rows[i]['uuid'] for i in range(4)] == cfg['gpu_uuids'], 'GPU topology changed')
                instant = time.monotonic()
                g3_since = (instant if g3_since is None else g3_since) if eligible(rows[3]) else None
                for gpu in (1, 2, 3):
                    if not pending:
                        break
                    if (gpu in [slot for _, slot in active.values()] or not eligible(rows[gpu])
                            or (gpu == 2 and science_fd is not None)
                            or (gpu == 3 and (g3_since is None or instant - g3_since < 30))):
                        continue
                    name = pending[0]
                    process, changed = dispatch(run, name, rows[gpu])
                    if gpu == 3 and changed:
                        g3_since = None
                    if process is not None:
                        pending.pop(0)
                        active[name] = (process, gpu)
                        launch_info[name] = dict(pid=process.pid, gpu=gpu, alias=ALIAS[name], started_beijing=now())
                phase = 'running' if active else 'waiting_gpu_lock_or_idle'
            elif active:
                phase = 'draining'
            signature = (phase, tuple(pending), tuple(results))
            if signature != last_signature:
                status(phase)
                last_signature = signature
            if pending and not stopping and not failure and science_fd is not None:
                if select.select([science_fd], [], [], .25)[0]:
                    os.close(science_fd)
                    science_fd = None
            else:
                time.sleep(1 if pending and not stopping and not failure else 5)
        if healthy:
            for name in (*ALIAS, 'scienceworld'):
                Client(run / 'ipc/t.sock', contract, name).done()
            settled = True
        status('stopped' if stopping else 'failed' if failure else 'complete', teacher_done=settled)
    except BaseException as exc:
        status('failed', error=repr(exc), teacher_done=settled)
        raise
    finally:
        if science_fd is not None:
            os.close(science_fd)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--worker', choices=tuple(ALIAS))
    args = parser.parse_args()
    require(socket.gethostname() == HOST and args.run == RUN and RUN.resolve() == RUN,
            'Wrong host or run directory')
    contract = read(RUN / 'contract.json')
    if args.worker:
        worker(RUN, contract, args.worker)
    else:
        supervise(RUN, contract, read(RUN / 'ablation_config.json'))
