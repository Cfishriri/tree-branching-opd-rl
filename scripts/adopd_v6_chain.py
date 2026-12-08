"""Switch the specifically authorized old workers and chain the two immutable releases."""
import argparse
from contextlib import ExitStack
from datetime import timedelta
import json
import os
from pathlib import Path
import select
import shlex
import signal
import socket
import subprocess
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.musique_frontier_pi_watcher import identity, is_holder, pidfd_api, query
from w2s.adopd_v6.ipc import BENCHMARKS, CONTEXT, Client
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import ROOT, HOST, BJ, idle, now, require, stop

EXPERIMENT = 'adopd_v6_qwen3_32b_bf16_to_8b_3bench'
OLD = ROOT / 'runs/unified_2bench_32b8b_manual_20261207_233620'
OLD_PIDS = (47352, 47355, 47358, 47361)
HOLDER_PIDS = (27911, 28280, 27912, 27913)
ALIASES = ('adopd-32b-tchr', 'adopd-8b-alf', 'adopd-8b-sci', 'adopd-8b-msq', 'adopd-v6-chain',
           'msqv2-g1pr', 'msqv2-g3a', 'msqv2-g3b', 'msqv2-g3c')
FULL = ('adopd_v6_teacher_32b_bf16', 'adopd_v6_alfworld_8b', 'adopd_v6_scienceworld_8b', 'adopd_v6_musique_8b')
BIN = ROOT / '.venv-agentic/bin'
RECEIPT = ROOT / 'runs/agentic_v4_opd_20261130/adopd_v6_4gpu_chain_receipt_20261208.json'


def proc_record(pid):
    proc = Path(f'/proc/{pid}')
    ident = identity(pid)
    if ident is None:
        return None
    fields = (proc / 'stat').read_bytes().rsplit(b')', 1)[1].split()
    return dict(pid=pid, start=ident[1], argv=[os.fsdecode(arg) for arg in ident[2]],
                uid=proc.stat().st_uid, ppid=int(fields[1]))


def pin_old():
    result = []
    for pid, arm in zip(OLD_PIDS, ('musique_disagreement_opd_grpo', 'musique_root_grpo',
                                  'alfworld_disagreement_opd_grpo', 'alfworld_root_grpo')):
        entry = proc_record(pid)
        require(entry and entry['uid'] == os.getuid() and entry['ppid'] == 1
                and entry['argv'][0] == str(BIN / 'python')
                and 'w2s.unified_disagreement_opd.train' in entry['argv']
                and str(OLD / arm) in entry['argv'], f'Old PID {pid} no longer matches the authorized run')
        result.append(entry)
    return result


def snapshot(cfg, *, old=False, deadline=None):
    until = deadline if deadline is not None else time.monotonic() + 8
    rows = {}
    for i, uuid, name, util, used, free, total in query(
            '--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.free,memory.total', until):
        rows[uuid] = dict(index=int(i), uuid=uuid, name=name, util=int(util), used_mib=int(used),
                          free_mib=int(free), total_mib=int(total), pids=[], verified_holders=[], apps=[])
    ordered = sorted(rows.values(), key=lambda r: r['index'])
    require(tuple(r['uuid'] for r in ordered) == tuple(cfg['gpu_uuids']), 'GPU topology changed')
    for uuid, pid, name, mib in query('--query-compute-apps=gpu_uuid,pid,process_name,used_memory', until):
        pid = int(pid)
        row = rows[uuid]
        row['pids'].append(pid)
        row['apps'].append(dict(pid=pid, name=name, mib=int(mib)))
        if old and pid == OLD_PIDS[row['index']]:
            continue
        expected = cfg['holders'][str(pid)] if str(pid) in cfg['holders'] else None
        require(expected and pid == HOLDER_PIDS[row['index']] and int(mib) <= 8192
                and is_holder(identity(pid)) and proc_record(pid) == expected,
                f'Unverified compute app on GPU {row["index"]} PID {pid}')
        row['verified_holders'].append(pid)
    if old:
        require(all(pid in row['pids'] for row, pid in zip(ordered, OLD_PIDS)), 'Old GPU worker mapping changed')
    return ordered


def old_switch(run, cfg):
    require(pin_old() == cfg['old_workers'], 'Old workers changed after staging')
    open_fd, send = pidfd_api()
    require(open_fd is not None, 'pidfd unavailable')
    with ExitStack() as cleanup:
        descriptors = []
        for expected in cfg['old_workers']:
            fd = open_fd(expected['pid'])
            cleanup.callback(os.close, fd)
            require(proc_record(expected['pid']) == expected, 'Old PID changed after acquiring pidfd')
            descriptors.append(fd)
        before = snapshot(cfg, old=True)
        require(pin_old() == cfg['old_workers'], 'Old worker identity changed during GPU admission')
        stop(run)
        for fd in descriptors:
            send(fd, signal.SIGTERM)
        remaining = set(descriptors)
        deadline = time.monotonic() + 15
        while remaining:
            retired, _, _ = select.select(remaining, [], [], max(0, deadline - time.monotonic()))
            require(retired, 'Old workers did not exit after SIGTERM')
            remaining.difference_update(retired)
        dump(run / 'previous_workers.json', dict(before=before, signaled=list(OLD_PIDS), at=now()))


def lock_all(cfg, stack):
    import fcntl

    fds = []
    for uuid in cfg['gpu_uuids']:
        path = ROOT / 'deployment/locks' / f'{uuid}.lock'
        require(path.resolve() == path, 'Unsafe UUID lock path')
        fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fds.append(fd)
    return fds


def gpu_idle(rows):
    return all(idle(row, allow_signals=False, holder_pids=row['verified_holders']) for row in rows)


def wait_gpu_idle(run, cfg):
    deadline = time.monotonic() + 10
    rows = None
    while True:
        stop(run)
        try:
            rows = snapshot(cfg, deadline=deadline)
        except (TimeoutError, subprocess.TimeoutExpired):
            if rows is None:
                raise
            break
        if gpu_idle(rows):
            return
        remaining = deadline - time.monotonic()
        if remaining <= .5:
            break
        time.sleep(.5)
    dump(run / 'gpu_admission_rejected.json', dict(at=now(), rows=rows))
    require(False, 'GPU is active after old-worker exit')


def stage2(run, cfg, fds, *, inspect=snapshot, execute=os.execve):
    stage = Path(cfg['stage2_run'])
    stop(run)
    stop(stage)
    rows = inspect(cfg)
    require(gpu_idle(rows), 'Stage 2 handoff found GPU activity')
    stage_cfg = read(stage / 'config.json')
    stage_cfg['started_beijing'] = now()
    dump(stage / 'config.json', stage_cfg)
    dump(stage / 'inherited_inventory.json', rows)
    for fd in fds:
        os.set_inheritable(fd, True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', ADOPD_INHERITED_LOCKS=','.join(map(str, fds)))
    executable = str(BIN / ALIASES[4])
    execute(executable, [ALIASES[4], '-B', '-u', str(Path(cfg['stage2_release']) / 'scripts/musique_v2_dedag_4gpu.py'),
                         str(stage)], env)


def start_worker(run, role, index, fd, uuid):
    alias = ALIASES[index]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, ADOPD_LOCK_FD=str(fd),
               __PYVENV_LAUNCHER__=str(BIN / alias))
    with (run / f'{role}.log').open('xb') as log:
        return subprocess.Popen([FULL[index], '-B', '-u', __file__, str(run), '--worker', role],
            executable=str(BIN / alias), env=env, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT)


def worker(run, cfg, role):
    index = ('teacher', *BENCHMARKS).index(role)
    process_title(ALIASES[index], FULL[index])
    fd = int(os.environ['ADOPD_LOCK_FD'])
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    locked, canonical = os.fstat(fd), (ROOT / 'deployment/locks' / f'{uuid}.lock').stat()
    require(uuid == cfg['gpu_uuids'][index] and (locked.st_dev, locked.st_ino) == (canonical.st_dev, canonical.st_ino),
            'Worker GPU or inherited UUID lock is wrong')
    if role == 'teacher':
        from w2s.adopd_v6.teacher import run_teacher
        run_teacher(run, cfg['contract'])
    else:
        from w2s.adopd_v6.student import run_student
        run_student(ROOT, run, role, cfg['contract'])


def health(run, cfg):
    client = Client(run / 'ipc/t.sock', cfg['contract'], 'health')
    blocks = list(client.request('forward', prompt=[151644] * (CONTEXT - 8), raw=[151645] * 8,
                                 rows=list(range(8)), temperature=.8))
    import numpy as np
    require(len(blocks) == 1 and np.isfinite(blocks[0][1]).all(), 'Nonfinite teacher health output')
    (run / 'teacher.healthy').touch(exist_ok=False)


def commands(run, cfg):
    path = shlex.quote(str(run))
    launch = (f'cd {ROOT} && setsid nohup env CUDA_VISIBLE_DEVICES="" '
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'JAVA_HOME={ROOT}/tools/jdk PATH={ROOT}/tools/jdk/bin:$PATH TMPDIR={run}/tmp HF_HOME={run}/cache '
        f'{BIN / ALIASES[4]} -B -u {RELEASE}/scripts/adopd_v6_chain.py {path}')
    if cfg.get('allow_signals', True):
        launch += ' --switch'
    launch = f'(set -C\n{launch} > {path}/chain.log 2>&1 < /dev/null &\n)'
    return dict(launch=launch, logs=f'tail -F {path}/chain.log {path}/teacher_server_metrics.jsonl {path}/{{alfworld,scienceworld,musique}}.log',
                health=f'cat {path}/live.json && nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv',
                stop=f'touch {path}/STOP {cfg["stage2_run"]}/STOP')


def live_evidence(run, cfg, children, started):
    until = time.monotonic() + 6
    observed = {int(pid): (uuid, name, int(mib)) for uuid, pid, name, mib in
                query('--query-compute-apps=gpu_uuid,pid,process_name,used_memory', until)}
    if any(p.pid not in observed or p.poll() is not None for p in children.values()):
        return False
    evidence = []
    for (role, p), alias, full, uuid in zip(children.items(), ALIASES[:4], FULL, cfg['gpu_uuids']):
        gpu, shown, mib = observed[p.pid]
        proc = Path(f'/proc/{p.pid}')
        comm = (proc / 'comm').read_text().strip()
        exe = Path(os.readlink(proc / 'exe'))
        require(gpu == uuid and comm == alias and exe == BIN / alias and Path(shown).name in (alias, full),
                f'Live GPU process name verification failed for {role}: {comm}, {shown}, {exe}')
        ps = subprocess.check_output(['ps', '-o', 'pid=,comm=,args=', '-p', str(p.pid)], text=True).strip()
        evidence.append(dict(role=role, pid=p.pid, uuid=gpu, memory_mib=mib, nvidia_smi_name=shown, ps=ps, exe=str(exe)))
    metrics = [json.loads(line) for line in (run / 'teacher_server_metrics.jsonl').read_text().splitlines()]
    first = next((m for m in metrics if m['event'] == 'first_request'), None)
    if not first:
        return False
    data = dict(stage1_release=str(RELEASE), stage1_run=str(run), stage2_release=cfg['stage2_release'],
                stage2_run=cfg['stage2_run'], chain_pid=os.getpid(), gpu_processes=evidence, start_beijing=started.isoformat(),
                teacher_startup=metrics[0], teacher_first_request=first, focused_tests=cfg['tests'], retry=False,
                stage1_eta=[(started + timedelta(hours=h)).isoformat() for h in (5, 23)],
                stage2_eta=[(started + timedelta(hours=h)).isoformat() for h in (10, 41)],
                eta_basis='Protocol wall-clock scenarios until service and rollout throughput is measured', commands=commands(run, cfg))
    dump(run / 'live.json', data)
    dump(Path(cfg.get('receipt', RECEIPT)), data)
    return True


def supervise(run, cfg, switch):
    from datetime import datetime

    process_title(ALIASES[4], ALIASES[4])
    require(socket.gethostname() == HOST and run.parent == ROOT / 'runs' / EXPERIMENT and run == run.resolve(), 'Host or run mismatch')
    require(RELEASE == Path(cfg['stage1_release']) and cfg['retry'] is False and cfg['staged_verified'], 'Staging incomplete')
    receipt = Path(cfg.get('receipt', RECEIPT))
    require(not receipt.exists() and not (run / 'chain_status.json').exists(), 'Use an unused verified run')
    require(not switch or cfg.get('allow_signals', True), 'Old-worker switch disabled for this run')
    start = datetime.now(BJ)
    children, exits = {}, {}
    stop(run)
    stop(Path(cfg['stage2_run']))
    with ExitStack() as stack:
        fds = lock_all(cfg, stack)
        try:
            if switch:
                old_switch(run, cfg)
            wait_gpu_idle(run, cfg)
            (run / 'ipc').mkdir(mode=0o700, exist_ok=False)
            dump(run / 'chain_status.json', dict(stage='launching', pid=os.getpid(), at=now(), retry=False))
            for i, role in enumerate(('teacher', *BENCHMARKS)):
                children[role] = start_worker(run, role, i, fds[i], cfg['gpu_uuids'][i])
            open_fd, _ = pidfd_api()
            descriptors = {role: open_fd(child.pid) for role, child in children.items()}
            for fd in descriptors.values():
                stack.callback(os.close, fd)
            warmed, live, settled = False, False, set()
            while len(exits) < len(children):
                stop(run)
                for role, p in children.items():
                    if role not in exits and p.poll() is not None:
                        exits[role] = p.returncode
                        dump(run / 'chain_status.json', dict(stage='stage1', exit_codes=exits, at=now(), retry=False))
                if not warmed:
                    require('teacher' not in exits, 'Teacher exited before real IPC health check')
                    if (run / 'teacher.ready').exists():
                        health(run, cfg)
                        warmed = True
                if warmed and 'teacher' not in exits:
                    for role in set(exits).intersection(BENCHMARKS) - settled:
                        if exits[role]:
                            try:
                                Client(run / 'ipc/t.sock', cfg['contract'], role).done()
                            except OSError:
                                pass
                        settled.add(role)
                if warmed and not live and not exits:
                    live = live_evidence(run, cfg, children, start)
                pending = [fd for role, fd in descriptors.items() if role not in exits]
                if pending:
                    select.select(pending, [], [], .25 if not live else 1)
            require(not any(exits.values()), f'Stage 1 settled with failed workers: {exits}')
            for name, n in zip(BENCHMARKS, (134, 100, 400)):
                out = run / name
                require((out / 'complete.json').is_file() and read(out / 'adopd_grpo/update8.json')['pass_gate'], f'{name} did not pass')
                for arm in ('adopd_grpo', 'root_grpo'):
                    summary = read(out / arm / 'summary.json')
                    require(summary['train_gen_tokens'] == 160_000 and summary['final_count'] == n, f'{name} {arm} incomplete')
            dump(run / 'chain_status.json', dict(stage='stage2_exec', exit_codes=exits, at=now(), retry=False))
            stage2(run, cfg, fds)
        except BaseException as exc:
            dump(run / 'chain_failure.json', dict(error=repr(exc), exit_codes=exits, at=now(), retry=False))
            raise
        finally:
            for child in children.values():
                if child.poll() is None:
                    child.terminate()
            for child in children.values():
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--switch', action='store_true')
    parser.add_argument('--worker', choices=('teacher', *BENCHMARKS))
    args = parser.parse_args()
    config = read(args.run / 'config.json')
    if args.worker:
        worker(args.run, config, args.worker)
    else:
        supervise(args.run, config, args.switch)
