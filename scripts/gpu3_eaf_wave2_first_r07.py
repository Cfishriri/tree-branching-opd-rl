"""Staged r06 handoff and dual-student ALFWorld supervisor."""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.gpu02_eaf_wave1_smoke_and_e import idle, lock_path, snapshot, stage2_summary, uuid_lock
from w2s.adopd_v6 import eaf_records as records, eaf_wave2
from w2s.adopd_v6.ipc import Client, SUPERVISOR
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

RUN = ROOT / 'runs/eaf_val_20261210_r07'
SOURCE = ROOT / 'runs/eaf_val_20261210_r06'
TMP = ROOT / 'tmp' / RUN.name
RELEASE_NAME = 'eaf_val_3gpu_20261210_r07'
BASE_GPU = 1  # Frozen r06 evaluation identity, independent of r07 assignment.
E_ROLES = ('E_s0', 'E_s1')
ROLES = ('teacher', *eaf_wave2.WAVE2_CHAIN, *E_ROLES)
FROZEN = ('lr_decision.json', 'probe_64.json', 'determinism_check.json', 'gpu1_base/eval_0k.jsonl',
          *(f'{arm}/{name}.jsonl' for arm in ('smoke_lr_1e4', 'smoke_lr_5e5') for name in ('updates', 'probe_metrics')))


def frozen(source, cfg):
    for name in FROZEN:
        require(sha256((source / name).read_bytes()).hexdigest() == cfg['r06_sha256'][name],
                f'Frozen r06 artifact differs: {name}')
    det, lr = (read(source / name) for name in ('determinism_check.json', 'lr_decision.json'))
    require(det['identical'] is True and det['count'] == 274 and det['differing_tasks'] == [], 'r06 determinism')
    rows = records.baseline(source, BASE_GPU)
    require(sum(r['won'] for r in rows) == 92 and sum(r['won'] for r in rows if r['split'] == 'valid_unseen') == 43,
            'Wrong frozen 0k evaluation')
    require((float(lr['selected_lr']), lr['winner_role'], lr['n_match'], lr['target_forests']) ==
            (1e-4, 'smoke_lr_1e4', 128, 400) and len(read(source / 'probe_64.json')) == 64,
            'Wrong r06 smoke decision or probe')


def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + '.part')
    shutil.copyfile(src, part)
    part.replace(dst)


def archive_e(source, run, role):
    src, dst = source / role, run / role
    dst.mkdir(exist_ok=True)
    cp = src / 'latest_checkpoint.pt'
    if not cp.is_file():
        require(role == 'E_s1', 'Missing winning E_s0 checkpoint')
        dump(dst / 'handoff.json', dict(mode='fresh', reason='no_published_r06_checkpoint', seed=20261208))
        return
    for name in ('latest_checkpoint.pt', 'checkpoint_128.pt', 'updates.jsonl', 'probe_metrics.jsonl',
                 'continuation.json', f'eval_{role}@128.jsonl', f'eval_{role}@400.jsonl'):
        if (src / name).exists():
            copy_file(src / name, dst / name)
    dump(dst / 'handoff.json', dict(mode='resume', source=str(cp)))


def pid_token(pid):
    try:
        fields = Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] in ('Z', 'X') else fields[19]  # starttime, independent of process title


@contextmanager
def acquire(nv, gpus, *, expected=None, tick=None, deadline=None):
    while True:
        if tick:
            tick()
        with ExitStack() as held:
            leases = {}
            for gpu in sorted(gpus):
                before = snapshot(nv, gpu)
                if expected:
                    require(before['uuid'] == expected[str(gpu)], 'r06 GPU identity changed')
                if not idle(before):
                    break
                try:
                    fd = held.enter_context(uuid_lock(before['uuid']))
                except BlockingIOError:
                    break
                after = snapshot(nv, gpu)
                require(before['uuid'] == after['uuid'], 'GPU UUID changed while acquiring lock')
                if not idle(after):
                    break
                leases[gpu] = (after['uuid'], fd)
            else:
                yield leases
                return
        require(deadline is not None and time.monotonic() < deadline, 'Idle unlocked target GPUs unavailable')
        time.sleep(.25)


def launch(role, gpu, uuid, fd):
    scratch = TMP / role
    scratch.mkdir(mode=0o700, parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, EAF_GPU=str(gpu), GPU02_LOCK_FD=str(fd),
               __PYVENV_LAUNCHER__=sys.executable,
               TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch), EAF_ROLE_TMP=str(scratch))
    with (RUN / f'{role}.log').open('xb') as log:
        # Keep the full formal name in argv[0] even on images without setproctitle.
        return subprocess.Popen(['eaf-r07-' + role, '-B', '-u', str(Path(__file__).resolve()), '--worker', role],
                                executable=sys.executable, env=env, pass_fds=(fd,), stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)


def worker(role, cfg, nv):
    import fcntl
    gpu, fd = int(os.environ['EAF_GPU']), int(os.environ['GPU02_LOCK_FD'])
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    plan = read(RUN / 'gpu_plan.json')
    require(plan['assignments'][role] == gpu and plan['uuids'][str(gpu)] == uuid and
            os.path.samestat(os.fstat(fd), lock_path(uuid).stat()), 'Worker GPU or lock mismatch')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(Path(os.environ['TMPDIR']).resolve() == TMP / role, 'Wrong worker scratch')
    snap = snapshot(nv, gpu)
    require(snap['uuid'] == uuid and idle(snap), 'Worker target is busy or changed')
    title = 'eaf-r07-' + role
    process_title(title, title)
    if (RUN / 'STOP').exists():
        raise InterruptedError('STOP')
    if role == 'teacher':
        from w2s.adopd_v6.teacher import run_teacher
        run_teacher(RUN, cfg['contract'], expected_clients=(SUPERVISOR,), forward_clients=eaf_wave2.WAVE2_CHAIN,
                    warn_low_headroom=True)
        return
    import torch
    from w2s.adopd_v6 import student, eaf_wave1
    from w2s.adopd_v6.eaf_runtime import pooled_benchmark
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    seed = cfg['seeds'][int(role[-1])]
    policy = student.Student('alfworld', cfg['contract'], seed=seed)
    bench, panels = student.load_alfworld_full(ROOT, policy.tokenizer, seed)
    out = RUN / role
    out.mkdir(exist_ok=True)
    dump(out / 'model.ready', dict(pid=os.getpid()))
    with pooled_benchmark(bench, os.environ['TMPDIR']) as bench:
        if role in eaf_wave2.WAVE2_CHAIN:
            eaf_wave2.train(RUN, policy, bench, panels, role, cfg, require_wave1_complete=False)
            return
        lr = read(RUN / 'lr_decision.json')
        def evaluate(output, mark):
            eaf_wave1.evaluate(RUN, policy, bench, output, panels, label=f'{role}@{mark}', observed_forests=mark)
        policy.eaf_evaluate = evaluate
        resume = out / 'latest_checkpoint.pt' if read(out / 'handoff.json')['mode'] == 'resume' else None
        if eaf_wave1.train_arm(RUN, policy, bench, out, seed=seed, learning_rate=float(lr['selected_lr']),
                               n_match=lr['n_match'], target_forests=lr['target_forests'],
                               shared_probe=RUN / 'probe_64.json', resume_checkpoint=resume):
            dump(out / 'complete.json', dict(role=role, retry=False))


def supervise(nv, cfg, source, t_gpu, students):
    assignments = dict(teacher=t_gpu, **{role: students[int(role.startswith('F') or role == 'E_s1')]
                                         for role in ROLES if role != 'teacher'})
    workers, children, leases = {}, {}, {}
    state = dict(pid=os.getpid(), retry=False, workers=workers, failures=[])

    def phase(name):
        state.update(phase=name, at=now())
        dump(RUN / 'status.json', state)

    def plan():
        dump(RUN / 'gpu_plan.json', dict(assignments=assignments, uuids={g: v[0] for g, v in leases.items()},
                                         gpus=list(leases)))

    def start(role):
        gpu = assignments[role]
        child = launch(role, gpu, *leases[gpu])
        children[role] = child
        workers[role] = dict(pid=child.pid, gpu=gpu, uuid=leases[gpu][0], started=now())
        phase(state['phase'])

    def tick(teacher=True):
        if (RUN / 'STOP').exists():
            raise InterruptedError('STOP')
        if teacher:
            require(children['teacher'].poll() is None, 'Teacher exited before DONE')
        for gpu, (uuid, _) in leases.items():
            snap = snapshot(nv, gpu)
            known = {child.pid for r, child in children.items() if assignments[r] == gpu and
                     (child.poll() is None or pid_token(child.pid) is None)}
            require(snap['uuid'] == uuid and not (set(snap['pids']) - known), f'Foreign compute or changed GPU {gpu}')

    def wait(test, *, teacher=True, deadline=None):
        while True:
            tick(teacher)
            if test():
                return
            require(deadline is None or time.monotonic() < deadline, 'Timed out waiting for r06 handoff')
            time.sleep(.25)

    def reap(role):
        rc = children[role].poll()
        if rc is not None and 'exit_code' not in workers[role]:
            workers[role]['exit_code'] = rc
            dump(RUN / f'{role}.exit.json', dict(exit_code=rc, retry=False))
            scratch = TMP / role
            if scratch.is_dir() and scratch.resolve() == scratch.absolute() and scratch.parent == TMP:
                shutil.rmtree(scratch)
            if rc or (role != 'teacher' and not (RUN / role / 'complete.json').is_file()):
                state['failures'].append(role)
            phase(state['phase'])
        return rc is not None

    def pair(roles, teacher):
        phase('running_' + '_and_'.join(roles))
        wait(lambda: all(idle(snapshot(nv, assignments[r])) for r in roles), teacher=teacher)
        for role in roles:
            start(role)
        wait(lambda: all([reap(r) for r in roles]), teacher=teacher)

    try:
        phase('admitting_teacher')
        prior = read(source / 'gpu_plan.json')
        require(set(students) == set(prior['gpus']) and t_gpu not in students, 'Source GPU assignments changed')
        with ExitStack() as locks:
            teacher_lease = locks.enter_context(ExitStack())
            leases.update(teacher_lease.enter_context(acquire(nv, [t_gpu])))
            plan()
            (RUN / 'ipc').mkdir()
            phase('loading_teacher')
            start('teacher')
            try:
                wait(lambda: (RUN / 'teacher.ready').is_file())
                frozen(source, cfg)
                for name in FROZEN:
                    copy_file(source / name, RUN / name)
                frozen(RUN, cfg)
                old = read(source / 'status.json')
                ids = {old['pid'], *(w['pid'] for w in old['workers'].values() if 'exit_code' not in w)}
                prior_pids = {pid: pid_token(pid) for pid in ids}
                tick()
                (source / 'STOP').touch(exist_ok=True)
                phase('draining_r06')
                deadline = time.monotonic() + 900
                wait(lambda: all(token is None or pid_token(pid) != token for pid, token in prior_pids.items()),
                     deadline=deadline)
                leases.update(locks.enter_context(acquire(nv, students, expected=prior['uuids'], tick=tick,
                                                          deadline=deadline)))
                plan()
                dump(RUN / 'wave1_paused.json', dict(paused=True, source=str(source), prior_pids=prior_pids))
                chain = eaf_wave2.WAVE2_CHAIN
                pair(chain[:2], True)
                pair(chain[2:], True)
                phase('releasing_teacher')
                Client(RUN / 'ipc/t.sock', cfg['contract'], SUPERVISOR).done()
                wait(lambda: reap('teacher') and idle(snapshot(nv, t_gpu)), teacher=False)
                del leases[t_gpu]
                teacher_lease.close()
                plan()
                phase('restoring_E')
                for role in E_ROLES:
                    archive_e(source, RUN, role)
                pair(E_ROLES, False)
                if not set(E_ROLES).intersection(state['failures']):
                    stage2_summary(BASE_GPU, RUN)
                if not state['failures']:
                    records.final_report(RUN, BASE_GPU)
            finally:
                if any(child.poll() is None for child in children.values()):
                    (RUN / 'STOP').touch(exist_ok=True)
                for role, child in children.items():
                    child.wait()
                    reap(role)
        phase('incomplete' if state['failures'] else 'completed')
    except InterruptedError:
        phase('stopped')
    except BaseException as exc:
        state['error'] = repr(exc)
        phase('failed')
        raise


def ipc_preflight(scratch, contract):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    import numpy as np
    from w2s.adopd_v6.ipc import serve

    with tempfile.TemporaryDirectory(dir=scratch) as directory, ThreadPoolExecutor(max_workers=3) as pool:
        path = Path(directory) / 't.sock'
        ready, stopped = Event(), Event()
        seen = []

        def forward(req):
            yield req['rows'], np.full((1, 4), req['forest'], dtype='<f4')

        server = pool.submit(serve, path, contract, forward, ready=ready.set, record=seen.append,
                             vocab=4, expected_clients=(SUPERVISOR,), forward_clients=eaf_wave2.WAVE2_CHAIN,
                             propose_action=lambda req: dict(raw_ids=[], no_deviation=True), stopped=stopped.is_set)
        def call(role, forest):
            client = Client(path, contract, role, vocab=4)
            rows = list(client.request('forward', forest, 0, prompt=[0], raw=[1], rows=[0], temperature=.8))
            require((rows[0][1] == forest).all(), 'Crossed student IPC reply')
            if role.startswith('F'):
                require(client.propose_action(forest, 0, prompt=[0], thought_prefix=[], legal_commands=['look'],
                                              excluded_command='look')['no_deviation'], 'Arm F proposal failed')
        try:
            if not ready.wait(5):
                server.result(timeout=1)
                raise RuntimeError('CPU IPC preflight socket did not open')
            tasks = [pool.submit(call, role, i) for i, role in enumerate(('A_s0', 'F_s0'))]
            for task in tasks:
                task.result(timeout=10)
            Client(path, contract, SUPERVISOR).done()
            server.result(timeout=5)
        finally:
            stopped.set()
    served = [r for r in seen if r['event'] in ('served', 'propose_action')]
    require(len({r['request_id'] for r in served}) == 3 and {r['benchmark'] for r in served} == {'A_s0', 'F_s0'},
            'Shared teacher IPC identities collided')


def preflight(source, cfg):
    import torch
    import alfworld, fast_downward, textworld, pynvml
    from w2s.adopd_v6 import eaf_runtime, eaf_wave1, student, teacher
    from w2s.adopd_v6.model import STUDENT, TEACHER, model_fingerprint, token_contract
    frozen(source, cfg)
    student_tok, student_sha = token_contract(STUDENT)
    _, teacher_sha = token_contract(TEACHER)
    require(student_sha == teacher_sha == cfg['contract']['tokenizer_sha'] and
            model_fingerprint(TEACHER) == cfg['contract']['model_sha'], 'Frozen model/tokenizer mismatch')
    _, panels = student.load_alfworld_full(ROOT, student_tok, cfg['seeds'][0])
    records.eval_rows(source / 'gpu1_base/eval_0k.jsonl', '0k', tasks=records.fixed_tasks(panels))
    require((source / 'E_s0/latest_checkpoint.pt').is_file(), 'Winning E checkpoint missing')
    with tempfile.TemporaryFile(dir=os.environ['TMPDIR']) as out:
        out.write(b'r07')
    ipc_preflight(os.environ['TMPDIR'], cfg['contract'])
    require(not torch.cuda.is_initialized(), 'Dry-run initialized CUDA')
    print(json.dumps(dict(cpu_preflight='passed', cuda_initialized=False, cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                          commit=cfg['git_commit_sha'], frozen_artifacts=len(FROZEN), rows=274, won=92, unseen_won=43,
                          probe=64, selected_lr='1e-4', ipc='two clients, three distinct requests, supervisor DONE',
                          contract=cfg['contract'], scratch=os.environ['TMPDIR'],
                          source_stop=(source / 'STOP').exists(), run_started=(RUN / 'status.json').exists())), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-gpu', type=int, default=2)
    parser.add_argument('--student-gpus', default='1,3')
    parser.add_argument('--source-r06', type=Path, default=SOURCE)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--worker', choices=ROLES)
    args = parser.parse_args()
    students = tuple(int(x) for x in args.student_gpus.split(','))
    require(len(students) == 2 and {args.teacher_gpu, *students} == {1, 2, 3}, 'Expected three distinct allowed GPUs')
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / RELEASE_NAME and
            args.source_r06.resolve() == SOURCE, 'Wrong host, source or release')
    cfg = read(RELEASE / 'eaf_launch.json')
    require(cfg['release'] == RELEASE_NAME and cfg['retry'] is False and cfg['seeds'] == [20261207, 20261208]
            and cfg['contract']['run_id'] == RUN.name and cfg['git_commit_sha'] == cfg['GIT_COMMIT_SHA'], 'Invalid release')
    import pynvml as nv
    if args.worker:
        nv.nvmlInit()
        try:
            worker(args.worker, cfg, nv)
        finally:
            nv.nvmlShutdown()
        return
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and Path(os.environ['TMPDIR']) == TMP / 'supervisor',
            'Use the CPU-only wake entry')
    require(set(students) == set(read(SOURCE / 'gpu_plan.json')['gpus']), 'Student GPUs must match r06')
    if args.dry_run:
        preflight(SOURCE, cfg)
        return
    import fcntl
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'supervisor.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (RUN / 'STOP').exists() and not (RUN / 'status.json').exists(), 'Run already used')
        signal.signal(signal.SIGTERM, lambda *_: (RUN / 'STOP').touch(exist_ok=True))
        nv.nvmlInit()
        try:
            supervise(nv, cfg, SOURCE, args.teacher_gpu, students)
        finally:
            nv.nvmlShutdown()


if __name__ == '__main__':
    main()
