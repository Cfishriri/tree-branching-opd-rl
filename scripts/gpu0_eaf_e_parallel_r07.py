"""GPU-0-only parallel E_s0 -> E_s1 runner paired with live 3-GPU A/F r07, with full exit after completion."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.gpu02_eaf_wave1_smoke_and_e import idle, lock_path, snapshot, stage2_summary, uuid_lock
from scripts.gpu3_eaf_wave2_first_r07 import BASE_GPU, FROZEN, archive_e, copy_file, frozen, pid_token
from w2s.adopd_v6 import eaf_records as records
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

RUN = ROOT / 'runs/eaf_val_20261210_r07_gpu0_e_s0'
SOURCE_R06 = ROOT / 'runs/eaf_val_20261210_r06'
LIVE_R07 = ROOT / 'runs/eaf_val_20261210_r07'
TMP = ROOT / 'tmp' / RUN.name
RELEASE_NAME = 'eaf_val_3gpu_20261210_r07'
GPU_INDEX = 0
E_ROLES = ('E_s0',)
ETA_TITLE = 'GPU123_free_by_2130_GPU0_2330'


def title_for(role):
    return ETA_TITLE


def launch_worker(role, gpu, uuid, fd):
    scratch = TMP / role
    scratch.mkdir(mode=0o700, parents=True, exist_ok=False)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        EAF_GPU=str(gpu),
        GPU02_LOCK_FD=str(fd),
        __PYVENV_LAUNCHER__=sys.executable,
        TMPDIR=str(scratch),
        TMP=str(scratch),
        TEMP=str(scratch),
        EAF_ROLE_TMP=str(scratch),
    )
    title = title_for(role)
    with (RUN / f'{role}.log').open('xb') as log:
        return subprocess.Popen(
            [title, '-B', '-u', str(Path(__file__).resolve()), '--worker', role],
            executable=sys.executable,
            env=env,
            pass_fds=(fd,),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def worker(role, cfg, nv):
    import fcntl
    gpu, fd = int(os.environ['EAF_GPU']), int(os.environ['GPU02_LOCK_FD'])
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    plan = read(RUN / 'gpu_plan.json')
    require(gpu == GPU_INDEX and plan['uuid'] == uuid and
            os.path.samestat(os.fstat(fd), lock_path(uuid).stat()), 'GPU 0 worker lock mismatch')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(Path(os.environ['TMPDIR']).resolve() == (TMP / role).resolve(), 'Wrong worker scratch')
    snap = snapshot(nv, gpu)
    require(snap['uuid'] == uuid and idle(snap), 'GPU 0 busy or changed')
    title = title_for(role)
    process_title(title, title)
    if (RUN / 'STOP').exists():
        raise InterruptedError('STOP')
    import torch
    from w2s.adopd_v6 import eaf_wave1, student
    from w2s.adopd_v6.eaf_runtime import pooled_benchmark
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    seed = cfg['seeds'][int(role[-1])]
    policy = student.Student('alfworld', cfg['contract'], seed=seed)
    bench, panels = student.load_alfworld_full(ROOT, policy.tokenizer, seed)
    out = RUN / role
    out.mkdir(exist_ok=True)
    dump(out / 'model.ready', dict(pid=os.getpid(), title=title))
    lr = read(RUN / 'lr_decision.json')
    with pooled_benchmark(bench, os.environ['TMPDIR']) as bench:
        def evaluate(output, mark):
            eaf_wave1.evaluate(RUN, policy, bench, output, panels, label=f'{role}@{mark}', observed_forests=mark)
        policy.eaf_evaluate = evaluate
        resume = out / 'latest_checkpoint.pt' if read(out / 'handoff.json')['mode'] == 'resume' else None
        if eaf_wave1.train_arm(
            RUN, policy, bench, out, seed=seed, learning_rate=float(lr['selected_lr']),
            n_match=lr['n_match'], target_forests=lr['target_forests'],
            shared_probe=RUN / 'probe_64.json', resume_checkpoint=resume,
        ):
            dump(out / 'complete.json', dict(role=role, retry=False))


def stop_r07_after_af(live_r07, stop_event, state_cb):
    """Seed-0-only mode: once live r07 finishes BOTH A_s0 and F_s0 (complete.json present
    or r07 advances to running_A_s1_and_F_s1), touch r07/STOP so GPUs 1, 2, 3 exit immediately
    at ~21:30 without starting seed1."""
    r07 = Path(live_r07)
    while not stop_event.is_set():
        both_s0_done = (r07 / 'A_s0' / 'complete.json').is_file() and (r07 / 'F_s0' / 'complete.json').is_file()
        status_path = r07 / 'status.json'
        phase = None
        if status_path.is_file():
            try:
                phase = read(status_path).get('phase')
            except (OSError, json.JSONDecodeError):
                phase = None
        if both_s0_done or phase in ('running_A_s1_and_F_s1', 'restoring_E'):
            (r07 / 'STOP').touch(exist_ok=True)
            state_cb('stopped_r07_after_seed0_A_and_F')
            return
        if phase in ('completed', 'failed', 'stopped', 'incomplete'):
            return
        stop_event.wait(1.0)


def merge_final_report(run_e, live_r07):
    """If both E arms here and all 4 Wave 2 A/F arms in live_r07 completed, build combined final report."""
    for arm in ('A_s0', 'F_s0', 'A_s1', 'F_s1'):
        if not (Path(live_r07) / arm / 'complete.json').is_file():
            return False
    for arm in ('A_s0', 'F_s0', 'A_s1', 'F_s1'):
        src_dir = Path(live_r07) / arm
        dst_dir = Path(run_e) / arm
        dst_dir.mkdir(exist_ok=True)
        for name in (f'eval_{arm}@128.jsonl', 'updates.jsonl', 'probe_metrics.jsonl', 'complete.json'):
            if (src_dir / name).is_file() and not (dst_dir / name).exists():
                copy_file(src_dir / name, dst_dir / name)
    records.final_report(Path(run_e), BASE_GPU)
    return True


def supervise(nv, cfg, source_r06, live_r07):
    workers, failures = {}, []
    state = dict(pid=os.getpid(), gpu=GPU_INDEX, eta_title=ETA_TITLE, seed0_only=True, retry=False,
                 workers=workers, failures=failures, notes=[])

    def write(phase):
        state.update(phase=phase, at=now())
        dump(RUN / 'status.json', state)

    def note(msg):
        state['notes'].append(dict(at=now(), event=msg))
        write(state.get('phase', 'running'))

    stop_watcher = threading.Event()
    watcher = threading.Thread(target=stop_r07_after_af, args=(live_r07, stop_watcher, note), daemon=True)
    watcher.start()

    try:
        write('admitting_gpu0')
        snap = snapshot(nv, GPU_INDEX)
        require(idle(snap), f'GPU 0 is not idle: {snap}')
        uuid = snap['uuid']
        with uuid_lock(uuid) as fd:
            after = snapshot(nv, GPU_INDEX)
            require(after['uuid'] == uuid and idle(after), 'GPU 0 changed during admission')
            dump(RUN / 'gpu_plan.json', dict(gpu=GPU_INDEX, uuid=uuid, eta_title=ETA_TITLE, at=now()))
            frozen(source_r06, cfg)
            for name in FROZEN:
                copy_file(source_r06 / name, RUN / name)
            frozen(RUN, cfg)
            for role in E_ROLES:
                archive_e(source_r06, RUN, role)

            for role in E_ROLES:
                if (RUN / 'STOP').exists():
                    raise InterruptedError('STOP')
                while not idle(snapshot(nv, GPU_INDEX)):
                    if (RUN / 'STOP').exists():
                        raise InterruptedError('STOP')
                    time.sleep(0.25)
                child = launch_worker(role, GPU_INDEX, uuid, fd)
                workers[role] = dict(pid=child.pid, gpu=GPU_INDEX, uuid=uuid, title=title_for(role), started=now())
                write(f'running_{role}')
                while True:
                    rc = child.poll()
                    if rc is not None:
                        workers[role]['exit_code'] = rc
                        dump(RUN / f'{role}.exit.json', dict(exit_code=rc, retry=False))
                        scratch = TMP / role
                        if scratch.is_dir() and scratch.resolve() == scratch.absolute() and scratch.parent == TMP:
                            shutil.rmtree(scratch)
                        if rc != 0 or not (RUN / role / 'complete.json').is_file():
                            failures.append(role)
                        break
                    if (RUN / 'STOP').exists():
                        child.wait()
                        raise InterruptedError('STOP')
                    cur = snapshot(nv, GPU_INDEX)
                    known = {child.pid} if pid_token(child.pid) is not None else set()
                    require(cur['uuid'] == uuid and not (set(cur['pids']) - known),
                            f'Foreign compute or changed GPU 0: {cur}')
                    time.sleep(0.25)

            if not failures:
                dump(RUN / 'seed0_e_complete.json', dict(role='E_s0', completed=True, at=now()))
        write('incomplete' if failures else 'completed')
    except InterruptedError:
        write('stopped')
    except BaseException as exc:
        state['error'] = repr(exc)
        write('failed')
        raise
    finally:
        stop_watcher.set()
        watcher.join(timeout=3.0)


def preflight(source_r06, cfg):
    import torch
    from w2s.adopd_v6 import eaf_wave1, student
    from w2s.adopd_v6.model import STUDENT, token_contract
    frozen(source_r06, cfg)
    tok, sha = token_contract(STUDENT)
    require(sha == cfg['contract']['tokenizer_sha'], 'Student tokenizer mismatch')
    _, panels = student.load_alfworld_full(ROOT, tok, cfg['seeds'][0])
    records.eval_rows(source_r06 / 'gpu1_base/eval_0k.jsonl', '0k', tasks=records.fixed_tasks(panels))
    require((source_r06 / 'E_s0/latest_checkpoint.pt').is_file(), 'r06 E_s0 checkpoint missing')
    with tempfile.TemporaryFile(dir=os.environ['TMPDIR']) as out:
        out.write(b'gpu0e')
    require(not torch.cuda.is_initialized(), 'Dry-run initialized CUDA')
    print(json.dumps(dict(
        cpu_preflight='passed',
        gpu=GPU_INDEX,
        eta_title=ETA_TITLE,
        seed0_only=True,
        titles=[title_for(r) for r in E_ROLES],
        e_s0_checkpoint=str(source_r06 / 'E_s0/latest_checkpoint.pt'),
        scratch=os.environ['TMPDIR'],
    )), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-r06', type=Path, default=SOURCE_R06)
    parser.add_argument('--live-r07', type=Path, default=LIVE_R07)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--worker', choices=E_ROLES)
    args = parser.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / RELEASE_NAME, 'Wrong host or release')
    cfg = read(RELEASE / 'eaf_launch.json')
    import pynvml as nv
    if args.worker:
        nv.nvmlInit()
        try:
            worker(args.worker, cfg, nv)
        finally:
            nv.nvmlShutdown()
        return
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and Path(os.environ['TMPDIR']) == TMP / 'supervisor',
            'Use the CPU-only wake script')
    if args.dry_run:
        preflight(args.source_r06, cfg)
        return
    import fcntl
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'supervisor.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (RUN / 'STOP').exists() and not (RUN / 'status.json').exists(), 'Run already used')
        signal.signal(signal.SIGTERM, lambda *_: (RUN / 'STOP').touch(exist_ok=True))
        nv.nvmlInit()
        try:
            supervise(nv, cfg, args.source_r06, args.live_r07)
        finally:
            nv.nvmlShutdown()


if __name__ == '__main__':
    main()
