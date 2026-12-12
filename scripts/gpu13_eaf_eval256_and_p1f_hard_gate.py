'''First-free E@256 evaluation, then a staggered two-card P1F run.'''
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
from threading import Event
import time

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.gpu02_eaf_wave1_smoke_and_e import idle, snapshot, uuid_lock
from scripts.gpu3_eaf_wave2_first_r07 import FROZEN, SOURCE, copy_file, frozen, pid_token
from scripts.gpu13_eaf_fork_grpo_ablation import launch_worker, verified_baseline, verify_worker
from w2s.adopd_v6 import eaf_records as records, eaf_wave2
from w2s.adopd_v6.ipc import Client, P1F_HARD_GATE_CLIENT, SUPERVISOR, serve
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import BJ, HOST, ROOT, now, require

NAME = 'eaf_p1f_hard_gate_20261212_r01'
RUN = ROOT / 'runs' / NAME
TMP = ROOT / 'tmp' / NAME
E_SOURCE = ROOT / 'runs/eaf_val_20261210_r07_gpu0_e_s0/E_s0'
EVAL, TEACHER, STUDENT = 'E_s0_eval256', 'teacher', P1F_HARD_GATE_CLIENT
GPUS = (1, 3)
SEED = 20261207


def stop_check():
    if (RUN / 'STOP').exists():
        raise InterruptedError('STOP')


def title(role):
    if role == EVAL:
        return EVAL
    eta = datetime.now(BJ) + timedelta(hours=5.5)
    prefix = 'P1F_t' if role == TEACHER else 'P1F_s'
    return f'{prefix}_end_{eta:%H_%M}'


def load_e256(path, model=None):
    import torch
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    state, adapter = ckpt['state'], ckpt['adapter']
    require((state['forests'], state['seed']) == (256, SEED), 'Wrong E checkpoint forests or seed')
    require(adapter and all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in adapter.values()),
            'Expected finite FP32 adapter')
    # LoRA A is random at initialization; B starts at zero.
    require(any('lora_B' in k and torch.count_nonzero(v) for k, v in adapter.items()), 'Untrained LoRA adapter')
    if model is not None:
        named = {k: p for k, p in model.named_parameters() if p.requires_grad}
        require(named.keys() == adapter.keys() and all(p.shape == adapter[k].shape and p.dtype == torch.float32
                                                       for k, p in named.items()), 'Adapter contract mismatch')
        require(any(not torch.equal(p.detach().cpu(), adapter[k]) for k, p in named.items()),
                'Adapter identical to initialization')
        with torch.no_grad():
            for k, p in named.items():
                p.copy_(adapter[k])
    return dict(forests=state['forests'], seed=state['seed'], fp32_tensors=len(adapter), nonzero_lora_B=True)


def worker(role, nv, cfg):
    plan = read(RUN / 'gpu_plan.json')
    gpu = plan['assignments'][role]
    require(gpu in GPUS, 'Forbidden GPU')
    verify_worker(RUN, nv, gpu)
    process_title(plan['titles'][role], plan['titles'][role])
    stop_check()
    if role == TEACHER:
        from w2s.adopd_v6.teacher import run_teacher
        run_teacher(RUN, cfg['contract'], expected_clients=(SUPERVISOR,), forward_clients=(STUDENT,),
                    warn_low_headroom=True)
        return
    import torch
    from w2s.adopd_v6 import eaf_wave1, student
    from w2s.adopd_v6.eaf_runtime import pooled_benchmark
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    policy = student.Student('alfworld', cfg['contract'], seed=SEED)
    if role == EVAL:
        load_e256(E_SOURCE / 'checkpoint_256.pt', policy.model)
    bench, panels = student.load_alfworld_full(ROOT, policy.tokenizer, SEED)
    out = RUN / role
    out.mkdir()
    dump(out / 'model.ready', dict(pid=os.getpid()))
    with pooled_benchmark(bench, os.environ['TMPDIR']) as bench:
        if role == EVAL:
            eaf_wave1.evaluate(RUN, policy, bench, out, panels, label='E_s0@256', observed_forests=256)
            return
        while not (RUN / 'teacher.ready').is_file():
            stop_check()
            time.sleep(.1)
        eaf_wave2.train(RUN, policy, bench, panels, STUDENT, cfg)


def e128_rows():
    rows = records.eval_rows(E_SOURCE / 'eval_E_s0@128.jsonl', 'E_s0@128', 128)
    require(sum(r['won'] for r in rows) == 91, 'Wrong E_s0@128 reference')
    return rows


def prepare(cfg):
    frozen(SOURCE, cfg)
    for name in FROZEN:
        copy_file(SOURCE / name, RUN / name)
    frozen(RUN, cfg)
    require((E_SOURCE / 'checkpoint_256.pt').is_file(), 'Missing E checkpoint')
    (RUN / 'ipc').mkdir()
    return records.baseline(RUN, 1), e128_rows()


def available(nv, gpu, leases, held, departing_pid=None):
    row = snapshot(nv, gpu)
    if gpu in leases:
        require(row['uuid'] == leases[gpu][0], 'Leased GPU UUID changed')
        # NVML can retain a reaped worker's context. A reused PID is not ours.
        if row['pids']:
            require(departing_pid is not None and set(row['pids']) == {departing_pid} and
                    pid_token(departing_pid) is None, 'Foreign process on leased GPU')
        return idle(row)
    if not idle(row):
        return False
    with ExitStack() as trial:
        try:
            fd = trial.enter_context(uuid_lock(row['uuid']))
        except BlockingIOError:
            return False
        after = snapshot(nv, gpu)
        require(row['uuid'] == after['uuid'], 'GPU UUID changed while locking')
        if not idle(after):
            return False
        held.enter_context(trial.pop_all())
        leases[gpu] = (row['uuid'], fd)
        return True


def supervise(nv, cfg, gpus=GPUS):
    require(tuple(sorted(gpus)) == GPUS, 'Only GPUs 1 and 3 allowed')
    children, leases, assigned, titles = {}, {}, {}, {}
    departed = {}
    state = dict(pid=os.getpid(), retry=False, git_commit_sha=cfg['git_commit_sha'], workers={}, paired={}, wins={})

    def phase(name):
        dump(RUN / 'status.json', dict(state, phase=name, at=now()))

    def launch(role, gpu):
        stop_check()
        assigned[role], titles[role] = gpu, title(role)
        dump(RUN / 'gpu_plan.json', dict(assignments=assigned, titles=titles,
                                          uuids={g: lease[0] for g, lease in leases.items()}))
        child = launch_worker(RUN, TMP, Path(__file__).resolve(), role, titles[role], *leases[gpu])
        children[role] = child
        state['workers'][role] = dict(pid=child.pid, gpu=gpu, uuid=leases[gpu][0], title=titles[role], started=now())
        phase('loading_' + role)

    with ExitStack() as held:
        try:
            phase('preparing')
            baseline, e128 = prepare(cfg)
            phase('waiting_first_free')
            training = False
            while True:
                stop_check()
                for role, child in list(children.items()):
                    gpu = assigned[role]
                    row = snapshot(nv, gpu)
                    require(row['uuid'] == leases[gpu][0] and not (set(row['pids']) - {child.pid}),
                            f'GPU {gpu} UUID changed or foreign process appeared')
                    rc = child.poll()
                    if rc is None:
                        continue
                    require(rc == 0 and role != TEACHER, f'{role} unexpected exit {rc}')
                    del children[role]
                    departed[gpu] = child.pid
                    state['workers'][role]['finished'] = now()
                    if role == EVAL:
                        rows = records.eval_rows(RUN / EVAL / 'eval_E_s0@256.jsonl', 'E_s0@256', 256)
                        state['wins']['E_s0@256'] = sum(r['won'] for r in rows)
                        state['paired']['E_s0@256_vs_0k'] = records.paired(rows, baseline)
                        state['paired']['E_s0@256_vs_E_s0@128'] = records.paired(rows, e128)
                        phase('evaluated_E_s0@256')
                    else:
                        require((RUN / STUDENT / 'latest_checkpoint.pt').is_file() and
                                read(RUN / STUDENT / 'complete.json')['forests'] == 128,
                                'Incomplete P1F artifacts')
                        rows = records.checkpoint_rows(RUN, STUDENT, 128)
                        state['wins']['P1F_s0@128'] = sum(r['won'] for r in rows)
                        state['paired']['P1F_s0@128_vs_0k'] = records.paired(rows, baseline)
                        Client(RUN / 'ipc/t.sock', cfg['contract'], SUPERVISOR).done()
                        require(children[TEACHER].wait(timeout=60) == 0, 'Teacher shutdown failed')
                        state['workers'][TEACHER]['finished'] = now()
                        held.close()
                        phase('completed')
                        return
                # Keep the E lease across handoff. Never wait for a pair or stop a predecessor.
                for gpu in gpus:
                    if gpu in (assigned[r] for r in children):
                        continue
                    if EVAL not in assigned:
                        role = EVAL
                    elif TEACHER not in assigned:
                        role = TEACHER
                    elif EVAL not in children and STUDENT not in assigned:
                        role = STUDENT
                    else:
                        continue
                    if available(nv, gpu, leases, held, departed.get(gpu)):
                        launch(role, gpu)
                if not training and STUDENT in children and (RUN / 'teacher.ready').is_file() and (
                        RUN / STUDENT / 'model.ready').is_file():
                    training = True
                    phase('training_and_evaluation')
                time.sleep(.1)
        except BaseException as exc:
            for child in children.values():
                if child.poll() is None:
                    child.terminate()
            for child in children.values():
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            state['error'] = repr(exc)
            phase('stopped' if isinstance(exc, InterruptedError) else 'failed')
            raise


def ipc_check(contract):
    import numpy as np
    ready, stopped = Event(), Event()
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as tmp, ThreadPoolExecutor(max_workers=1) as pool:
        path = Path(tmp) / 't.sock'
        def forward(req):
            yield req['rows'], np.ones((1, 4), dtype='<f4')
        server = pool.submit(serve, path, contract, forward, vocab=4, ready=ready.set, stopped=stopped.is_set,
                             expected_clients=(SUPERVISOR,), forward_clients=(STUDENT,),
                             propose_action=lambda req: dict(raw_ids=[2], no_deviation=False, command='go'))
        try:
            require(ready.wait(5), 'IPC bind failed')
            client = Client(path, contract, STUDENT, vocab=4)
            rows = list(client.request('forward', 0, 0, prompt=[0], raw=[1], rows=[0], temperature=.8))
            require((rows[0][1] == 1).all(), 'P1F forward failed')
            reply = client.propose_action(0, 0, prompt=[0], thought_prefix=[], legal_commands=['look', 'go'],
                                          excluded_command='look')
            require(reply['command'] == 'go', 'P1F proposal failed')
            Client(path, contract, SUPERVISOR).done()
            server.result(timeout=5)
        finally:
            stopped.set()


def gate_check():
    from types import SimpleNamespace
    from w2s.adopd_v6.optimization import gated_opd
    from w2s.adopd_v6.student import Turn
    from w2s.unified_disagreement_opd.train import Lane
    leaves = []
    for i in range(4):
        state = SimpleNamespace(done=True, reward=float(i == 0))
        turn = Turn([1], [1, 2], [1], [], (0,), True, 'look', state, 0, i * 50, 0, False,
                    is_teacher_intervention=i >= 2)
        leaves.append(Lane(None, state, state, None, False, turns=[turn], max_turns=35))
    leaves[0].teacher_tokens = 1
    (turns, _), credit, ledger = eaf_wave2.forest_input((0, [], leaves, [], None), 'F', hard_gate=True)
    require(ledger['delta'] == -.5 and ledger['gated_teacher_rows'] == 1 and
            credit[id(leaves[2].turns[0])] == (0., 0., 0.) and
            [gated_opd(credit[id(t)]) for t, _, _ in turns] == [False, False, True], 'Gate check failed')


def preflight(cfg):
    import torch
    baseline = verified_baseline(cfg)
    e128 = e128_rows()
    checkpoint = load_e256(E_SOURCE / 'checkpoint_256.pt')
    ipc_check(cfg['contract'])
    gate_check()
    require(not torch.cuda.is_initialized() and not (RUN / 'status.json').exists(), 'CUDA or run already started')
    print(json.dumps(dict(cpu_preflight='passed', cuda_initialized=False, run_started=False,
                          git_commit_sha=cfg['git_commit_sha'], r06_sha256=cfg['r06_sha256'],
                          baseline_rows=len(baseline), baseline_won=sum(r['won'] for r in baseline),
                          e128_won=sum(r['won'] for r in e128), checkpoint_256=checkpoint,
                          ipc='P1F_s0 forward + propose_action + supervisor DONE', P1F_hard_gate=0.0,
                          scratch=os.environ['TMPDIR'], forests=128, scheduled_updates=32)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=int, nargs=2, choices=GPUS, default=GPUS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--worker', choices=(EVAL, TEACHER, STUDENT))
    args = parser.parse_args()
    require(tuple(sorted(args.gpus)) == GPUS, 'Only GPUs 1 and 3 allowed')
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / NAME, 'Wrong host or release')
    cfg = read(RELEASE / 'eaf_launch.json')
    require(cfg['release'] == cfg['contract']['run_id'] == NAME and cfg['retry'] is False and
            cfg['seeds'] == [SEED] and cfg['git_commit_sha'] == cfg['GIT_COMMIT_SHA'] and
            cfg['target_forests'] == cfg['n_match'] == 128 and float(cfg['selected_lr']) == 1e-4,
            'Invalid launch configuration')
    scratch = TMP / (args.worker or 'supervisor')
    require(scratch.resolve() == scratch and all(Path(os.environ[k]) == scratch for k in ('TMPDIR', 'TEMP', 'TMP')),
            'Launch through the role-specific scratch environment')
    if not args.worker:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU supervisor requires hidden CUDA devices')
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
            supervise(nv, cfg, args.gpus)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
