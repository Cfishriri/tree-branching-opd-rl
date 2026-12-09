"""CPU-only supervisor for the ALFWorld E wave and GPU 2 then GPU 0 handoff."""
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
from scripts.musique_frontier_pi_watcher import stat_start
from scripts.gpu02_root_opd_and_v2_chain import GPUS, BIN, idle, lock_path
from w2s.adopd_v6.ipc import Client
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import HOST, ROOT, now, require

SOURCE_RUN = ROOT / 'runs/alfworld_640k_2seed_20261209'
RUN = ROOT / 'runs/eaf_val_20261209_r04'
PROTECTED = {12091: 318868771, 12092: 318868772}
SMOKE_A, SMOKE_B = 'smoke_lr_1e4', 'smoke_lr_5e5'
E0, E1 = 'E_s0', 'E_s1'
EVAL_E0, EVAL_E1 = 'eval_E_s0', 'eval_E_s1'
ROLES = {SMOKE_A: (2, 'alf640k-eaf-s0', 'eaf_e_seed0_lr1e4'),
         SMOKE_B: (0, 'alf640k-eaf-s0', 'eaf_e_seed0_lr5e5'),
         E1: (0, 'alf640k-eaf-s1', 'eaf_e_seed1'),
         EVAL_E0: (0, 'alf640k-eaf-s0', 'eaf_eval_s0'),
         EVAL_E1: (0, 'alf640k-eaf-s1', 'eaf_eval_s1'),}
POLL = .25
GPU_CUTOVER_ORDER = (2, 0)


def alive(pid):
    try:
        start = stat_start(Path(f'/proc/{pid}/stat'))
    except FileNotFoundError:
        return False
    require(start is None or start == PROTECTED[pid], f'Protected PID {pid} changed identity')
    return start is not None


def wait_until(predicate, timeout=None):
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        if (RUN / 'STOP').exists():
            raise InterruptedError('STOP')
        value = predicate()
        if value:
            return value
        require(deadline is None or time.monotonic() < deadline, 'Timed out waiting for EAF condition')
        time.sleep(POLL)


def gpu_apps(nv, gpu):
    handle = nv.nvmlDeviceGetHandleByUUID(GPUS[gpu])
    require(nv.nvmlDeviceGetIndex(handle) == gpu, 'GPU UUID/index mismatch')
    return handle, {app.pid: app.usedGpuMemory // 2**20 for app in nv.nvmlDeviceGetComputeRunningProcesses(handle)}


@contextmanager
def gpu_lease(nv, gpu):
    import fcntl
    require(gpu in {0, 2}, 'Only GPUs 0 and 2 are permitted')
    path = lock_path(GPUS[gpu])
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o644)
    try:
        def acquire():
            if not idle(nv, gpu):
                return False
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            if idle(nv, gpu):
                return True
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        wait_until(acquire, 15)
        yield fd
    finally:
        os.close(fd)


def launch(role, fd, gpu_override=None):
    default_gpu, alias, title = ROLES[role]
    gpu = default_gpu if gpu_override is None else gpu_override
    executable = str(BIN / alias)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPUS[gpu], GPU02_LOCK_FD=str(fd), EAF_GPU=str(gpu),
               __PYVENV_LAUNCHER__=executable)
    with (RUN / f'{role}.log').open('xb') as log:
        return subprocess.Popen([title, '-B', '-u', __file__, '--worker', role], executable=executable,
                                env=env, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)


def worker(role, cfg):
    import fcntl
    import torch
    from w2s.adopd_v6 import eaf_wave1, student

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    default_gpu, alias, title = ROLES[role]
    gpu = int(os.environ.get('EAF_GPU', default_gpu))
    require(gpu in {0, 2}, 'Only GPUs 0 and 2 are permitted')
    process_title(alias, title)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == GPUS[gpu], 'Worker GPU mismatch')
    fd = int(os.environ['GPU02_LOCK_FD'])
    require(os.path.samestat(os.fstat(fd), lock_path(GPUS[gpu]).stat()), 'Worker lock mismatch')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (RUN / 'lr_decision.json').exists():
        decision = read(RUN / 'lr_decision.json')
        for key in ('selected_lr', 'target_forests', 'n_match'):
            if key in decision:
                cfg[key] = decision[key]
    seed_index = 1 if role in {E1, EVAL_E1} else 0
    policy = student.Student('alfworld', cfg['contract'], seed=cfg['seeds'][seed_index])
    (RUN / role / 'model.ready').parent.mkdir(parents=True, exist_ok=True)
    (RUN / role / 'model.ready').touch(exist_ok=False)
    bench, panels = student.load_alfworld_full(ROOT, policy.tokenizer, cfg['seeds'][seed_index])
    def evaluate_at(output, forests):
        n_match = cfg.get('n_match', 128)
        target_forests = cfg.get('target_forests', 400)
        if (RUN / 'lr_decision.json').exists():
            dec = read(RUN / 'lr_decision.json')
            n_match = dec.get('n_match', n_match)
            target_forests = dec.get('target_forests', target_forests)
        if forests not in ({96} if output.name.startswith('smoke_lr_') else
                           {n_match, target_forests}):
            return
        if not eaf_wave1.evaluation_gpu_allowed(RUN, gpu):
            return
        label = f'{output.name}@{forests}'
        eaf_wave1.evaluate(RUN, policy, bench, output, panels, label=label,
                           observed_forests=forests)
    policy.eaf_evaluate = evaluate_at
    base_dir = RUN / f'gpu{gpu}_base'
    if not (base_dir / 'eval_0k.jsonl').exists():
        eaf_wave1.evaluate(RUN, policy, bench, base_dir, panels, label='0k', base_model=True)
    if role in {EVAL_E0, EVAL_E1}:
        arm = E0 if role == EVAL_E0 else E1
        output = RUN / arm
        named = [(name, parameter) for name, parameter in policy.model.named_parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW([parameter for _, parameter in named],
                                      lr=float(cfg['selected_lr']), weight_decay=0)
        for forests in (cfg['n_match'], cfg['target_forests']):
            label = f'{arm}@{forests}'
            if (output / f'eval_{label}.jsonl').exists():
                continue
            checkpoint = (output / 'latest_checkpoint.pt' if forests == cfg['target_forests']
                          else output / f'checkpoint_{forests}.pt')
            state = eaf_wave1.load_eaf_checkpoint(checkpoint, policy, named, optimizer,
                                                  expected_seed=cfg['seeds'][seed_index])
            require(state['forests'] == forests, 'Evaluation checkpoint forest count mismatch')
            eaf_wave1.evaluate(RUN, policy, bench, output, panels, label=label,
                               observed_forests=forests)
        return
    if role == SMOKE_A:
        output, lr = RUN / SMOKE_A, 1e-4
        result = eaf_wave1.train_arm(RUN, policy, bench, output, seed=cfg['seeds'][0],
            learning_rate=lr, target_forests=96, smoke=True, decision_dir=RUN)
    elif role == SMOKE_B:
        output, lr = RUN / SMOKE_B, 5e-5
        result = eaf_wave1.train_arm(RUN, policy, bench, output, seed=cfg['seeds'][0],
            learning_rate=lr, target_forests=96, smoke=True, decision_dir=RUN)
    else:
        output, lr = RUN / E1, float(cfg['selected_lr'])
        result = eaf_wave1.train_arm(RUN, policy, bench, output, seed=cfg['seeds'][1],
            learning_rate=lr, target_forests=cfg['target_forests'], shared_probe=RUN / 'probe_64.json',
            decision_dir=RUN, n_match=cfg['n_match'])
    if result is not None:
        output = Path(result)
        dump(output / 'complete.json', dict(role=role, target_forests=cfg['target_forests'], retry=False))


def stage2_summary():
    outputs = {}
    for role in (E0, E1):
        summary = RUN / role / f'eval_{role}@{read(RUN / "lr_decision.json")["target_forests"]}.jsonl'
        if summary.exists():
            outputs[role] = [json.loads(line) for line in summary.read_text(encoding='utf-8').splitlines()]
    if len(outputs) != 2:
        return False
    base_rows = [json.loads(line) for line in (RUN / 'gpu0_base/eval_0k.jsonl').read_text().splitlines()]
    baseline_wins = sum(row['won'] for row in base_rows)
    arms = {}
    for role, rows in outputs.items():
        wins = sum(row['won'] for row in rows)
        delta = wins / len(rows) - baseline_wins / len(base_rows)
        arms[role] = dict(count=len(rows), won=wins, paired_mcnemar=eaf_wave1.mcnemar(base_rows, rows),
                          baseline_delta=delta,
                          plus_6pp_gate='INFO' if delta >= .06 else 'WARNING')
    dump(RUN / 'wave1_summary.json', dict(arms=arms,
        baseline=dict(count=len(base_rows), won=baseline_wins)))
    (RUN / 'wave1_complete.json').touch()
    return True


def supervise(nv, cfg):
    status = dict(pid=os.getpid(), retry=False, phase='waiting_stage1', workers={}, handoffs={}, warnings=[])
    children = {}
    def write(phase):
        status['phase'] = phase
        dump(RUN / 'status.json', dict(status, at=now()))
    def start(role, gpu_override=None):
        gpu = ROLES[role][0] if gpu_override is None else gpu_override
        observed = time.monotonic()
        with gpu_lease(nv, gpu) as fd:
            eligible = time.monotonic()
            child = children[role] = launch(role, fd, gpu_override)
        status['workers'][role] = dict(pid=child.pid, gpu=gpu, uuid=GPUS[gpu], started_beijing=now())
        status['handoffs'][role] = dict(exit_observed_to_spawn_ms=round((time.monotonic() - observed) * 1000, 2),
            eligible_to_spawn_ms=round((time.monotonic() - eligible) * 1000, 2))
        write(f'loading_{role}')
        return child
    try:
        write('waiting_stage1')
        require(set(GPUS) == {0, 2}, 'GPU allowlist changed')
        require(all(alive(pid) for pid in PROTECTED), 'Protected process invalid')
        require(not gpu_apps(nv, 2)[1], 'GPU 2 is not clear for the first smoke')
        require(not gpu_apps(nv, 0)[1], 'GPU 0 is not clear for the second smoke')
        smoke_a = start(SMOKE_A, 2)
        smoke_b = start(SMOKE_B, 0)
        def both_loaded():
            require(smoke_a.poll() is None, f'{SMOKE_A} exited early with code {smoke_a.returncode}')
            require(smoke_b.poll() is None, f'{SMOKE_B} exited early with code {smoke_b.returncode}')
            return ((RUN / SMOKE_A / 'model.ready').exists()
                    and gpu_apps(nv, 2)[1].get(smoke_a.pid, 0) >= 15_000
                    and (RUN / SMOKE_B / 'model.ready').exists()
                    and gpu_apps(nv, 0)[1].get(smoke_b.pid, 0) >= 15_000)
        wait_until(both_loaded, 900)
        write('smoke_running')
        def both_base_evals():
            require(smoke_a.poll() is None or (RUN / 'gpu2_base/eval_0k.jsonl').exists(),
                    f'{SMOKE_A} exited before completing 0k eval (code={smoke_a.returncode})')
            require(smoke_b.poll() is None or (RUN / 'gpu0_base/eval_0k.jsonl').exists(),
                    f'{SMOKE_B} exited before completing 0k eval (code={smoke_b.returncode})')
            return ((RUN / 'gpu0_base/eval_0k.jsonl').exists()
                    and (RUN / 'gpu2_base/eval_0k.jsonl').exists())
        wait_until(both_base_evals, 86_400)
        base0 = [json.loads(line) for line in (RUN / 'gpu0_base/eval_0k.jsonl').read_text().splitlines()]
        base2 = [json.loads(line) for line in (RUN / 'gpu2_base/eval_0k.jsonl').read_text().splitlines()]
        identical = len(base0) == len(base2) == 274 and all(
            a['task_id'] == b['task_id'] and a['token_sha256'] == b['token_sha256']
            for a, b in zip(base0, base2))
        check = dict(gpu0_count=len(base0), gpu2_count=len(base2), identical=identical,
                     differing_tasks=[a['task_id'] for a, b in zip(base0, base2)
                                      if a['token_sha256'] != b['token_sha256']])
        if not identical:
            check['warning'] = dict(level='WARNING', code='cross_gpu_eval_nondeterminism',
                                    action='Pin subsequent evaluations to GPU 0')
            status['warnings'].append(check['warning'])
            dump(RUN / 'evaluation_gpu0_only.json', dict(gpu=0, reason='cross_gpu_eval_nondeterminism'))
        dump(RUN / 'determinism_check.json', check)
        wait_until(lambda: ((RUN / SMOKE_A / 'smoke_ready.json').exists() or smoke_a.poll() is not None)
                   and ((RUN / SMOKE_B / 'smoke_ready.json').exists() or smoke_b.poll() is not None), None)
        for role, child in ((SMOKE_A, smoke_a), (SMOKE_B, smoke_b)):
            if child.poll() is not None and not (RUN / role / 'smoke_ready.json').exists():
                dump(RUN / role / 'exit.json', dict(exit_code=child.returncode, retry=False))
        decision = eaf_wave1.compare_smokes(RUN)
        winner = SMOKE_A if decision['selected_lr'] == '1e-4' else SMOKE_B
        loser = SMOKE_B if winner == SMOKE_A else SMOKE_A
        if children[winner].poll() is not None and children[loser].poll() is None:
            winner, loser = loser, winner
            speed = decision['smoke'][winner]['mean_wall_s_per_forest']
            decision['n_match'] = 128
            decision['target_forests'] = 400
            decision['mean_wall_s_per_forest'] = speed
            decision['warnings'].append(dict(level='WARNING', code='selected_smoke_exited',
                                             action='Continue the only live smoke process'))
            decision['selected_lr'] = '1e-4' if winner == SMOKE_A else '5e-5'
            dump(RUN / 'lr_decision.json', decision)
        require(children[winner].poll() is None, 'No live smoke process can continue without restart')
        dump(RUN / 'probe_64.json', read(RUN / winner / 'probe_64.json'))
        dump(RUN / 'lr_decision.json', decision)
        dump(RUN / f'{winner}.decision.json', dict(action='continue', role=winner,
            target_forests=decision['target_forests'], selected_lr=decision['selected_lr'], n_match=decision['n_match']))
        dump(RUN / f'{loser}.decision.json', dict(action='stop', role=loser,
            target_forests=decision['target_forests'], selected_lr=decision['selected_lr'], n_match=decision['n_match']))
        loser_child = children[loser]
        wait_until(lambda: loser_child.poll() is not None, 120)
        cfg.update(selected_lr=decision['selected_lr'], target_forests=decision['target_forests'], n_match=decision['n_match'])
        e1_gpu = ROLES[loser][0]
        e1 = start(E1, e1_gpu)
        write('e_wave_running')
        wait_until(lambda: e1.poll() is not None and children[winner].poll() is not None, 86_400)
        if (RUN / 'evaluation_gpu0_only.json').exists():
            for role in (EVAL_E0, EVAL_E1):
                child = start(role, 0)
                wait_until(lambda: child.poll() is not None, 86_400)
                require(child.returncode == 0, f'{role} failed on pinned GPU 0')
        if stage2_summary():
            write('completed')
        else:
            status['warnings'].append(dict(level='WARNING', code='wave1_evaluations_incomplete'))
            write('incomplete')
    except InterruptedError:
        write('stopped')
    except BaseException as exc:
        status['error'] = repr(exc)
        write('failed')
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', choices=ROLES)
    args = parser.parse_args()
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases/eaf_val_wave1_20261209_r04',
            'Wrong host or release path')
    cfg = read(RELEASE / 'eaf_launch.json')
    if args.worker:
        worker(args.worker, cfg)
        return
    require(os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Supervisor must be CPU-only')
    import pynvml as nv
    nv.nvmlInit()
    try:
        RUN.mkdir(parents=True, exist_ok=True)
        with (RUN / 'supervisor.lock').open('ab') as lock:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(not (RUN / 'status.json').exists() and cfg['retry'] is False, 'EAF run already started')
            supervise(nv, cfg)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
