"""Dispatch dynamic OF then OR to independently leased idle GPUs."""
import argparse
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

ENTRY = Path(__file__).resolve()
RELEASE = ENTRY.parents[1]
sys.path.insert(0, str(RELEASE))
from scripts.gpu02_eaf_nopriv_and_opsd_ablation import train_student
from scripts.gpu02_eaf_wave1_smoke_and_e import idle, snapshot, uuid_lock
from scripts.gpu13_eaf_fork_grpo_ablation import launch_worker, verified_baseline, verify_worker
from scripts.gpu3_eaf_wave2_first_r07 import FROZEN, SOURCE, copy_file, frozen
from w2s.adopd_v6 import eaf_records as records, eaf_wave2
from w2s.adopd_v6.model import process_title
from w2s.musique_frontier_pi.data import dump, read
from w2s.musique_frontier_pi.supervisor import BJ, HOST, ROOT, now, require, stop

NAME = 'eaf_dyn_opsd_256_20261213_r02'
RUN = ROOT / 'runs' / NAME
TMP = ROOT / 'tmp' / NAME
GPUS = (0, 1, 2, 3)
ROLES = (eaf_wave2.DYN_OPSD_F_ROLE, eaf_wave2.DYN_OPSD_ROOT_ROLE)
MARKS = (128, 256)


def title(role):
    eta = datetime.now(BJ) + timedelta(hours=9.8)
    prefix = 'dynOR' if role == eaf_wave2.DYN_OPSD_ROOT_ROLE else 'dynOF'
    return f'{prefix}_end_{eta:%H_%M}'


def worker(role, nv, cfg):
    plan = read(RUN / 'gpu_plan.json')
    gpu = plan['assignments'][role]
    require(gpu in plan['allowed_gpus'] and gpu in cfg['allowed_student_gpus'] and gpu in GPUS and
            list(plan['assignments'].values()).count(gpu) == 1, 'Unexpected GPU assignment')
    verify_worker(RUN, nv, gpu)
    process_title(plan['titles'][role], plan['titles'][role])
    stop(RUN)
    train_student(RUN, role, cfg)


def try_lock(nv, gpu, held):
    before = snapshot(nv, gpu)
    if not idle(before):
        return None
    with ExitStack() as trial:
        try:
            fd = trial.enter_context(uuid_lock(before['uuid']))
        except BlockingIOError:
            return None
        after = snapshot(nv, gpu)
        require(before['uuid'] == after['uuid'], 'GPU UUID changed during admission')
        if not idle(after):
            return None
        held.enter_context(trial.pop_all())
        return after['uuid'], fd


def collect(role, baseline):
    out = RUN / role
    summary = read(out / 'complete.json')
    require(summary['forests'] == 256 and summary['milestones'] == list(MARKS) and
            (out / 'latest_checkpoint.pt').is_file(), f'Incomplete {role} run')
    result = {}
    for mark in MARKS:
        require((out / f'checkpoint_{mark}.pt').is_file(), f'Missing {role}@{mark} checkpoint')
        rows = records.checkpoint_rows(RUN, role, mark)
        result[f'{role}@{mark}'] = dict(count=len(rows), won=sum(r['won'] for r in rows),
                                       versus_0k=records.paired(rows, baseline))
    return result


def cleanup(role, child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    scratch = TMP / role
    if scratch.is_dir() and scratch.resolve() == scratch.absolute():
        shutil.rmtree(scratch)


def supervise(nv, cfg, allowed_gpus=GPUS):
    state = dict(pid=os.getpid(), retry=False, git_commit_sha=cfg['git_commit_sha'], workers={}, results={},
                 errors={}, warnings=[], allowed_gpus=list(allowed_gpus))
    plan = dict(allowed_gpus=list(allowed_gpus), assignments={}, uuids={}, titles={})
    pending, children = list(ROLES), {}
    warned = {role: set() for role in ROLES}

    def phase(name):
        dump(RUN / 'status.json', dict(state, phase=name, at=now(), pending=list(pending),
                                       held_gpus=sorted(plan['assignments'].values())))

    def monitor(role, child):
        gpu = plan['assignments'][role]
        row = snapshot(nv, gpu)
        expected = plan['uuids'][str(gpu)]
        require(row['uuid'] == expected, f'GPU {gpu} UUID changed: {expected} -> {row["uuid"]}')
        # A compute PID appearing after admission is diagnostic, not grounds for termination.
        foreign = set(row['pids']) - {child.pid} - warned[role]
        if foreign:
            warned[role].update(foreign)
            warning = dict(level='WARNING', code='foreign_compute_pid', at=now(), role=role, gpu=gpu,
                           uuid=expected, worker_pid=child.pid, foreign_pids=sorted(foreign),
                           observed_pids=sorted(row['pids']))
            state['warnings'].append(warning)
            with suppress(OSError):
                print(json.dumps(warning), flush=True)
            with suppress(OSError):
                phase('running')

    with ExitStack() as owned:
        locks = {role: owned.enter_context(ExitStack()) for role in ROLES}

        def release(role):
            child = children.pop(role, None)
            try:
                if child is not None:
                    cleanup(role, child)
                    state['workers'][role].update(exit_code=child.poll(), finished=now())
            finally:
                locks[role].close()
                gpu = plan['assignments'].pop(role, None)
                if gpu is not None:
                    del plan['uuids'][str(gpu)], plan['titles'][role]
                    dump(RUN / 'gpu_plan.json', plan)

        try:
            phase('preparing')
            frozen(SOURCE, cfg)
            for name in FROZEN:
                copy_file(SOURCE / name, RUN / name)
            frozen(RUN, cfg)
            baseline = records.baseline(RUN, 1)
            dump(RUN / 'gpu_plan.json', plan)
            phase('waiting')
            while pending or children:
                for role, child in list(children.items()):
                    stop(RUN)
                    try:
                        rc = child.poll()
                        if rc is None:
                            monitor(role, child)
                            continue
                        require(rc == 0, f'{role} exited with code {rc}')
                        state['results'].update(collect(role, baseline))
                    except Exception as exc:
                        state['errors'][role] = repr(exc)
                    release(role)
                    phase('running' if children else 'waiting')
                for gpu in allowed_gpus:
                    if not pending:
                        break
                    if str(gpu) in plan['uuids']:
                        continue
                    stop(RUN)
                    role = pending[0]
                    lease = try_lock(nv, gpu, locks[role])
                    if lease is None:
                        continue
                    stop(RUN)
                    pending.pop(0)
                    uuid, fd = lease
                    argv0 = title(role)
                    plan['assignments'][role] = gpu
                    plan['uuids'][str(gpu)] = uuid
                    plan['titles'][role] = argv0
                    dump(RUN / 'gpu_plan.json', plan)
                    try:
                        child = launch_worker(RUN, TMP, ENTRY, role, argv0, uuid, fd)
                        children[role] = child
                        state['workers'][role] = dict(pid=child.pid, gpu=gpu, uuid=uuid, title=argv0, started=now())
                    except Exception as exc:
                        state['errors'][role] = repr(exc)
                        release(role)
                    phase('running' if children else 'waiting')
                if pending or children:
                    time.sleep(.25)
            require(not state['errors'], 'One or more dynamic OPSD roles failed, retry=false')
            phase('completed')
        except BaseException as exc:
            for role in list(children):
                release(role)
            state['error'] = repr(exc)
            phase('stopped' if isinstance(exc, InterruptedError) else 'failed')
            raise


def check_dynamic():
    import torch
    from w2s.adopd_v6 import student

    class Tokenizer:
        pieces = ['', 'Action: ', 'look', 'open', 'go']
        eos_token_id = 0
        all_special_ids = [0]

        def encode(self, text, **kwargs):
            return [1, self.pieces.index(text.removeprefix('Action: '))]

        def decode(self, ids, **kwargs):
            return ''.join(self.pieces[i] for i in ids)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = torch.nn.Parameter(torch.zeros(1, 5))
            self.register_buffer('base', torch.tensor([[0., 0., 0., 1., 0.]]))
            self.disabled = False

        @contextmanager
        def disable_adapter(self):
            self.disabled = True
            try:
                yield
            finally:
                self.disabled = False

        def forward(self, h):
            require(not self.training and torch.is_inference_mode_enabled() and h.shape == (1, 1),
                    'Invalid teacher mode or projection')
            return h @ (self.base if self.disabled else self.base + self.adapter)

    model = Model()
    def backbone(input_ids, **kwargs):
        require(input_ids.tolist()[0][:3] == [1, 2, 3], 'Missing privileged proposal context')
        h = torch.zeros((*input_ids.shape, 1))
        h[:, -1] = 1.
        return SimpleNamespace(last_hidden_state=h)

    def hidden(prompt, raw, rows):
        require(prompt == [1, 2], 'Missing privileged teacher context')
        return torch.ones(len(rows), 1)

    policy = SimpleNamespace(model=model, weight=model.base, project=model, base=SimpleNamespace(model=backbone),
                             hidden=hidden, tokenizer=Tokenizer(), eos={0})
    turn = student.Turn([1], [1, 2], [2], [], (0,), True, 'look', None, 0, 0, 0, False, True)
    client, query = eaf_wave2.training_teacher(RUN, policy, eaf_wave2.DYN_OPSD_F_ROLE, {})
    live = eaf_wave2.local_dynamic_self_proposer(policy)
    frozen_query = student.local_frozen_self_teacher(policy)
    base = eaf_wave2.local_frozen_self_proposer(policy)

    def observe(teacher, proposer):
        target = list(teacher(turn, .8))[0][1]
        answer = proposer.propose_action(0, 0, prompt=turn.privileged, thought_prefix=[3],
                                         legal_commands=['look', 'open', 'go'], excluded_command='look')
        require(not target.requires_grad and not target.is_inference() and model.training and not model.disabled,
                'Self teacher leaked gradients or training state')
        return target, answer['command']

    before, first = observe(query, live)
    reference, original = observe(frozen_query, base)
    with torch.no_grad():
        model.adapter[0, 4] = 2.
    after, second = observe(query, live)
    unchanged, last = observe(frozen_query, base)
    require(client is None and not torch.equal(before, after) and (first, second) == ('open', 'go') and
            torch.equal(reference, unchanged) and original == last == 'open', 'Dynamic adapter sensitivity failed')
    return dict(max_logp_change=float((after-before).abs().max()), commands=[first, second],
                frozen_unchanged=True, requires_grad=False, ipc=False)


def check_root():
    from unittest.mock import patch
    from w2s.adopd_v6 import student
    from w2s.unified_disagreement_opd.train import Lane

    role = eaf_wave2.DYN_OPSD_ROOT_ROLE
    options = eaf_wave2.rollout_options(role)
    require(options == dict(privileged=True, fork_mode='root'), 'Invalid root rollout options')
    def lane_for(bench, stack, task, index, leaf, *, privilege, seed):
        require(privilege and seed == 20261207, 'Missing root evidence or wrong seed')
        state = SimpleNamespace(done=True, reward=float(leaf == 0))
        turn = student.Turn([1], [1, 2], [2], [-1.], (0,), True, 'look', state, index, leaf*50, 0, False, True)
        lane = Lane(None, state, state, None, False, turns=[turn])
        lane.forest, lane.leaf = index, leaf
        return lane

    with patch.object(student, 'lane_for', lane_for), patch.object(student, 'score_turn') as score:
        group, = student.forests(RUN, None, None, [0], 0, None, object(), seed=20261207,
                                 max_turns=35, intervene=None, **options)
    (turns, _), credit, ledger = eaf_wave2.forest_input(group, 'O')
    require(not score.called and ledger['fork'] == 0 and len(turns) == 4 and all(
        not shared and t.has_facts and t.privileged != t.blind and credit[id(t)] == (.75 if i == 0 else -.25, 0.)
        for t, i, shared in turns), 'Root rollout credit check failed')
    return dict(role=role, fork=ledger['fork'], leaves=len(turns), score_turn_calls=score.call_count, **options)


def preflight(cfg, allowed_gpus):
    import torch
    baseline = verified_baseline(cfg)
    checks = check_dynamic()
    root = check_root()
    require(not torch.cuda.is_initialized() and not (RUN / 'status.json').exists(), 'CUDA or run already started')
    print(json.dumps(dict(cpu_preflight='passed', cuda_initialized=False, run_started=False,
                          git_commit_sha=cfg['git_commit_sha'], r06_sha256=cfg['r06_sha256'],
                          baseline_rows=len(baseline), baseline_won=sum(r['won'] for r in baseline),
                          allowed_gpus=allowed_gpus, priority=ROLES, foreign_pid_policy='warning_only',
                          milestones=MARKS, scheduled_updates=64, dynamic=checks, root_check=root,
                          scratch=os.environ['TMPDIR'])), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=int, nargs='+', choices=GPUS, default=GPUS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--worker', choices=ROLES)
    args = parser.parse_args()
    require(len(set(args.gpus)) == len(args.gpus), 'Duplicate GPU indices')
    require(socket.gethostname() == HOST and RELEASE == ROOT / 'releases' / NAME, 'Wrong host or release')
    cfg = read(RELEASE / 'eaf_launch.json')
    require(cfg['release'] == cfg['contract']['run_id'] == NAME and cfg['retry'] is False and
            cfg['seeds'] == [20261207] and cfg['git_commit_sha'] == cfg['GIT_COMMIT_SHA'] and
            cfg['allowed_student_gpus'] == list(GPUS) and cfg['roles'] == list(ROLES) and
            cfg['target_forests'] == 256 and cfg['milestones'] == list(MARKS) and
            cfg['n_match'] == 128 and float(cfg['selected_lr']) == 1e-4, 'Invalid launch configuration')
    scratch = TMP / (args.worker or 'supervisor')
    require(scratch.resolve() == scratch and scratch.is_dir() and os.access(scratch, os.W_OK) and
            all(Path(os.environ[k]) == scratch for k in ('TMPDIR', 'TEMP', 'TMP')), 'Invalid role scratch')
    if not args.worker:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU supervisor requires hidden CUDA devices')
        if args.dry_run:
            preflight(cfg, args.gpus)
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
            stop(RUN)
            signal.signal(signal.SIGTERM, lambda *_: (RUN / 'STOP').touch(exist_ok=True))
            supervise(nv, cfg, args.gpus)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
