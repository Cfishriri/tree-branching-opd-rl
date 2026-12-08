"""Dispatch MuSiQue V2 work onto strictly idle A800 GPUs on :34591."""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('/root/data2/w2s_mvp')
RELEASE = ROOT / 'releases/musique_v2_qwen3_20261208_switch01'
BIN = ROOT / '.venv-agentic/bin'
sys.path.insert(0, str(RELEASE))

from w2s.musique_frontier_pi.data import append, digest, dump, read, score
from w2s.musique_frontier_pi.supervisor import inventory as gpu_snapshot, now, require, start_barrier, stop
from w2s.musique_frontier_pi.v2_handoff import ALIASES, set_worker_title

ARM_ORDER = ('G1_PR', 'G3_A', 'G3_B', 'G3_C')
POLL_SECONDS = 15
WATCH_SECONDS = 0.25
HANDOFF_SECONDS = 10
IDLE_SECONDS = 30


def pid_start(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_bytes().rsplit(b')', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if stat[0] in (b'Z', b'X') else int(stat[19])


def parse_watch_pids(value):
    result = {}
    try:
        for item in value.split(','):
            gpu, pid = map(int, item.split(':'))
            if gpu < 0 or pid <= 0 or gpu in result or pid in result.values():
                raise ValueError
            result[gpu] = pid
    except ValueError:
        raise argparse.ArgumentTypeError('expected unique GPU indices and positive PIDs as gpu:pid,...') from None
    return result


def parse_arms(value):
    arms = tuple(value.split(','))
    if not set(arms) <= set(ARM_ORDER) or len(set(arms)) != len(arms):
        raise argparse.ArgumentTypeError('expected a comma-separated subset of ' + ','.join(ARM_ORDER))
    return arms


def gpu_is_free(row):
    return (not row['pids'] and row['util'] < 3
            and row['free_mib'] >= 65_536 and row['total_mib'] >= 78_000)


def worker_names(phase, slot):
    if phase == 'hard':
        return 'msqv2-hard', f'musique_v2_hard_{slot}'
    return ALIASES[slot], ALIASES[slot]


def set_title(alias, title, train_slot=None):
    try:
        from setproctitle import setproctitle
    except ImportError:
        pass
    else:
        setproctitle(title)
    if train_slot is not None:
        set_worker_title(train_slot)
    elif ctypes.CDLL(None, use_errno=True).prctl(15, alias.encode(), 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'PR_SET_NAME')


def run_worker(run, phase, slot_index):
    alias, title = worker_names(phase, slot_index)
    set_title(alias, title, slot_index if phase == 'train' else None)
    cfg = read(run / 'config.json')
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    fd = int(os.environ['MSQV2_GPU_LOCK_FD'])
    held = os.fstat(fd)
    expected = (run / 'locks' / f'{uuid}.lock').stat()
    require((held.st_dev, held.st_ino) == (expected.st_dev, expected.st_ino), 'wrong GPU lock')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop(run)
    if phase == 'train':
        from w2s.musique_frontier_pi import v2

        slot = cfg['slots'][slot_index]
        original_check = v2.stop_if
        gate = run / 'train_start.json'

        def check_start(path):
            original_check(path)
            if gate.is_file():
                baseline, ready = read(gate), read(run / f'{slot["slot_id"]}_init.json')
                identity = dict(ready['identity'])
                adapter = identity.pop('adapter')
                require(identity == baseline['identity'] and adapter == baseline['initial_adapter_sha256']
                        and ready['schedule_sha256'] == baseline['schedule_sha256'],
                        f'{slot["slot_id"]} initialization differs from the first V2 arm')
                v2.stop_if = original_check

        v2.stop_if = check_start
        v2.train(run, cfg, **slot)
    else:
        from w2s.musique_frontier_pi.hard_panel import panel_worker
        panel_worker(run, cfg, slot_index)


def launch_child(run, phase, slot_index, label, uuid):
    alias, title = worker_names(phase, slot_index)
    executable = str(BIN / alias)
    lock_dir = run / 'locks'
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / f'{uuid}.lock').open('ab') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        if not any(row['uuid'] == uuid and gpu_is_free(row) for row in gpu_snapshot()):
            return None
        stop(run)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED='1',
                   ADOPD_PROCESS_ALIAS=alias, __PYVENV_LAUNCHER__=executable,
                   MSQV2_GPU_LOCK_FD=str(lock.fileno()))
        with (run / f'{phase}_{label}.log').open('xb') as log:
            return subprocess.Popen(
                [title, '-B', '-u', str(Path(__file__).resolve()), str(run), '--worker', phase, str(slot_index)],
                executable=executable, pass_fds=(lock.fileno(),), stdout=log,
                stderr=subprocess.STDOUT, env=env, start_new_session=True,
            )


def load_pending(path, offset):
    if not path.exists():
        return offset, []
    with path.open('rb') as stream:
        stream.seek(offset)
        rows = []
        while (line := stream.readline()).endswith(b'\n'):
            rows.append(json.loads(line))
            offset = stream.tell()
    return offset, rows


def hard_candidates(public, main, seed):
    remaining = set(public) - set(main)
    return {hop: sorted((qid for qid in remaining if int(qid[0]) == hop),
                        key=lambda qid: (digest(seed, 'hard', qid), qid)) for hop in (3, 4)}


def restore(run, cfg, arms=ARM_ORDER):

    done_slots = {slot for slot in range(4) if (run / f'hard_slot_{slot}.json').is_file()}
    panel_path = run / 'hard_panel.json'
    completed_arms = [arm for arm in arms if (run / f'{arm}_eval.json').is_file()]
    gated_arms = [arm for arm in arms if arm not in completed_arms
                  and (run / f'{arm}_delivery_gate_failed.json').is_file()]
    status_path = run / 'dynamic_status.json'
    failures = read(status_path).get('failed', []) if status_path.is_file() else []
    first_failure = run / 'first_failure.json'
    if first_failure.is_file():
        failures.append(read(first_failure))
    failed = []
    for err in failures:
        if err['phase'] == 'train' and err['label'] not in arms:
            continue
        if err['label'] in gated_arms and err['exit_code'] == 0:
            continue
        if err not in failed:
            failed.append(err)
    require(panel_path.is_file() or not any(err['phase'] == 'hard' for err in failed),
            'prior hard shard failure, retry=false')

    pending_hard = [slot for slot in range(4) if slot not in done_slots]
    for slot in pending_hard:
        require(not any((run / pattern.format(slot)).exists() for pattern in
                        ('hard_{}.log', 'hard_raw_{}.jsonl', 'hard_progress_{}.jsonl')),
                f'hard shard {slot} already started, retry=false')
    failed_arms = {err['label'] for err in failed if err['phase'] == 'train'}
    gated_arms = [arm for arm in gated_arms if arm not in failed_arms]
    pending_arms = []
    for arm in arms:
        if arm in completed_arms or arm in gated_arms or arm in failed_arms:
            continue
        if any((run / pattern.format(arm)).exists() for pattern in
               ('train_{}.log', '{}_init.json', '{}_latest.pt', '{}_train.json')):
            failed.append(dict(phase='train', label=arm, exit_code=None,
                               missing_completion=True, at=now(), retry=False))
        else:
            pending_arms.append(arm)
    state = dict(done_slots=done_slots, gated_arms=gated_arms, failed=failed)
    if panel_path.is_file():
        panel = read(panel_path)
        ids = panel['ids']
        require(len(set(ids)) == len(ids) == 80 and all(q.startswith('3hop') for q in ids[:40])
                and all(q.startswith('4hop') for q in ids[40:]) and panel['sha256'] == digest(*ids)
                and panel['seed'] == cfg['panel_seed'], 'invalid frozen hard panel')
        state['panel'] = panel
        require(not pending_hard, 'frozen hard panel is missing shard completion markers')
        return pending_hard, pending_arms, completed_arms, state

    root = Path(cfg['index'])
    scored_path = run / 'hard_preselection_scored.jsonl'
    end, existing = load_pending(scored_path, 0)
    if scored_path.exists() and end < scored_path.stat().st_size:
        with scored_path.open('r+b') as stream:
            stream.truncate(end)
    scored = {(row['hop'], row['ordinal']): row for row in existing}
    require(len(scored) == len(existing), 'duplicate existing hard preselection records')
    state.update(
        by_hop=hard_candidates(read(root / 'dev_public.json'), read(root / 'main_panel.json'), cfg['panel_seed']),
        sealed=read(root / 'dev_sealed.json'), offsets=[0] * 4,
        chosen={3: [], 4: []}, cursor={3: 0, 4: 0}, records={3: {}, 4: {}}, scored=scored,
    )
    update_hard_freeze(run, cfg, state)
    return pending_hard, pending_arms, completed_arms, state


def update_hard_freeze(run, cfg, state):
    if 'panel' in state:
        return True
    by_hop = state['by_hop']
    sealed = state['sealed']
    offsets, chosen, cursor, records = state['offsets'], state['chosen'], state['cursor'], state['records']
    for slot in range(4):
        offsets[slot], batch = load_pending(run / f'hard_raw_{slot}.jsonl', offsets[slot])
        for row in batch:
            hop, qid, ordinal = row['hop'], row['id'], row['ordinal']
            if ordinal % 4 != slot or by_hop[hop][ordinal] != qid or ordinal in records[hop]:
                raise RuntimeError('hard panel shard ordering violation')
            saved = state['scored'].pop((hop, ordinal), None)
            if saved is None:
                k = sum(score(r['answer'], sealed[qid])[0] for r in row['responses'])
                append(run / 'hard_preselection_scored.jsonl', dict(hop=hop, id=qid, ordinal=ordinal, k_pre=k))
            else:
                require(saved['id'] == qid and 0 <= saved['k_pre'] <= 4, 'invalid saved hard score')
                k = saved['k_pre']
            records[hop][ordinal] = k
    require(not state['scored'], 'saved hard scores without matching raw rows')
    for hop, ids in by_hop.items():
        while len(chosen[hop]) < 40 and cursor[hop] in records[hop]:
            i = cursor[hop]
            cursor[hop] += 1
            if records[hop][i] == 0:
                chosen[hop].append(ids[i])
            if len(chosen[hop]) == 40:
                path = run / f'hard_{hop}_ready.json'
                ready = dict(hop=hop, ids=chosen[hop], prefix=cursor[hop])
                if path.exists():
                    require(read(path) == ready, f'hard {hop}-hop ready marker differs from raw rows')
                else:
                    dump(path, ready)
    if len(state['done_slots']) == 4 and all(len(x) == 40 for x in chosen.values()):
        ids = chosen[3] + chosen[4]
        panel = dict(
            ids=ids, sha256=digest(*ids), stratified={3: 40, 4: 40},
            prefixes=cursor, examined={k: len(v) for k, v in records.items()}, seed=cfg['panel_seed'],
        )
        dump(run / 'hard_panel.json', panel)
        state['panel'] = panel
        return True
    return False


def supervise(run, watch_pids=None, arms=ARM_ORDER):
    stop(run)
    with (run / 'dynamic_supervisor.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dispatch(run, watch_pids, arms)


def dispatch(run, watch_pids=None, arms=ARM_ORDER):
    cfg = read(run / 'config.json')
    slot_by_arm = {s['slot_id']: i for i, s in enumerate(cfg['slots'])}
    require(all(ALIASES[slot_by_arm[a]] == 'msqv2-' + a.lower().replace('_', '') for a in ARM_ORDER),
            'run slots do not match worker aliases')
    pending_hard, pending_arms, completed_arms, freeze_state = restore(run, cfg, arms)
    watch_pids = watch_pids or {}
    require(all(g < len(cfg['gpu_uuids']) for g in watch_pids), 'watched GPU index is outside frozen topology')
    watched = {g: (pid, start) for g, pid in watch_pids.items() if (start := pid_start(pid)) is not None}
    handoff_until, clean_since = {}, {}
    next_sample = 0
    active = {}  # gpu_index -> dict(phase, label, slot_index, proc, uuid, started)
    gated_arms, failed = freeze_state['gated_arms'], freeze_state['failed']
    draining = False
    last_status = None

    def drain(_signum, _frame):
        nonlocal draining
        draining = True

    signal.signal(signal.SIGTERM, drain)

    def write_status(phase):
        nonlocal last_status
        status = dict(
            phase=phase,
            pid=os.getpid(),
            completed_hard=sorted(freeze_state['done_slots']),
            pending_hard=pending_hard,
            pending_arms=pending_arms,
            active={str(g): dict(phase=v['phase'], label=v['label'], pid=v['proc'].pid, started=v['started'])
                    for g, v in active.items()},
            completed_arms=completed_arms,
            gated_arms=gated_arms,
            failed=failed,
            watch_pids=watch_pids,
            retry=False,
        )
        serialized = json.dumps(status, sort_keys=True)
        if serialized != last_status:
            dump(run / 'dynamic_status.json', dict(status, at=now()))
            last_status = serialized

    def poll_workers():
        for g in list(active):
            item = active[g]
            rc = item['proc'].poll()
            if rc is None:
                continue
            active.pop(g)
            if watch_pids:
                handoff_until[g] = time.monotonic() + HANDOFF_SECONDS
            hard = item['phase'] == 'hard'
            label = item['label']
            marker = run / (f'hard_slot_{label}.json' if hard else f'{label}_eval.json')
            if (rc == 0 and not hard and not marker.is_file()
                    and (run / f'{label}_delivery_gate_failed.json').is_file()):
                gated_arms.append(label)
                continue
            if rc != 0 or not marker.is_file():
                err = dict(phase=item['phase'], label=label, gpu=g, pid=item['proc'].pid,
                           exit_code=rc, missing_completion=not marker.is_file(), at=now(), retry=False)
                failed.append(err)
                if not (run / 'first_failure.json').exists():
                    dump(run / 'first_failure.json', err)
            elif hard:
                freeze_state['done_slots'].add(item['slot_index'])
            else:
                completed_arms.append(label)

    def release_initialized_workers():
        gate = run / 'train_start.json'
        if gate.exists():
            return
        for item in active.values():
            if item['phase'] != 'train' or not (run / f'{item["label"]}_init.json').is_file():
                continue
            start_barrier(run, [item['proc']], [cfg['slots'][item['slot_index']]], v2=True)
            break

    try:
        while pending_hard or pending_arms or active:
            poll_workers()
            if not (run / 'STOP').exists():
                release_initialized_workers()
            hard_ready = update_hard_freeze(run, cfg, freeze_state)
            hard_failed = not hard_ready and any(err['phase'] == 'hard' for err in failed)
            if draining or (run / 'STOP').exists() or hard_failed:
                if not active:
                    break
                write_status('draining')
                time.sleep(POLL_SECONDS)
                continue
            require(hard_ready or pending_hard or active, 'four hard shards ended without a feasible panel')

            dispatchable = pending_arms if hard_ready else pending_hard
            tick = time.monotonic()
            if dispatchable:
                for g, (pid, start) in list(watched.items()):
                    if pid_start(pid) != start:
                        del watched[g]
                        handoff_until[g] = tick + HANDOFF_SECONDS
            handoff_until = {g: until for g, until in handoff_until.items() if tick <= until}
            sample = tick >= next_sample
            rows = gpu_snapshot() if dispatchable and (sample or handoff_until) else []
            if rows:
                require(tuple(row['uuid'] for row in rows) == tuple(cfg['gpu_uuids']), 'GPU topology changed')
                if sample:
                    next_sample = tick + POLL_SECONDS
                rows.sort(key=lambda row: handoff_until.get(row['index'], float('inf')))
            for row in rows:
                g = row['index']
                if draining or not dispatchable:
                    break
                if g in active or g in watched or not gpu_is_free(row):
                    clean_since.pop(g, None)
                    continue
                if sample:
                    clean_since.setdefault(g, tick)
                fast = g in handoff_until and time.monotonic() <= handoff_until[g]
                if not fast and (not sample or tick - clean_since[g] < IDLE_SECONDS):
                    continue
                item = dispatchable[0]
                phase, slot = ('train', slot_by_arm[item]) if hard_ready else ('hard', item)
                proc = launch_child(run, phase, slot, str(item), row['uuid'])
                if proc is None:
                    clean_since.pop(g, None)
                    continue
                handoff_until.pop(g, None)
                clean_since.pop(g, None)
                dispatchable.pop(0)
                active[g] = dict(phase=phase, label=str(item), slot_index=slot,
                                 proc=proc, uuid=row['uuid'], started=now())

            write_status('running' if active else ('waiting_gpu' if (pending_hard or pending_arms) else 'done'))
            if pending_hard or pending_arms or active:
                time.sleep(WATCH_SECONDS if watch_pids and (pending_hard or pending_arms) else POLL_SECONDS)

        if draining or (run / 'STOP').exists():
            write_status('stopped')
        elif not failed and len(completed_arms) == len(arms):
            if len(arms) == len(ARM_ORDER):
                from w2s.musique_frontier_pi.v2_summary import summarize
                summarize(run, cfg)
            write_status('completed')
        elif failed:
            write_status('completed_with_failures')
        else:
            write_status('completed_with_gated_arms')
    except InterruptedError:
        while active:
            poll_workers()
            if active:
                time.sleep(POLL_SECONDS)
        write_status('stopped')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--worker', nargs=2, metavar=('PHASE', 'SLOT'))
    parser.add_argument('--watch-pids', type=parse_watch_pids)
    parser.add_argument('--arms', type=parse_arms, default=ARM_ORDER)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.run.resolve(), args.worker[0], int(args.worker[1]))
    else:
        set_title('msqv2-queue', 'msqv2-queue')
        supervise(args.run.resolve(), args.watch_pids, args.arms)
