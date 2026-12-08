"""One-shot holder release and uninterrupted four-card ownership."""
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from .config import SLOTS
from .data import DAG_RULE, PANEL_SEED, PROTOCOL_SHA, dump, file_sha, read

ROOT = Path('/root/data2/w2s_mvp')
MODEL = Path('/public/huggingface-models/Qwen/Qwen2.5-7B-Instruct')
HOST = 'cs-c58a3-afbe0-server'
INDEX = ROOT / 'data/musique/bm25_index_v1'
BJ = timezone(timedelta(hours=8), 'Asia/Shanghai')
RECEIPT = ROOT / 'runs/agentic_v4_opd_20261130/musique_frontier_pi_2seed_launch_receipt_20261205.json'


def now():
    return datetime.now(BJ).isoformat(timespec='seconds')


def require(test, reason):
    if not test:
        raise RuntimeError(reason)


def stop(run):
    if (run / 'STOP').exists():
        raise InterruptedError('STOP present')


def model_file_stats(names, model=MODEL):
    result = {}
    for name in names:
        st = (model / name).stat()
        result[name] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]
    return result


def inventory():
    import pynvml as nv

    nv.nvmlInit()
    try:
        rows = []
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            as_text = lambda x: x.decode() if isinstance(x, bytes) else x
            m = nv.nvmlDeviceGetMemoryInfo(h)
            rows.append(dict(index=i, uuid=as_text(nv.nvmlDeviceGetUUID(h)), name=as_text(nv.nvmlDeviceGetName(h)),
                             used_mib=m.used // 2**20, free_mib=m.free // 2**20, total_mib=m.total // 2**20,
                             util=nv.nvmlDeviceGetUtilizationRates(h).gpu,
                             pids=sorted({p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h)})))
        require(len(rows) == 4 and all('A800' in r['name'] and r['total_mib'] >= 78_000 for r in rows), 'not four A800 80GB devices')
        return rows
    finally:
        nv.nvmlShutdown()


def idle(row, *, allow_signals=True, holder_pids=()):
    if allow_signals:
        return not row['pids'] and row['util'] == 0 and row['used_mib'] <= 4096 and row['free_mib'] >= 65536
    return (set(row['pids']) <= set(holder_pids) and row['util'] < 3 and row['used_mib'] <= 8192
            and row['free_mib'] >= 65536)


def handoff(run, stack):
    import fcntl

    before = inventory()
    dump(run / 'gpu_inspection.json', dict(rows=before))
    require(all(idle(row) for row in before), 'GPU became busy after watcher handoff')
    locks = []
    for row in before:
        path = ROOT / 'deployment/locks' / f'{row["uuid"]}.lock'
        require(path.resolve() == path, f'unsafe lock path: {path}')
        fd = stack.enter_context(path.open('a+')).fileno()
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(fd)
    after = inventory()
    require([r['uuid'] for r in before] == [r['uuid'] for r in after] and all(idle(row) for row in after),
            'admission changed after acquisition of UUID locks')
    stop(run)
    dump(run / 'gpu_handoff.json', dict(before=before, after=after, started_beijing=now()))
    return after, locks


def launch(run, phase, slot, uuid, fd, slots=SLOTS):
    stop(run)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, MUSIQUE_LOCK_FD=str(fd))
    args = [sys.executable, str(Path(sys.argv[0]).resolve()), str(run), '--worker', phase, str(slot)]
    executable = None
    if 'ADOPD_INHERITED_LOCKS' in env:
        from .v2_handoff import ALIASES
        alias = ALIASES[slot]
        executable = str(ROOT / '.venv-agentic/bin' / alias)
        args[0] = alias
        env['ADOPD_PROCESS_ALIAS'] = alias
    name = str(slot) if phase == 'hard' else slots[slot]['slot_id']
    with (run / f'{phase}_{name}.log').open('xb') as output:
        return subprocess.Popen(args, executable=executable, stdout=output, stderr=subprocess.STDOUT,
                                env=env, pass_fds=(fd,), start_new_session=True)


def worker(run, phase, slot, *, v2=False):
    import fcntl

    if 'ADOPD_PROCESS_ALIAS' in os.environ:
        from .v2_handoff import set_worker_title
        set_worker_title(slot)

    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    lock_name = ROOT / 'deployment/locks' / f'{uuid}.lock'
    lock = int(os.environ['MUSIQUE_LOCK_FD'])
    a, b = os.fstat(lock), lock_name.stat()
    require((a.st_dev, a.st_ino) == (b.st_dev, b.st_ino), 'invalid inherited UUID lock')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = read(run / 'config.json')
    if phase == 'hard':
        from .hard_panel import panel_worker
        panel_worker(run, cfg, slot)
    else:
        if v2:
            from .v2 import train
        else:
            from .trainer import train
        train(run, cfg, **cfg['slots'][slot])


def eta(cfg, measured=None):
    date = datetime.fromisoformat(cfg['started_beijing'])
    low, high = ((5., 18.) if cfg.get('v2') else (3.5, 11.)) if measured is None else measured
    return dict(start=cfg['started_beijing'], earliest=(date + timedelta(hours=low)).isoformat(timespec='minutes'),
                latest=(date + timedelta(hours=high)).isoformat(timespec='minutes'), queue_wait_hours=0,
                hours_after_admission=[low, high],
                assumptions='Planning range includes hard-panel selection, model loading, G3 forwards and resident eval.'
                            if measured is None else 'Estimated from the slowest available first block and resident eval allowance.')


def launch_receipt(run, cfg, workers, gpu_rows, progress, *, v2=False):
    if v2:
        from . import v2_config
    destination = (run / 'launch_receipt.json' if cfg.get('allow_signals') is False
                   else ROOT / v2_config.RECEIPT if v2 else RECEIPT)
    receipt = dict(run=str(run), release=cfg['release'], protocol_sha256=v2_config.PROTOCOL_SHA if v2 else PROTOCOL_SHA,
        dag_rule='none; canonical unordered support keys' if v2 else DAG_RULE,
        dataset=cfg['dataset'], dataset_manifest_sha256=cfg['index_manifest_sha256'], supervisor_pid=os.getpid(),
        phase='hard_panel_preselection', workers=[p.pid for p in workers], gpu_snapshots=gpu_rows,
        progress=progress, eta_beijing=eta(cfg), tests=cfg['tests'], retry=False,
        slots=cfg['slots'], panel_seed=cfg['panel_seed'],
        release_manifest_sha256=cfg['release_manifest_sha256'], observed_at_beijing=now())
    require(not destination.exists(), 'launch receipt already exists; refusing overwrite')
    dump(run / 'launch_receipt.json', receipt)
    if destination != run / 'launch_receipt.json':
        dump(destination, receipt)


def train_monitor(run, cfg, workers, status, slots=SLOTS):
    first = {}
    pending = set(range(len(workers)))
    while pending:
        stop(run)
        for i in tuple(pending):
            slot_id = slots[i]['slot_id']
            proc = workers[i]
            log = run / f'{slot_id}_blocks.jsonl'
            if slot_id not in first and log.exists():
                import json
                with log.open(encoding='utf-8') as f:
                    line = f.readline()
                if line.endswith('\n'):
                    first[slot_id] = json.loads(line)
            code = proc.poll()
            if code is not None:
                pending.remove(i)
                if code:
                    detail = dict(**slots[i], phase='train_eval', pid=proc.pid, exit_code=code, retry=False,
                                  log=str(run / f'train_{slot_id}.log'), at=now())
                    if not (run / 'first_failure.json').exists():
                        dump(run / 'first_failure.json', detail)
        eta_file = run / ('eta_all_first_blocks.json' if len(first) == len(workers) else 'eta_first_block.json')
        if first and not eta_file.exists():
            m = max(v['seconds'] for v in first.values()) * 31 / 3600
            elapsed = (datetime.now(BJ) - datetime.fromisoformat(cfg['started_beijing'])).total_seconds() / 3600
            dump(eta_file, dict(slots=first, eta_beijing=eta(cfg, (elapsed + .75 * m + 1, elapsed + 1.6 * m + 4))))
        if pending:
            time.sleep(.5)
    status('summarizing')


def start_barrier(run, workers, slots=SLOTS, *, v2=False):
    ready = [run / f'{slot["slot_id"]}_init.json' for slot in slots]
    until = time.monotonic() + 600
    while not all(p.exists() for p in ready):
        stop(run)
        require(all(p.poll() is None for p in workers), 'worker failed before initialization barrier')
        require(time.monotonic() < until, 'initialization barrier timed out')
        time.sleep(.2)
    rows = [read(p) for p in ready]
    stop(run)
    for slot, row, proc in zip(slots, rows, workers, strict=True):
        require(row['pid'] == proc.pid and proc.poll() is None and all(row[k] == v for k, v in slot.items()),
                'initialization slot identity mismatch')
    identities = [row['identity'] for row in rows]
    frozen = {k: v for k, v in identities[0].items() if k != 'adapter'}
    require(all(frozen.get(k) for k in ('base', 'head', 'tokenizer', 'chat_template')) and
            all({k: v for k, v in identity.items() if k != 'adapter'} == frozen for identity in identities),
            'initial frozen base/head/tokenizer/template identity drift')
    adapters = [identity['adapter'] for identity in identities]
    if v2:
        schedules = {row['schedule_sha256'] for row in rows}
        require(all(adapters) and len(set(adapters)) == 1 and len(schedules) == 1 and all(schedules),
                'initial adapters or fixed question schedules differ across V2 arms')
        dump(run / 'train_start.json', dict(identity=frozen, initial_adapter_sha256=adapters[0],
             schedule_sha256=next(iter(schedules)), workers=rows, started_at=now()))
        return
    require(all(adapters) and adapters[0] == adapters[1] and adapters[2] == adapters[3],
            'initial adapters differ within a seed pair')
    require(adapters[0] != adapters[2], 'initial adapters match across distinct seeds')
    dump(run / 'train_start.json', dict(identity=frozen, initial_adapter_by_seed={'s0': adapters[0], 's1': adapters[2]},
                                      workers=rows, started_at=now()))


def supervise(run, *, v2=False):
    require(socket.gethostname() == HOST and ROOT.resolve() == ROOT and run.resolve() == run
            and run.parent == ROOT / 'runs', 'host/run path mismatch')
    check = lambda: stop(run)
    cfg = read(run / 'config.json')
    release = Path(cfg['release'])
    if v2:
        from . import v2_config
        from .v2_handoff import handoff as v2_handoff
    slots = v2_config.SLOTS if v2 else SLOTS
    protocol = v2_config.PROTOCOL if v2 else 'docs/MUSIQUE_FRONTIER_PI_TREE_GRPO_PROTOCOL_20261204.md'
    protocol_sha = v2_config.PROTOCOL_SHA if v2 else PROTOCOL_SHA
    receipt = (run / 'launch_receipt.json' if cfg.get('allow_signals') is False
               else ROOT / v2_config.RECEIPT if v2 else RECEIPT)
    workers = []

    def status(stage):
        dump(run / 'status.json', dict(stage=stage, pid=os.getpid(), workers=[p.pid for p in workers],
                                       retry=False, at=now()))

    try:
        check()
        require(release == Path(__file__).resolve().parents[2] and release.parent == ROOT / 'releases', 'release path mismatch')
        model = Path(v2_config.MODEL) if v2 else MODEL
        require(Path(cfg['index']) == INDEX and Path(cfg['model']) == model and not cfg['retry'], 'config path/policy mismatch')
        require(cfg['slots'] == slots and cfg['panel_seed'] == PANEL_SEED, 'frozen slot/panel seed mismatch')
        require(file_sha(release / 'SHA256.json') == cfg['release_manifest_sha256'], 'release digest mismatch')
        for name, sha in read(release / 'SHA256.json').items():
            require(file_sha(release / name) == sha, f'unfrozen release file {name}')
        require(file_sha(release / protocol) == protocol_sha, 'frozen protocol mismatch')
        require(file_sha(release / 'model_SHA256.json') == cfg['model_manifest_sha256'] and
                model_file_stats(read(release / 'model_SHA256.json'), model) == cfg['model_file_stats'],
                'frozen model manifest or model file metadata drift')
        index_pin = v2_config.INDEX_SHA if v2 else cfg['index_manifest_sha256']
        require(file_sha(INDEX / 'manifest.json') == cfg['index_manifest_sha256'] == index_pin and
                (v2 or cfg['dataset']['dag_rule'] == DAG_RULE), 'dataset manifest mismatch')
        require(file_sha(INDEX / 'main_panel.json') == cfg['dataset']['assets_sha256']['main_panel.json'],
                'fixed main panel drift')
        require(set(cfg['tests']) == {'windows', 'linux'} and
                all(t['exit_code'] == 0 and t['passed'] >= (5 if v2 else 17) and t['seconds'] < 5 for t in cfg['tests'].values()),
                'focused test gate failed')
        require(not receipt.exists(), 'receipt already exists')
        status('admission')
        with ExitStack() as stack:
            try:
                rows, locks = (v2_handoff(run, stack, cfg, allow_signals=cfg.get('allow_signals', True))
                               if v2 else handoff(run, stack))
                for i, row in enumerate(rows):
                    workers.append(launch(run, 'hard', i, row['uuid'], locks[i], slots))
                status('hard_panel_preselection')
                # Observe launch progress concurrently without holding up panel scoring/handoff.
                from concurrent.futures import ThreadPoolExecutor
                from threading import Event
                from .hard_panel import freeze
                ended = Event()
                with ThreadPoolExecutor(1) as pool:
                    active = pool.submit(verify_launch, run, cfg, tuple(workers), ended, v2=v2)
                    try:
                        freeze(run, cfg, workers)
                    finally:
                        ended.set()
                    active.result()
                workers.clear()
                check()
                # No idle gate here: locks remained held across the entire hard-panel phase.
                for i, row in enumerate(rows):
                    workers.append(launch(run, 'train', i, row['uuid'], locks[i], slots))
                status('train_and_resident_eval')
                start_barrier(run, workers, slots, v2=v2)
                train_monitor(run, cfg, workers, status, slots)
                if v2:
                    from .v2_summary import summarize
                else:
                    from .summary import summarize
                summarize(run, cfg)
                status('completed_with_failures' if (run / 'first_failure.json').exists() else
                       'completed_with_delivery_gate_failures' if v2 and any(run.glob('*_delivery_gate_failed.json')) else 'completed')
            finally:
                for proc in workers:
                    if proc.poll() is None:
                        proc.terminate()
                for proc in workers:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    except InterruptedError:
        status('stopped')
        raise
    except Exception as exc:
        if not (run / 'first_failure.json').exists():
            dump(run / 'first_failure.json', dict(error=repr(exc), traceback=traceback.format_exc(), retry=False, at=now()))
        status('failed')
        raise


def verify_launch(run, cfg, workers, ended, *, v2=False):
    evidence, snapshots = {}, []
    prev = [0] * 4
    while not ended.is_set():
        rows = inventory()
        for i, (row, p) in enumerate(zip(rows, workers)):
            if p.pid in row['pids'] and row['used_mib'] > 10_000 and row['util'] > 0:
                evidence[i] = row
        if evidence:
            snapshots.append(dict(at=now(), rows=rows))
            snapshots = snapshots[-8:]
        paths = [run / f'hard_progress_{i}.jsonl' for i in range(4)]
        sizes = [path.stat().st_size if path.exists() else 0 for path in paths]
        if len(evidence) == 4 and all(s > 0 for s in sizes) and any(s > old for s, old in zip(sizes, prev)):
            if not (run / 'first_failure.json').exists() and all(p.poll() is None for p in workers):
                launch_receipt(run, cfg, workers, [evidence[i] for i in range(4)],
                               dict(files=[str(p) for p in paths], byte_counts=sizes, last_smi_samples=snapshots), v2=v2)
            return
        prev = sizes
        ended.wait(.5)
