"""Synthetic device events, real OS locks, CPU Qwen replay and panel-level oracles."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Barrier, Event
import time

import numpy as np
import pytest
import torch

from test_latent_opd_cpu3 import models, SP, TP, PAIRS, OPTIONS
from w2s.latent_opd import assets, checkpoint, eval_runner as ev, fsdp_step as f, launch
from w2s.latent_opd import leases as ls, objective as obj, report, scheduler as sch
from w2s.latent_opd.spec import Protocol, TASKS


@pytest.fixture(scope='module', autouse=True)
def small_cpu():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_four_route_mismatch_replay():
    args = models('qwen3')
    actor = args[0]
    routes = tuple(f.Route(SP, TP, ids) for ids in ((1, 2, 22), (6, 8, 4, 22), (3, 5, 22), (1, 2, 22)))
    batch = f.Microbatch(routes, PAIRS)
    frozen = f.score_batch(*args, batch, target_mode='mismatch', **OPTIONS)
    assert all(t.mode == 'mismatch' and t.repeats == 1 for t in frozen.targets)
    parts = list(f.split_scored(frozen, 2))
    assert [len(b.layouts) for b in parts] == [2, 2]
    assert parts[0].targets[1] is frozen.targets[1] and parts[1].targets[1] is frozen.targets[3]
    counts = dict(global_tokens=13, global_responses=4, alpha=2.5)
    grads = []
    for group in ([frozen], parts):
        actor.zero_grad(set_to_none=True)
        for b in group:
            d, r = f.replay(actor, b, **counts)
            (d+.2*r).backward()
        grads.append(torch.cat([p.grad.flatten() for p in actor.parameters()]))
    torch.testing.assert_close(grads[0], grads[1], rtol=2e-6, atol=1e-8)
    receipt = f.train_step(*args, [batch], f.optimizer_for(actor), obj.KLController(),
                           scale=.2, target_mode='mismatch', **OPTIONS)
    assert receipt['global_tokens'] == 13 and receipt['global_responses'] == 4
    with pytest.raises(ValueError, match='four routes'):
        f.score_batch(*args, replace(batch, routes=routes[:2]), target_mode='mismatch', **OPTIONS)


def test_checkpoint_lock_waits_for_publisher(tmp_path):
    waiting = Event()

    def reader():
        waiting.set()
        with checkpoint._lock(tmp_path):
            return 1

    with ThreadPoolExecutor(2) as pool:
        with checkpoint._lock(tmp_path):
            job = pool.submit(reader)
            assert waiting.wait(1)
            time.sleep(.04)
            assert not job.done()
        assert job.result(timeout=2) == 1


CARDS = ('GPU-a', 'GPU-b', 'GPU-c', 'GPU-d')


def acquire(tmp, cards=CARDS[:2], *, observe=None, mode='shared'):
    return ls.acquire(cards, tmp, authorized=CARDS, mapped_uuid=lambda u: u, cluster_mode=mode,
                      observe=observe or (lambda u: ls.Observation(u, 767, ())))


@pytest.mark.parametrize('used,pids,ok', [(0, (), True), (767, (), True), (2048, (), True),
                                        (2049, (), False), (0, None, False), (0, (123,), False)])
def test_shared_admission(tmp_path, used, pids, ok):
    lease = acquire(tmp_path, observe=lambda u: ls.Observation(u, used, pids, utilization=100))
    assert (lease is not None) == ok
    if ok:
        assert acquire(tmp_path) is None
        lease.close()


def test_lock_order_group_rollback_mapping_and_dedicated(tmp_path):
    seen = []

    def race(u):
        seen.append(u)
        return ls.Observation(u, 767, (88,) if len(seen) == 4 else ())

    assert acquire(tmp_path, CARDS[1::-1], observe=race) is None
    assert seen == list(CARDS[:2])*2
    held = acquire(tmp_path, CARDS[1:2])
    assert acquire(tmp_path) is None
    free = acquire(tmp_path, CARDS[:1])
    free.close()
    held.close()
    with pytest.raises(ValueError):
        ls.acquire(CARDS, tmp_path, authorized=CARDS, cluster_mode='dedicated', mapped_uuid=lambda u: 'wrong')
    with pytest.raises(ValueError):
        ls.acquire(CARDS, tmp_path, authorized=(), cluster_mode='dedicated', mapped_uuid=lambda u: u)
    skip = lambda u: pytest.fail('must not inspect a dedicated device')
    dedicated = acquire(tmp_path, mode='dedicated', observe=skip)
    assert acquire(tmp_path, mode='dedicated', observe=skip) is None
    assert ls.ExternalPidWatcher(dedicated).inspect(CARDS[0], [(1, 1)]) == []
    dedicated.close()


def test_runtime_pid_identity_warning_only(tmp_path):
    lease = acquire(tmp_path)
    watcher = ls.ExternalPidWatcher(lease)
    a, b = CARDS[:2]
    watcher.register(a, 22, 100)
    watcher.register(a, 24, 110, parent=(22, 100))
    events = watcher.inspect(a, [(22, 100), (24, 110), (33, 115), (33, 115)])
    assert events == [dict(level='WARNING', event='external_compute_pid', uuid=a, pid=33, start_time=115)]
    assert not watcher.inspect(a, [(33, 115)])
    assert len(watcher.inspect(a, [(33, 119), (24, 122)])) == 2
    assert len(watcher.inspect(b, [(33, 115)])) == 1
    assert acquire(tmp_path) is None
    lease.close()
    assert ls.process_title('w2s_lat_d0') == 'w2s_lat_d0'
    assert ls.process_title('w2s_lat_d0', end_time='21:03') == 'w2s_lat_d0_end_21_03'
    with pytest.raises(ValueError):
        ls.process_title('arm_end_22_00')


def test_staggered_handoff_and_replacement(tmp_path):
    a, b, c = CARDS[:3]
    snapshots = []

    def observe(u):
        return ls.Observation(u, 767, snapshots.pop(0) if snapshots else ())

    group = acquire(tmp_path, observe=observe)
    kwargs = dict(sources_done=True, pg_destroyed=True, controllable=[a, b], preload_before_pg=True)
    for key in ('sources_done', 'pg_destroyed', 'preload_before_pg'):
        with pytest.raises(ValueError):
            ls.StaggeredHandoff(group, **dict(kwargs, **{key: False}))
    state = ls.StaggeredHandoff(group, **kwargs)
    assert state.release_grant(a)['uuid'] == a
    assert state.poll(a, old_tree_exited=False)['reason'] == 'old_tree'
    replacement = acquire(tmp_path, [c])
    with pytest.raises(ValueError):
        state.rematch(a, replacement)
    snapshots.extend([(888,), (), (999,)])
    assert state.poll(a, old_tree_exited=True)['status'] == 'WAITING'
    assert state.poll(a, old_tree_exited=True)['rematch']
    with pytest.raises(ValueError):
        state.release_grant(b)
    state.rematch(a, replacement)
    assert state.poll(c, old_tree_exited=True)['status'] == 'PRELOAD'
    assert not state.can_init_pg
    with pytest.raises(ValueError):
        state.model_shard_loaded(c, context_ready=True, memory_confirmed=False)
    with pytest.raises(ValueError):
        state.release_grant(b)
    state.model_shard_loaded(c, context_ready=True, memory_confirmed=True)
    assert not state.can_init_pg
    state.release_grant(b)
    state.poll(b, old_tree_exited=True)
    state.model_shard_loaded(b, context_ready=True, memory_confirmed=True)
    assert state.can_init_pg and state.loaded == [c, b]
    group.close()


READY = {'pair4', 'bases4', 'order0', 'scale4', 'panels', 'base4', 'cal_questions'}
TASK = {x.key: x for x in TASKS}
GATES = {'approved:1b', 'approved:2'}


@pytest.mark.parametrize('n,keys', [(1, {'cal4'}), (2, {'D0'}), (3, {'D0', 'cal4'}), (4, {'D0', 'L0'})])
def test_exact_packing(n, keys):
    result = sch.schedule(CARDS[:n], READY)
    assert set(result['assignments']) == keys
    assert sorted(u for group in result['assignments'].values() for u in group) == list(CARDS[:n])
    if n == 1:
        assert 'GPU_COUNT' in result['reasons']['D0']
    cold = sch.schedule(CARDS, READY-{'scale4'})
    assert set(cold['assignments']) == {'D0', 'cal4', 'S0.4.eval'}


def test_stage_barrier_wide_aging_and_failure():
    refs = {'r1_15.eval', 'justrl.eval', 'J7.inputs', 'J17.inputs', 'J17.plan', 'base7', 'panels'}
    denied = sch.schedule(CARDS, refs, stage='2', tier='C', waits={'J7.D': 10**6})
    assert not denied['assignments'] and any('WAITING_STAGE' in r for r in denied['reasons']['J7.D'])
    assert 'DISABLED_BY_BUDGET' in sch.schedule(CARDS, refs|GATES, stage='2', tier='B')['reasons']['J7.D']
    allowed = sch.schedule(CARDS, refs|GATES, stage='2', tier='C', waits={'J7.D': 100})
    assert allowed['assignments'] == {'J7.D': CARDS}
    partial = sch.schedule(CARDS[:3], refs|GATES, stage='2', tier='C', waits={'J7.D': 100})
    assert 'J7.D' not in partial['assignments'] and len(partial['assignments']) == 3
    assert sch.schedule(CARDS[:2], READY, waits={'L0': 10})['assignments'] == {'L0': CARDS[:2]}
    q = sch.schedule(CARDS, GATES|{'approved:3'}, stage='3', tier='C', blocked=['questa_contract'])
    assert not q['assignments'] and 'BLOCKED_CONTRACT' in q['reasons']['Q17.D']
    result = sch.schedule(CARDS[:2], READY, failed={'D0'})
    assert not result['retry'] and set(result['assignments']) == {'L0'}
    assert 'FAILED:retry=false' in result['reasons']['D0']
    stopped = sch.schedule(CARDS, READY, stop=True)
    assert stopped['status'] == 'BLOCKED' and not stopped['assignments']


def test_capacity_atomic_reservation(tmp_path):
    tasks = [TASK['D0'], TASK['L0']]
    for disk, width in [(140, 0), (141, 1), (261, 1), (262, 2)]:
        assert len(sch.schedule(CARDS, READY, disk_gib=disk, tasks=tasks)['assignments']) == width
    assert sch.disk_charge(TASK['J7.L'])+20 == 249
    assert sch.disk_charge(TASK['J17.D'])+20 == 72
    assert sch.schedule(CARDS, READY, ram_gib=5, ram_by_task={'D0': 6}, tasks=tasks)['status'] == 'WAITING'
    book = sch.ResourceBook(tmp_path, 261, 80)
    sync = Barrier(2)

    def run(i):
        sync.wait()
        return book.reserve(CARDS[2*i:2*i+2], READY, tasks=[tasks[i]], ram_by_task={tasks[i].key: 20})

    with ThreadPoolExecutor(2) as pool:
        runs = list(pool.map(run, range(2)))
    assert sum(len(r['assignments']) for r in runs) == 1
    key, = json.loads(book.path.read_bytes())
    book.release(key)
    assert json.loads(book.path.read_bytes()) == {}


def test_tier_costs_and_beijing_eta():
    assert [sch.budget(t)['reserved_hours'] for t in 'ABC'] == pytest.approx([779.2, 1097+1/30, 1973+1/30])
    assert sch.budget('B', 60)['reserved_hours'] == pytest.approx(1257.9)
    assert 'sequential.JQ' not in sch.budget('C', 100)['enabled']
    estimate = sch.estimate([8, 9, 10, 11, 12, 1000], steps_left=10, train_gpus=2,
                            eval_tokens=200, eval_tokens_per_second=10,
                            now=datetime(2026, 12, 21, 16, tzinfo=timezone.utc))
    assert estimate['beijing_eta'] == '2026-12-22T00:02:00+08:00'
    assert estimate['gpu_hours'] == pytest.approx(220/3600)



IDS = {name: [str(i) for i in range(size)] for name, size in assets.PANEL_SIZES.items()}


def test_ledger_reconcile_and_independent_grader_version(tmp_path):
    ledger = assets.panel_ledger(IDS)
    blocks = ev.split_blocks(IDS, block_size=7)
    all_requests = [r for b in blocks for r in b.requests]
    assert len(set(all_requests)) == len(all_requests) == 3888
    assert set(all_requests) == set(ledger.generation)
    assert sum(r.panel == 'aime26' and r.rep < 16 for r in all_requests) == 480
    manifest = ev.Manifest('run', 'weights-L0', 'grader1', blocks)
    b = blocks[0]
    path = tmp_path/manifest.generation_id/'generated'
    path.mkdir(parents=True)
    (path/(b.key+'.json.part')).touch()
    stale = {'exported': True, 'generated': [b.key], 'graded': [b.key], 'unrelated': 'keep'}
    result = ev.reconcile_marks(tmp_path, manifest, stale)
    assert not result['exported'] and result['generated'] == result['graded'] == []
    assert result['unrelated'] == 'keep'
    ev.mark_exported(tmp_path, manifest)
    gen = [dict(**asdict(r), token_ids=[1, 2], finish_reason='stop', seconds=1.) for r in b.requests]
    grades = [dict(**asdict(r), correct=True, format_error=False) for r in b.requests]
    with pytest.raises(ValueError):
        ev.write_block(tmp_path, manifest, b, 'generated', gen[:-1])
    with pytest.raises(ValueError):
        ev.write_block(tmp_path, manifest, b, 'graded', grades)
    ev.write_block(tmp_path, manifest, b, 'generated', gen)
    result = ev.reconcile_marks(tmp_path, manifest, {})
    assert result['exported'] and result['generated'] == [b.key] and not result['graded']
    ev.write_block(tmp_path, manifest, b, 'graded', grades)
    assert ev.reconcile_marks(tmp_path, manifest)['graded'] == [b.key]
    other = ev.reconcile_marks(tmp_path, replace(manifest, grader='grader2'))
    assert not other['graded'] and other['generated'] == [b.key]
    file = path/(b.key+'.json')
    doc = json.loads(file.read_bytes())
    doc['records'][0]['token_ids'] = [9]
    file.write_text(json.dumps(doc), encoding='utf8')
    with pytest.raises(ValueError, match='checksum'):
        ev.reconcile_marks(tmp_path, manifest)


def test_worker_environment(tmp_path):
    env = ev.build_worker_env(tmp_path, 'rank1', base={'RANK': '9', 'TMP': '/tmp', 'HF_HUB_OFFLINE': '0'})
    assert env['TMPDIR'] == env['TMP'] == env['TEMP'] and 'RANK' not in env
    for key in ('TMPDIR', 'TORCH_HOME', 'XDG_CACHE_HOME', 'TRITON_CACHE_DIR', 'VLLM_CACHE_ROOT', 'HF_HOME'):
        assert Path(env[key]).is_dir() and tmp_path in Path(env[key]).parents
    assert env['VLLM_USE_V1'] == env['HF_HUB_OFFLINE'] == env['TRANSFORMERS_OFFLINE'] == '1'
    assert env['VLLM_USE_FLASHINFER_SAMPLER'] == env['VLLM_ENABLE_V1_MULTIPROCESSING'] == '0'
    assert env['TMPDIR'] != ev.build_worker_env(tmp_path, 'rank0')['TMPDIR']
    with pytest.raises(ValueError):
        ev.build_worker_env(tmp_path, '../escape')


def test_seed_pairing_whole_question_bootstrap_and_atomic_report(tmp_path):
    ledger = assets.panel_ledger(IDS)
    pairs = []
    for i in range(3):
        direct, latent = {}, {}
        for r in ledger.generation:
            q = int(r.qid)
            direct[r] = report.Outcome(False, q in (24, 25), q == 26, 4)
            latent[r] = report.Outcome(q < 3*(i+1), q == 25, False, 8)
        pairs.append((direct, latent))
    stats = report.paired_report(ledger, pairs, repeats=1000, seed=4)
    assert stats['independent_questions'] == 153 and stats['physical_requests'] == 3888
    main, ext = stats['main'], stats['extension']
    assert main['questions'] == 90 and ext['questions'] == 93
    assert main['by_seed'] == pytest.approx([.1, .2, .3])
    assert main['seed_sd'] == pytest.approx(.1) and main['leave_one_range'] == pytest.approx([.15, .25])
    assert main['pair0'] == pytest.approx(.1) and main['pair12'] == pytest.approx(.25)
    assert main['truncation']['both']['ties'] == main['truncation']['one']['ties'] == 3*32*3
    assert main['metrics']['L']['mean_length'] == 8
    assert main['metrics']['D']['format_error_rate'] == pytest.approx(1/30)
    # Independent question bootstrap oracle, preserving each competition's fixed sample size.
    rng = np.random.default_rng(4)
    values = np.repeat([1, 2/3, 1/3, 0], [3, 3, 3, 21])
    oracle = sum(values[rng.integers(30, size=(1000, 30))].sum(1) for _ in range(3))/90
    assert main['ci95'] == pytest.approx(np.quantile(oracle, [.025, .975]))
    assert 'question_sign_flip_two_sided' in main
    assert ext['delta'] == pytest.approx(18/93)
    report.publish_report(tmp_path, stats)
    assert json.loads((tmp_path/'report.json').read_bytes()) == stats
    assert '95% CI' in (tmp_path/'report.md').read_text(encoding='utf8') and not list(tmp_path.glob('*.part'))
    del pairs[1][1][ledger.main[0]]
    with pytest.raises(ValueError):
        report.paired_report(ledger, pairs)


def test_cpu_cli_no_side_effects_and_stop_preservation(tmp_path):
    root = tmp_path/'run'
    path = tmp_path/'protocol.json'
    doc = dict(protocol=asdict(Protocol()), run_id='test', run_dir=str(root), authorized_gpus=list(CARDS),
               cluster_mode='shared', tier='B')
    path.write_text(json.dumps(doc), encoding='utf8')
    common = ['--protocol', str(path)]
    args = [*common, '--tier', 'B', '--gpus', ','.join(CARDS), '--cluster-mode', 'shared']
    receipt = launch.control([*args, '--dry-run'])
    assert receipt['status'] == 'DRY_RUN' and not root.exists()
    assert not any(receipt[x] for x in ('cuda_initialized', 'nvml_queried', 'run_created', 'run_started'))
    with pytest.raises(ValueError):
        launch.control([*args, '--cluster-mode', 'dedicated', '--dry-run'])
    root.mkdir()
    ev.publish_file(root/'run.json', {k: receipt[k] for k in ('run_id', 'manifest_id')})
    assert launch.control(args)['reason'] == 'CPU_ONLY'
    with ls.try_lock(root/'supervisor.lock'):
        assert launch.control(args)['reason'] == 'SUPERVISOR_BUSY'
    assert launch.control(['stop', *common])['stop']
    assert launch.control(['health', *common])['stop']
    assert launch.control(args)['reason'] == 'STOP'
    (root/'STOP').write_text('historical STOP', encoding='utf8')
    launch.control(['stop', *common])
    assert (root/'STOP').read_text(encoding='utf8') == 'historical STOP'
    assert launch.control(['logs', *common])['lines'] == []
    doc['protocol']['top_k'] = 1
    path.write_text(json.dumps(doc), encoding='utf8')
    with pytest.raises(ValueError):
        launch.control([*args, '--dry-run'])
