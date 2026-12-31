"""CPU-only Stage 1a scheduler. Model imports belong exclusively to exec children."""
from dataclasses import asdict, dataclass, replace
import json
from itertools import combinations
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from . import leases, runtime_data as rd, scheduler
from .eval_runner import build_worker_env, publish_file, read_json
from .spec import TASKS, Protocol, Task, student_key


# D also needs the frozen plan for its observational audit, not for the direct loss.
STAGE = tuple(replace(t, priority=116, requires=(*t.requires, 'plan4')) if t.key == 'D0' else t
              for t in TASKS if t.stage == '1a')
KEYS = {t.key for t in STAGE}
RAM = {t.key: 32*t.min_gpus for t in STAGE}


def nvml_observer():
    """The only NVML import. Users of dedicated mode call index(), never query PIDs."""
    if not sys.platform.startswith('linux'):
        raise OSError('Linux deployment required')
    import pynvml as nv
    nv.nvmlInit()

    def index(uuid):
        handle = nv.nvmlDeviceGetHandleByUUID(uuid)
        idx = nv.nvmlDeviceGetIndex(handle)
        physical = nv.nvmlDeviceGetHandleByIndex(idx)
        found = nv.nvmlDeviceGetUUID(physical)
        if isinstance(found, bytes):
            found = found.decode()
        if not uuid.startswith('GPU-') or found != uuid or nv.nvmlDeviceGetIndex(physical) != idx:
            raise ValueError('invalid physical device mapping')
        return idx

    def observe(uuid):
        handle = nv.nvmlDeviceGetHandleByIndex(index(uuid))
        try:
            pids = tuple(p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle))
        except nv.NVMLError:
            pids = None
        try:
            used = (nv.nvmlDeviceGetMemoryInfo(handle).used+2**20-1)//2**20
        except nv.NVMLError:
            used = None
        try:
            utilization = nv.nvmlDeviceGetUtilizationRates(handle).gpu
        except nv.NVMLError:
            utilization = None
        return leases.Observation(uuid, used, pids, utilization)
    observe.index, observe.close = index, nv.nvmlShutdown
    return observe


def _process(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return int(fields[1]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return 0, None


def _owned(pid, parent):
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == parent:
            return True
        seen.add(pid)
        pid, _ = _process(pid)
    return False


def _exec(job, env, root):
    slot = Path(job['slot'])
    slot.mkdir(parents=True, exist_ok=False)
    publish_file(slot/'job.json', job)
    with (root/(job['task']+'.log')).open('ab') as out:
        return subprocess.Popen([sys.executable, '-B', '-u', '-m', 'w2s.latent_opd.worker_entry', str(slot/'job.json')],
                                pass_fds=tuple(fd for fd, _ in job['leases']), start_new_session=True,
                                env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)


@dataclass
class Rank:
    process: object
    slot: Path
    handle: object
    task: str
    watcher: object


@dataclass
class Job:
    key: str
    cards: tuple
    attempt: Path
    lease: object
    ranks: dict
    world: int
    handoff: object = None


class Supervisor:
    """One scheduler owner. Parked ranks retain their locks; only a single gate may be open."""
    def __init__(self, doc, devices, observer, lock, *, spawn=_exec, resume=False):
        self.doc, self.cards, self.observer, self.lock, self.spawn = doc, tuple(devices), observer, lock, spawn
        self.root, self.cfg = Path(doc['run_dir']), doc['runtime']
        self.project = Path(self.cfg['project_root'])
        self.mode = doc['cluster_mode']
        self.locks = self.project/'deployment/locks'
        self.protocol = Protocol(**doc['protocol'])
        defer_s0 = self.cfg.get('defer_s0_eval', False)
        single_gpu = self.cfg.get('single_gpu_4b', False)
        save_ckpts = self.cfg.get('save_checkpoints', True)
        eval_teachers = self.cfg.get('eval_teachers', False)
        self.staged = self.cfg.get('staged_multi_gpu_acquire', False)
        if type(self.staged) is not bool:
            raise ValueError('invalid staged_multi_gpu_acquire')
        rd.validate_runtime(self.cfg)
        self.paired = rd.paired_run(self.cfg)
        count = rd.early_shard_count(self.cfg)
        self.early_shards = rd.early_shards(count)
        self.sharded_early = bool(self.early_shards)
        self.early_step = rd.early_eval_step(self.cfg)
        if type(defer_s0) is not bool:
            raise ValueError('invalid defer_s0_eval')
        if type(single_gpu) is not bool:
            raise ValueError('invalid single_gpu_4b')
        if type(save_ckpts) is not bool:
            raise ValueError('invalid save_checkpoints')
        if type(eval_teachers) is not bool:
            raise ValueError('invalid eval_teachers')
        train_gpus = self.cfg.get('train_gpus')
        if train_gpus is not None:
            if type(train_gpus) is not int or train_gpus not in (1, 2, 4):
                raise ValueError('invalid train_gpus')
            if single_gpu and train_gpus != 1:
                raise ValueError('conflicting single_gpu_4b and train_gpus')
            if train_gpus > len(self.cards):
                raise ValueError('train_gpus exceeds authorized devices')
        arm_gpus = 1 if single_gpu else train_gpus
        self.disk_charge_fn = (scheduler.disk_charge if save_ckpts
                               else (lambda t: 10 if t.steps4 else scheduler.disk_charge(t)))
        if student_key(self.cfg) == 'r1_7':
            # A four-rank scale4 writes just a scalar, not a 4-GPU training checkpoint.
            # Budget for both arms' exports and a rotating pair plus the other arm's last generation.
            snapshots = 2*len(rd.paired_exports(self.cfg))
            generations = 3+len(self.cfg.get('keep_checkpoint_steps', ())) if save_ckpts else 0
            self.disk_charge_fn = lambda t: 10+16*snapshots+86*generations if t.key in rd.ARMS else 0
        extra = (
            Task('justrl.eval', '1a', 1, 108, ('base4', 'panels'), 7.0),
            Task('r1_15.eval', '1a', 1, 107, ('base4', 'panels'), 7.0),
        ) if eval_teachers else ()
        self.tasks = tuple(
            replace(
                t,
                min_gpus=arm_gpus if arm_gpus is not None and t.key in (*rd.ARMS, 'scale4') else t.min_gpus,
                requires=(
                    (*t.requires, *rd.ARMS) if defer_s0 and t.key == 'S0.4.eval'
                    else tuple(f'L0@{self.early_step}' if r == 'L0@100' else r for r in t.requires)
                    if t.key == 'L0.early' and self.early_step != 100 else t.requires
                ),
            )
            for t in STAGE
        ) + extra
        if rd.warm_only(self.cfg):
            self.tasks = scheduler.warm_tasks(self.cfg)
            self.disk_charge_fn = lambda t: 10+16*len(rd.paired_exports(self.cfg))+2*86
        elif self.paired:
            # A bounded launch must never wait for @100/160/200/300 or launch full-panel eval.
            self.tasks = tuple(t for t in self.tasks if '.' not in t.key) + extra
            if rd.paired_exports(self.cfg) and self.cfg.get('daily_phase') not in ('train40', 'train100'):
                self.tasks += tuple(replace(t, requires=(f'{t.key[:2]}@{self.early_step}', 'aime'))
                                    for t in STAGE if t.key.endswith('.early'))
        if self.sharded_early:
            parents = [t for t in self.tasks if t.key.endswith('.early') and (self.paired or t.key == 'L0.early')]
            shards = tuple(replace(t, key=key, hours=t.hours/count) for t in parents
                           for key in rd.early_shards(count, t.key[:2]))
            self.tasks = tuple(t for t in self.tasks if t not in parents) + shards
            self.early_shards = tuple(t.key for t in shards)
        self.keys = {t.key for t in self.tasks}
        # R1 freezes are serialized, actor shards materialize on-device, and only one rank
        # stages its AdamW checkpoint at once. Four eval workers must also fit the 108 GiB reservation.
        per_gpu = 26 if student_key(self.cfg) == 'r1_7' else 32
        self.ram = {t.key: (96 if single_gpu and t.key in rd.ARMS else per_gpu*t.min_gpus) for t in self.tasks}
        self.active, self.parked, self.waits, self.freeing = {}, {}, {}, None
        self.done, self.failed = set(rd.INPUTS), set()
        if rd.warm_only(self.cfg):
            if not all(rd.verified(self.root, key) for key in ('data', 'cal4', 'plan4')):
                raise ValueError('missing frozen warm inputs')
            self.done.add('plan4')
        self.book = scheduler.ResourceBook(self.root/'capacity', self.cfg['disk_gib'], self.cfg['ram_gib'])
        self.transfer = None
        self.reasons = {}
        self.warned = set()
        if resume:
            self._recover()

    def _recover(self):
        # Every child inherits the supervisor lock. Acquiring it excludes live previous ranks.
        if self.book.path.exists():
            for k in read_json(self.book.path):
                self.book.release(k)
        for k in sorted(self.keys):
            if k in rd.ARMS:
                self._milestones(k, check=True)
            if (self.root/'failures'/(k+'.json')).exists():
                self.failed.add(k)
                continue
            if k in rd.ARMS:
                # Preserve interrupted transactions as evidence; never read partial data.
                folder = self.root/k/'checkpoints'
                for stage in folder.glob('gen-*.part'):
                    if stage.is_symlink() or not stage.is_dir() or not stage.stem[4:].isdigit():
                        raise ValueError('invalid interrupted checkpoint path')
                    stage.rename(folder/('interrupted-'+uuid4().hex))
                if (self.root/k/'checkpoints/latest.json').exists():
                    self._check_generation(k)
            if '.' in k:
                version = next(t.requires[0] for t in self.tasks if t.key == k)
                if version in self.done and rd.finish_eval(self.root, k, self.protocol):
                    self.done.add(k)
            elif rd.verified(self.root, k):
                self.done.add(k)

    def _check_generation(self, arm):
        folder = self.root/arm/'checkpoints'
        pointer = read_json(folder/'latest.json')
        path = folder/f"gen-{pointer['generation']}"
        manifest = read_json(path/'manifest.json')
        if (pointer['sha256'] != rd.sha(path/'COMMITTED')
                or read_json(path/'COMMITTED')['sha256'] != rd.sha(path/'manifest.json')
                or any(pointer[k] != manifest[k] for k in ('run', 'generation'))
                or len(manifest['shards']) != manifest['world']):
            raise ValueError('invalid checkpoint publication')
        for i, record in enumerate(manifest['shards']):
            file = path/f'rank-{i}.pt'
            if (read_json(path/f'rank-{i}.json') != record or file.stat().st_size != record['bytes']
                    or rd.sha(file) != record['sha256']):
                raise ValueError('invalid checkpoint shard')

    def _milestones(self, arm, check=False):
        steps = rd.EXPORTS + ((self.early_step,) if arm == 'L0' and self.early_step not in rd.EXPORTS else ())
        for step in rd.paired_exports(self.cfg) if self.paired else steps:
            key = f'{arm}@{step}'
            if key not in self.done and rd.verified(self.root, key):
                if check:
                    path = self.root/'exports'/key
                    data = read_json(path/'manifest.json')
                    if (data['identity']['arm'] != arm or data['identity']['step'] != step
                            or any(rd.sha(path/f'{i}.pt') != rec['sha256'] for i, rec in enumerate(data['tensors']))):
                        raise ValueError('wrong exported policy')
                self.done.add(key)
                self.event(event='milestone', task=key)

    def event(self, **fields):
        with (self.root/'events.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(time=time.time(), **fields), allow_nan=False)+'\n')

    def _index(self, uuid):
        return self.observer.index(uuid) if hasattr(self.observer, 'index') else self.cards.index(uuid)

    def _mapped(self, uuid):
        self._index(uuid)
        return uuid

    def _acquire(self, cards):
        return leases.acquire(cards, self.locks, authorized=self.cards, mapped_uuid=self._mapped,
                              observe=self.observer, cluster_mode=self.mode)

    def _monitor(self, uuid, rank):
        rank.watcher.lease.verify(uuid)
        if self.mode != 'shared':
            return
        obs = self.observer(uuid)
        if obs.uuid != uuid:
            raise ValueError('running UUID mismatch')
        processes = []
        for pid in obs.compute_pids or ():
            _, start = _process(pid)
            if _owned(pid, rank.process.pid):
                rank.watcher.register(uuid, pid, start)
            processes.append((pid, start))
        for warning in rank.watcher.inspect(uuid, processes):
            self.event(task=rank.task, **warning)

    def _start_rank(self, job, uuid):
        job.lease.verify(uuid)
        rank = job.cards.index(uuid)
        slot = job.attempt/str(rank)
        worker = job.attempt.name+'_'+str(rank)
        env = build_worker_env(self.project, worker)
        idx = self._index(uuid)
        env.update(CUDA_VISIBLE_DEVICES=str(idx))
        h = job.lease.handles[uuid]
        fds = [(h.fileno(), str(self.locks/(uuid+'.lock'))), (self.lock.fileno(), str(self.root/'supervisor.lock'))]
        spec = dict(task=job.key, owner=job.key, doc=str(self.root/'frozen.json'), parent=os.getpid(),
                    leases=fds, index=idx, uuid=uuid, slot=str(slot), attempt=str(job.attempt), worker=worker,
                    rank=rank, world=job.world, scratch=str(Path(self.cfg['shared_root'])/job.attempt.name))
        proc = self.spawn(spec, env, self.root)
        watcher = leases.ExternalPidWatcher(job.lease)
        watcher.warned = self.warned
        watcher.register(uuid, proc.pid, _process(proc.pid)[1])
        job.ranks[uuid] = Rank(proc, slot, h, job.key, watcher)
        self.event(event='started', task=job.key, pid=proc.pid, uuid=uuid, rank=rank)

    def _loaded(self, uuid, rank):
        if not (rank.slot/'loaded.json').exists():
            return False
        for name in ('context', 'loaded'):
            info = read_json(rank.slot/(name+'.json'))
            if info['uuid'] != uuid or info['pid'] != rank.process.pid:
                raise ValueError('invalid rank acknowledgement')
        return info['allocated'] > 0

    def _dispatch(self, key, cards):
        fresh = tuple(u for u in cards if u not in self.parked)
        lease = self._acquire(fresh) if fresh else leases.LeaseGroup(
            self.mode, self.observer, self._mapped, set(self.cards), self.locks)
        if lease is None:
            # A foreign lock on the first UUID must not starve other viable packings.
            busy = {u for item in read_json(self.book.path).values() for u in item['uuids']}
            candidates = set(self.cards)-busy-set(self.parked)-{self.freeing}
            for attempt_cards in combinations(sorted(candidates | set(fresh)), len(fresh)):
                if attempt_cards == fresh:
                    continue
                lease = self._acquire(attempt_cards)
                if lease:
                    for old, new in zip(sorted(set(fresh)-set(attempt_cards)), sorted(set(attempt_cards)-set(fresh))):
                        self.book.rematch(key, old, new)
                        cards = tuple(new if u == old else u for u in cards)
                    fresh = attempt_cards
                    break
        if lease is None:
            self.book.release(key)
            self.reasons[key] = ['LOCK_OR_RECHECK_BUSY']
            return
        attempt = self.root/'attempts'/uuid4().hex
        attempt.mkdir(parents=True)
        world = next(t.min_gpus for t in self.tasks if t.key == key)
        job = Job(key, cards, attempt, lease, {}, world)
        self.active[key] = job
        old = [u for u in cards if u in self.parked]
        if old:
            self._handoff(job, old)
        for uuid in fresh:
            self._start_rank(job, uuid)

    def _handoff(self, job, old):
        retiring = leases.LeaseGroup(self.mode, self.observer, self._mapped, set(self.cards), self.locks)
        retiring.handles = {u: self.parked[u].handle for u in old}
        job.lease.handles.update(retiring.handles)
        job.handoff = leases.StaggeredHandoff(retiring, sources_done=True, pg_destroyed=True,
                                               controllable=old, preload_before_pg=True)

    def _join_next(self, job, free):
        # A staged rank has loaded its real reference but cannot initialize a partial PG.
        if (len(job.ranks) < len(job.cards) or not all(self._loaded(u, r) for u, r in job.ranks.items())
                or (job.attempt/'abort').exists() or (self.root/'STOP').exists()):
            return
        joined = False
        for u in list(free):
            if len(job.cards) >= job.world:
                break
            parked = u in self.parked
            lease = None if parked else self._acquire((u,))
            if not parked and lease is None:
                continue
            try:
                self.book.extend(job.key, u)
            except Exception:
                if lease is not None:
                    lease.close()
                raise
            job.cards += (u,)
            free.remove(u)
            joined = True
            if parked:
                self._handoff(job, (u,))
                break
            job.lease.handles[u] = lease.handles.pop(u)
            self._start_rank(job, u)
        if joined:
            self._advance(job)

    def _advance(self, job):
        gate = job.handoff
        if gate and not gate.can_init_pg:
            if self.transfer not in (None, job.key) or self.freeing:
                return
            self.transfer = job.key
            u = gate.order[len(gate.loaded)]
            if gate.state == 'ready':
                if not all(self._loaded(v, rank) for v, rank in job.ranks.items()):
                    return
                self.event(**gate.release_grant(u))
                publish_file(self.parked[u].slot/'release', True)
            if gate.state == 'exiting':
                rc = self.parked[u].process.poll() if u in self.parked else 0
                if rc not in (None, 0):
                    raise RuntimeError('old rank failed during release')
                result = gate.poll(u, old_tree_exited=rc == 0)
                if result['status'] != 'PRELOAD':
                    self.reasons[job.key] = [result['reason']]
                    if gate.rematch_allowed:
                        unavailable = {v for j in self.active.values() for v in j.cards} | set(self.parked)
                        for new in sorted(set(self.cards)-unavailable):
                            replacement = self._acquire([new])
                            if replacement is None:
                                continue
                            self.book.rematch(job.key, u, new)
                            gate.rematch(u, replacement)
                            del job.lease.handles[u]
                            self.parked.pop(u, None)
                            job.lease.handles[new] = gate.lease.handles[new]
                            job.cards = tuple(new if v == u else v for v in job.cards)
                            self.event(event='rematch', task=job.key, old=u, uuid=new)
                            break
                    return
                self.parked.pop(u, None)
                self._start_rank(job, u)
            if gate.state == 'preloading' and self._loaded(u, job.ranks[u]):
                gate.model_shard_loaded(u, context_ready=True, memory_confirmed=True)
                self.event(event='model_shard_loaded', task=job.key, uuid=u)
                if gate.can_init_pg:
                    self.transfer = None
        if len(job.ranks) == job.world and not (job.attempt/'go').exists() and all(
                self._loaded(u, r) for u, r in job.ranks.items()):
            publish_file(job.attempt/'go', True)

    def _finish(self, job, failed=False):
        if failed:
            if not (self.root/'STOP').exists() and job.key not in self.failed:
                self.failed.add(job.key)
                publish_file(self.root/'failures'/(job.key+'.json'), dict(task=job.key, retry=False))
                self.event(event='failed', task=job.key, retry=False)
            publish_file(job.attempt/'abort', True)
            if any(r.process.poll() is None for r in job.ranks.values()):
                return
        success = not failed and rd.verified(self.root, job.key)
        if not success and job.key not in self.failed and not (self.root/'STOP').exists():
            self.failed.add(job.key)
            publish_file(self.root/'failures'/(job.key+'.json'), dict(task=job.key, retry=False))
            self.event(event='failed', task=job.key, retry=False)
        elif success:
            self.done.add(job.key)
            self.event(event='committed', task=job.key)
        for u, handle in job.lease.handles.items():
            if u in self.parked:
                continue
            if failed or u not in job.ranks:
                handle.close()
            else:
                self.parked[u] = job.ranks[u]
        if self.transfer == job.key:
            self.transfer = None
        self.book.release(job.key)
        del self.active[job.key]

    def _drain(self):
        reserved = {u for job in self.active.values() for u in job.cards}
        if self.transfer or self.freeing or any(j.handoff and not j.handoff.can_init_pg for j in self.active.values()):
            return
        for u, rank in self.parked.items():
            if u not in reserved:
                self.freeing = u
                publish_file(rank.slot/'release', True)
                break

    def tick(self):
        stop = (self.root/'STOP').exists()
        self.reasons = {}
        if self.freeing and self.parked[self.freeing].process.poll() is not None:
            self.parked.pop(self.freeing).handle.close()
            self.freeing = None
        for job in list(self.active.values()):
            if job.key in rd.ARMS:
                self._milestones(job.key)
            if any(r.process.poll() is not None for r in job.ranks.values()) or (job.attempt/'abort').exists():
                self._finish(job, failed=True)
                continue
            for u, rank in job.ranks.items():
                self._monitor(u, rank)
            if stop and (len(job.ranks) != job.world or self.staged and not (job.attempt/'go').exists()):
                self._finish(job, failed=True)
                continue
            try:
                self._advance(job)
            except (OSError, ValueError, RuntimeError) as exc:
                self.event(event='handoff_error', task=job.key, error=str(exc), retry=False)
                self._finish(job, failed=True)
                continue
            if len(job.ranks) == job.world and all((r.slot/'parked.json').is_file() for r in job.ranks.values()):
                for u, rank in job.ranks.items():
                    ack = read_json(rank.slot/'parked.json')
                    if ack != dict(pg_destroyed=True, pid=rank.process.pid, uuid=u):
                        raise ValueError('invalid parked acknowledgement')
                self._finish(job)
        busy = {u for job in self.active.values() for u in job.cards}
        free, observations = [], {}
        for u in self.cards:
            if u in busy or u == self.freeing or stop:
                continue
            if self.mode == 'shared' and u not in self.parked:
                obs = self.observer(u)
                observations[u] = asdict(obs)
                if obs.uuid != u or not obs.idle:
                    continue
            free.append(u)
        pending = next((j for j in self.active.values() if len(j.cards) < j.world), None)
        if pending and free and not stop:
            try:
                self._join_next(pending, free)
            except (OSError, ValueError, RuntimeError) as exc:
                self.event(event='launch_error', task=pending.key, error=str(exc), retry=False)
                self._finish(pending, failed=True)
            # Do not give away the next rank while its predecessor is preloading.
            if len(pending.cards) < pending.world:
                free = []
        options = dict(ram_by_task=self.ram, failed=self.failed, waits=self.waits,
                       tier=self.doc['tier'], stop=stop, disk_charge_fn=self.disk_charge_fn)
        if self.sharded_early:
            # Use the requested device order, not lexicographic UUID order, for the release gates.
            options['card_order'] = self.cards
        decision = self.book.reserve(free, self.done, tasks=self.tasks, **options)
        if self.staged and not pending and free and not decision['assignments'] and not stop:
            # Only relax GPU_COUNT. Keep prerequisites, budget, full RAM and disk charges.
            take = len(free)
            candidates = [replace(t, min_gpus=take) for t in self.tasks
                          if take < t.min_gpus <= len(self.cards)
                          and decision['reasons'].get(t.key) == ['GPU_COUNT']]
            if candidates:
                staged = self.book.reserve(free[:take], self.done, tasks=candidates, **options)
                decision['assignments'].update(staged['assignments'])
                for k in staged['assignments']:
                    del decision['reasons'][k]
        self.reasons.update(decision['reasons'])
        for k, group in decision['assignments'].items():
            if (self.root/'STOP').exists():
                self.book.release(k)
                continue
            try:
                self._dispatch(k, group)
                if k in self.early_shards and k in self.active:
                    self._advance(self.active[k])
            except (OSError, ValueError, RuntimeError) as exc:
                self.event(event='launch_error', task=k, error=str(exc), retry=False)
                if k in self.active:
                    self._finish(self.active[k], failed=True)
                else:
                    self.book.release(k)
                    self.failed.add(k)
                    publish_file(self.root/'failures'/(k+'.json'), dict(task=k, retry=False, error=str(exc)))
        for k in self.reasons:
            self.waits[k] = self.waits.get(k, 0)+1
        self._drain()
        progress = {arm: read_json(self.root/arm/'progress.json') for arm in rd.ARMS
                    if (self.root/arm/'progress.json').is_file()}
        progress.update({k: read_json(self.root/'evaluation'/k/'progress.json') for k in self.active
                         if (self.root/'evaluation'/k/'progress.json').is_file()})
        state = 'RUNNING' if self.active or self.parked else (
            'STOPPED' if stop else 'DONE' if self.keys <= self.done else 'WAITING')
        if state == 'WAITING' and self.failed:
            blocked = set(self.failed)
            for _ in self.tasks:
                blocked.update(t.key for t in self.tasks if any(k.split('@')[0] in blocked and k not in self.done for k in t.requires))
            if self.keys <= self.done | blocked:
                state = 'BLOCKED'
        record = dict(status=state, stop=stop, retry=False, pid=os.getpid(), observations=observations,
                      active={k: j.cards for k, j in self.active.items()}, parked=list(self.parked),
                      reasons=self.reasons, failed=sorted(self.failed), receipts=sorted(self.done), progress=progress)
        if self.staged:
            record['active_loaded'] = {
                k: [u for u, r in j.ranks.items() if self._loaded(u, r) and r.process.poll() is None]
                for k, j in self.active.items() if not (j.attempt/'abort').exists()}
        publish_file(self.root/'status.json', record)
        self.event(event='tick', **record)
        return record


def _cpu_task(doc, task, lock):
    root = Path(doc['run_dir'])
    slot = root/'attempts'/uuid4().hex
    job = dict(task=task, slot=str(slot), doc=str(root/'frozen.json'),
               leases=[(lock.fileno(), str(root/'supervisor.lock'))])
    env = build_worker_env(Path(doc['runtime']['project_root']), slot.name)
    env['CUDA_VISIBLE_DEVICES'] = ''
    return _exec(job, env, root)


def _runtime_config(doc, devices):
    import socket
    from .preflight import audit_release_tree
    cfg = doc['runtime']
    root, project = Path(doc['run_dir']), Path(cfg['project_root'])
    if (not sys.platform.startswith('linux') or socket.gethostname() != cfg['hostname']
            or not project.is_absolute() or project.resolve() != project or project == Path('/')
            or root.resolve() != project/'runs'/doc['run_id'] or root.parent != project/'runs'
            or not set(devices) <= set(doc['authorized_gpus']) or not all(u.startswith('GPU-') for u in devices)
            or not cfg['code_sha'] or cfg['model_revisions'].keys() != {student_key(cfg), 'r1_15', 'justrl'}
            or not all(cfg['model_revisions'].values())):
        raise ValueError('deployment host, path, model or authorization mismatch')
    release = Path(__file__).resolve().parents[2]
    if release.parent != project/'releases':
        raise ValueError('not an installed release')
    audited = audit_release_tree(release, read_json(release/'release.json'))
    if audited['git_sha'] != cfg['code_sha']:
        raise ValueError('release and protocol code identity mismatch')
    for key in cfg['model_revisions']:
        model = Path(cfg['models'][key])
        if not model.is_absolute() or not (model/'config.json').is_file():
            raise ValueError('missing offline model '+key)
    shared = Path(cfg['shared_root'])
    if shared.resolve() != shared or Path('/dev/shm') not in shared.parents:
        raise ValueError('need isolated project tmpfs for policy publication')
    shared.mkdir(parents=True, mode=0o700, exist_ok=True)
    snapshot_gib = 16 if len(devices) == 4 or student_key(cfg) == 'r1_7' else 8
    if shutil.disk_usage(shared).free < snapshot_gib*2**30:
        raise ValueError('insufficient shared snapshot space')
    for key in ('disk_gib', 'ram_gib'):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError('invalid capacity')
    if not root.exists() and cfg['disk_gib'] > shutil.disk_usage(project).free/2**30:
        raise ValueError('disk reservation exceeds available storage')


def run_supervisor(doc, devices, *, resume=False):
    """Only a frozen runtime manifest opts into real hardware. No probe on status/dry-run paths."""
    _runtime_config(doc, devices)
    root = Path(doc['run_dir'])
    rd.validate_runtime(doc['runtime'])
    identity = rd.run_identity(doc)
    if resume and not (root/'run.json').is_file():
        raise ValueError('missing resume identity')
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    handle = leases.try_lock(root/'supervisor.lock')
    if handle is None:
        return dict(status='BLOCKED', reason='SUPERVISOR_BUSY')
    with handle:
        if resume:
            rd.check_resume(root, doc)
        else:
            publish_file(root/'run.json', identity)
            publish_file(root/'frozen.json', doc)
        if (root/'STOP').exists():
            return dict(status='STOPPED')
        publish_file(root/'status.json', dict(status='PREPARING', pid=os.getpid()))
        if not rd.verified(root, 'data'):
            if _cpu_task(doc, 'prepare', handle).wait() or not rd.verified(root, 'data'):
                publish_file(root/'status.json', dict(status='BLOCKED', reason='offline inputs', retry=False))
                return dict(status='BLOCKED', reason='offline inputs')
        observer = nvml_observer()
        try:
            queue = Supervisor(doc, devices, observer, handle, resume=resume)
            writers = {}
            while True:
                status = queue.tick()
                for key, dependencies in [('dynamic', rd.ARMS), ('paired', ('D0.end', 'L0.end'))]:
                    if (not status['stop'] and set(dependencies) <= queue.done and key not in writers
                            and not rd.verified(root, key)):
                        writers[key] = _cpu_task(doc, key, handle)
                if status['status'] in ('STOPPED', 'DONE', 'BLOCKED'):
                    for key, writer in writers.items():
                        if writer.wait() or not rd.verified(root, key):
                            status.update(status='BLOCKED', reason='failed '+key+' report', retry=False)
                    publish_file(root/'status.json', status)
                    return status
                time.sleep(2)
        finally:
            observer.close()
