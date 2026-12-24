"""CPU lease decisions only. Observations and worker acknowledgements are injected."""
from dataclasses import dataclass
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import re
import time


def process_title(exp_name, *, end_time=None):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', exp_name) or '_end_' in exp_name:
        raise ValueError('expected a plain experiment name')
    if end_time is None:
        return exp_name
    if not re.fullmatch(r'(?:[01]\d|2[0-3])[:_][0-5]\d', end_time):
        raise ValueError('invalid Beijing HH:MM')
    return exp_name+'_end_'+end_time.replace(':', '_')


def flock_retry(fd, op, *, attempts=8, delay=0.05):
    """Retry transient Lustre/NFS flock EIO/EINTR/ESTALE without masking real lock contention."""
    import fcntl
    transient = tuple(e for e in (getattr(errno, 'EIO', None), getattr(errno, 'EINTR', None),
                                  getattr(errno, 'ESTALE', None)) if e is not None)
    for attempt in range(attempts):
        try:
            fcntl.flock(fd, op)
            return
        except OSError as exc:
            if exc.errno not in transient or attempt+1 >= attempts:
                raise
            time.sleep(delay*(attempt+1))


def try_lock(path):
    """Never unlink a lock file: its inode is the shared identity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a+b') if os.name == 'nt' else os.fdopen(
        os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), 'r+b')
    try:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            flock_retry(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return None
        raise
    return handle


@contextmanager
def resource_lock(root):
    deadline = time.monotonic()+10
    while (handle := try_lock(Path(root)/'.capacity.lock')) is None:
        if time.monotonic() >= deadline:
            raise TimeoutError('busy resource book')
        time.sleep(.02)
    with handle:
        yield


@dataclass(frozen=True)
class Observation:
    uuid: str
    used_mib: int | None
    compute_pids: tuple | None
    utilization: float | None = None  # telemetry only

    @property
    def idle(self):
        return (self.compute_pids is not None and not len(self.compute_pids)
                and self.used_mib is not None and 0 <= self.used_mib <= 2048)


class LeaseGroup:
    def __init__(self, mode, observe, mapped_uuid, authorized, locks_dir):
        self.mode, self.observe, self.mapped_uuid = mode, observe, mapped_uuid
        self.authorized = authorized
        self.locks_dir = Path(locks_dir).resolve()
        self.handles = {}

    def verify(self, uuid):
        handle = self.handles[uuid]
        path = self.locks_dir/(uuid+'.lock')
        if (handle.closed or not os.path.samestat(os.fstat(handle.fileno()), os.stat(path, follow_symlinks=False))
                or self.mapped_uuid(uuid) != uuid):
            raise ValueError('UUID or lease identity mismatch')

    def available(self, uuid):
        if self.mode == 'dedicated':
            return True
        obs = self.observe(uuid)
        if obs.uuid != uuid:
            raise ValueError('observation UUID mismatch')
        return obs.idle

    def close(self):
        for h in self.handles.values():
            h.close()
        self.handles.clear()


def acquire(uuids, locks_dir, *, authorized, mapped_uuid, observe=None, cluster_mode='shared'):
    """Nonblocking all-or-none admission, returning None for contention or unavailable devices."""
    group = tuple(sorted(uuids))
    authorized = frozenset(authorized)
    if (cluster_mode not in ('shared', 'dedicated') or not group or len(set(group)) != len(group)
            or not set(group) <= authorized or any(not re.fullmatch('[A-Za-z0-9_-]+', u) for u in group)
            or (cluster_mode == 'shared' and observe is None)):
        raise ValueError('unauthorized cluster mode or GPUs')
    lease = LeaseGroup(cluster_mode, observe, mapped_uuid, authorized, locks_dir)
    if not all(lease.available(u) for u in group):
        return None
    committed = False
    try:
        for u in group:
            h = try_lock(Path(locks_dir)/(u+'.lock'))
            if h is None:
                return None
            lease.handles[u] = h
        for u in group:
            lease.verify(u)
            if not lease.available(u):
                return None
        committed = True
        return lease
    finally:
        if not committed:
            lease.close()


class ExternalPidWatcher:
    def __init__(self, lease):
        self.lease = lease
        self.own, self.warned = set(), set()

    def register(self, uuid, pid, start_time, *, parent=None):
        self.lease.verify(uuid)
        if parent is not None and (uuid, *parent) not in self.own:
            raise ValueError('unregistered parent')
        self.own.add((uuid, pid, start_time))

    def inspect(self, uuid, processes):
        if self.lease.mode == 'dedicated':
            return []
        events = []
        for pid, start in processes:
            key = (uuid, pid, start)
            if key not in self.own and key not in self.warned:
                self.warned.add(key)
                events.append(dict(level='WARNING', event='external_compute_pid', uuid=uuid,
                                   pid=pid, start_time=start))
        return events


class StaggeredHandoff:
    """Keep supervisor locks throughout. One old rank may be in transition at a time."""
    def __init__(self, lease, *, sources_done, pg_destroyed, controllable, preload_before_pg):
        self.lease = lease
        self.order = list(lease.handles)
        if (not self.order or not sources_done or not pg_destroyed or set(controllable) != set(self.order)
                or (len(self.order) > 1 and not preload_before_pg)):
            raise ValueError('no deadlock-free whole-group handoff')
        for u in self.order:
            lease.verify(u)
        self.loaded = []
        self.rematch_allowed = False
        self.state = 'ready'

    @property
    def can_init_pg(self):
        return self.state == 'complete'

    def _expect(self, uuid, state):
        if self.state != state or uuid != self.order[len(self.loaded)]:
            raise ValueError('out-of-order handoff')
        self.lease.verify(uuid)

    def release_grant(self, uuid):
        self._expect(uuid, 'ready')
        self.state = 'exiting'
        return dict(event='release_grant', uuid=uuid)

    def poll(self, uuid, *, old_tree_exited):
        self._expect(uuid, 'exiting')
        self.rematch_allowed = False
        if not old_tree_exited:
            return dict(status='WAITING', reason='old_tree', uuid=uuid)
        if not self.lease.available(uuid) or not self.lease.available(uuid):
            self.rematch_allowed = True
            return dict(status='WAITING', reason='residual_or_busy', rematch=True, uuid=uuid)
        self.state = 'preloading'
        return dict(status='PRELOAD', uuid=uuid)

    def rematch(self, uuid, replacement):
        """Substitute a freshly admitted single device; keep every other release gate shut."""
        self._expect(uuid, 'exiting')
        if (not self.rematch_allowed or len(replacement.handles) != 1
                or replacement.mode != self.lease.mode or replacement.locks_dir != self.lease.locks_dir):
            raise ValueError('invalid replacement')
        new = next(iter(replacement.handles))
        replacement.verify(new)
        if new in self.order or new not in self.lease.authorized or self.lease.mapped_uuid(new) != new:
            raise ValueError('incompatible replacement')
        self.lease.handles[new] = replacement.handles.pop(new)
        self.order[len(self.loaded)] = new
        self.lease.handles.pop(uuid).close()
        self.rematch_allowed = False

    def model_shard_loaded(self, uuid, *, context_ready, memory_confirmed):
        self._expect(uuid, 'preloading')
        if not context_ready or not memory_confirmed:
            raise ValueError('missing real shard confirmation')
        self.loaded.append(uuid)
        self.state = 'complete' if self.loaded == self.order else 'ready'
