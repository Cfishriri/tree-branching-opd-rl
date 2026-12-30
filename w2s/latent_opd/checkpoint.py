"""CPU logical AdamW shards, transactional publication and explicit work-slot rotation."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import time
from uuid import uuid4

import numpy as np
import torch


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sync_dir(path):
    if os.name != 'nt':  # Windows does not expose directory fsync via os.open
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic(path, value, *, tensor=False):
    tmp = path.with_name(path.name+'.part')
    with tmp.open('xb') as f:
        if tensor:
            torch.save(value, f)
        else:
            f.write(json.dumps(value, sort_keys=True, allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def read_json(path):
    return json.loads(path.read_bytes())


@dataclass(frozen=True)
class Progress:
    step: int
    tokens: int
    seconds: float
    cursor: int
    keys: dict
    plan: torch.Tensor
    scale: float
    science_id: str
    arm_id: str
    environment_id: str
    code_sha: str
    parent_version: str | None
    mesh: tuple
    data_id: str
    model_id: str
    marks: dict
    dose_consumed: float | None = None  # absent in legacy checkpoints


def _generation(root, generation):
    if type(generation) is not int or generation < 0:
        raise ValueError('invalid generation')
    path = Path(root)/f'gen-{generation}'
    if path.resolve().parent != Path(root).resolve() or path.is_symlink():
        raise ValueError('unowned generation path')
    return path


def _span(rows, rank, world):
    if not 0 <= rank < world:
        raise ValueError('invalid checkpoint rank')
    width = (rows+world-1)//world
    return min(rows, rank*width), min(rows, (rank+1)*width)


def _groups(model, optimizer):
    names = {p: name for name, p in model.named_parameters()}
    groups = [dict(g, params=[names[p] for p in g['params']]) for g in optimizer.param_groups]
    if sorted(n for g in groups for n in g['params']) != sorted(names.values()):
        raise ValueError('optimizer must cover unique parameters exactly once')
    return groups


def _rng():
    name, keys, pos, has, cached = np.random.get_state()
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                numpy=(name, keys.tolist(), pos, has, cached))


def _reshard(model):
    if hasattr(model, 'modules'):
        for m in model.modules():
            if hasattr(m, 'reshard'):
                m.reshard()


def write_rank(root, run, generation, model, optimizer, controller, progress, *, rank=0, world=1):
    """One writer per rank. CPU full tensors simulate dim-0 shards; DTensors use local data."""
    _reshard(model)
    final = _generation(root, generation)
    stage = final.with_suffix('.part')
    file = stage/f'rank-{rank}.pt'
    if not run or final.exists() or file.exists() or stage.resolve().parent != Path(root).resolve():
        raise ValueError('invalid or duplicate checkpoint write')
    stage.mkdir(exist_ok=True, parents=True)
    params = {}
    for name, p in model.named_parameters():
        state = optimizer.state[p]
        lo, hi = _span(len(p), rank, world)
        values = {}
        for key, x in [('weight', p), ('exp_avg', state['exp_avg']), ('exp_avg_sq', state['exp_avg_sq'])]:
            value = x.to_local() if hasattr(x, 'to_local') else x[lo:hi]
            if value.dtype != torch.float32 or value.shape != (hi-lo, *p.shape[1:]):
                raise ValueError('expected FP32 dim-0 parameter and AdamW shards')
            values[key] = value.detach() if value.device.type == 'cpu' else value.detach().to('cpu', copy=True)
        params[name] = dict(shape=tuple(p.shape), step=state['step'].detach().cpu(), **values)
    meta = asdict(progress)
    if progress.dose_consumed is None:
        del meta['dose_consumed']
    meta['plan'] = progress.plan.detach().cpu().double().tolist()
    shared = dict(run=run, generation=generation, world=world, progress=meta,
                  alpha=controller.alpha, groups=_groups(model, optimizer))
    atomic(file, dict(rank=rank, shared=shared, rng=_rng(), params=params), tensor=True)
    receipt = dict(bytes=file.stat().st_size, sha256=digest(file))
    atomic(stage/f'rank-{rank}.json', receipt)


def _files(world):
    return {f'rank-{i}.{ext}' for i in range(world) for ext in ('pt', 'json')}


def _read_shards(path, manifest, *, rank=0, world=1, verify_only=False):
    """Read one source shard at a time and retain only the requested destination slices."""
    import gc
    result, shared, rng = {}, None, None
    old = manifest['world']
    if old < 1 or len(manifest['shards']) != old or any(path.glob('*.part')):
        raise ValueError('incomplete generation')
    for i, receipt in enumerate(manifest['shards']):
        file = path/f'rank-{i}.pt'
        if (receipt != read_json(path/f'rank-{i}.json') or file.stat().st_size != receipt['bytes']
                or digest(file) != receipt['sha256']):
            raise ValueError('checkpoint shard hash/size mismatch')
        mapped = os.name == 'posix' and (verify_only or old == world > 1)
        shard = torch.load(file, map_location='cpu', weights_only=True, mmap=mapped)
        try:
            if i == 0:
                shared = shard['shared']
                if any(shared[k] != manifest[k] for k in ('generation', 'run', 'world')):
                    raise ValueError('wrong generation or run')
            if shard['rank'] != i or shared != shard['shared']:
                raise ValueError('inconsistent rank metadata')
            if i == rank % old:
                rng = shard['rng']
            if i and shard['params'].keys() != result.keys():
                raise ValueError('inconsistent parameter keys')
            for name, src in shard['params'].items():
                shape = src['shape']
                a, b = _span(shape[0], i, old)
                lo, hi = _span(shape[0], rank, world)
                if not i:
                    result[name] = dict(shape=shape, step=src['step'].clone())
                dst = result[name]
                if dst['shape'] != shape or not torch.equal(dst['step'], src['step']):
                    raise ValueError('inconsistent parameter metadata')
                for key in ('weight', 'exp_avg', 'exp_avg_sq'):
                    part = src[key]
                    if part.dtype != torch.float32 or part.shape != (b-a, *shape[1:]):
                        raise ValueError('invalid shard shape or dtype')
                    if verify_only:
                        continue
                    if old == world:
                        # Keep just this rank's original mapped tensors. Never allocate a second
                        # AdamW shard or deserialize other ranks' payloads on Linux.
                        if i == rank:
                            dst[key] = part
                        continue
                    if not i:
                        dst[key] = part.new_empty((hi-lo, *shape[1:]))
                    start, stop = max(lo, a), min(hi, b)
                    if start < stop:
                        dst[key][start-lo:stop-lo].copy_(part[start-a:stop-a])
        finally:
            del shard
            if verify_only:
                gc.collect()
    return dict(shared=shared, params=result, rng=rng, rank=rank, world=world)


def _manifest(path, run):
    marker = read_json(path/'COMMITTED')
    if digest(path/'manifest.json') != marker['sha256']:
        raise ValueError('invalid commit checksum')
    info = read_json(path/'manifest.json')
    if info['run'] != run or path.name != f"gen-{info['generation']}":
        raise ValueError('foreign checkpoint')
    return info


def _latest(root, run):
    pointer = read_json(Path(root)/'latest.json')
    if pointer['run'] != run:
        raise ValueError('foreign run')
    path = _generation(root, pointer['generation'])
    if digest(path/'COMMITTED') != pointer['sha256']:
        raise ValueError('invalid latest pointer')
    return pointer['generation']


@contextmanager
def _lock(root):
    # Cooperating readers and the single publisher serialize lease acquisition vs retirement.
    lock = Path(root)/'.checkpoint-lock'
    if os.name == 'posix':
        import fcntl
        from .leases import flock_retry
        with lock.open('a+b') as handle:
            flock_retry(handle, fcntl.LOCK_EX)
            yield  # close releases flock even if the caller raises
        return
    deadline = time.monotonic()+10
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'busy checkpoint lock: {lock}')
            time.sleep(.02)
    try:
        yield
    finally:
        lock.rmdir()


@contextmanager
def reader(root, run, generation=None):
    with _lock(root):
        if generation is None:
            generation = _latest(root, run)
        path = _generation(root, generation)
        manifest = _manifest(path, run)
        lease = path/('reader-'+uuid4().hex)
        lease.touch(exist_ok=False)
    try:
        yield path, manifest
    finally:
        lease.unlink()


def read_rank(root, run, generation=None, *, rank=0, world=1):
    with reader(root, run, generation) as (path, info):
        return _read_shards(path, info, rank=rank, world=world)


def commit(root, run, generation, *, world=1, rotatable=False):
    """Single publisher after all writers return. An incomplete staging dir is never a checkpoint."""
    path = _generation(root, generation)
    stage = path.with_suffix('.part')
    if (path.exists() or stage.resolve().parent != Path(root).resolve()
            or {p.name for p in stage.iterdir()} != _files(world)):
        raise ValueError('incomplete or duplicate generation')
    receipts = [read_json(stage/f'rank-{r}.json') for r in range(world)]
    info = dict(run=run, generation=generation, world=world, rotatable=rotatable, shards=receipts)
    _read_shards(stage, info, world=world, verify_only=True)
    with _lock(root):
        previous = _latest(root, run) if (Path(root)/'latest.json').exists() else None
        if previous is not None and generation <= previous:
            raise ValueError('nonmonotonic generation')
        atomic(stage/'manifest.json', info)
        sync_dir(stage)
        stage.rename(path)
        sync_dir(Path(root))
        atomic(path/'COMMITTED', dict(sha256=digest(path/'manifest.json')))
        _manifest(path, run)
        atomic(Path(root)/'latest.json', dict(run=run, generation=generation, sha256=digest(path/'COMMITTED')))
    return previous


def retire(root, run, generation):
    """Explicit only. Unknown files (including pins, STOP, references or readers) protect the slot."""
    with _lock(root):
        latest = _latest(root, run)
        if generation >= latest:
            return False
        path = _generation(root, generation)
        info = _manifest(path, run)
        allowed = _files(info['world']) | {'manifest.json', 'COMMITTED'}
        if (info['rotatable'] is not True or {p.name for p in path.iterdir()} != allowed
                or any(not p.is_file() or p.is_symlink() for p in path.iterdir())):
            return False
        current = _generation(root, latest)
        new = _manifest(current, run)
        _read_shards(current, new, world=new['world'], verify_only=True)  # recovery probe before removing old state
        for name in allowed:
            (path/name).unlink()
        path.rmdir()
        sync_dir(Path(root))
        return True


@torch.no_grad()
def restore(state, model, optimizer, controller, *, science_id, arm_id):
    """Restore a CPU model or a matching local DTensor partition; return the saved progress."""
    shared = state['shared']
    meta = shared['progress']
    if (meta['science_id'], meta['arm_id']) != (science_id, arm_id):
        raise ValueError('wrong scientific identity')
    params = dict(model.named_parameters())
    groups = _groups(model, optimizer)
    if (params.keys() != state['params'].keys() or [g['params'] for g in groups]
            != [g['params'] for g in shared['groups']]):
        raise ValueError('incompatible optimizer names')
    for name, p in params.items():
        src = state['params'][name]
        local = p.to_local() if hasattr(p, 'to_local') else p
        lo, hi = _span(src['shape'][0], state['rank'], state['world'])
        expected = (hi-lo, *src['shape'][1:])
        if (p.dtype != torch.float32 or local.shape != expected or src['weight'].shape != expected
                or (hasattr(p, 'to_local') and tuple(p.shape) != src['shape'])):
            raise ValueError('incompatible destination partition')
    optimizer.zero_grad(set_to_none=True)
    for name, p in params.items():
        src = state['params'][name]
        local = p.to_local() if hasattr(p, 'to_local') else p
        local.copy_(src['weight'])
        moments = {}
        for key in ('exp_avg', 'exp_avg_sq'):
            x = torch.empty_like(p)
            (x.to_local() if hasattr(x, 'to_local') else x).copy_(src[key])
            moments[key] = x
        optimizer.state[p] = dict(step=src['step'].clone(), **moments)
    for dst, src in zip(optimizer.param_groups, shared['groups'], strict=True):
        dst.update(src, params=dst['params'])
    controller.alpha = shared['alpha']
    rng = state['rng']
    random.setstate(rng['python'])
    torch.set_rng_state(rng['torch'])
    np.random.set_state(rng['numpy'])
    return Progress(**dict(meta, plan=torch.tensor(meta['plan'], dtype=torch.float64)))
