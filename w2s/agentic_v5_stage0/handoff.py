"""Shared A800 admission and worker-owned, scoped GPU handoff."""
from pathlib import Path
import json
import time

from w2s.gpu_queue import lock_file
from .roster import ROOT, require

IDLE_POLICY = dict(minimum_free_mib=65536, maximum_used_mib=4096,
                   utilization_percent=0, compute_pids=0)


def inventory(uuids=None):
    import pynvml as nv

    handles = ([nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
               if uuids is None else [nv.nvmlDeviceGetHandleByUUID(uuid) for uuid in uuids])
    rows = []
    for handle in handles:
        uuid = nv.nvmlDeviceGetUUID(handle)
        memory = nv.nvmlDeviceGetMemoryInfo(handle)
        rows.append(dict(index=nv.nvmlDeviceGetIndex(handle), uuid=uuid.decode('ascii') if isinstance(uuid, bytes) else uuid,
                         used_mib=memory.used//2**20, free_mib=memory.free//2**20,
                         util_percent=nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                         compute_pids=sorted({p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)})))
    return rows


def idle(row):
    return (row['compute_pids'] == [] and row['util_percent'] == IDLE_POLICY['utilization_percent']
            and row['free_mib'] >= IDLE_POLICY['minimum_free_mib']
            and 0 <= row['used_mib'] <= IDLE_POLICY['maximum_used_mib'])


def command(pid):
    try:
        return [item.decode() for item in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\x00') if item]
    except FileNotFoundError:
        return []


def process_identity(pid):
    try:
        fields = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0] == 'Z' else (int(fields[1]), int(fields[19]))
    except FileNotFoundError:
        return None


def matches(argv, flag, value):
    return any(argv[i:i+2] == [flag,str(value)] for i in range(len(argv)-1))


def watcher_state(config):
    argv = command(config['watcher_pid'])
    alive = (config['reservation_release'] in argv and config['run_local_launcher'] in argv
             and matches(argv,'--mode','watcher') and matches(argv,'--run',config['run_dir'])
             and matches(argv,'--config',config['config_path']))
    path = Path(config['watcher_status_path'])
    state = json.loads(path.read_bytes()) if alive and path.is_file() else {}
    require(not state or state.get('pid') == config['watcher_pid'], 'watcher identity')
    return alive,state


def owned(row, state, config):
    item = state.get('attempts',{}).get(row['uuid'],{})
    pid = item.get('pid')
    identity = process_identity(pid) if pid else None
    if (not identity or row['compute_pids'] != [pid] or identity[0] != config['watcher_pid']
            or item.get('holder_status',{}).get('status') != 'holding'):
        return None
    card = Path(config['run_dir'])/f'gpu_{row["index"]}'
    marker = card/'RELEASE'
    argv = command(pid)
    require(config['reservation_release'] in argv and matches(argv,'--mode','holder')
            and matches(argv,'--gpu',row['uuid']) and matches(argv,'--run',card)
            and matches(argv,'--config',config['config_path'])
            and item['release_marker'] == str(marker) and marker.resolve() == marker, 'watcher holder identity')
    if marker.exists():
        return None
    return dict(pid=pid, marker=str(marker), uuid=row['uuid'], watcher_pid=identity[0], start_ticks=identity[1])


def owned_standalone(row, config):
    spec = config.get('standalone_holders', {}).get(row['uuid'])
    if not spec or row['compute_pids'] != [spec['pid']]:
        return None
    card = Path(spec['run_dir'])/f'gpu_{row["index"]}'
    marker = card/'RELEASE'
    status = card/'status.json'
    identity = process_identity(spec['pid'])
    if (identity != (1, spec['start_ticks']) or marker.exists() or
            (card.parent/'STOP').exists() or (card.parent/'RELEASE').exists() or
            marker.resolve() != marker or not status.is_file()):
        return None
    detail = json.loads(status.read_bytes())
    argv = command(spec['pid'])
    if (detail['status'] != 'holding' or detail['pid'] != spec['pid'] or detail['deadline_epoch'] <= time.time() or
            detail['gpu_uuid'] != row['uuid'] or detail['release_marker'] != str(marker) or
            detail['run_dir'] != str(card) or detail['retry'] is not False or
            spec.get('reservation_release',config['reservation_release']) not in argv or
            spec.get('run_local_launcher',config['run_local_launcher']) not in argv or
            not matches(argv,'--mode','holder') or not matches(argv,'--gpu',row['uuid']) or
            not matches(argv,'--run',card) or not matches(argv,'--config',card.parent/'reservation_config.json')):
        return None
    return dict(pid=spec['pid'], marker=str(marker), uuid=row['uuid'], watcher_pid=1, start_ticks=identity[1])


def acquire_pair(uuids, holders, config, stop, stack):
    """Called only after CPU preflight; retain both lock handles in the worker's stack."""
    require(len(uuids) == len(set(uuids)) == 2 and set(holders) <= set(uuids), 'invalid assigned pair')
    live, state = watcher_state(config) if holders else (False, {})
    for row in inventory(uuids):
        uuid = row['uuid']
        if uuid in holders:
            holder = owned_standalone(row,config) if uuid in config.get('standalone_holders',{}) else (
                owned(row,state,config) if live else None)
            require(holder == holders[uuid], f'assigned holder changed: {uuid}')
        else:
            require(idle(row), f'assigned idle GPU changed: {uuid}')
    stop()
    for holder in holders.values():
        Path(holder['marker']).touch(exist_ok=False)

    deadline = time.monotonic() + 20
    handles = {}
    while time.monotonic() < deadline:
        stop()
        if all(process_identity(h['pid']) != (h['watcher_pid'], h['start_ticks']) for h in holders.values()):
            for uuid in uuids:
                if uuid not in handles:
                    handle = lock_file(ROOT/'deployment/locks'/(uuid+'.lock'))
                    if handle is not None:
                        handles[uuid] = stack.enter_context(handle)
            if len(handles) == 2:
                rows = inventory(uuids)
                require(not any(row['compute_pids'] for row in rows), 'GPU gained a compute process during handoff')
                if all(idle(row) for row in rows):
                    stop()
                    return
        time.sleep(.05)
    raise RuntimeError('GPU handoff timed out: assigned holders, UUID locks or NVML idle state')
