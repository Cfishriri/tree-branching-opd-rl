"""Pure <=4 UUID packing, explicit budget gates, and serialized capacity commitments."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import combinations
import math
from pathlib import Path

from .eval_runner import publish_file, read_json
from .leases import resource_lock
from .runtime_data import EARLY_SHARDS_4, early_shards
from .spec import STAGES, TASKS


TIERS = {'A': 800, 'B': 1300, 'C': 2100}


def warm_tasks(cfg):
    # Both warm and pure KL import the verified plan and order, with no calibration jobs.
    base = next(t for t in TASKS if t.key == 'L0')
    return (replace(base, min_gpus=cfg['train_gpus'], steps4=cfg['train_steps'],
                    requires=('order0', 'pair4', 'bases4', 'plan4')),)


def budget(tier, t=80):
    """Reserve complete pairs and their evaluations. Never infer scientific approval."""
    if not math.isfinite(t) or t <= 0:
        raise ValueError('invalid 300-step estimate')
    cap = TIERS[tier]
    tasks = {x.key: x for x in TASKS}
    chosen, spent = set(), 0.
    groups = [set(x.key for x in TASKS if x.stage == '1a'),
              {f'{arm}{i}{end}' for arm in 'DL' for i in (1, 2) for end in ('', '.end')},
              {'mismatch0', 'mismatch1', 'mismatch0.early', 'mismatch1.early'}, {'L1.early'},
              {'noise', 'noise.early'}, {x.key for x in TASKS if x.stage == '1b'},
              {x.key for x in TASKS if x.stage == '2' and not x.key.startswith(('J7.', 'S0.7.'))},
              {x.key for x in TASKS if x.stage == '2'},
              {x.key for x in TASKS if x.stage == '3' and not x.key.startswith('sequential.')},
              {x.key for x in TASKS if x.stage == '3'}]
    for group in groups:
        extra = math.fsum(tasks[k].hours+tasks[k].steps4*t/300 for k in group-chosen)
        if spent+extra > cap:
            break
        chosen.update(group)
        spent += extra
    return dict(limit=cap, reserved_hours=spent, enabled=chosen)


def disk_charge(task):
    """GiB excluding the 20 GiB machine-wide margin, charged once across reservations."""
    if task.steps4:
        return 121
    if task.min_gpus == 4:
        return 229
    if task.key.startswith('sequential.') and not task.key.endswith('.end'):
        return 52
    if task.key in ('J17.D', 'J17.L', 'Q17.D', 'Q17.L'):
        return 52
    return 0


class ResourceBook:
    """One file per filesystem/host; plan and reserve under the same cross-process lock."""
    def __init__(self, directory, disk_gib, ram_gib):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root/'reservations.json'
        self.disk, self.ram = disk_gib, ram_gib

    def reserve(self, uuids, receipts, *, ram_by_task, **options):
        with resource_lock(self.root):
            active = read_json(self.path) if self.path.exists() else {}
            busy = {u for item in active.values() for u in item['uuids']}
            disk = self.disk-sum(item['disk'] for item in active.values())
            ram = self.ram-sum(item['ram'] for item in active.values())
            decision = schedule(set(uuids)-busy, receipts, running=active, disk_gib=disk,
                                ram_gib=ram, ram_by_task=ram_by_task, **options)
            if decision['assignments']:
                for key, group in decision['assignments'].items():
                    active[key] = dict(uuids=group, disk=decision['charges'][key], ram=ram_by_task[key])
                publish_file(self.path, active)
            return decision

    def release(self, key):
        with resource_lock(self.root):
            active = read_json(self.path)
            del active[key]
            publish_file(self.path, active)

    def extend(self, key, uuid):
        """A staged job reserved its full RAM and disk budget on the first rank."""
        with resource_lock(self.root):
            active = read_json(self.path)
            if any(uuid in item['uuids'] for item in active.values()):
                raise ValueError('device already reserved')
            active[key]['uuids'].append(uuid)
            publish_file(self.path, active)

    def rematch(self, key, old, new):
        with resource_lock(self.root):
            active = read_json(self.path)
            if old not in active[key]['uuids'] or any(new in item['uuids'] for item in active.values()):
                raise ValueError('incompatible replacement reservation')
            active[key]['uuids'] = [new if u == old else u for u in active[key]['uuids']]
            publish_file(self.path, active)


def schedule(uuids, receipts, *, stage='1a', tier='A', t=80, failed=(), running=(), stop=False,
             blocked=(), waits=None, disk_gib=math.inf, ram_gib=math.inf, ram_by_task=None,
             tasks=TASKS, disk_charge_fn=disk_charge, card_order=None):
    """Homogeneous devices: UUID permutations are equivalent, enumerate every task subset."""
    cards = sorted(uuids, key=card_order.index if card_order is not None else None)
    if len(cards) > 4 or len(set(cards)) != len(cards):
        raise ValueError('expected at most four distinct UUIDs')
    done, waits = set(receipts), waits or {}
    eligible = budget(tier, t)['enabled']
    gates = {f'approved:{s}' for s in STAGES[1:STAGES.index(stage)+1]}-done
    reasons, charges, ram, ready = {}, {}, {}, []
    for x in tasks:
        k = x.key
        if x.stage != stage or k in done or k in running:
            continue
        why = []
        if stop:
            why.append('STOP')
        if k in failed:
            why.append('FAILED:retry=false')
        if k in blocked or (stage == '3' and 'questa_contract' in blocked):
            why.append('BLOCKED_CONTRACT')
        if (k.rsplit('.', 1)[0] if k in EARLY_SHARDS_4+early_shards(4, 'D0') else k) not in eligible:
            why.append('DISABLED_BY_BUDGET')
        if gates:
            why.append('WAITING_STAGE:'+','.join(sorted(gates)))
        missing = set(x.requires)-done
        if stage == '3' and k != 'questa_contract' and 'questa_contract' not in done:
            missing.add('questa_contract')
        if missing:
            why.append('PREREQUISITES:'+','.join(sorted(missing)))
        if x.min_gpus > len(cards):
            why.append('GPU_COUNT')
        charges[k] = disk_charge_fn(x)
        if 20+charges[k] > disk_gib:
            why.append('DISK')
        if ram_by_task is None and math.isinf(ram_gib):
            ram[k] = 0
        else:
            ram[k] = (ram_by_task or {}).get(k)
            if ram[k] is None or not 0 <= ram[k] <= ram_gib:
                why.append('RAM')
        if why:
            reasons[k] = why
        else:
            ready.append(x)
    cpu = [x for x in ready if not x.min_gpus]
    gpu = [x for x in ready if x.min_gpus]
    best, selection = None, ()
    for count in range(min(len(cards), len(gpu))+1):
        for subset in combinations(gpu, count):
            used = sum(x.min_gpus for x in subset)
            if used > len(cards):
                continue
            group = (*cpu, *subset)
            if (20+sum(charges[x.key] for x in group) > disk_gib
                    or sum(ram[x.key] for x in group) > ram_gib):
                continue
            # Protect scarce groups. Age breaks ties and can promote a waiting wide arm.
            width = max((x.min_gpus for x in subset), default=0)
            wide = sum(x.min_gpus for x in subset if x.min_gpus >= 2)
            merit = sum((x.priority+waits.get(x.key, 0))*x.min_gpus for x in subset)
            score = (width, wide, used, merit, -sum(x.hours for x in group))
            if best is None or score > best:
                best, selection = score, group
    assignments = {}
    offset = 0
    for x in sorted(selection, key=lambda x: -x.min_gpus):
        assignments[x.key] = tuple(cards[offset:offset+x.min_gpus])
        offset += x.min_gpus
    for x in ready:
        if x.key not in assignments:
            reasons[x.key] = ['CAPACITY_OR_PRIORITY']
    hard = ('STOP', 'FAILED', 'BLOCKED', 'DISABLED')
    blocked_only = reasons and all(any(r.startswith(hard) for r in why) for why in reasons.values())
    status = 'READY' if assignments else ('BLOCKED' if blocked_only else 'WAITING')
    return dict(status=status, assignments=assignments, reasons=reasons, retry=False,
                charges={k: charges[k] for k in assignments})


def estimate(step_seconds, *, steps_left, train_gpus, eval_tokens, eval_tokens_per_second,
             eval_gpus=1, now=None):
    """Sequential training and evaluation, aggregate observed evaluation throughput."""
    sample = step_seconds[:5]
    if (len(sample) != 5 or any(not math.isfinite(v) or v <= 0 for v in sample)
            or min(train_gpus, eval_gpus, eval_tokens_per_second) <= 0 or min(steps_left, eval_tokens) < 0):
        raise ValueError('expected five measured steps and valid throughput')
    zone = timezone(timedelta(hours=8))
    now = now or datetime.now(zone)
    if now.tzinfo is None:
        raise ValueError('timezone required')
    train, evaluation = sum(sample)/5*steps_left, eval_tokens/eval_tokens_per_second
    eta = now.astimezone(zone)+timedelta(seconds=train+evaluation)
    return dict(gpu_hours=(train*train_gpus+evaluation*eval_gpus)/3600,
                seconds=train+evaluation, beijing_eta=eta.isoformat())
