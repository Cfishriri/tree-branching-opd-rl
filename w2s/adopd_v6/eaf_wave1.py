"""Compact pure-GRPO validation helpers shared by the E/A/F wave supervisor."""
from contextlib import ExitStack, contextmanager, nullcontext
from hashlib import sha256
import json
import math
import shutil
import time
from pathlib import Path

import torch

from colab import alfworld_disagreement_opd as base
from w2s.musique_frontier_pi.data import append, dump

from . import student

EVAL_BATCH_SIZE = 32
EVAL_TURNS = 50
TRAIN_TURNS = 35
NEW_TOKENS = 96
FORESTS_PER_UPDATE = 4
ROLLOUT_BATCH = 8
MILESTONE_UPDATES = 32
SMOKE_UPDATES = 24


@contextmanager
def evaluation_mode(model):
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


def fixed_tasks(panels):
    tasks = [*panels['valid_seen'], *panels['valid_unseen']]
    tasks.sort(key=lambda task: (task.split, task.task_id))
    if (len(panels['valid_seen']) != 140 or len(panels['valid_unseen']) != 134 or
            len(tasks) != 274 or len({task.task_id for task in tasks}) != 274):
        raise ValueError('EAF evaluation roster must contain exactly 274 unique tasks')
    return tasks


def evaluation_gpu_allowed(run, gpu):
    return gpu == 0 or not (Path(run) / 'evaluation_gpu0_only.json').exists()


@torch.inference_mode()
def evaluate(run, policy, bench, output, panels, *, label, observed_forests=0, base_model=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tasks = fixed_tasks(panels)
    if label.startswith('smoke_'):
        tasks = sorted(panels['valid_unseen'], key=lambda task: (task.split, task.task_id))
        if len(tasks) != 134:
            raise ValueError('Smoke evaluation roster must contain exactly 134 valid_unseen tasks')
    output.mkdir(parents=True, exist_ok=True)
    target = output / f'eval_{label}.jsonl'
    if target.exists():
        raise FileExistsError(target)
    with evaluation_mode(policy.model):
        for start in range(0, len(tasks), EVAL_BATCH_SIZE):
            batch = tasks[start:start + EVAL_BATCH_SIZE]
            with ExitStack() as stack:
                lanes = [student.lane_for(bench, stack, task, i, 0, greedy=True, seed=student.SEED)
                         for i, task in enumerate(batch, start)]
                for lane in lanes:
                    if lane.token_limit != NEW_TOKENS:
                        raise ValueError(f'Unexpected eval lane token_limit: {lane.token_limit}')
                    lane.max_turns = EVAL_TURNS
                context = policy.model.disable_adapter() if base_model else nullcontext()
                with context:
                    student.rollout(run, policy, lanes, greedy=True)
                for task, lane in zip(batch, lanes):
                    raw = [token for turn in lane.turns for token in turn.raw]
                    invalid = sum(not turn.valid for turn in lane.turns)
                    append(target, dict(task_id=task.task_id, split=task.split, family=task.kind,
                        won=bool(lane.current.won), reward=lane.current.reward, tokens=lane.tokens,
                        turns=len(lane.turns), invalid_turns=invalid,
                        token_sha256=sha256(json.dumps(raw, separators=(',', ':')).encode()).hexdigest(),
                        observed_forests=observed_forests, label=label))
    return target


def build_probe(run, policy, bench, output):
    path = output / 'probe_64.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    tasks = bench.train[:16]
    if len(tasks) != 16:
        raise ValueError('Probe requires the first 16 training tasks')
    records = []
    with ExitStack() as stack:
        lanes = [student.lane_for(bench, stack, task, i, leaf, seed=student.SEED)
                 for i, task in enumerate(tasks) for leaf in range(4)]
        for lane in lanes:
            if lane.token_limit != NEW_TOKENS:
                raise ValueError(f'Unexpected probe lane token_limit: {lane.token_limit}')
            lane.max_turns = TRAIN_TURNS
        student.rollout(run, policy, lanes)
        for lane in lanes:
            turn = next((turn for turn in lane.turns if turn.rows), None)
            if turn is None:
                raise ValueError('Probe rollout produced no Action rows')
            records.append(dict(task_id=tasks[lane.forest].task_id, forest=lane.forest,
                leaf=lane.leaf, blind=turn.blind, raw=turn.raw, rows=list(turn.rows)))
    if len(records) != 64:
        raise ValueError(f'Probe requires exactly 64 turns, got {len(records)}')
    dump(path, records)
    return records


@torch.inference_mode()
def probe_metrics(policy, records, output, *, scheduled_update, forests):
    entropies, kls = [], []
    with evaluation_mode(policy.model):
        with policy.model.disable_adapter():
            initial_logps = []
            for item in records:
                turn = student.Turn(item['blind'], item['blind'], item['raw'], [], tuple(item['rows']),
                                    True, None, None, item['forest'], item['leaf'], 0, False)
                hidden = policy.hidden_batch([turn])[0]
                logits = policy.project(hidden) / .8
                initial_logps.append(logits.log_softmax(-1))
        for item, initial in zip(records, initial_logps):
            turn = student.Turn(item['blind'], item['blind'], item['raw'], [], tuple(item['rows']),
                                True, None, None, item['forest'], item['leaf'], 0, False)
            hidden = policy.hidden_batch([turn])[0]
            logp = (policy.project(hidden) / .8).log_softmax(-1)
            probs = logp.exp()
            entropies.extend((-(probs * logp).sum(-1)).tolist())
            kls.extend((probs * (logp - initial)).sum(-1).tolist())
    result = dict(scheduled_update=scheduled_update, forests=forests,
                  action_entropy=sum(entropies) / len(entropies),
                  kl_from_init=sum(kls) / len(kls), action_rows=len(entropies))
    append(output / 'probe_metrics.jsonl', result)
    return result


def mcnemar(left, right):
    if len(left) != len(right) or any(a['task_id'] != b['task_id'] for a, b in zip(left, right)):
        raise ValueError('McNemar inputs must contain the same ordered task roster')
    discordant_left = sum(a['won'] and not b['won'] for a, b in zip(left, right))
    discordant_right = sum(not a['won'] and b['won'] for a, b in zip(left, right))
    n = discordant_left + discordant_right
    if n == 0:
        return dict(better_left=0, better_right=0, p_value=1.0)
    tail = sum(math.comb(n, k) for k in range(min(discordant_left, discordant_right) + 1)) / 2**n
    return dict(better_left=discordant_left, better_right=discordant_right, p_value=min(1.0, 2 * tail))


def compare_smokes(run):
    smokes = {}
    for lr_name in ('5e-5', '1e-4'):
        arm = run / ('smoke_lr_' + lr_name.replace('-', ''))
        update_path, probe_path = arm / 'updates.jsonl', arm / 'probe_metrics.jsonl'
        updates = ([json.loads(line) for line in update_path.read_text().splitlines()]
                   if update_path.exists() else [])[:SMOKE_UPDATES]
        probes = ([json.loads(line) for line in probe_path.read_text().splitlines()]
                  if probe_path.exists() else [])
        smokes[lr_name] = dict(updates=updates, probe_metrics=probes,
            mean_wall_s_per_forest=sum(row['wall_s_per_forest'] for row in updates) / max(1, len(updates)),
            exit_code=read_optional(arm / 'exit.json', {}).get('exit_code', 0))
    decision = tripwire_summary(smokes)
    winner_name = 'smoke_lr_' + decision['selected_lr'].replace('-', '')
    result = dict(**decision, winner_role=winner_name, smoke=smokes)
    dump(run / 'lr_decision.json', result)
    return result


def read_optional(path, default):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def train_arm(run, policy, bench, output, *, seed, learning_rate, initial_update=0,
              initial_forests=0, target_forests=128, smoke=False, shared_probe=None,
              decision_dir=None, n_match=None):
    """Train pure root-GRPO in eight-forest rollout batches and four-forest updates."""
    output.mkdir(parents=True, exist_ok=True)
    named = [(name, parameter) for name, parameter in policy.model.named_parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW([p for _, p in named], lr=learning_rate, weight_decay=0)
    callback = getattr(policy, 'eaf_evaluate', None)
    scheduled_update, forests_seen = initial_update, initial_forests
    cursor = initial_forests
    cumulative_rollout_tokens = 0
    stop_path = (decision_dir or run) / 'STOP'
    start_time = time.monotonic()
    if shared_probe is None and (run / 'probe_64.json').exists():
        probe = json.loads((run / 'probe_64.json').read_text(encoding='utf-8'))
    else:
        probe = build_probe(run, policy, bench, output) if shared_probe is None else json.loads(
            shared_probe.read_text(encoding='utf-8'))
    dump(output / 'probe_64.json', probe)
    if initial_update == 0:
        probe_metrics(policy, probe, output, scheduled_update=0, forests=0)
    while forests_seen < target_forests:
        if stop_path.exists():
            save_eaf_checkpoint(output / 'latest_checkpoint.pt', policy, named, optimizer, seed,
                                scheduled_update, forests_seen, cursor, learning_rate, probe)
            return None
        batch_tasks = [bench.train[(cursor + offset) % len(bench.train)] for offset in range(ROLLOUT_BATCH)]
        batch_start = time.monotonic()
        groups = student.forests(run, policy, bench, batch_tasks, cursor,
                                 base.Budget(1 << 60, 1 << 60), None,
                                 privileged=False, fork_mode='root', seed=seed, max_turns=TRAIN_TURNS)
        cursor += ROLLOUT_BATCH
        rollout_tokens = sum(len(turn.raw) for _, _, group, _, _ in groups for leaf in group for turn in leaf.turns)
        cumulative_rollout_tokens += rollout_tokens
        if len(groups) != ROLLOUT_BATCH or any(len(group[2]) != 4 or
                                               not all(leaf.complete for leaf in group[2]) for group in groups):
            raise RuntimeError('Root rollout did not return eight complete four-leaf forests')
        for offset in (0, FORESTS_PER_UPDATE):
            block = groups[offset:offset + FORESTS_PER_UPDATE]
            inputs = [(student_rows(group[2]), [leaf.current.reward for leaf in group[2]])
                      for group in block]
            step = student.optimize(policy, None, inputs, named, optimizer, None, turn_micro_batch=8)
            if not all(math.isfinite(step.get(key, 0.0)) for key in ('g_R', 'grpo_loss', 'opd_loss')):
                raise RuntimeError('Nonfinite pure-GRPO loss or gradient')
            scheduled_update += 1
            forests_seen += FORESTS_PER_UPDATE
            leaves = [leaf for _, _, group, _, _ in block for leaf in group]
            turns = [turn for _, _, group, _, _ in block for leaf in group for turn in leaf.turns]
            invalid = sum(not turn.valid for turn in turns)
            record = dict(scheduled_update=scheduled_update, delivered=bool(step['updated']), forests=forests_seen,
                leaf_success_rate=sum(leaf.current.won for leaf in leaves) / max(1, len(leaves)),
                mixed_rate=sum(len({leaf.current.won for leaf in group}) > 1 for _, _, group, _, _ in block) / 4,
                k_zero_rate=sum(not any(leaf.current.won for leaf in group) for _, _, group, _, _ in block) / 4,
                invalid_action_rate=invalid / max(1, len(turns)), g_R=step['g_R'],
                rollout_tokens=rollout_tokens // 2,
                cumulative_rollout_tokens=cumulative_rollout_tokens,
                cumulative_wall_seconds=time.monotonic() - start_time,
                wall_s_per_forest=(time.monotonic() - batch_start) / ROLLOUT_BATCH)
            append(output / 'updates.jsonl', record)
            if scheduled_update % 4 == 0:
                probe_metrics(policy, probe, output, scheduled_update=scheduled_update, forests=forests_seen)
            if scheduled_update % MILESTONE_UPDATES == 0 or forests_seen == target_forests:
                save_eaf_checkpoint(output / 'latest_checkpoint.pt', policy, named, optimizer, seed,
                                    scheduled_update, forests_seen, cursor, learning_rate, probe)
                if scheduled_update % MILESTONE_UPDATES == 0:
                    save_eaf_checkpoint(output / f'checkpoint_{forests_seen}.pt', policy, named, optimizer,
                                        seed, scheduled_update, forests_seen, cursor,
                                        learning_rate, probe)
            if smoke and forests_seen == 96:
                save_eaf_checkpoint(output / 'checkpoint_96.pt', policy, named, optimizer, seed,
                                    scheduled_update, forests_seen, cursor, learning_rate, probe)
            if not smoke and forests_seen in {128, target_forests}:
                if callback is not None:
                    callback(output, forests_seen)
            if not smoke and n_match is not None and forests_seen == n_match:
                save_eaf_checkpoint(output / f'checkpoint_{n_match}.pt', policy, named, optimizer, seed,
                                    scheduled_update, forests_seen, cursor, learning_rate, probe)
            if smoke and forests_seen == 96 and callback is not None:
                callback(output, forests_seen)
            if smoke and scheduled_update >= SMOKE_UPDATES:
                save_eaf_checkpoint(output / 'latest_checkpoint.pt', policy, named, optimizer, seed,
                                    scheduled_update, forests_seen, cursor, learning_rate, probe)
                dump(output / 'smoke_ready.json', dict(scheduled_updates=scheduled_update,
                    forests=forests_seen, wall_s=time.monotonic() - start_time,
                    wall_s_per_forest=record['wall_s_per_forest']))
                decision_root = decision_dir or run
                decision_path = decision_root / f'{output.name}.decision.json'
                while not decision_path.exists():
                    if stop_path.exists():
                        save_eaf_checkpoint(output / 'latest_checkpoint.pt', policy, named, optimizer, seed,
                                            scheduled_update, forests_seen, cursor, learning_rate, probe)
                        return None
                    time.sleep(.1)
                decision = json.loads(decision_path.read_text(encoding='utf-8'))
                if decision.get('action') == 'stop':
                    return None
                if decision.get('action') != 'continue' or decision.get('role') != output.name:
                    raise ValueError('Invalid smoke continuation decision')
                smoke_output = output
                output = decision_root / 'E_s0'
                output.mkdir(parents=True, exist_ok=True)
                target_forests = decision['target_forests']
                n_match = decision['n_match']
                dump(output / 'probe_64.json', probe)
                # Keep this process, policy and optimizer resident across the phase boundary.
                initial_update = scheduled_update
                initial_forests = forests_seen
                shared_probe = output / 'probe_64.json'
                smoke = False
                start_time = time.monotonic()
                dump(output / 'continuation.json', dict(source=str(smoke_output / 'latest_checkpoint.pt'),
                    scheduled_update=scheduled_update, forests=forests_seen, selected_lr=learning_rate,
                    target_forests=target_forests))
                optimizer.param_groups[0]['lr'] = learning_rate
                save_eaf_checkpoint(output / 'latest_checkpoint.pt', policy, named, optimizer, seed,
                                    scheduled_update, forests_seen, cursor, learning_rate, probe)
                if n_match is not None and n_match < forests_seen:
                    checkpoint = smoke_output / f'checkpoint_{n_match}.pt'
                    if checkpoint.exists():
                        shutil.copy2(checkpoint, output / checkpoint.name)
                    if callback is not None and checkpoint.exists():
                        load_eaf_checkpoint(checkpoint, policy, named, optimizer, expected_seed=seed)
                        callback(output, n_match)
                        load_eaf_checkpoint(smoke_output / 'latest_checkpoint.pt', policy, named,
                                            optimizer, expected_seed=seed)
                elif n_match == forests_seen:
                    save_eaf_checkpoint(output / f'checkpoint_{n_match}.pt', policy, named, optimizer,
                                        seed, scheduled_update, forests_seen, cursor, learning_rate, probe)
        if stop_path.exists() and forests_seen < target_forests:
            save_eaf_checkpoint(output / 'latest_checkpoint.pt', policy, named, optimizer, seed,
                                scheduled_update, forests_seen, cursor, learning_rate, probe)
            return None
    return output


def student_rows(leaves):
    return [(turn, leaf_index, False) for leaf_index, lane in enumerate(leaves)
            for turn in lane.turns]


def save_eaf_checkpoint(path, policy, named, optimizer, seed, updates, forests, cursor, lr, probe):
    state = dict(seed=seed, scheduled_update=updates, forests=forests, task_cursor=cursor,
                 learning_rate=lr, probe=probe)
    temp = path.with_suffix('.pt.part')
    torch.save(dict(state=state, adapter={name: p.detach().cpu() for name, p in named},
                    optimizer=optimizer.state_dict(), rng_state=dict(cpu=torch.random.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)), temp)
    temp.replace(path)


def load_eaf_checkpoint(path, policy, named, optimizer, *, expected_seed):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint['state']
    if state['seed'] != expected_seed or set(checkpoint['adapter']) != {name for name, _ in named}:
        raise ValueError('EAF checkpoint seed or LoRA names differ')
    with torch.no_grad():
        for name, parameter in named:
            value = checkpoint['adapter'][name]
            if value.shape != parameter.shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError('EAF checkpoint LoRA tensor contract differs')
            parameter.copy_(value)
    optimizer.load_state_dict(checkpoint['optimizer'])
    torch.random.set_rng_state(checkpoint['rng_state']['cpu'])
    if checkpoint['rng_state'].get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(checkpoint['rng_state']['cuda'])
    return state


def tripwire_summary(smokes):
    """Pure CPU LR arbitration used by the supervisor and focused tests."""
    warnings = []
    flags = {}
    common = min((len(value.get('updates', [])) for value in smokes.values()), default=0)
    for lr, rows in smokes.items():
        probes = [row for row in rows.get('probe_metrics', []) if row['scheduled_update'] <= common]
        updates = rows.get('updates', [])[:common]
        trip = []
        if rows.get('exit_code', 0) != 0:
            trip.append('fatal_or_nonzero_exit')
        if probes and probes[-1]['action_entropy'] < .5 * probes[0]['action_entropy']:
            trip.append('probe_entropy_below_half_initial')
        invalid = [row['invalid_action_rate'] for row in updates]
        if len(invalid) >= 16 and sum(invalid[-8:]) / 8 - sum(invalid[:8]) / 8 >= .10:
            trip.append('invalid_action_rate_increased_10pp')
        flags[lr] = trip
    high, low = smokes.get('1e-4', {}).get('updates', [])[:common], smokes.get('5e-5', {}).get('updates', [])[:common]
    if len(high) >= 12 and len(low) >= 12:
        high_rate = sum(row['leaf_success_rate'] for row in high[-12:]) / 12
        low_rate = sum(row['leaf_success_rate'] for row in low[-12:]) / 12
        if high_rate <= low_rate - .15:
            flags['1e-4'].append('leaf_success_15pp_below_other_lr')
    selected = '5e-5' if flags.get('1e-4') else '1e-4'
    for lr, tripwires in flags.items():
        for code in tripwires:
            warnings.append(dict(level='WARNING', code=code, learning_rate=lr))
    if not any(flags.values()):
        warnings.append(dict(level='WARNING', code='no_lr_tripwire_default_to_1e4'))
    speed = smokes[selected].get('mean_wall_s_per_forest', 0.0)
    return dict(selected_lr=selected, flags=flags, warnings=warnings,
                n_match=128, target_forests=400,
                mean_wall_s_per_forest=speed)

