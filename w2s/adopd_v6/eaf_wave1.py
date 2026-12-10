"""Compact pure-GRPO validation helpers shared by the E/A/F wave supervisor."""
from contextlib import ExitStack, contextmanager, nullcontext
from hashlib import sha256
import json
import math
import os
import shutil
import time

import torch

from colab import alfworld_disagreement_opd as base
from w2s.musique_frontier_pi.data import dump

from .eaf_records import append, eval_rows, fixed_tasks, tripwire_summary, SMOKE_UPDATES
from . import student
from .eaf_runtime import batch_tmp

EVAL_BATCH_SIZE = 32
EVAL_TURNS = 50
TRAIN_TURNS = 35
NEW_TOKENS = 96
FORESTS_PER_UPDATE = 4
ROLLOUT_BATCH = 8
MILESTONE_UPDATES = 32


@contextmanager
def evaluation_mode(model):
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


@torch.inference_mode()
def evaluate(run, policy, bench, output, panels, *, label, observed_forests=0, base_model=False, reuse=False):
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
        if not reuse:
            raise FileExistsError(target)
        try:
            eval_rows(target, label, observed_forests, tasks)
        except (ValueError, TypeError, KeyError):
            pass  # Replace an invalid historical file only when a full new panel is ready.
        else:
            return target
    part = target.with_name(target.name + '.part')
    with part.open('w', encoding='utf-8') as stream, evaluation_mode(policy.model):
        for start in range(0, len(tasks), EVAL_BATCH_SIZE):
            batch = tasks[start:start + EVAL_BATCH_SIZE]
            with batch_tmp(), ExitStack() as stack:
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
                    stream.write(json.dumps(dict(task_id=task.task_id, split=task.split, family=task.kind,
                        won=bool(lane.current.won), reward=lane.current.reward, tokens=lane.tokens,
                        turns=len(lane.turns), invalid_turns=invalid,
                        token_sha256=sha256(json.dumps(raw, separators=(',', ':')).encode()).hexdigest(),
                        observed_forests=observed_forests, label=label), allow_nan=False) + '\n')
            dump(output / f'eval_{label}.progress.json', dict(rows=start + len(batch), expected=len(tasks)))
        stream.flush()
        os.fsync(stream.fileno())
    eval_rows(part, label, observed_forests, tasks)
    part.replace(target)
    return target


def build_probe(run, policy, bench, output):
    path = output / 'probe_64.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    tasks = bench.train[:16]
    if len(tasks) != 16:
        raise ValueError('Probe requires the first 16 training tasks')
    records = []
    for start in range(0, len(tasks), 8):
        with batch_tmp(), ExitStack() as stack:
            lanes = [student.lane_for(bench, stack, task, i, leaf, seed=student.SEED)
                     for i, task in enumerate(tasks[start:start + 8], start) for leaf in range(4)]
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
        for item in records:
            turn = student.Turn(item['blind'], item['blind'], item['raw'], [], tuple(item['rows']),
                                True, None, None, item['forest'], item['leaf'], 0, False)
            with policy.model.disable_adapter():
                initial = (policy.project(policy.hidden_batch([turn])[0]) / .8).log_softmax(-1)
            logp = (policy.project(policy.hidden_batch([turn])[0]) / .8).log_softmax(-1)
            probs = logp.exp()
            entropies.extend((-(probs * logp).sum(-1)).tolist())
            kls.extend((probs * (logp - initial)).sum(-1).tolist())
    result = dict(scheduled_update=scheduled_update, forests=forests,
                  action_entropy=sum(entropies) / len(entropies),
                  kl_from_init=sum(kls) / len(kls), action_rows=len(entropies))
    append(output / 'probe_metrics.jsonl', result)
    return result


def resume_ledgers(output, state):
    """Align the copied logs with committed weights. E_s0 has a separate smoke prefix."""
    last = state['scheduled_update']
    if state['forests'] != last * FORESTS_PER_UPDATE or state['forests'] % ROLLOUT_BATCH:
        raise ValueError('Checkpoint is not at a complete rollout batch boundary')
    paths = [output]
    if output.name == 'E_s0':
        decision = json.loads((output.parent / 'lr_decision.json').read_bytes())
        paths.insert(0, output.parent / decision['winner_role'])
    tail = None
    for filename, expected in [('updates.jsonl', range(1, last + 1)),
                               ('probe_metrics.jsonl', range(0, last + 1, 4))]:
        steps = []
        for directory in paths:
            path = directory / filename
            lines = path.read_bytes().splitlines(keepends=True) if path.exists() else []
            kept = []
            for line in lines:
                row = json.loads(line)
                update = row['scheduled_update']
                if update > last:
                    continue
                if row['forests'] != FORESTS_PER_UPDATE * update:
                    raise ValueError(f'Forest counter mismatch in {path}')
                steps.append(update)
                kept.append(line)
                if filename == 'updates.jsonl':
                    tail = row
            if directory == output and len(kept) != len(lines):
                part = path.with_name(path.name + '.part')
                part.write_bytes(b''.join(kept))
                part.replace(path)
        if steps != list(expected):
            raise ValueError(f'Incomplete {filename} at checkpoint update {last}')
    return tail or dict(cumulative_rollout_tokens=0, cumulative_wall_seconds=0.)


def train_arm(run, policy, bench, output, *, seed, learning_rate, initial_update=0,
              initial_forests=0, target_forests=128, smoke=False, shared_probe=None,
              decision_dir=None, n_match=None, resume_checkpoint=None):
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
    if resume_checkpoint is not None:
        state = load_eaf_checkpoint(resume_checkpoint, policy, named, optimizer, expected_seed=seed)
        if state['probe'] != probe or state['learning_rate'] != learning_rate:
            raise ValueError('Checkpoint differs from the frozen probe or selected learning rate')
        scheduled_update, forests_seen, cursor = (state[k] for k in ('scheduled_update', 'forests', 'task_cursor'))
        if not 0 <= forests_seen <= target_forests or cursor < forests_seen:
            raise ValueError('Invalid EAF checkpoint progress')
        tail = resume_ledgers(output, state)
        cumulative_rollout_tokens = tail['cumulative_rollout_tokens']
        if state.get('cumulative_rollout_tokens', cumulative_rollout_tokens) != cumulative_rollout_tokens:
            raise ValueError('Checkpoint and update ledger token totals differ')
        start_time -= state.get('cumulative_wall_seconds', tail['cumulative_wall_seconds'])
        # r06 saves the weights before evaluation. STOP may have interrupted that panel.
        for mark in sorted({m for m in (n_match, target_forests) if m is not None and m <= forests_seen}):
            if callback is None:
                continue
            if (output / f'eval_{output.name}@{mark}.jsonl').exists():
                eval_rows(output / f'eval_{output.name}@{mark}.jsonl', f'{output.name}@{mark}', mark)
                continue
            if mark != forests_seen:
                milestone = load_eaf_checkpoint(output / f'checkpoint_{mark}.pt', policy, named, optimizer,
                                                expected_seed=seed)
                if milestone['forests'] != mark:
                    raise ValueError('Wrong E evaluation checkpoint')
            callback(output, mark)
            load_eaf_checkpoint(resume_checkpoint, policy, named, optimizer, expected_seed=seed)
    elif initial_update == 0:
        probe_metrics(policy, probe, output, scheduled_update=0, forests=0)
    def save(path):
        save_eaf_checkpoint(path, policy, named, optimizer, seed, scheduled_update, forests_seen, cursor,
                            learning_rate, probe, cumulative_rollout_tokens=cumulative_rollout_tokens,
                            cumulative_wall_seconds=time.monotonic() - start_time)

    while forests_seen < target_forests:
        if stop_path.exists():
            save(output / 'latest_checkpoint.pt')
            return None
        batch_tasks = [bench.train[(cursor + offset) % len(bench.train)] for offset in range(ROLLOUT_BATCH)]
        batch_start = time.monotonic()
        with batch_tmp():
            groups = student.forests(run, policy, bench, batch_tasks, cursor,
                                     base.Budget(1 << 60, 1 << 60), None,
                                     privileged=False, fork_mode='root', seed=seed, max_turns=TRAIN_TURNS)
        cursor += ROLLOUT_BATCH
        if len(groups) != ROLLOUT_BATCH or any(len(group[2]) != 4 or
                                               not all(leaf.complete for leaf in group[2]) for group in groups):
            raise RuntimeError('Root rollout did not return eight complete four-leaf forests')
        for offset in (0, FORESTS_PER_UPDATE):
            if forests_seen >= target_forests:
                break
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
            rollout_tokens = sum(len(turn.raw) for turn in turns)
            cumulative_rollout_tokens += rollout_tokens
            record = dict(scheduled_update=scheduled_update, delivered=bool(step['updated']), forests=forests_seen,
                leaf_success_rate=sum(leaf.current.won for leaf in leaves) / max(1, len(leaves)),
                mixed_rate=sum(len({leaf.current.won for leaf in group}) > 1 for _, _, group, _, _ in block) / 4,
                k_zero_rate=sum(not any(leaf.current.won for leaf in group) for _, _, group, _, _ in block) / 4,
                invalid_action_rate=invalid / max(1, len(turns)), g_R=step['g_R'],
                rollout_tokens=rollout_tokens,
                cumulative_rollout_tokens=cumulative_rollout_tokens,
                cumulative_wall_seconds=time.monotonic() - start_time,
                wall_s_per_forest=(time.monotonic() - batch_start) / ROLLOUT_BATCH)
            append(output / 'updates.jsonl', record)
            if scheduled_update % 4 == 0:
                probe_metrics(policy, probe, output, scheduled_update=scheduled_update, forests=forests_seen)
            if scheduled_update % MILESTONE_UPDATES == 0 or forests_seen == target_forests:
                save(output / 'latest_checkpoint.pt')
                if scheduled_update % MILESTONE_UPDATES == 0:
                    save(output / f'checkpoint_{forests_seen}.pt')
            if smoke and forests_seen == 96:
                save(output / 'checkpoint_96.pt')
            if not smoke and forests_seen in {n_match, target_forests}:
                if callback is not None:
                    callback(output, forests_seen)
            if not smoke and n_match is not None and forests_seen == n_match:
                save(output / f'checkpoint_{n_match}.pt')
            if smoke and forests_seen == 96 and callback is not None:
                callback(output, forests_seen)
            if smoke and scheduled_update >= SMOKE_UPDATES:
                save(output / 'latest_checkpoint.pt')
                dump(output / 'smoke_ready.json', dict(scheduled_updates=scheduled_update,
                    forests=forests_seen, wall_s=time.monotonic() - start_time,
                    wall_s_per_forest=record['wall_s_per_forest']))
                decision_root = decision_dir or run
                decision_path = decision_root / f'{output.name}.decision.json'
                while not decision_path.exists():
                    if stop_path.exists():
                        save(output / 'latest_checkpoint.pt')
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
                dump(output / 'continuation.json', dict(source=str(smoke_output / 'latest_checkpoint.pt'),
                    scheduled_update=scheduled_update, forests=forests_seen, selected_lr=learning_rate,
                    target_forests=target_forests))
                optimizer.param_groups[0]['lr'] = learning_rate
                save(output / 'latest_checkpoint.pt')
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
                    save(output / f'checkpoint_{n_match}.pt')
        if stop_path.exists() and forests_seen < target_forests:
            save(output / 'latest_checkpoint.pt')
            return None
    return output


def student_rows(leaves):
    return [(turn, leaf_index, False) for leaf_index, lane in enumerate(leaves)
            for turn in lane.turns]


def save_eaf_checkpoint(path, policy, named, optimizer, seed, updates, forests, cursor, lr, probe, **counters):
    state = dict(seed=seed, scheduled_update=updates, forests=forests, task_cursor=cursor,
                 learning_rate=lr, probe=probe, **counters)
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


