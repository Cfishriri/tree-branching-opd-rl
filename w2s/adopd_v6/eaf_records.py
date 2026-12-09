"""Published evaluation and smoke decision contracts shared by both waves."""
import json
import math
import os
from pathlib import Path
import re
import shutil

from w2s.musique_frontier_pi.data import dump

SMOKE_UPDATES = 24


def fixed_tasks(panels):
    tasks = [*panels['valid_seen'], *panels['valid_unseen']]
    tasks.sort(key=lambda task: (task.split, task.task_id))
    if (len(panels['valid_seen']) != 140 or len(panels['valid_unseen']) != 134 or
            len(tasks) != 274 or len({task.task_id for task in tasks}) != 274):
        raise ValueError('EAF evaluation roster must contain exactly 274 unique tasks')
    return tasks


def evaluation_gpu_allowed(run, gpu):
    pin = Path(run) / 'evaluation_gpu_only.json'
    return not pin.exists() or gpu == json.loads(pin.read_bytes())['gpu']


def append(path, row):
    # Metrics are small (at most 100 updates). A failed smoke can still be read.
    part = path.with_name(path.name + '.part')
    with part.open('wb') as stream:
        if path.exists():
            with path.open('rb') as previous:
                shutil.copyfileobj(previous, stream)
        stream.write((json.dumps(row, allow_nan=False) + '\n').encode())
        stream.flush()
        os.fsync(stream.fileno())
    part.replace(path)


def eval_rows(path, label, forests=0, tasks=None):
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    counts = {'valid_unseen': 134}
    if not label.startswith('smoke_'):
        counts['valid_seen'] = 140
    ids = [(row['split'], row['task_id']) for row in rows]
    if (len(rows) != sum(counts.values()) or len(set(i for _, i in ids)) != len(rows)
            or ids != sorted(ids)
            or any(sum(split == key for split, _ in ids) != n for key, n in counts.items())
            or any(type(row.get('reward')) not in (int, float) or not math.isfinite(row['reward'])
                   or not isinstance(row.get('family'), str)
                   or any(type(row.get(k)) is not int or row[k] < 0 for k in ('tokens','turns','invalid_turns'))
                   or row['invalid_turns'] > row['turns'] for row in rows)
            or any(row['label'] != label or row['observed_forests'] != forests
                   or type(row['won']) is not bool or not re.fullmatch('[0-9a-f]{64}', row['token_sha256'])
                   for row in rows)
            or tasks is not None and ids != [(t.split, t.task_id) for t in tasks]):
        raise ValueError(f'Invalid evaluation roster or metadata in {path}')
    return rows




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
    return result


def read_optional(path, default):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default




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



def baseline(run, gpu):
    return eval_rows(run / f'gpu{gpu}_base/eval_0k.jsonl', '0k')


def checkpoint_rows(run, role, forests):
    label = f'{role}@{forests}'
    return eval_rows(run / role / f'eval_{label}.jsonl', label, forests)


def paired(left, right):
    def compare(a, b):
        result = mcnemar(a, b)
        return dict(**result, count=len(a), delta_pp=100 * (result['better_left'] - result['better_right']) / len(a))
    return dict(**compare(left, right), splits={split: compare(
        [r for r in left if r['split'] == split], [r for r in right if r['split'] == split])
        for split in ('valid_seen', 'valid_unseen')})


def final_report(run, gpu):
    decision = read_optional(run / 'lr_decision.json', {})
    match, final = decision['n_match'], decision['target_forests']
    zero = baseline(run, gpu)
    pairs = {}
    diagnostics = {}
    for seed in ('s0', 's1'):
        results = {'0k': zero, 'E_final': checkpoint_rows(run, 'E_' + seed, final)}
        for arm in ('A', 'E', 'F'):
            role = arm + '_' + seed
            results[arm] = checkpoint_rows(run, role, match)
            paths = [run / role]
            if role == 'E_s0':
                paths.insert(0, run / decision['winner_role'])
            records = {}
            for name in ('updates', 'probe_metrics'):
                records[name] = [json.loads(line) for path in paths
                                 for line in (path / f'{name}.jsonl').read_text().splitlines()]
            diagnostics[role] = records
        for l, r in [('E_final','0k'), ('A','E'), ('F','E'), ('F','A'), ('A','0k'), ('F','0k')]:
            pairs.setdefault(f'{l}_vs_{r}', []).append((results[l], results[r]))
    comparisons = {}
    for key, ((l0, r0), (l1, r1)) in pairs.items():
        comparisons[key] = dict(s0=paired(l0, r0), s1=paired(l1, r1), pooled=paired(l0+l1, r0+r1))
    alignment = {}
    for seed in ('s0', 's1'):
        rows = {arm: [r for r in diagnostics[f'{arm}_{seed}']['updates'] if r['forests'] <= match]
                for arm in ('E', 'A', 'F')}
        if any(len(arm_rows) != match // 4 for arm_rows in rows.values()):
            raise ValueError(f'Incomplete matched update ledger for {seed}')
        def point(row):
            return {k: row[k] for k in ('scheduled_update', 'cumulative_rollout_tokens', 'cumulative_wall_seconds')}
        common_tokens = min(r[-1]['cumulative_rollout_tokens'] for r in rows.values())
        token_rows = []
        for budget in sorted({r['cumulative_rollout_tokens'] for rs in rows.values() for r in rs
                              if r['cumulative_rollout_tokens'] <= common_tokens}):
            reached = {arm: next((point(r) for r in reversed(rs) if r['cumulative_rollout_tokens'] <= budget), None)
                       for arm, rs in rows.items()}
            if all(reached.values()):
                token_rows.append(dict(budget=budget, arms=reached))
        alignment[seed] = dict(by_update=[{arm: point(rs[i]) for arm, rs in rows.items()}
                                          for i in range(match // 4)], by_token=token_rows,
                               token_rule='last completed update at or below a common observed token budget')
    for seed in ('s0','s1'):
        row = comparisons['E_final_vs_0k'][seed]
        row['plus_6pp_gate'] = 'INFO' if row['delta_pp'] >= 6 else 'WARNING'
    dump(run / 'eaf_final_report.json', dict(comparisons=comparisons, diagnostics=diagnostics, alignment=alignment,
        pooled_unit='seed-task pair; repeated task IDs across seeds', n_match=match, target_forests=final))

