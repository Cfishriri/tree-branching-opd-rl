"""Validate matched runs, then plot actual measurements without interpolation."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_runs(root):
    runs = []
    for file in sorted(root.rglob('metrics.csv')):
        manifest = json.loads((file.parent / 'manifest.json').read_text(encoding='utf-8'))
        status = json.loads((file.parent / 'status.json').read_text(encoding='utf-8'))
        if status['status'] != 'completed':
            raise ValueError(f'Incomplete run: {file.parent}')
        with file.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        args = manifest['args']
        if not rows or int(rows[-1]['rollout_tokens']) != args['total_tokens']:
            raise ValueError(f'Budget mismatch: {file.parent}')
        if any(int(row['total_generated_tokens']) != int(row['rollout_tokens']) + int(row['eval_tokens']) for row in rows):
            raise ValueError(f'Ledger mismatch: {file.parent}')
        runs.append((manifest, rows))
    if not runs:
        raise ValueError(f'No runs found under {root}')
    kinds = {m['kind'] for m, _ in runs}
    if len(kinds) != 1:
        raise ValueError('Never mix synthetic smoke and benchmark results')
    compare_keys = ['strong_model', 'strong_revision', 'weak_model', 'weak_revision', 'data_revision',
                    'total_tokens', 'eval_every_tokens', 'max_new_tokens', 'eval_max_new_tokens',
                    'max_prompt_tokens', 'train_size', 'eval_size', 'data_seed', 'group_size',
                    'top_k', 'node_stride', 'min_suffix', 'max_candidates', 'score_window',
                    'learning_rate', 'lora_rank', 'clip']
    reference, first_rows = runs[0]
    keys_seen = set()
    for manifest, rows in runs:
        key = manifest['args']['method'], manifest['args']['seed']
        if key in keys_seen:
            raise ValueError(f'Duplicate method/seed: {key}')
        keys_seen.add(key)
        for key in compare_keys:
            if manifest['args'][key] != reference['args'][key]:
                raise ValueError(f'Incomparable setting: {key}')
        for key, default in [('train_offset', 0), ('sibling_groups', False)]:
            if manifest['args'].get(key, default) != reference['args'].get(key, default):
                raise ValueError(f'Incomparable setting: {key}')
        for key in ['sample_sha256', 'strong_commit', 'packages', 'source_sha256']:
            if manifest[key] != reference[key]:
                raise ValueError(f'Incomparable provenance: {key}')
        if [r['rollout_tokens'] for r in rows] != [r['rollout_tokens'] for r in first_rows]:
            raise ValueError('Exploration checkpoint grids differ')
    return runs


def plot(root):
    runs = read_runs(root)
    out = root / 'plots'
    out.mkdir(exist_ok=True)
    smoke = runs[0][0]['kind'] == 'synthetic_smoke'
    development = runs[0][0]['kind'] == 'gsm8k_development_preflight'
    colors = {'grpo': '#3B5B92', 'random': '#8A8A8A', 'entropy': '#B27B24', 'weak': '#18846C', 'learned': '#8750A5'}
    axes = [('rollout_tokens', 'Training exploration tokens (exactly matched)', 'accuracy_vs_rollout_tokens'),
            ('total_generated_tokens', 'All generated tokens (training + evaluation)', 'accuracy_vs_total_tokens'),
            ('wall_seconds', 'Wall-clock seconds (training + evaluation + prior saves)', 'accuracy_vs_wall_clock')]
    for key, label, filename in axes:
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        for manifest, rows in runs:
            method, seed = manifest['args']['method'], manifest['args']['seed']
            x = [float(r[key]) for r in rows]
            y = [float(r['accuracy']) for r in rows]
            ax.plot(x, y, 'o-', color=colors[method], label=f'{method}, seed={seed}', markersize=4)
            ax.fill_between(x, [float(r['accuracy_low']) for r in rows],
                            [float(r['accuracy_high']) for r in rows], color=colors[method], alpha=0.07)
        ax.set(xlabel=label, ylabel='Synthetic parity rate' if smoke else
               'GSM8K development exact-match accuracy' if development else 'Held-out GSM8K exact-match accuracy',
               ylim=(0, 1), title='SYNTHETIC SMOKE - NO BENCHMARK EVIDENCE' if smoke else
               'DEVELOPMENT PREFLIGHT - NO METHOD COMPARISON' if development else 'Weak-to-Strong allocation pilot')
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)
        fig.savefig(out / f'{filename}.png', dpi=180)
        fig.savefig(out / f'{filename}.svg')
        plt.close(fig)
    summary = []
    for manifest, rows in runs:
        final = rows[-1]
        summary.append({key: final[key] for key in ['method', 'seed', 'kind', 'rollout_tokens',
                       'total_generated_tokens', 'accuracy', 'wall_seconds', 'scoring_seconds',
                       'weak_forward_tokens', 'updates', 'peak_cuda_gb']})
    with (out / 'final_summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out / 'interpretation.txt').write_text(
        'Bands: per-checkpoint Wilson intervals over evaluation questions, not seed uncertainty.\n'
        'Compare exploration-token checkpoints exactly. All-generated-token/wall-time x values can differ.\n'
        'No smoothing, extrapolation, significance test, or fabricated baseline.\n'
        'Equal generation tokens do not establish equal FLOPs; include scorer and forward costs.\n', encoding='utf-8')
    print(f'Wrote figures and summary to {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    plot(p.parse_args().root)
