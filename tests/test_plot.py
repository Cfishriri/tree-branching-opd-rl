import csv
import json

import pytest

from w2s.plot import read_runs


def make_run(path, kind='synthetic_smoke', final=8):
    path.mkdir()
    (path / 'manifest.json').write_text(json.dumps({'kind': kind, 'args': {'total_tokens': 8}}))
    (path / 'status.json').write_text(json.dumps({'status': 'completed'}))
    with (path / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['rollout_tokens', 'eval_tokens', 'total_generated_tokens'])
        writer.writeheader()
        writer.writerow({'rollout_tokens': final, 'eval_tokens': 2, 'total_generated_tokens': final + 2})


def test_plot_rejects_unfinished_budget(tmp_path):
    make_run(tmp_path / 'a', final=7)
    with pytest.raises(ValueError, match='Budget mismatch'):
        read_runs(tmp_path)


def test_plot_rejects_smoke_mixed_with_benchmark(tmp_path):
    make_run(tmp_path / 'a')
    make_run(tmp_path / 'b', kind='gsm8k_benchmark')
    with pytest.raises(ValueError, match='Never mix'):
        read_runs(tmp_path)
