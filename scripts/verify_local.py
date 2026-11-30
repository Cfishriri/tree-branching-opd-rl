"""Offline end-to-end verification using real tiny-model forward/backward."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


def verify(root):
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    for method in ['grpo', 'random', 'entropy', 'weak']:
        with (root / f'{method}.log').open('w', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-m', 'w2s.train', '--smoke', '--method', method,
                            '--output', str(root / method)], stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=120)
        state = json.loads((root / method / 'status.json').read_text())
        assert state['status'] == 'completed' and state['rollout_tokens'] == 256
        assert state['updates'] > 0, f'No real optimizer updates in {method}'
        with (root / method / 'metrics.csv').open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r['rollout_tokens']) for r in rows] == [0, 128, 256]
        assert int(rows[-1]['weak_forward_tokens']) > 0 if method == 'weak' else int(rows[-1]['weak_forward_tokens']) == 0
        entries = [json.loads(x) for x in (root / method / 'train.jsonl').read_text().splitlines()]
        previous = 0
        for entry in entries:
            unique = sum(entry['completion_lengths']) - sum(entry['train_starts'])
            assert unique == entry['rollout_tokens'] - previous
            previous = entry['rollout_tokens']
        if method != 'grpo':
            assert any(e.get('selected') for e in entries)
        print(f'{method}: exact budget, real updates and branch accounting verified', flush=True)
    subprocess.run([sys.executable, '-m', 'w2s.plot', '--root', str(root)], check=True, timeout=120)
    assert len(list((root / 'plots').glob('*.png'))) == 3
    print(f'Offline verification complete: {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    verify(parser.parse_args().output)
