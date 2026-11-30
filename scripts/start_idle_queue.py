"""Detach a prepared GPU queue from this SSH session."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--start-now', action='store_true', help='Skip first idle duration after a manual queue check')
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    plan = json.loads(manifest.read_text())
    root = Path(plan['working_dir']).resolve()
    locations = {
        'HF_HOME': root / 'cache/huggingface',
        'HF_HUB_CACHE': root / 'cache/huggingface/hub',
        'HF_DATASETS_CACHE': root / 'cache/huggingface/datasets',
        'XDG_CACHE_HOME': root / 'cache',
        'MPLCONFIGDIR': root / 'cache/matplotlib',
        'TORCH_HOME': root / 'cache/torch',
        'CUDA_CACHE_PATH': root / 'cache/cuda',
        'PIP_CACHE_DIR': root / 'cache/pip',
        'TRITON_CACHE_DIR': root / 'cache/triton',
        'TORCHINDUCTOR_CACHE_DIR': root / 'cache/torchinductor',
        'TMPDIR': root / 'tmp', 'TMP': root / 'tmp', 'TEMP': root / 'tmp',
    }
    for path in locations.values():
        path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **{key: str(path) for key, path in locations.items()})
    state = manifest.parent / 'queue'
    state.mkdir(exist_ok=False)
    with (state / 'launcher.log').open('x') as log:
        process = subprocess.Popen(
            [sys.executable, '-u', '-m', 'w2s.gpu_queue', '--manifest', str(manifest),
             '--state-dir', str(state), '--idle-seconds', '600', '--poll-seconds', '15']
            + (['--start-now'] if args.start_now else []),
            cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    print(json.dumps({'submitted_pid': process.pid, 'state_file': str(state / 'state.json')}))


if __name__ == '__main__':
    main()
