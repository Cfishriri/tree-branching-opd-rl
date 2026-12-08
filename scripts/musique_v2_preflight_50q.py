"""Run one admitted MuSiQue V2 forward-only worker."""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path('/root/data2/w2s_mvp')
INDEX = ROOT / 'data/musique/bm25_index_v1'
ARCHIVE = ROOT / 'runs/agentic_v4_opd_20261130/musique_v2_qwen3_preflight_50q_20261205.json'


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run_dir = args.run
    if (run_dir.resolve() != run_dir or run_dir.parent != ROOT / 'runs'
            or not run_dir.name.startswith('musique_v2_qwen3_preflight_')
            or not os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-')):
        parser.error('run path or single-GPU admission is invalid')
    output = run_dir / 'preflight_50q_report.json'
    if output.exists() or ARCHIVE.exists():
        parser.error('preflight report already exists')

    def check():
        if os.path.lexists(run_dir / 'STOP'):
            raise InterruptedError('run-local STOP')

    check()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from w2s.musique_frontier_pi.data import dump, file_sha
    from w2s.musique_frontier_pi.preflight_50q import print_summary, run
    from w2s.musique_frontier_pi.v2_config import INDEX_SHA, PROTOCOL, V2_PROTOCOL_SHA

    if (file_sha(INDEX / 'manifest.json') != INDEX_SHA
            or file_sha(Path(__file__).resolve().parents[1] / PROTOCOL) != V2_PROTOCOL_SHA):
        raise RuntimeError('frozen index or protocol manifest mismatch')
    report = run(INDEX, check, started)
    check()
    report['gpu_uuid'] = os.environ['CUDA_VISIBLE_DEVICES']
    report['under_180_seconds'] = report['wall_seconds'] < 180
    dump(output, report)
    with ARCHIVE.open('xb') as archived:
        archived.write(output.read_bytes())
    print_summary(report)


if __name__ == '__main__':
    main()
