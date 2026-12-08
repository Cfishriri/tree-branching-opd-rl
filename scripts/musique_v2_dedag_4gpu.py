"""Entry point for the immutable V2 release."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w2s.musique_frontier_pi.supervisor import supervise, worker


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--worker', nargs=2, metavar=('PHASE', 'SLOT'))
    args = parser.parse_args()
    if args.worker:
        worker(args.run, args.worker[0], int(args.worker[1]), v2=True)
    else:
        supervise(args.run, v2=True)
