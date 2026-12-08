"""Entry point from the project's immutable release directory."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w2s.musique_frontier_pi.supervisor import supervise, worker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--worker', nargs=2, metavar=('PHASE', 'SLOT'))
    args = parser.parse_args()
    if args.worker:
        phase, slot = args.worker
        worker(args.run, phase, int(slot))
    else:
        supervise(args.run)


if __name__ == '__main__':
    main()
