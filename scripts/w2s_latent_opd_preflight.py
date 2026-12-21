"""Standalone CPU preflight. Exit 2 on a failed contract, never launch a workload."""
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--release-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--require-vllm', action='store_true')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--cluster-mode', choices=('shared', 'dedicated'))
    parser.add_argument('--tier', choices=('A', 'B', 'C'))
    parser.add_argument('--gpus')
    args = parser.parse_args()
    result = dict(cuda_initialized=False, nvml_queried=False, run_started=False, run_created=False,
                  ok=False, blocked=[])
    try:
        root = args.release_root.resolve(strict=True)
        sys.path.insert(0, str(root))
        with redirect_stdout(sys.stderr):
            from w2s.latent_opd import preflight
            manifest = json.loads(args.manifest.read_bytes())
            result['release'] = preflight.audit_release_tree(root, manifest)
            from w2s.latent_opd import launch
            doc = json.loads(args.protocol.read_bytes())
            result['launch'] = launch.control([
                'launch', '--protocol', str(args.protocol), '--dry-run',
                '--cluster-mode', args.cluster_mode or doc['cluster_mode'],
                '--tier', args.tier or doc['tier'],
                '--gpus', args.gpus if args.gpus is not None else ','.join(doc['authorized_gpus'])])
            result.update(preflight.check_runtime_contracts(require_vllm=args.require_vllm))
    except (Exception, SystemExit) as exc:
        result['blocked'].append(f'{type(exc).__name__}: {exc}')
    print(json.dumps(result, ensure_ascii=True, indent=None if args.json else 2))
    return 0 if result['ok'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
