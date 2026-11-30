"""Verify CPU G0 evidence and pinned assets, then create a new queue plan."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from w2s.gate_queue import check_plan, digest, within


def prepare(spec, root, run_name, *, local_test=False):
    root = Path(root).resolve()
    if not run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_name):
        raise ValueError('run-name must contain only letters, digits, underscore or hyphen')
    run = within(root / 'runs' / run_name, root)
    if run.exists():
        raise FileExistsError('Refusing existing run directory: ' + str(run))
    g0_path = within(spec['g0']['path'], root)
    g0_hash = digest(g0_path)
    if spec['g0'].get('sha256', g0_hash) != g0_hash:
        raise ValueError('G0 report hash mismatch')
    assets = [dict(a, path=str(Path(a['path']).resolve())) for a in spec['assets']]
    code_dir = within(spec.get('code_dir', root), root)
    # Include queue and experiment code in the immutable evidence at preparation.
    for path in sorted((code_dir / 'w2s').glob('*.py')):
        if not any(a['path'] == str(path) for a in assets):
            assets.append(dict(path=str(path), sha256=digest(path), role='code'))
    for relative in ('monitor/remote_probe.py', 'scripts/start_hard_math_queue.py',
                     'scripts/prepare_hard_math_queue.py'):
        path = code_dir / relative
        if path.is_file() and not any(a['path'] == str(path) for a in assets):
            assets.append(dict(path=str(path), sha256=digest(path), role='code'))
    python = str(spec.get('python', sys.executable))
    jobs = []
    for raw in spec['jobs']:
        output = within(run / raw.get('output', raw['name']), run)
        substitutions = {'{python}': python, '{root}': str(root), '{output}': str(output), '{run}': str(run)}
        argv = []
        for arg in raw['argv']:
            for key, value in substitutions.items():
                arg = arg.replace(key, value)
            argv.append(arg)
        jobs.append(dict(raw, output=str(output), argv=argv))
    postprocess = spec.get('postprocess')
    if postprocess:
        postprocess = [arg.replace('{python}', python).replace('{root}', str(root)).replace('{run}', str(run))
                       for arg in postprocess]
    plan = dict(schema_version=1, prepared=True, local_test=local_test, code_dir=str(code_dir), python=python,
                server=spec.get('server'), working_dir=str(root), run_dir=str(run), state_dir=str(run / 'queue'),
                g0=dict(path=str(g0_path), sha256=g0_hash), assets=assets, jobs=jobs,
                env=spec.get('env', {}), postprocess=postprocess,
                allow_frozen_probes_after_failed_audit=spec.get('allow_frozen_probes_after_failed_audit') is True)
    check_plan(plan, local_test=local_test)
    run.mkdir(parents=True, exist_ok=False)
    with (run / 'plan.json').open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
    return run / 'plan.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--local-test', action='store_true')
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding='utf-8'))
    path = prepare(spec, Path(spec.get('project_root', Path(__file__).resolve().parents[1])),
                   args.run_name, local_test=args.local_test)
    print(json.dumps({'manifest': str(path), 'status': 'prepared_not_started'}))


if __name__ == '__main__':
    main()
