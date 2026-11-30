"""Detach a validated gate queue. Does not create its worker-owned state directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from w2s.gate_queue import check_plan, digest, execution_env, within


def start(manifest, *, local_test=False, start_now=False):
    manifest = Path(manifest).resolve()
    plan = json.loads(manifest.read_text(encoding='utf-8'))
    root = check_plan(plan, local_test=local_test)
    run = within(plan['run_dir'], root)
    within(manifest, run)
    if Path(plan['state_dir']).exists():
        raise FileExistsError('Refusing existing queue state directory')
    argv = [plan.get('python', sys.executable), '-u', '-m', 'w2s.gate_queue', '--manifest', str(manifest),
            '--idle-seconds', '600', '--poll-seconds', '15']
    if start_now:
        argv.append('--start-now')
    if local_test:
        argv.append('--local-test')
    env = execution_env(plan, root)
    options = {'start_new_session': True} if os.name == 'posix' else {
        'creationflags': subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    # An exclusive receipt prevents two launchers from submitting this plan.
    with (run / 'launch.json').open('x', encoding='utf-8') as receipt:
        with (run / 'launcher.log').open('x', encoding='utf-8') as log:
            process = subprocess.Popen(argv, cwd=plan.get('code_dir', root), env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, **options)
        record = {'submitted_pid': process.pid, 'manifest_sha256': digest(manifest),
                  'state_file': str(Path(plan['state_dir']) / 'state.json'),
                  'status': 'submitted_not_yet_started', 'manual_start_now': start_now,
                  'queue_wait': 'unknown; requires a continuously observed idle window >600 seconds'}
        json.dump(record, receipt, indent=2)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--local-test', action='store_true')
    parser.add_argument('--start-now', action='store_true', help='Explicit manual authorization only')
    args = parser.parse_args()
    print(json.dumps(start(args.manifest, local_test=args.local_test, start_now=args.start_now)))


if __name__ == '__main__':
    main()
