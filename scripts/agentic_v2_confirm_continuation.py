"""Continue only Confirm after a graceful, audited Dev supervisor handoff."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from scripts import agentic_v2_queue as queue
from w2s.agentic.v2_runner import frozen_configuration, validate_previous_stage


def process_identity(pid):
    try:
        proc = Path('/proc')/str(pid)
        fields = (proc/'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] in ('Z', 'X'):
            return None
        command = (proc/'cmdline').read_bytes()
        if not command:
            return None
        return dict(pid=pid, start_ticks=fields[19],
                    cmdline_sha256=hashlib.sha256(command).hexdigest())
    except FileNotFoundError:
        return None


def run_confirm_continuation(plan, *, local_test=False, identity=None, sleep=None, **queue_options):
    if plan.get('iteration_no_idle_wait') is not True or plan.get('auto_confirm') is not True:
        raise ValueError('Confirm continuation requires explicit iteration policy and auto_confirm')
    root, manifest, subsets = queue.check_plan(plan, local_test=local_test)
    source = queue.within(plan['continuation']['source_run'], root/'runs')
    run = Path(plan['run_dir']).resolve()
    if source == run:
        raise ValueError('Confirm continuation requires an independent run')
    original = queue.read(source/'plan.json')
    required_stops = {str(source/'STOP'), str(Path(original['state_dir'])/'STOP'),
                      *original.get('stop_paths', [])}
    if not required_stops <= set(plan.get('stop_paths', [])):
        raise ValueError('Confirm continuation must retain every source STOP barrier')
    if (run/'dev_v2').resolve() != (source/'dev_v2').resolve():
        raise ValueError('Confirm continuation must reuse the exact source Dev directory')
    expected = plan['continuation']['source_identity']
    if type(expected.get('pid')) is not int or expected['pid'] <= 1:
        raise ValueError('Source supervisor process identity is required')
    config = frozen_configuration(SimpleNamespace(data_manifest=plan['data_manifest'],
        executor_model=plan.get('executor_model'), controller_model=plan.get('controller_model'),
        raw_done_probe=plan.get('raw_done_probe')), manifest)
    identity, sleep = identity or process_identity, sleep or time.sleep
    handoff = run/'handoff'
    handoff.mkdir(parents=True, exist_ok=False)
    state = dict(status='waiting_for_dev', stage='confirm_v2', iteration_no_idle_wait=True,
                 source_run=str(source), source_identity=expected)
    def save():
        queue.atomic_json(handoff/'status.json', state)
    stopping = [False]
    handlers = {}
    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, lambda *_:stopping.__setitem__(0, True))
        save()
        while True:
            if stopping[0] or any(Path(p).exists() for p in
                    [run/'STOP', Path(plan['state_dir'])/'STOP', *plan['stop_paths']]):
                state['status'] = 'stopped'; save(); return 0
            current = identity(expected['pid'])
            if current is not None and current != expected:
                raise RuntimeError('Source supervisor process identity changed; no automatic retry')
            status = queue.read(Path(original['state_dir'])/'status.json')
            if status.get('status') == 'failed':
                raise RuntimeError('Source Dev failed; no automatic retry')
            if status.get('active_stage') not in ('dev_v2', None):
                raise RuntimeError('Source supervisor left the expected Dev stage')
            if (source/'confirm_v2').exists():
                raise RuntimeError('Source Confirm already exists; refusing duplicate dispatch')
            if current is None:
                if status.get('status') != 'stopped' or status.get('last_completed_stage') != 'dev_v2':
                    raise RuntimeError('Source supervisor exited without successful Dev handoff')
                measurement = validate_previous_stage(source/'dev_v2/status.json', 'dev_v2',
                                                      config, manifest, subsets)
                owner = queue.queue_lock(root/'deployment/locks/agentic_v2_queue.lock')
                if owner is not None:
                    owner.close()
                    break
            sleep(queue_options.get('poll_seconds', 15))
        state.update(status='dev_handoff_validated', previous_config_sha256=measurement['config_sha256'],
                     previous_stage=str(source/'dev_v2/status.json'), only_stage='confirm_v2')
        save()
    except Exception as error:
        state.update(status='failed', error=type(error).__name__+': '+str(error)); save(); return 1
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    resumed = dict(plan, estimated_peak_gib=max(plan.get('estimated_peak_gib', 0),
                                               measurement['peak_reserved_cuda_gib']))
    estimate = queue.stage_estimate
    def measured_estimate(stage, episodes, workers, current=None):
        return estimate(stage, episodes, workers, current or measurement)
    try:
        with patch.object(queue, 'V2_STAGES', ('confirm_v2',)), \
             patch.object(queue, 'stage_estimate', measured_estimate):
            result = queue.run_queue(resumed, local_test=local_test, sleep=sleep, **queue_options)
        actual = queue.read(Path(plan['state_dir'])/'status.json')
        state.update(status=actual['status'], queue_returncode=result)
    except Exception as error:
        state.update(status='failed', error=type(error).__name__+': '+str(error))
        result = 1
    save()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--plan', required=True, type=Path)
    args = parser.parse_args()
    return run_confirm_continuation(json.loads(args.plan.read_text(encoding='utf-8')))


if __name__ == '__main__':
    raise SystemExit(main())
