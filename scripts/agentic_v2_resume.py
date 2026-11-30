"""Explicit user-authorized two-card Dev continuation of a passed frozen V2 preflight."""
import argparse
import datetime as dt
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch


from w2s.gpu_queue import IdleGate, is_idle


class ManualDevGate(IdleGate):
    def __init__(self, seconds, poll, *, gpu_uuids):
        super().__init__(seconds, poll)
        self.gpu_uuids = tuple(gpu_uuids)
        self.manual_dev = True

    def observe(self, gpus, now):
        eligible = super().observe(gpus, now)
        if not self.manual_dev:
            return eligible
        selected = {g['uuid']:g for g in gpus if is_idle(g) and g['uuid'] in self.gpu_uuids}
        return [selected[u] for u in self.gpu_uuids] if len(selected) == 2 else []

    def reset(self):
        super().reset()
        self.manual_dev = False


def run_dev_resume(plan, gpu_uuids, *, local_test=False, **queue_options):
    from scripts import agentic_v2_queue as queue
    from w2s.agentic.v2_runner import frozen_configuration, validate_previous_stage

    if len(gpu_uuids) != 2 or len(set(gpu_uuids)) != 2 or plan.get('max_parallel_gpus', 1) < 2:
        raise ValueError('Manual Dev requires exactly two distinct permitted GPUs')
    if plan.get('allowed_gpu_uuids') is not None and not set(gpu_uuids) <= set(plan['allowed_gpu_uuids']):
        raise ValueError('Manual Dev GPU is outside the frozen plan allowance')
    _, manifest, subsets = queue.check_plan(plan, local_test=local_test)
    previous = Path(plan['run_dir'])/'preflight_v2/status.json'
    config = frozen_configuration(SimpleNamespace(data_manifest=plan['data_manifest'],
        executor_model=plan.get('executor_model'), controller_model=plan.get('controller_model'),
        raw_done_probe=plan.get('raw_done_probe')), manifest)
    measurement = validate_previous_stage(previous, 'preflight_v2', config, manifest, subsets)
    resumed = dict(plan, estimated_peak_gib=max(plan.get('estimated_peak_gib', 0), measurement['peak_reserved_cuda_gib']))
    receipt = dict(authorization='User requested immediate start after manual review and two-GPU Dev',
        authorized_stage='dev_v2', idle_duration_exemption_only=True, gpu_uuids=list(gpu_uuids),
        previous_stage=str(previous), previous_config_sha256=measurement['config_sha256'],
        confirm_uses_normal_idle_gate=True, time=dt.datetime.now(queue.BEIJING).isoformat())
    with (Path(plan['run_dir'])/'manual_dev_resume_receipt.json').open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2)
    spawn = queue_options.pop('popen', subprocess.Popen)
    def guarded_spawn(argv, **kwargs):
        if argv[argv.index('--stage')+1] == 'dev_v2' and argv[argv.index('--shard-count')+1] != '2':
            raise RuntimeError('Manual Dev must launch exactly two shards; no automatic retry')
        return spawn(argv, **kwargs)
    estimate = queue.stage_estimate
    def measured_estimate(stage, episodes, workers, current=None):
        return estimate(stage, episodes, workers, current or measurement)
    with patch.object(queue, 'V2_STAGES', ('dev_v2', 'confirm_v2')), \
         patch.object(queue, 'IdleGate', partial(ManualDevGate, gpu_uuids=gpu_uuids)), \
         patch.object(queue, 'stage_estimate', measured_estimate):
        return queue.run_queue(resumed, local_test=local_test, popen=guarded_spawn, **queue_options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--gpu-uuids', nargs=2, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    sys.path.insert(0, plan['code_dir'])
    return run_dev_resume(plan, args.gpu_uuids)


if __name__ == '__main__':
    raise SystemExit(main())
