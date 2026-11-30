"""One pinned development diagnostic, with a real exit receipt and no retries."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from w2s.gate_queue import atomic_json, digest, execution_env, timing, within


def validate_scorer(plan, job, output, code, status, manifest):
    if (status.get('status') != 'completed' or status.get('formal_training_ready') is not False
            or status.get('generated_tokens') != 0 or status.get('actor_optimizer_updates') != 0
            or status.get('nodes') != job['expected_nodes']
            or manifest.get('formal_training_ready') is not False
            or manifest.get('scorer_generated_tokens') != 0
            or manifest.get('actor_optimizer_updates') != 0):
        raise RuntimeError('Incomplete or nonzero-update scorer result')
    pinned = {str(Path(a['path']).resolve()):a['sha256'] for a in plan['assets']}
    for field in ('input_sha256', 'model_sha256'):
        if not manifest.get(field):
            raise RuntimeError('Missing scorer provenance: '+field)
        for path, sha in manifest[field].items():
            if pinned.get(str(Path(path).resolve())) != sha or digest(path) != sha:
                raise RuntimeError('Scorer asset was modified or not pinned: '+path)
    source = code/'w2s/frozen_math_scorer.py'
    if (manifest.get('source_sha256') != pinned.get(str(source.resolve()))
            or digest(source) != manifest['source_sha256']):
        raise RuntimeError('Scorer source hash mismatch')
    order = [(r['question_id'],r['node']) for r in manifest['feature_order']]
    if (len(order) != job['expected_nodes'] or len(set(order)) != len(order)
            or len({q for q,_ in order}) != job['expected_questions']):
        raise RuntimeError('Scorer feature coverage mismatch')
    metrics = json.loads((output/'metrics.json').read_text(encoding='utf-8'))
    split_by_question = {}
    for split in ('train','validation','test'):
        row = metrics['splits'][split]
        ids = row['question_ids']
        if (len(ids) != row['questions'] or len(set(ids)) != len(ids)
                or any(q in split_by_question for q in ids)):
            raise RuntimeError('Scorer question splits overlap or have wrong counts')
        split_by_question.update({q:split for q in ids})
        if sum(split_by_question.get(q)==split for q,_ in order) != row['nodes']:
            raise RuntimeError('Scorer split node count mismatch')
    if set(split_by_question) != {q for q,_ in order}:
        raise RuntimeError('Scorer split question coverage mismatch')
    predictions = [json.loads(line) for line in (output/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    heads = ('depth_only','frozen_prefix_and_depth')
    expected = {(head,q,node) for head in heads for q,node in order}
    observed = [(r['head'],r['question_id'],r['node']) for r in predictions]
    if (len(observed) != len(expected) or set(observed) != expected
            or any(r['split'] != split_by_question[r['question_id']] for r in predictions)):
        raise RuntimeError('Scorer prediction coverage mismatch')
    for head in heads:
        if (metrics[head]['test']['questions'] != metrics['splits']['test']['questions']
                or metrics[head]['test']['nodes'] != metrics['splits']['test']['nodes']):
            raise RuntimeError('Scorer test metrics coverage mismatch')
    import torch
    features = torch.load(output/'features_and_heads.pt',map_location='cpu',weights_only=True)
    if (features['hidden'].ndim != 2 or features['hidden'].shape[0] != len(order)
            or not torch.isfinite(features['hidden']).all() or set(features['heads']) != set(heads)):
        raise RuntimeError('Scorer saved feature coverage mismatch')
    return dict(nodes=len(order),questions=len(split_by_question),generated_tokens=0,
                actor_optimizer_updates=0,development_only=True,peak_cuda_gib=status['peak_cuda_gib'])


def run(plan, index, *, local_test=False):
    root = Path(plan['working_dir']).resolve()
    code = within(plan['code_dir'], root)
    run_dir = within(plan['run_dir'], root)
    job = plan['jobs'][index]
    kind = job.get('kind','bridge')
    modules = {'bridge':'w2s.logprob_bridge','frozen_scorer':'w2s.frozen_math_scorer'}
    if kind not in modules:
        raise ValueError('Unsupported fixed diagnostic kind')
    output = within(job['output'], run_dir)
    control = within(job['control'], run_dir)
    dependency = job.get('dependency')
    dependency_control = within(dependency['control'], root/'runs') if dependency else None
    if not local_test:
        if (root != Path('/root/blockdata/w2s_mvp')
                or socket.gethostname() != plan['hostname']
                or not code.is_relative_to(root/'releases')
                or Path(__file__).resolve() != code/'scripts/run_fixed_diagnostic.py'):
            raise ValueError('Server, project root or pinned code mismatch')
        if job['argv'][:3] != [str(root/'.venv/bin/python'), '-m', modules[kind]]:
            raise ValueError('Only the pinned diagnostic module is admitted')
        if job['argv'][job['argv'].index('--output')+1] != str(output):
            raise ValueError('Declared output differs from argv')
    for asset in plan['assets']:
        if digest(asset['path']) != asset['sha256']:
            raise ValueError('Pinned asset hash mismatch: '+asset['path'])
    if output.exists():
        raise FileExistsError('Refusing existing diagnostic output')
    control.mkdir(parents=True, exist_ok=False)
    state = dict(status='waiting_dependency' if dependency else 'starting', pid=os.getpid(),
                 gpu_uuid=job['gpu_uuid'],kind=kind,formal_training_ready=False,queue_wait_seconds=0)
    started = time.monotonic()
    launched = None
    def save(event):
        state['wall_seconds'] = time.monotonic()-started
        if launched is not None:
            state['run_seconds'] = time.monotonic()-launched
        atomic_json(control/'state.json', state)
        with (control/'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(event=event, **state))+'\n')
    try:
        if dependency:
            state['dependency_control'] = str(dependency_control)
            save('waiting_dependency')
            while True:
                path = dependency_control/'state.json'
                prior = json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
                state['queue_wait_seconds'] = time.monotonic()-started
                if prior is not None and prior.get('status') == 'completed' and prior.get('returncode') == 0:
                    break
                if prior is not None and prior.get('status') not in ('starting','running','waiting_dependency'):
                    state.update(status='stopped_by_dependency',dependency_status=prior.get('status'),
                        error='Dependency did not complete successfully; no child was started')
                    save('stopped_by_dependency')
                    return 2
                atomic_json(control/'state.json', dict(state,wall_seconds=time.monotonic()-started))
                time.sleep(2)
            # Evidence may have changed during dependency waiting.
            for asset in plan['assets']:
                if digest(asset['path']) != asset['sha256']:
                    raise ValueError('Pinned asset hash mismatch: '+asset['path'])
        if output.exists():
            raise FileExistsError('Refusing existing diagnostic output')
        launched = time.monotonic()
        state.update(status='starting',timing=timing(job))
        env = execution_env(plan, root)
        env['CUDA_VISIBLE_DEVICES'] = job['gpu_uuid']
        # Child admission independently holds the shared UUID lock. No parent GPU
        # lock is held or inherited, avoiding duplicate flock acquisition.
        save('launch_checked')
        with (control/'worker.log').open('x', encoding='utf-8') as log:
            process = subprocess.Popen(job['argv'], cwd=code, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            state.update(status='running', child_pid=process.pid)
            save('job_started')
            while process.poll() is None:
                atomic_json(control/'state.json', dict(state,wall_seconds=time.monotonic()-started,
                                                       run_seconds=time.monotonic()-launched))
                time.sleep(2)
            state['returncode'] = process.returncode
        if process.returncode != 0:
            raise RuntimeError('Diagnostic child exited with code '+str(process.returncode))
        status = json.loads((output/'status.json').read_text(encoding='utf-8'))
        manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
        if kind == 'frozen_scorer':
            validation = validate_scorer(plan,job,output,code,status,manifest)
        else:
            results = json.loads((output/'results.json').read_text(encoding='utf-8'))
            if (status.get('status') != 'completed' or status.get('formal_training_ready') is not False
                or status.get('groups') != job['expected_groups'] or len(results) != job['expected_groups']
                or manifest.get('optimizer_updates') != 0 or manifest.get('generated_tokens') != 0
                or manifest.get('formal_training_ready') is not False):
                raise RuntimeError('Incomplete or nonzero-update diagnostic result')
            if sum(row['gradient'] is not None for row in results) != job['expected_mixed_groups']:
                raise RuntimeError('Missing mixed-group gradient controls')
            if any(digest(p) != sha for p, sha in manifest['input_sha256'].items()):
                raise RuntimeError('Diagnostic input was modified')
            validation = dict(groups=len(results),generated_tokens=0,optimizer_updates=0,
                              peak_cuda_gib=status['peak_cuda_gib'])
        state.update(status='completed',validation=validation)
        save('job_completed')
        return 0
    except Exception as error:
        state.update(status='failed', error=str(error))
        save('job_failed')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--job', type=int, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    raise SystemExit(run(plan, args.job))
