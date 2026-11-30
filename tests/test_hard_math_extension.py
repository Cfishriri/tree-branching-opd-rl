from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from w2s.core import Ledger
from w2s.hard_math_extension import adjudicate, boundary_eligible, checked_records
from w2s.hard_math_merge import digest
from w2s.hard_math_probe import probe_summary


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def row(index, mixed_nodes):
    branches = []
    for i, node in enumerate((2, 4)):
        rewards = [1., 0., 1., 0.] if i < mixed_nodes else [1.] * 4
        branches.append(dict(node=node, selection_probability=1., suffix_tokens=[[1, 2]] * 4,
            cached_logps=[[-.1, -.2]] * 4, ended=[True] * 4, rewards=rewards,
            verification_states=['correct' if v else 'incorrect' for v in rewards], mixed=int(i < mixed_nodes)))
    return dict(example_id=f'q/{index}', main_tokens=[1] * 8, main_cached_logps=[-.1] * 8,
        main_ended=True, verification=dict(status='correct', reward=1.),
        candidates=[dict(node=2), dict(node=4)], branches=branches)


@pytest.fixture
def setup(tmp_path):
    data = tmp_path / 'data.json'
    assets = {}
    for name, offset in [('g2', 0), ('g2_reserve', 128)]:
        path = tmp_path / (name + '.jsonl')
        path.write_text(''.join(json.dumps(dict(source_id=f'q/{i}', original_split='train',
            problem_sha256=f'{i:064x}')) + '\n' for i in range(offset, offset + 128)), encoding='utf-8')
        assets[name] = dict(file=path.name, sha256=digest(path), questions=128)
    write(data, dict(partitions=assets))
    common = dict(stage='g2', smoke=False, seed=20261125, response_cap=2048,
        candidate_version='step_gap32_v1', data_manifest_sha256=digest(data),
        shard_count=2, seed_protocol='question_sha256_v1', source_sha256={'hard_math_probe.py': 'a' * 64},
        optimizer_updates=0)
    paths, original_jobs, extension_jobs = [], [], []
    prior = tmp_path / 'prior'
    prior.mkdir()
    initial = [row(i, 2 if i < 7 else int(i < 31)) for i in range(128)]
    def save(path, partition, rows, index=None):
        ids = [f'q/{i}' for i in range(0 if partition == 'g2' else 128, 128 if partition == 'g2' else 256)]
        manifest = dict(common, partition=partition, all_question_ids=ids,
            question_ids=[r['example_id'] for r in rows], generated_tokens=24 * len(rows),
            ledger=asdict(Ledger(len(rows) * 2048 * 9, rollout_tokens=24 * len(rows))))
        summary, failures = probe_summary(rows, 'g2')
        if index is not None:
            manifest['shard_index'] = index
            failures += ['debug_or_extension_requires_separate_predeclared_adjudication', 'partial_shard_requires_merge']
        write(path / 'manifest.json', manifest)
        write(path / 'status.json', dict(status='completed', stage='g2', gate_passed=not failures,
            gate_failures=failures, summary=summary, generated_tokens=24 * len(rows),
            questions=len(rows), wall_seconds=1., peak_cuda_gib=28.))
        (path / 'questions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    save(prior, 'g2', initial)
    def job(index, partition, output):
        return dict(kind='g2_probe', output=str(output), argv=['python', '-m', 'w2s.hard_math_probe',
            '--stage', 'g2', '--partition', partition, '--shard-index', str(index), '--shard-count', '2',
            '--model', '/model/14b', '--max-new-tokens', '2048', '--seed', '20261125',
            '--data-manifest', str(data), '--output', str(output)])
    for index in range(2):
        path = tmp_path / f'reserve{index}'
        path.mkdir()
        save(path, 'g2_reserve', [row(i, 1) for i in range(128 + index, 256, 2)], index)
        paths.append(path)
        original_jobs.append(job(index, 'g2', tmp_path / f'old{index}'))
        extension_jobs.append(job(index, 'g2_reserve', path))
    plan = dict(code_dir='/release/v1', python='/python', working_dir='/root/blockdata/w2s_mvp',
        server={'profile': 'old'}, assets=[dict(role='model', path='/model/14b/weights', sha256='b'*64, bytes=4)])
    original_plan, extension_plan = tmp_path/'original.json', tmp_path/'extension.json'
    for index, (plan_path, jobs, status) in enumerate([(original_plan, original_jobs, 'stopped_by_gate'),
            (extension_plan, extension_jobs, 'awaiting_extension_adjudication')]):
        run_dir = tmp_path / ('run' + str(index))
        state_dir = run_dir / 'queue'
        state_dir.mkdir(parents=True)
        write(plan_path, dict(plan, jobs=jobs, run_dir=str(run_dir), state_dir=str(state_dir)))
        write(state_dir / 'state.json', dict(status=status, pid=100 + index,
            merge_output=str(prior), jobs=[dict(job, status='completed', returncode=0,
                pid=1000 + 2 * index + shard) for shard, job in enumerate(jobs)]))
        write(run_dir / 'launch.json', dict(submitted_pid=100 + index, manifest_sha256=digest(plan_path)))
    return dict(prior=prior, shards=paths, data_manifest=data, original_plan=original_plan,
                extension_plan=extension_plan, output=tmp_path/'adjudicated')


def test_one_extension_recomputes_256_and_preserves_initial_failure(setup):
    before = (setup['prior'] / 'status.json').read_bytes()
    result = adjudicate(**setup)
    assert result['questions'] == 256 and result['status'] == 'completed'
    assert result['gate_passed'] is True and result['formal_training_ready'] is False
    assert result['generated_tokens'] == 256 * 24
    assert (setup['prior'] / 'status.json').read_bytes() == before
    manifest = read(setup['output'] / 'manifest.json')
    assert manifest['max_predeclared_questions'] == 256 and manifest['optimizer_updates'] == 0
    assert manifest['question_ids'] == [f'q/{i}' for i in range(256)]
    with pytest.raises(ValueError, match='not eligible'):
        boundary_eligible(setup['output'], setup['data_manifest'])


@pytest.mark.parametrize('problem', ['prior_gate', 'source', 'overlap', 'ledger', 'missing_shard',
    'duplicate_index', 'changed_model', 'changed_code', 'wrong_partition', 'bad_summary', 'nonfinite'])
def test_invalid_evidence_fails_closed(setup, problem):
    if problem == 'prior_gate':
        path = setup['prior'] / 'status.json'
        value = read(path); value['gate_failures'].append('unresolved_verifier_result'); write(path, value)
    elif problem in ('changed_model', 'changed_code', 'wrong_partition'):
        path = setup['extension_plan']; value = read(path)
        if problem == 'changed_model': value['assets'][0]['sha256'] = 'c' * 64
        elif problem == 'changed_code': value['code_dir'] = '/release/other'
        else: value['jobs'][0]['argv'][value['jobs'][0]['argv'].index('--partition') + 1] = 'g2'
        write(path, value)
    elif problem == 'missing_shard':
        setup['shards'].pop()
    elif problem in ('source', 'overlap', 'ledger', 'duplicate_index'):
        path = setup['shards'][1] / 'manifest.json'; value = read(path)
        if problem == 'source': value['source_sha256']['hard_math_probe.py'] = 'd' * 64
        elif problem == 'overlap': value['question_ids'][0] = 'q/0'
        elif problem == 'ledger': value['ledger']['rollout_tokens'] += 1
        else: value['shard_index'] = 0
        write(path, value)
    elif problem == 'bad_summary':
        path = setup['shards'][0] / 'status.json'; value = read(path); value['summary']['main_accuracy'] = 0; write(path, value)
    else:
        path = setup['shards'][0] / 'questions.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['main_cached_logps'][0] = float('nan')
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    with pytest.raises(ValueError):
        adjudicate(**setup)
    assert read(setup['output'] / 'status.json')['status'] == 'failed'


def test_existing_output_is_preserved(setup):
    setup['output'].mkdir()
    marker = setup['output'] / 'marker'
    marker.write_text('preserve')
    with pytest.raises(FileExistsError): adjudicate(**setup)
    assert marker.read_text() == 'preserve'


def test_boundary_interval_must_actually_cross_point_threshold(setup):
    path = setup['prior']
    rows = [row(i, int(i < 21)) for i in range(128)]
    summary, failures = probe_summary(rows, 'g2')
    assert failures == ['question_macro_mixed_rate'] and summary['mixed_cluster95'][1] < .15
    status = read(path / 'status.json')
    status.update(summary=summary, gate_failures=failures)
    write(path / 'status.json', status)
    (path / 'questions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    with pytest.raises(ValueError, match='does not cross'):
        boundary_eligible(path, setup['data_manifest'])


@pytest.mark.parametrize('which', ['original_plan', 'extension_plan'])
@pytest.mark.parametrize('problem', ['nonzero_exit', 'boolean_exit', 'missing_exit', 'running',
    'wrong_phase', 'output', 'argv', 'duplicate_pid', 'supervisor_pid', 'receipt_pid', 'receipt_hash'])
def test_actual_child_exit_and_launch_binding_are_required(setup, which, problem):
    plan = read(setup[which])
    state_path = Path(plan['state_dir']) / 'state.json'
    state = read(state_path)
    if problem in ('receipt_pid', 'receipt_hash'):
        launch_path = Path(plan['run_dir']) / 'launch.json'
        launch = read(launch_path)
        launch['submitted_pid' if problem == 'receipt_pid' else 'manifest_sha256'] = -1
        write(launch_path, launch)
    else:
        if problem == 'nonzero_exit': state['jobs'][0]['returncode'] = 7
        elif problem == 'boolean_exit': state['jobs'][0]['returncode'] = False
        elif problem == 'missing_exit': del state['jobs'][0]['returncode']
        elif problem == 'running': state['jobs'][0]['status'] = 'running'
        elif problem == 'wrong_phase': state['status'] = 'completed'
        elif problem == 'output': state['jobs'][0]['output'] = str(setup['output'])
        elif problem == 'argv': state['jobs'][0]['argv'][0] = '/different/python'
        elif problem == 'duplicate_pid': state['jobs'][1]['pid'] = state['jobs'][0]['pid']
        else: state['jobs'][0]['pid'] = state['pid']
        write(state_path, state)
    with pytest.raises(ValueError):
        adjudicate(**setup)
    assert read(setup['output'] / 'status.json')['status'] == 'failed'


def test_real_tiny_frozen_sampling_forward_counters_are_accepted_and_preserved(setup, tmp_path):
    from w2s.hard_math_probe import run
    measured = []
    for index, count in [(0, 1), (0, 2), (1, 2)]:
        path = tmp_path / f'tiny_{count}_{index}'
        state = run(SimpleNamespace(stage='g2', partition=None, output=path, smoke=True,
            seed=19, shard_index=index, shard_count=count, wait_for_g1_state=None))
        manifest = read(path / 'manifest.json')
        rows = checked_records(path, manifest, state, manifest['question_ids'])
        assert len(rows) == state['questions']
        assert manifest['ledger']['strong_forward_tokens'] > 0
        assert manifest['ledger']['train_forward_tokens'] == manifest['ledger']['train_loss_tokens'] == 0
        measured.append(manifest['ledger']['strong_forward_tokens'])
    # Replicate the measured frozen generation workload 32 times per block.
    values = [32 * value for value in measured]
    for path, value in zip([setup['prior'], *setup['shards']], values):
        manifest = read(path / 'manifest.json')
        manifest['ledger']['strong_forward_tokens'] = value
        write(path / 'manifest.json', manifest)
    state = adjudicate(**setup)
    assert state['status'] == 'completed' and state['generated_tokens'] == 256 * 24
    ledger = read(setup['output'] / 'manifest.json')['ledger']
    assert ledger['strong_forward_tokens'] == sum(values) > 0
    assert ledger['rollout_tokens'] == 256 * 24
    assert ledger['limit'] == 256 * 2048 * 9
    assert all(ledger[k] == 0 for k in ('eval_tokens', 'weak_forward_tokens',
                                       'train_forward_tokens', 'train_loss_tokens'))


@pytest.mark.parametrize('field,value', [('strong_forward_tokens', -1), ('strong_forward_tokens', True),
    ('strong_forward_tokens', 1.5), ('eval_tokens', 1), ('weak_forward_tokens', 1),
    ('train_forward_tokens', 1), ('train_loss_tokens', 1)])
def test_only_nonnegative_generation_forward_work_is_allowed(setup, field, value):
    path = setup['prior'] / 'manifest.json'
    manifest = read(path)
    manifest['ledger'][field] = value
    write(path, manifest)
    with pytest.raises(ValueError):
        adjudicate(**setup)
    assert read(setup['output'] / 'status.json')['status'] == 'failed'
