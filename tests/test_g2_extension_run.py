import json
from pathlib import Path

import pytest

from scripts import g2_extension_run
from scripts.prepare_hard_math_queue import prepare
from w2s.gate_queue import atomic_json, digest, queue_lock
from w2s import gate_queue


@pytest.fixture
def setup(tmp_path):
    prior = tmp_path / 'runs/prior/merged'
    prior.mkdir(parents=True)
    atomic_json(prior / 'status.json', dict(status='completed', gate_passed=False,
        gate_failures=['question_macro_mixed_rate'], questions=128,
        summary=dict(mixed_cluster95=[.1015625, .19921875])))
    report = tmp_path / 'g0.json'
    atomic_json(report, dict(status='passed', scope='linux_server_frozen_probes_only'))
    asset = tmp_path / 'asset'
    asset.write_text('fixture')
    child = tmp_path / 'child.py'
    child.write_text('''import json,os,pathlib,sys,time
p=pathlib.Path(sys.argv[1]);p.mkdir()
def save(value):
 q=p/'status.tmp';q.write_text(json.dumps(value));q.replace(p/'status.json')
value=dict(status='running',questions=0,generated_tokens=0,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
 inherited=[k for k in os.environ if k.startswith('W2S_QUEUE_')])
save(value)
if sys.argv[2]=='fail': raise SystemExit(7)
if sys.argv[2]=='stop':
 pathlib.Path(sys.argv[3]).touch()
 time.sleep(10)
time.sleep(.03)
value.update(status='completed',questions=64,generated_tokens=64,gate_passed=False,
 gate_failures=['debug_or_extension_requires_separate_predeclared_adjudication','partial_shard_requires_merge'])
save(value)
''', encoding='utf-8')
    jobs = [dict(name='shard'+str(i), kind='g2_probe', output='shard'+str(i),
        argv=['{python}', str(child), '{output}', 'ok', '{run}/queue/STOP']) for i in range(2)]
    spec = dict(g0=dict(path=str(report)), jobs=jobs,
        assets=[dict(path=str(asset), sha256=digest(asset), role=r) for r in ('model','data')])
    path = prepare(spec, tmp_path, 'extension', local_test=True)
    plan = json.loads(path.read_text())
    plan.update(prior_merged=str(prior), prior_status_sha256=digest(prior/'status.json'),
        gpu_uuids=['GPU-abcd-0000','GPU-abcd-1111'])
    (tmp_path/'deployment/locks').mkdir(parents=True)
    return plan


def state(plan):
    return json.loads((Path(plan['state_dir'])/'state.json').read_text())


def test_real_two_cpu_workers_complete_without_claiming_gate(setup, monkeypatch):
    monkeypatch.setenv('W2S_QUEUE_HELD_GPU_LOCK','forged')
    assert g2_extension_run.run(setup, local_test=True, poll_seconds=.01) == 0
    result = state(setup)
    assert result['status'] == 'awaiting_extension_adjudication'
    assert result['formal_training_ready'] is False
    for index, job in enumerate(result['jobs']):
        payload = json.loads((Path(job['output'])/'status.json').read_text())
        assert job['status'] == 'completed' and job['returncode'] == 0
        assert payload['gpu'] == setup['gpu_uuids'][index]
        assert payload['inherited'] == [] and payload['gate_passed'] is False
        assert 'timing' in job


def test_failed_child_stops_without_retry(setup, monkeypatch):
    setup['jobs'][0]['argv'][-2] = 'fail'
    dispatched = []
    original = g2_extension_run.subprocess.Popen
    def popen(*args, **kwargs):
        dispatched.append(args[0][2])
        return original(*args, **kwargs)
    monkeypatch.setattr(g2_extension_run.subprocess,'Popen',popen)
    with pytest.raises(RuntimeError, match='failed; no retry'):
        g2_extension_run.run(setup, local_test=True, poll_seconds=.01)
    assert state(setup)['status'] == 'failed'
    assert len(dispatched) == 2 and len(set(dispatched)) == 2
    assert not (Path(setup['run_dir'])/'adjudicated').exists()


def test_stop_terminates_owned_children(setup):
    setup['jobs'][0]['argv'][-2] = 'stop'
    assert g2_extension_run.run(setup, local_test=True, poll_seconds=.01) == 0
    assert state(setup)['status'] == 'stopped'


def test_stop_between_dispatches_prevents_second_child(setup, monkeypatch):
    dispatched=[]
    original=g2_extension_run.subprocess.Popen
    def popen(*args, **kwargs):
        process=original(*args, **kwargs)
        dispatched.append(process)
        (Path(setup['state_dir'])/'STOP').touch()
        return process
    monkeypatch.setattr(g2_extension_run.subprocess,'Popen',popen)
    assert g2_extension_run.run(setup,local_test=True,poll_seconds=.01)==0
    assert state(setup)['status']=='stopped'
    assert len(dispatched)==1 and dispatched[0].poll() is not None
    assert not Path(setup['jobs'][1]['output']).exists()


@pytest.mark.parametrize('change',[
    lambda s:s.update(gate_passed=True),
    lambda s:s.update(gate_failures=['branch_truncation']),
    lambda s:s.update(questions=127),
    lambda s:s['summary'].update(mixed_cluster95=[.01,.14]),
    lambda s:s['summary'].update(mixed_cluster95=[.16,.20]),
])
def test_ineligible_trigger_never_dispatches(setup, change):
    prior = Path(setup['prior_merged'])/'status.json'
    status=json.loads(prior.read_text());change(status);atomic_json(prior,status)
    setup['prior_status_sha256']=digest(prior)
    with pytest.raises(ValueError, match='not eligible'):
        g2_extension_run.run(setup, local_test=True)
    assert not Path(setup['jobs'][0]['output']).exists()


def test_changed_original_evidence_is_rejected(setup):
    setup['prior_status_sha256']='0'*64
    with pytest.raises(ValueError, match='evidence changed'):
        g2_extension_run.run(setup, local_test=True)


def test_supervisor_lock_exclusion(setup):
    lock=queue_lock(Path(setup['working_dir'])/'deployment/locks/g2_boundary_extension.lock')
    assert lock is not None
    try:
        with pytest.raises(RuntimeError, match='owns the lock'):
            g2_extension_run.run(setup, local_test=True)
    finally:
        lock.close()
    assert not Path(setup['jobs'][0]['output']).exists()


def test_existing_output_is_not_overwritten(setup):
    output=Path(setup['jobs'][0]['output']);output.mkdir()
    keep=output/'keep';keep.write_text('preserved')
    with pytest.raises(FileExistsError):
        g2_extension_run.run(setup, local_test=True)
    assert keep.read_text()=='preserved'


def test_existing_queue_state_is_not_overwritten(setup):
    directory=Path(setup['state_dir']);directory.mkdir()
    keep=directory/'state.json';keep.write_text('{"preserved":true}')
    before=keep.read_bytes()
    with pytest.raises(FileExistsError):
        g2_extension_run.run(setup, local_test=True)
    assert keep.read_bytes()==before


@pytest.mark.parametrize('key',['--model','--data-manifest','--max-new-tokens','--seed'])
def test_production_original_sampler_settings_are_bound(setup, monkeypatch, key):
    for index,job in enumerate(setup['jobs']):
        job['argv']=['python','-m','w2s.hard_math_probe','--stage','g2',
            '--partition','g2_reserve','--shard-index',str(index),'--shard-count','2',
            '--model','weights','--data-manifest','math.json','--max-new-tokens','2048','--seed','20261125']
    original=json.loads(json.dumps(setup))
    original_path=Path(setup['working_dir'])/'runs/original_plan.json'
    atomic_json(original_path, original)
    setup.update(original_plan=str(original_path),original_plan_sha256=digest(original_path))
    setup['jobs'][0]['argv'][setup['jobs'][0]['argv'].index(key)+1]='changed'
    monkeypatch.setattr(gate_queue,'check_plan',lambda *a,**kw:Path(setup['working_dir']))
    with pytest.raises(ValueError, match='Original sampling setting changed'):
        g2_extension_run.run(setup)
    assert not Path(setup['jobs'][0]['output']).exists()
