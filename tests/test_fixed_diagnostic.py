import json
from pathlib import Path
import sys

import pytest

from scripts.run_fixed_diagnostic import run
from w2s.gate_queue import digest


def fixture(tmp_path, child):
    root = tmp_path
    code = root/'release'
    code.mkdir()
    output = root/'run/output'
    plan = dict(working_dir=str(root), code_dir=str(code), run_dir=str(root/'run'),
        assets=[], jobs=[dict(gpu_uuid='GPU-test', output=str(output),
            control=str(root/'run/control'), argv=[sys.executable, '-c', child],
            expected_groups=1, expected_mixed_groups=1)])
    return plan, output


def test_actual_child_exit_failure_is_preserved(tmp_path):
    plan, output = fixture(tmp_path, 'raise SystemExit(7)')
    with pytest.raises(RuntimeError, match='code 7'):
        run(plan, 0, local_test=True)
    state = json.loads((tmp_path/'run/control/state.json').read_text(encoding='utf-8'))
    assert state['status'] == 'failed' and state['returncode'] == 7
    assert state['formal_training_ready'] is False and not output.exists()


def test_success_receipt_and_repeated_dispatch_rejected(tmp_path):
    # The fixture child writes tiny result artifacts, exercising real dispatch.
    child = "import json,os; from pathlib import Path; p=Path(os.environ['OUT_TEST']); p.mkdir(); "
    child += "(p/'status.json').write_text(json.dumps(dict(status='completed',formal_training_ready=False,groups=1,peak_cuda_gib=0))); "
    child += "(p/'manifest.json').write_text(json.dumps(dict(formal_training_ready=False,optimizer_updates=0,generated_tokens=0,input_sha256={}))); "
    child += "(p/'results.json').write_text(json.dumps([dict(gradient={})]))"
    plan, output = fixture(tmp_path, child)
    import os
    prior = os.environ.get('OUT_TEST')
    os.environ['OUT_TEST'] = str(output)
    try:
        assert run(plan, 0, local_test=True) == 0
        state = json.loads((tmp_path/'run/control/state.json').read_text(encoding='utf-8'))
        assert state['returncode'] == 0 and state['status'] == 'completed'
        with pytest.raises(FileExistsError):
            run(plan, 0, local_test=True)
    finally:
        if prior is None:
            os.environ.pop('OUT_TEST', None)
        else:
            os.environ['OUT_TEST'] = prior


def test_hash_mismatch_before_child_dispatch(tmp_path):
    plan, _ = fixture(tmp_path, "raise RuntimeError('must not run')")
    asset = tmp_path/'asset'
    asset.write_text('data')
    plan['assets'] = [dict(path=str(asset), sha256='wrong')]
    with pytest.raises(ValueError, match='hash mismatch'):
        run(plan, 0, local_test=True)
    assert not (tmp_path/'run/control').exists()


def scorer_fixture(tmp_path):
    plan, output = fixture(tmp_path, '')
    code = Path(plan['code_dir'])
    (code/'w2s').mkdir()
    source = code/'w2s/frozen_math_scorer.py'
    source.write_text('pinned source',encoding='utf-8')
    input_path, model_path = tmp_path/'labels.json', tmp_path/'model.json'
    input_path.write_text('labels',encoding='utf-8')
    model_path.write_text('model',encoding='utf-8')
    plan['assets'] = [dict(path=str(p),sha256=digest(p)) for p in (source,input_path,model_path)]
    order = [dict(question_id=q,node=10) for q in ('q0','q1','q2')]
    heads = ('depth_only','frozen_prefix_and_depth')
    splits = {s:dict(question_ids=[q],questions=1,nodes=1)
        for s,q in zip(('train','validation','test'),('q0','q1','q2'))}
    metrics = dict(splits=splits,**{h:dict(test=dict(questions=1,nodes=1)) for h in heads})
    manifest = dict(formal_training_ready=False,scorer_generated_tokens=0,actor_optimizer_updates=0,
        input_sha256={str(input_path):digest(input_path)},model_sha256={str(model_path):digest(model_path)},
        source_sha256=digest(source),feature_order=order)
    status = dict(status='completed',formal_training_ready=False,generated_tokens=0,
        actor_optimizer_updates=0,nodes=3,peak_cuda_gib=0)
    predictions = [dict(head=h,question_id=q,node=10,split=s)
        for h in heads for s,q in zip(('train','validation','test'),('q0','q1','q2'))]
    child = "import json,torch; from pathlib import Path; p=Path("+repr(str(output))+"); p.mkdir(); "
    for name,data in [('status',status),('manifest',manifest),('metrics',metrics)]:
        child += "(p/"+repr(name+'.json')+").write_text("+repr(json.dumps(data))+",encoding='utf-8'); "
    child += "(p/'predictions.jsonl').write_text("+repr('\n'.join(map(json.dumps,predictions)))+",encoding='utf-8'); "
    child += "torch.save(dict(hidden=torch.zeros(3,2),heads={h:{} for h in "+repr(heads)+"}),p/'features_and_heads.pt')"
    plan['jobs'][0].update(kind='frozen_scorer',expected_nodes=3,expected_questions=3,
        argv=[sys.executable,'-c',child])
    return plan,output


def test_frozen_scorer_real_dispatch_and_coverage(tmp_path):
    plan, output = scorer_fixture(tmp_path)
    assert run(plan,0,local_test=True) == 0
    state = json.loads((output.parent/'control/state.json').read_text(encoding='utf-8'))
    assert state['status'] == 'completed' and state['returncode'] == 0
    assert state['validation']['nodes'] == 3 and state['validation']['development_only']
    assert state['queue_wait_seconds'] == 0 and state['run_seconds'] > 0


def test_frozen_scorer_refuses_incomplete_predictions(tmp_path):
    plan, output = scorer_fixture(tmp_path)
    plan['jobs'][0]['argv'][2] += "; (p/'predictions.jsonl').write_text('',encoding='utf-8')"
    with pytest.raises(RuntimeError,match='prediction coverage'):
        run(plan,0,local_test=True)
    state = json.loads((output.parent/'control/state.json').read_text(encoding='utf-8'))
    assert state['status'] == 'failed' and state['returncode'] == 0


def test_failed_dependency_stops_without_dispatch(tmp_path):
    plan, output = scorer_fixture(tmp_path)
    dependency = tmp_path/'runs/prior/control'
    dependency.mkdir(parents=True)
    (dependency/'state.json').write_text(json.dumps(dict(status='failed',returncode=7)),encoding='utf-8')
    plan['jobs'][0]['dependency'] = dict(control=str(dependency))
    assert run(plan,0,local_test=True) == 2
    state = json.loads((output.parent/'control/state.json').read_text(encoding='utf-8'))
    assert state['status'] == 'stopped_by_dependency' and 'child_pid' not in state
    assert not output.exists() and 'timing' not in state


def test_successful_dependency_allows_dispatch(tmp_path):
    plan, output = scorer_fixture(tmp_path)
    dependency = tmp_path/'runs/prior/control'
    dependency.mkdir(parents=True)
    (dependency/'state.json').write_text(json.dumps(dict(status='completed',returncode=0)),encoding='utf-8')
    plan['jobs'][0]['dependency'] = dict(control=str(dependency))
    assert run(plan,0,local_test=True) == 0
    state = json.loads((output.parent/'control/state.json').read_text(encoding='utf-8'))
    assert state['queue_wait_seconds'] >= 0 and state['run_seconds'] > 0
    assert state['timing']['queue_wait_included'] is False


def test_dependency_path_must_stay_in_project_runs(tmp_path):
    plan, output = scorer_fixture(tmp_path)
    plan['jobs'][0]['dependency'] = dict(control=str(tmp_path.parent/'other_project'))
    with pytest.raises(ValueError,match='escapes'):
        run(plan,0,local_test=True)
    assert not output.exists()
