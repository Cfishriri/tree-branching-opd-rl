import csv
import json

import pytest

from w2s import hard_math_rl_plot as module


@pytest.fixture
def make_run(tmp_path):
    def make(name='grpo',**options):
        path=tmp_path/name; path.mkdir()
        args=dict(method=name,seed=17,total_tokens=8,max_new_tokens=2048,
            scorer_head='utility_unweighted',output=str(path),preflight=False)
        args.update(options)
        ledger=dict(rollout_tokens=8,eval_tokens=7)
        manifest=dict(args=args,kind='math_scalar_development_rl',generated_tokens=8,
            ledger=ledger,eval_ids=list(range(256)),train_ids=['train1'])
        for file,data in [('manifest.json',manifest),('status.json',dict(status='completed',
                rollout_tokens=8,ledger=ledger)),('final_test.json',dict(accuracy=.99,generated_tokens=3))]:
            (path/file).write_text(json.dumps(data),encoding='utf-8')
        with (path/'metrics.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=['rollout_tokens','eval_tokens',
                'total_generated_tokens','accuracy','wall_seconds'])
            writer.writeheader()
            writer.writerow(dict(rollout_tokens=0,eval_tokens=1,total_generated_tokens=1,accuracy=.5,wall_seconds=1))
            writer.writerow(dict(rollout_tokens=8,eval_tokens=4,total_generated_tokens=12,accuracy=.75,wall_seconds=2))
        return path
    return make


def change(path,file,**values):
    source=path/file; data=json.loads(source.read_text(encoding='utf-8'))
    data.update(values); source.write_text(json.dumps(data),encoding='utf-8')


def test_actual_three_curves_and_independent_test_summary(make_run):
    path=make_run(); output=module.plot(path)
    assert len(list(output.glob('*.png')))==3 and len(list(output.glob('*.svg')))==3
    svg=(output/'accuracy_vs_rollout_tokens.svg').read_text(encoding='utf-8')
    assert 'Development accuracy (n=256)' in svg and 'sealed' not in svg
    dev=json.loads((output/'development_summary.json').read_text())
    final=json.loads((output/'final_test_summary.json').read_text())
    assert dev[0]['final_checkpoint']['accuracy']=='0.75'
    assert final[0]['sealed_test']['accuracy']==.99


def test_batch_excludes_engineering_and_control_receipts(make_run,tmp_path):
    first=make_run(); make_run('random')
    preflight=make_run('preflight'); source=json.loads((preflight/'manifest.json').read_text())
    source['args']['preflight']=True; change(preflight,'manifest.json',**source)
    control=tmp_path/'train_control'; control.mkdir(); (control/'metrics.csv').write_text('not metrics')
    assert len(module.read_runs(tmp_path,batch=True))==2
    assert module.plot(tmp_path,batch=True)==tmp_path/'plots'
    with pytest.raises(ValueError,match='Engineering preflight'):module.read_runs(preflight)


@pytest.mark.parametrize('file,values,message',[
    ('status.json',dict(status='running'),'Incomplete run'),
    ('status.json',dict(rollout_tokens=7),'training budget'),
    ('final_test.json',dict(generated_tokens=4),'ledger differs')])
def test_bad_completion_or_ledger_refuses_comparison(make_run,file,values,message):
    path=make_run(); change(path,file,**values)
    with pytest.raises(ValueError,match=message):module.read_runs(path)


def test_batch_refuses_incomparable_settings(make_run,tmp_path):
    make_run(); make_run('random',max_new_tokens=4096)
    with pytest.raises(ValueError,match='Incomparable experiment'):module.read_runs(tmp_path,batch=True)
