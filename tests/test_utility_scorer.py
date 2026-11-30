import copy
import json
import math
from types import SimpleNamespace

import pytest
import torch

from w2s import utility_scorer as module
from w2s.core import Ledger
from w2s.train import tiny_model


def rows(count=20):
    result = []
    for q in range(count):
        for n in (2,4):
            p,u,w = module.targets([1]*((q+n)%5)+[0]*(4-(q+n)%5))
            result.append(dict(question_id=f'q{q}',node=n,depth=[n/20,math.log1p(n)],
                success_rate=p,utility=u,utility_weight=w,mixed=int(0<p<1)))
    return result


def test_targets_preserve_endpoint_nodes_and_midpoint_preference():
    actual = [module.targets([1]*k+[0]*(4-k)) for k in range(5)]
    assert [u for p,u,w in actual] == [0.,.75,1.,.75,0.]
    assert [w for p,u,w in actual] == [1.,1.75,2.,1.75,1.]
    with pytest.raises(ValueError):
        module.targets([0,0,0])
    with pytest.raises(ValueError):
        module.targets([1,.5,0,0])


def test_weighting_changes_utility_estimand_but_success_fit_is_unweighted():
    torch.set_num_threads(2)
    x = torch.zeros(5,1,dtype=torch.float64)
    p = torch.tensor([0.,.25,.5,.75,1.],dtype=torch.float64)
    utility = 4*p*(1-p)
    success = module.fit_head(x,p,1.)
    plain = module.fit_head(x,utility,1.)
    weighted = module.fit_head(x,utility,1.,1+utility)
    assert float(success(x).sigmoid().mean()) == pytest.approx(.5,abs=1e-5)
    assert float(plain(x).sigmoid().mean()) == pytest.approx(float(utility.mean()),abs=1e-5)
    assert float(weighted(x).sigmoid().mean()) == pytest.approx(
        float(((1+utility)*utility).sum()/(1+utility).sum()),abs=1e-5)
    assert float(weighted(x).sigmoid().mean()) > float(plain(x).sigmoid().mean())


def test_probability_head_unweighted_and_all_nodes_retained(monkeypatch):
    torch.set_num_threads(2)
    records = rows()
    torch.manual_seed(5)
    hidden = torch.randn(len(records),4)
    original = module.fit_head
    weights = []
    def observe(x,target,penalty,weight=None):
        weights.append(None if weight is None else weight.clone())
        return original(x,target,penalty,weight)
    monkeypatch.setattr(module,'fit_head',observe)
    heads,metrics,predictions = module.fit_and_evaluate(records,hidden,42)
    assert all(w is None for w in weights[:8])
    assert all(w is not None and float(w.min())>=1 for w in weights[8:12])
    assert all(w is None for w in weights[12:])
    assert len(predictions) == 4*len(records)
    assert sum(r['target_histogram']['0.0'] for r in metrics['splits'].values()) > 0
    assert metrics['p_success']['weighted'] is False
    assert 'branch_brier' in metrics['p_success']['test']
    changed = copy.deepcopy(records)
    split = module.split_questions(sorted({r['question_id'] for r in records}),42)
    train = [r for r in records if split[r['question_id']]=='train']
    assert metrics['train_prior_success']['training_prior'] == pytest.approx(
        sum(r['success_rate'] for r in train)/len(train))
    assert metrics['train_prior_utility']['training_prior'] == pytest.approx(
        sum(r['utility'] for r in train)/len(train))
    for r in changed:
        if split[r['question_id']]=='test':
            r['success_rate']=1-r['success_rate']
            r['utility']=1-r['utility']
            r['utility_weight']=1+r['utility']
    other,_,_ = module.fit_and_evaluate(changed,hidden,42)
    for name in heads:
        for field in ('weight','bias','mean','std'):
            torch.testing.assert_close(heads[name][field],other[name][field],rtol=0,atol=0)


def test_score_sees_only_current_prefix_and_counts_real_tokens():
    torch.set_num_threads(2)
    torch.manual_seed(19)
    model = tiny_model().model
    hidden_size = model.config.hidden_size+2
    head = dict(mean=torch.zeros(hidden_size,dtype=torch.float64),
        std=torch.ones(hidden_size,dtype=torch.float64),
        weight=torch.randn(1,hidden_size,dtype=torch.float64),bias=torch.zeros(1,dtype=torch.float64))
    scorer = module.UtilityScorer(model,head,20,batch_tokens=32)
    before = {k:p.clone() for k,p in model.named_parameters()}
    ledger = Ledger(100)
    main = SimpleNamespace(tokens=[5,4,3,8,9,1])
    scores = scorer.score([1,3],main,[dict(node=2),dict(node=4)],20,ledger)
    changed = SimpleNamespace(tokens=main.tokens[:4]+[15,14,13])
    assert scores == scorer.score([1,3],changed,[2,4],20,ledger)
    assert ledger.weak_forward_tokens == 2*((2+2)+(2+4))
    assert scorer.forward_slots >= scorer.forward_tokens
    assert all(torch.equal(before[k],p) and p.grad is None and not p.requires_grad
        for k,p in model.named_parameters())
    with pytest.raises(ValueError,match='cap'):
        scorer.score([1],main,[2],21,ledger)
    with pytest.raises(ValueError,match='inside'):
        scorer.score([1],main,[10],20,ledger)


def write(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload),encoding='utf-8')


def fixture(tmp_path):
    features,labels,model = (tmp_path/n for n in ('features','labels','model'))
    raw = [dict(example_id=f'q{q}',branches=[dict(node=n,rewards=
        [1]*((q+n)%5)+[0]*(4-(q+n)%5)) for n in (2,4)]) for q in range(20)]
    write(labels/'manifest.json',dict(generated_tokens=999))
    write(labels/'status.json',dict(status='completed'))
    (labels/'questions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in raw),encoding='utf-8')
    write(model/'config.json',dict(model_type='test'))
    manifest = dict(response_cap=20,actor_optimizer_updates=0,scorer_generated_tokens=0,formal_training_ready=False,
        input_sha256={str(p.resolve()):module.digest(p) for p in labels.iterdir()},
        model_sha256={str((model/'config.json').resolve()):module.digest(model/'config.json')},
        feature_order=[dict(question_id=r['example_id'],node=b['node']) for r in raw for b in r['branches']],
        args=dict(model=str(model)),actor_model_path=str(tmp_path/'actor'),
        original_question_ids=[r['example_id'] for r in raw],source_sha256='test-source',
        source_gate_passed=False,scorer_forward_tokens=12345)
    write(features/'manifest.json',manifest)
    write(features/'status.json',dict(status='completed',generated_tokens=0,actor_optimizer_updates=0,formal_training_ready=False))
    torch.manual_seed(2)
    torch.save(dict(hidden=torch.randn(40,4),heads={}),features/'features_and_heads.pt')
    return features,labels


def test_real_saved_features_fit_and_export_cpu_only(tmp_path):
    features,labels = fixture(tmp_path)
    args = SimpleNamespace(features=features,labels=labels,output=tmp_path/'output',seed=42)
    info = module.run(args)
    assert info['source_gate_passed'] is False
    assert info['label_generated_tokens']==999 and info['reused_feature_forward_tokens']==12345
    assert info['generated_tokens']==info['actor_optimizer_updates']==info['scorer_forward_tokens']==0
    status = module.read(args.output/'status.json')
    assert status['status']=='completed' and status['nodes']==40
    predictions = [json.loads(s) for s in (args.output/'predictions.jsonl').read_text().splitlines()]
    assert len(predictions)==160
    assert set(torch.load(args.output/'heads.pt',weights_only=True))==set(info['available_heads'])
    with pytest.raises(FileExistsError):
        module.run(args)


@pytest.mark.parametrize('target',['labels','features','model'])
def test_corrupted_provenance_rejected_before_fitting(tmp_path,target):
    features,labels = fixture(tmp_path)
    if target=='labels':
        (labels/'questions.jsonl').write_text('modified',encoding='utf-8')
    elif target=='model':
        (tmp_path/'model/config.json').write_text('modified',encoding='utf-8')
    else:
        manifest=module.read(features/'manifest.json');manifest['feature_order']=manifest['feature_order'][:-1]
        write(features/'manifest.json',manifest)
    with pytest.raises(ValueError):
        module.load_features(features,labels)
