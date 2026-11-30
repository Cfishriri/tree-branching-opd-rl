import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from w2s import frozen_math_scorer as module
from w2s.hard_math_probe import probe_summary
from w2s.train import tiny_model


def sample_records(count=20):
    return [dict(question_id=f'q/{q}',node=n,tokens=[1,3]+[4]*n,
        depth=[n/20.,float(n)],mixed=int((q+n)%3==0),suffix_cost=20-n,main_cost=15)
        for q in range(count) for n in [2,4]]


def test_split_is_question_disjoint_order_independent_and_label_blind():
    ids = [f'q/{q}' for q in range(20)]
    result = module.split_questions(ids,42)
    assert result == module.split_questions(ids[::-1],42)
    assert [sum(v==s for v in result.values()) for s in ['train','validation','test']] == [12,4,4]
    assert len(result) == 20
    with pytest.raises(ValueError,match='distinct'):
        module.split_questions(ids+ids[:1],42)


def test_real_tiny_frozen_features_batching_and_padding_preserve_prefixes():
    torch.set_num_threads(2)
    torch.manual_seed(23)
    model = tiny_model().model
    records = sample_records(10)
    before = {k:p.detach().clone() for k,p in model.named_parameters()}
    original = copy.deepcopy(records)
    serial,cost = module.representations(model,records,1)
    batched,batch_cost = module.representations(model,records,32)
    torch.testing.assert_close(serial,batched,atol=2e-6,rtol=2e-5)
    assert cost['scorer_forward_tokens'] == batch_cost['scorer_forward_tokens'] == sum(len(r['tokens']) for r in records)
    assert batch_cost['scorer_forward_slots'] >= batch_cost['scorer_forward_tokens']
    assert all(torch.equal(before[k],p) and p.grad is None and not p.requires_grad
               for k,p in model.named_parameters())
    assert records == original
    for indices in module.batches(records,16):
        assert max(len(records[i]['tokens']) for i in indices)*len(indices) <= 16 or len(indices)==1
    with pytest.raises(ValueError,match='positive'):
        list(module.batches(records,0))


def test_average_precision_ties_and_known_ranking():
    labels = torch.tensor([1.,0.,1.,0.],dtype=torch.float64)
    assert module.average_precision(torch.ones(4),labels) == pytest.approx(.5)
    assert module.average_precision(torch.tensor([.9,.1,.8,.2]),labels) == pytest.approx(1.)
    assert module.average_precision(torch.ones(4),torch.zeros(4)) is None


def test_heads_use_train_only_stats_and_preserve_test_predictions():
    torch.set_num_threads(2)
    records = sample_records()
    torch.manual_seed(17)
    hidden = torch.randn(len(records),4)
    metrics,heads,predictions = module.fit_and_evaluate(records,hidden,42)
    split = module.split_questions(sorted({r['question_id'] for r in records}),42)
    train = [i for i,r in enumerate(records) if split[r['question_id']]=='train']
    combined = torch.cat([hidden.double(),torch.tensor([r['depth'] for r in records]).double()],dim=1)
    torch.testing.assert_close(heads['frozen_prefix_and_depth']['mean'],combined[train].mean(0))
    assert len(predictions) == 2*len(records)
    assert metrics['random']['questions'] == 4
    assert metrics['frozen_prefix_and_depth']['test']['questions'] == 4
    assert len(metrics['frozen_prefix_and_depth']['test']['selected']) == 4
    changed = copy.deepcopy(records)
    for r in changed:
        if split[r['question_id']]=='test':
            r['mixed'] = 1-r['mixed']
    _,changed_heads,changed_predictions = module.fit_and_evaluate(changed,hidden,42)
    for name in heads:
        torch.testing.assert_close(heads[name]['weight'],changed_heads[name]['weight'],rtol=0,atol=0)
    assert [p['probability'] for p in predictions] == [p['probability'] for p in changed_predictions]


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


@pytest.fixture
def evidence(tmp_path,monkeypatch):
    runs = tmp_path/'runs'
    prior = runs/'original'/'merged'
    adjudicated = runs/'extension'/'adjudicated'
    data = tmp_path/'data'/'B_manifest.json'
    write(data,dict(partitions='fixture'))
    raw = []
    for i in range(256):
        rewards = [1.,0.,1.,1.] if i%2 else [1.]*4
        raw.append(dict(example_id=f'q/{i}',main_tokens=[3,4,5,6],main_cached_logps=[-.1]*4,
            main_ended=True,verification=dict(status='correct'),candidates=[dict(node=1)],
            branches=[dict(node=1,selection_probability=1.,suffix_tokens=[[7]]*4,cached_logps=[[-.1]]*4,
                rewards=rewards,ended=[True]*4,verification_states=['correct' if r else 'incorrect' for r in rewards],
                mixed=int(i%2))]))
    source_inputs = []
    for path,part in [(prior,raw[:128]),(runs/'extension'/'shard0',raw[128::2]),
                      (runs/'extension'/'shard1',raw[129::2])]:
        write(path/'status.json',dict(status='completed'))
        write(path/'manifest.json',dict(response_cap=2048))
        (path/'questions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in part),encoding='utf-8')
        source_inputs.append(dict(path=str(path),**{k+'_sha256':module.digest(path/(k+ext))
            for k,ext in [('manifest','.json'),('status','.json'),('questions','.jsonl')]}))
    write(prior.parent/'plan.json',dict(jobs=[dict(argv=['python','--model',str(tmp_path/'actor')])]))
    actual = sum(module.record_tokens(r,2048) for r in raw)
    summary,failures = probe_summary(raw,'g2')
    write(adjudicated/'status.json',dict(status='completed',questions=256,generated_tokens=actual,
        summary=summary,gate_failures=failures,gate_passed=not failures))
    write(adjudicated/'manifest.json',dict(stage='g2_boundary_extension',optimizer_updates=0,
        formal_training_ready=False,data_manifest_sha256=module.digest(data),prior=str(prior),
        **{'prior_'+k+'_sha256':source_inputs[0][k+'_sha256'] for k in ('manifest','status','questions')},
        reserve_inputs=source_inputs[1:],question_ids=[r['example_id'] for r in raw],
        generated_tokens=actual,ledger=dict(rollout_tokens=actual),
        original_plan_sha256=module.digest(prior.parent/'plan.json')))
    (adjudicated/'questions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in raw),encoding='utf-8')
    def load(_manifest,partition,_tokenizer):
        ii = range(128) if partition=='g2' else range(128,256)
        return [dict(id=f'q/{i}',prompt=[10,11],answer='DO NOT READ') for i in ii],{}
    monkeypatch.setattr(module,'load_math_partition',load)
    return adjudicated,data,raw


def test_checked_inputs_reconstruct_prefix_only_without_future_gold(evidence):
    labels,data,_ = evidence
    records,info = module.checked_inputs(labels,data,None)
    assert len(records) == 256
    assert records[0]['tokens'] == [10,11,3]
    assert records[0]['depth'][0] == 1/2048
    assert not any('answer' in r or 'main_tokens' in r for r in records)
    assert info['input_sha256'][str(labels/'questions.jsonl')] == module.digest(labels/'questions.jsonl')


def test_run_writes_predictions_zero_actor_updates_and_never_certifies_training(evidence,tmp_path,monkeypatch):
    from transformers import AutoModel,AutoTokenizer
    labels,data,_ = evidence
    torch.set_num_threads(2)
    model = tiny_model().model
    monkeypatch.setattr(model,'to',lambda *_args,**_kwargs:model)
    monkeypatch.setattr(AutoModel,'from_pretrained',lambda *_args,**_kwargs:model)
    tokenizer=SimpleNamespace(get_vocab=lambda:{'x':1},all_special_ids=[1])
    monkeypatch.setattr(AutoTokenizer,'from_pretrained',lambda *_args,**_kwargs:tokenizer)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:0)
    args=SimpleNamespace(labels=labels,data_manifest=data,model=tmp_path/'scorer',
        actor_model=tmp_path/'actor',output=tmp_path/'output',batch_tokens=32,seed=42)
    write(args.model/'config.json',dict(model_type='tiny_fixture'))
    original={p:p.read_bytes() for p in [labels/'questions.jsonl',data]}
    status=module.run(args)
    assert status['status']=='completed'
    assert status['formal_training_ready'] is False
    assert status['generated_tokens']==status['actor_optimizer_updates']==0
    manifest=module.read(args.output/'manifest.json')
    assert manifest['selection_score']=='predicted mixed probability only'
    assert manifest['actor_optimizer_updates']==manifest['scorer_generated_tokens']==0
    assert manifest['formal_training_ready'] is False
    predictions=[json.loads(s) for s in (args.output/'predictions.jsonl').read_text().splitlines()]
    assert len(predictions)==512
    assert (args.output/'features_and_heads.pt').is_file()
    assert all(p.read_bytes()==b for p,b in original.items())
    with pytest.raises(FileExistsError):
        module.run(args)


@pytest.mark.parametrize('mutation',['source','merged','incomplete','data'])
def test_bad_provenance_rejected_before_model_loading(evidence,mutation):
    labels,data,raw = evidence
    if mutation=='source':
        p=labels.parent/'shard0'/'questions.jsonl'
        p.write_text(p.read_text()+'\n')
    elif mutation=='merged':
        raw[0]['main_tokens'][2]=9
        (labels/'questions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in raw))
    elif mutation=='incomplete':
        s=module.read(labels/'status.json');s['status']='running';write(labels/'status.json',s)
    else:
        write(data,dict(modified=True))
    with pytest.raises(ValueError):
        module.checked_inputs(labels,data,None)
