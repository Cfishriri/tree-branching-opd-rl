import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig,get_peft_model

from w2s import hard_math_rl as module
from w2s.backend import Backend
from w2s.core import Ledger
from w2s.hard_math_probe import SmokeTokenizer
from w2s.rollout import Sample
from w2s.train import tiny_model


def model():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    value=get_peft_model(tiny_model().float(),LoraConfig(r=4,lora_alpha=8,lora_dropout=0.,
        target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    value.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    value.enable_input_require_grads()
    return value.eval()


def samples(value,ledger):
    draws=Backend(value,ledger,[],17).sample([1,3,4],4,8)
    return [Sample([1,3,4],d.tokens,0,d.logps,d.ended) for d in draws]


def test_real_update_preserves_sampling_denominator_and_base_weights():
    value=model(); ledger=Ledger(64); draws=samples(value,ledger)
    original=copy.deepcopy(draws)
    before={k:p.detach().clone() for k,p in value.named_parameters()}
    optimizer=torch.optim.AdamW([p for p in value.parameters() if p.requires_grad],lr=.01)
    result=module.checked_update(value,optimizer,draws,[0.,1.,0.,1.],ledger)
    assert result['updated'] and result['grad_norm']>0
    assert result['abs_logp_max']<1e-5 and result['active_clip_fraction']==0
    assert draws==original
    assert any(not torch.equal(before[k],p) for k,p in value.named_parameters() if p.requires_grad)
    assert all(torch.equal(before[k],p) for k,p in value.named_parameters() if not p.requires_grad)
    assert ledger.train_loss_tokens==32 and ledger.rollout_tokens==32


@pytest.mark.parametrize('reward',[0.,1.])
def test_constant_outcomes_kept_and_audited_without_update(reward):
    value=model(); ledger=Ledger(64); draws=samples(value,ledger)
    before={k:p.detach().clone() for k,p in value.named_parameters()}
    optimizer=torch.optim.AdamW([p for p in value.parameters() if p.requires_grad],lr=.01)
    result=module.checked_update(value,optimizer,draws,[reward]*4,ledger)
    assert not result['updated'] and result['reason']=='constant_rewards'
    assert result['audit_tokens']==32 and result['ratio_outside_fraction']==0
    assert ledger.train_forward_tokens>0 and ledger.train_loss_tokens==0
    assert all(torch.equal(before[k],p) for k,p in value.named_parameters())


def test_bad_behavior_probability_stops_before_optimizer_step():
    value=model(); ledger=Ledger(64); draws=samples(value,ledger)
    draws[-1].old_logps=[x-1 for x in draws[-1].old_logps]
    before={k:p.detach().clone() for k,p in value.named_parameters()}
    optimizer=torch.optim.AdamW([p for p in value.parameters() if p.requires_grad],lr=.01)
    with pytest.raises(FloatingPointError,match='ratio audit'):
        module.checked_update(value,optimizer,draws,[0.,1.,0.,1.],ledger)
    assert all(torch.equal(before[k],p) and p.grad is None for k,p in value.named_parameters())


def test_four_arms_smoke_exact_budget_independent_eval_and_nonzero_updates(tmp_path):
    final=[]
    for method in ('grpo','random','entropy','utility'):
        args=module.arguments(['--method',method,'--output',str(tmp_path/method),'--smoke'])
        status=module.run(args)
        assert status['status']=='completed' and status['rollout_tokens']==256
        assert status['updates']>0 and status['validation']['training_path_validated']
        assert status['validation']['probability_audit_passed']
        assert status['validation']['initial_clip_fraction']==0
        rows=list(csv.DictReader((args.output/'metrics.csv').open(encoding='utf-8')))
        assert [int(r['rollout_tokens']) for r in rows]==[0,128,256]
        assert all(int(r['total_generated_tokens'])==int(r['rollout_tokens'])+int(r['eval_tokens']) for r in rows)
        entries=[json.loads(s) for s in (args.output/'train.jsonl').read_text().splitlines()]
        assert entries[-1]['rollout_tokens']==256
        assert all(len(r['rewards'])==len(r['samples']) for r in entries)
        assert all(r['actor_group_weight']==1 for r in entries)
        assert all(len(s['old_logps'])==len(s['completion'])-s['train_start'] for r in entries for s in r['samples'])
        final.append(json.loads((args.output/'manifest.json').read_text()))
        with pytest.raises(FileExistsError): module.run(args)
    assert all(m['train_ids']==final[0]['train_ids'] and m['eval_ids']==final[0]['eval_ids'] for m in final)


def test_branch_group_has_one_fresh_parent_and_main_is_budgeted():
    value=model(); ledger=Ledger(256); backend=Backend(value,ledger,[],11)
    args=SimpleNamespace(method='entropy',max_new_tokens=16,smoke=True)
    draws,info=module.collect(backend,SmokeTokenizer(),[1,3,4],args,__import__('random').Random(3))
    assert len(draws)==4 and info['selected'] is not None
    assert ledger.rollout_tokens==len(info['main_tokens'])+sum(d.loss_tokens for d in draws)
    node=info['selected']
    assert all(d.completion[:node]==info['main_tokens'][:node] and d.train_start==node for d in draws)
    assert len({tuple(d.prompt+d.completion[:d.train_start]) for d in draws})==1


def test_native_progress_tracks_real_engine_without_changing_budget(tmp_path,monkeypatch):
    from w2s.process_progress import ProcessProgress
    args=module.arguments(['--method','grpo','--output',str(tmp_path/'run'),'--smoke'])
    titles=[]
    progress=ProcessProgress(args.method,args.total_tokens,setter=titles.append)
    monkeypatch.setattr(module,'ProcessProgress',lambda method,budget: progress)
    status=module.run(args)
    assert status['status']=='completed' and status['rollout_tokens']==256 and status['updates']>0
    assert titles[0]=='W2S:grpo load 0/256'
    assert titles.count('W2S:grpo 0/4')==3
    assert 'W2S:grpo 128/256' in titles
    assert 'W2S:grpo 256/256' in titles
    assert titles[-1]=='W2S:grpo done 256/256'
    manifest=json.loads((args.output/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['command_argv']==list(progress.original_argv)


def test_formal_run_cannot_skip_or_shrink_independent_evaluation(tmp_path):
    basic=['--method','grpo','--output',str(tmp_path/'run'),'--model','model','--data-manifest','data']
    with pytest.raises(SystemExit): module.arguments(basic+['--dev-limit','8'])
    with pytest.raises(SystemExit): module.arguments(basic+['--skip-final-test'])
    args=module.arguments(basic+['--preflight','--dev-limit','8','--skip-final-test'])
    assert args.preflight and args.dev_limit==8


def test_sealed_test_loader_checks_hash_original_split_and_exact_prompt(tmp_path):
    from w2s.data import MATH_REVISION
    rows=[dict(source_id='algebra/test/0',original_split='test',problem_sha256='x',
               problem='Question',answer=r'\boxed{1}')]
    source=tmp_path/'sealed_test.jsonl'
    source.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    path=tmp_path/'manifest.json'
    manifest=dict(revision=MATH_REVISION,partitions=dict(sealed_test=dict(
        file=source.name,sha256=module.sha(source),questions=1)))
    path.write_text(json.dumps(manifest),encoding='utf-8')
    seen=[]
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):
            seen.extend(messages); return [1,2,3]
    actual,_=module.sealed_examples(path,Tokenizer())
    assert actual[0]['prompt']==[1,2,3]
    assert seen[0]['content']=='Solve the problem step by step. End with one final \\boxed{answer}. Use a single exact real constant; write fractions as integer ratios.'
    source.write_text(source.read_text()+' ',encoding='utf-8')
    with pytest.raises(ValueError,match='hash'): module.sealed_examples(path,Tokenizer())


def test_scorer_actor_cap_and_label_pool_must_match(tmp_path):
    actor=tmp_path/'actor'
    source=dict(actor_model_path=str(actor),response_cap=2048,excluded_question_ids=['label/question'])
    (tmp_path/'scorer.json').write_text(json.dumps(source),encoding='utf-8')
    module.check_scorer_identity(tmp_path,actor,2048,[dict(id='actor/question')])
    with pytest.raises(ValueError,match='overlaps'):
        module.check_scorer_identity(tmp_path,actor,2048,[dict(id='label/question')])
    with pytest.raises(ValueError,match='overlaps'):
        module.check_scorer_identity(tmp_path,actor,2048,[],[dict(id='label/question')])
    with pytest.raises(ValueError,match='identity'):
        module.check_scorer_identity(tmp_path,tmp_path/'other',2048,[])
    with pytest.raises(ValueError,match='cap'):
        module.check_scorer_identity(tmp_path,actor,1024,[])


def test_scorer_token_ids_must_have_identical_meaning():
    class Tokenizer:
        all_special_ids=[1,2]
        bos_token_id=1
        eos_token_id=2
        pad_token_id=2
        def get_vocab(self): return {'bos':1,'eos':2,'value':3}
    actor=Tokenizer(); scorer=Tokenizer()
    module.check_tokenizer_identity(actor,scorer)
    scorer.get_vocab=lambda: {'bos':1,'eos':2,'different':3}
    with pytest.raises(ValueError,match='vocabulary'):
        module.check_tokenizer_identity(actor,scorer)
    scorer=Tokenizer(); scorer.pad_token_id=1
    with pytest.raises(ValueError,match='special token'):
        module.check_tokenizer_identity(actor,scorer)


def test_verifier_failure_retains_entire_pending_evaluation_batch(tmp_path,monkeypatch):
    args=module.arguments(['--method','grpo','--output',str(tmp_path/'run'),'--smoke'])
    args.smoke=False
    args.data_manifest=tmp_path/'data.json'
    args.data_manifest.write_text('{}',encoding='utf-8')
    examples=[dict(id=f'question/{i}',prompt=[1,3,4],answer='#### 1') for i in range(2)]
    monkeypatch.setattr(module,'load',lambda _: (model(),None,SmokeTokenizer(),[],
        [dict(id='training',prompt=[1,3,4],answer='#### 1')],examples,dict(contract='A')))
    def fail(*args): raise RuntimeError('synthetic verifier failure')
    monkeypatch.setattr(module,'verify_rational',fail)
    with pytest.raises(RuntimeError,match='synthetic verifier failure'):
        module.run(args)
    pending=json.loads((args.output/'pending_eval_batch.json').read_text())
    assert pending['filename']=='eval.jsonl' and pending['rollout_tokens']==0
    assert [s['example_id'] for s in pending['samples']]==['question/0','question/1']
    assert all(s['tokens'] for s in pending['samples'])
    assert json.loads((args.output/'status.json').read_text())['status']=='failed'


@pytest.mark.parametrize('prediction,expected_status,expected_reward',[
    (r'\boxed{2\sqrt{2}}','correct',1.),
    (r'\boxed{3}','incorrect',0.),
    (r'\boxed{x}','format_invalid',0.),
])
def test_non_smoke_run_serializes_real_symbolic_reward(tmp_path,monkeypatch,
        prediction,expected_status,expected_reward):
    args=module.arguments(['--method','grpo','--output',str(tmp_path/'run'),'--smoke'])
    args.smoke=False
    args.preflight=True
    args.skip_final_test=True
    args.total_tokens=32
    args.eval_every_tokens=16
    args.max_new_tokens=args.eval_max_new_tokens=4
    args.data_manifest=tmp_path/'data.json'
    args.data_manifest.write_text('{}',encoding='utf-8')
    class Tokenizer(SmokeTokenizer):
        def decode(self,tokens,**kwargs): return prediction
    gold=r'\boxed{\sqrt{8}}'
    evaluation=[dict(id=f'dev/{i}',prompt=[1,3,4],answer=gold) for i in range(2)]
    training=[dict(id='train/0',prompt=[1,3,4],answer=gold)]
    monkeypatch.setattr(module,'load',lambda _: (model(),None,Tokenizer(),[],
        training,evaluation,dict(contract='B')))
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda: 0)
    status=module.run(args)
    assert status['status']=='completed' and status['rollout_tokens']==32
    assert status['validation']['probability_audit_passed']
    rows=[json.loads(line) for line in (args.output/'eval.jsonl').read_text().splitlines()]
    assert len(rows)==6
    assert all(r['verification']['status']==expected_status for r in rows)
    assert all(r['verification']['reward']==expected_reward for r in rows)
    groups=[json.loads(line) for line in (args.output/'train.jsonl').read_text().splitlines()]
    assert len(groups)==2 and all(r['rewards']==[expected_reward]*4 for r in groups)
    assert all(r['verification'][0]['status']==expected_status for r in groups)
    pending=json.loads((args.output/'pending_eval_batch.json').read_text())
    assert len(pending['samples'])==2 and all(r['tokens'] for r in pending['samples'])
