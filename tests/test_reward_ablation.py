import json
import random
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model

from w2s import reward_ablation as module
from w2s.backend import Backend
from w2s.core import Ledger
from w2s.hard_math_probe import SmokeTokenizer
from w2s.hard_math_rl import checked_update
from w2s.rollout import Sample
from w2s.train import tiny_model


def tiny():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    model=get_peft_model(tiny_model().float(),LoraConfig(r=4,lora_alpha=8,lora_dropout=0.,
        target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    return model.eval()


def test_scored_displacement_equals_real_adam_and_restores_every_parameter():
    model=tiny();initial=module.snapshot(model)
    full={n:p.detach().clone() for n,p in model.named_parameters()}
    ledger=Ledger(64)
    draws=Backend(model,ledger,[],17).sample([1,3,4],4,8)
    samples=[Sample([1,3,4],d.tokens,0,d.logps,d.ended) for d in draws]
    reference={n:torch.ones_like(v) for n,v in initial.items()}
    stats=module.candidate_update(model,initial,reference,samples,[0,1,0,1],ledger,.001)
    assert stats['updated'] and stats['grad_norm']>0
    assert all(torch.equal(full[n],p) for n,p in model.named_parameters())
    optimizer=module.new_optimizer(model,.001)
    checked_update(model,optimizer,samples,[0,1,0,1],ledger)
    assert module.displacement_dot(model,initial,reference)==pytest.approx(stats['phi'],abs=1e-12)
    negative={n:-v for n,v in reference.items()}
    assert module.displacement_dot(model,initial,negative)==pytest.approx(-stats['phi'],abs=1e-12)
    module.restore(model,initial)
    for reward in (0,1):
        s=module.candidate_update(model,initial,reference,samples,[reward]*4,ledger,.001)
        assert not s['updated'] and s['phi']==0 and s['grad_norm']==0


def test_fixed_additive_weights_and_cost_have_expected_direction():
    record=dict(phi=-2.,grad_norm=4.,success_rate=.5,suffix_tokens=100)
    scales=dict(phi=2.,grad=4.,cost=100)
    assert module.score_record(record,scales,'proxy')==pytest.approx(-1.1)
    assert module.score_record(record,scales,'proxy_mixed')==pytest.approx(-.85)
    assert module.score_record(record,scales,'proxy_grad')==pytest.approx(-.85)
    assert module.score_record(record,scales,'proxy_both')==pytest.approx(-.6)
    assert module.score_record(dict(record,success_rate=1.),scales,'proxy_mixed')==pytest.approx(-1.1)
    assert module.score_record(dict(record,suffix_tokens=200),scales,'proxy')==-1.2
    assert module.scales_from([dict(record,phi=0.,grad_norm=0.)])['phi']>0
    assert module.choose([record,record],scales,'static_random',random.Random(7)) in (0,1)


def test_reference_gradient_has_reward_ascent_sign_and_zero_is_not_a_gate():
    model=tiny();initial=module.snapshot(model);ledger=Ledger(128)
    draws=Backend(model,ledger,[],19).sample([1,3,4],4,8)
    class FixedBackend:
        def sample(self,*args):return draws
    rewards=iter([0.,1.,0.,1.])
    ref,stats=module.reference_gradient(model,FixedBackend(),[dict(id='x',prompt=[1,3,4],answer='1')],
        8,lambda *args:dict(reward=next(rewards)),Ledger(0),lambda row:None)
    assert stats['informative'] and stats['norm']>0
    samples=[Sample([1,3,4],d.tokens,0,d.logps,d.ended) for d in draws]
    scored=module.candidate_update(model,initial,ref,samples,[0.,1.,0.,1.],Ledger(0),.001)
    assert scored['phi']>0
    zero,stats=module.reference_gradient(model,FixedBackend(),[dict(id='x',prompt=[1,3,4],answer='1')],
        8,lambda *args:dict(reward=1.),Ledger(0),lambda row:None)
    assert not stats['informative'] and stats['norm']==0
    assert all(torch.count_nonzero(v)==0 for v in zero.values())


def test_shared_prefix_is_charged_once_but_all_suffixes_are_charged():
    model=tiny();ledger=Ledger(1000)
    main,nodes,groups=module.collect_pool(Backend(model,ledger,[],11),SmokeTokenizer(),
        dict(prompt=[1,3,4]),16,True)
    assert len(nodes)==3
    assert ledger.rollout_tokens==len(main.tokens)+sum(s.loss_tokens for g in groups for s in g)
    for node,group in zip(nodes,groups):
        assert len({tuple(s.prompt+s.completion[:s.train_start]) for s in group})==1
        assert all(s.train_start==node for s in group)


def test_smoke_end_to_end_equal_budget_disjoint_data_no_overwrite(tmp_path):
    args=SimpleNamespace(output=tmp_path/'trial',smoke=True,model=None,data_manifest=None,
        blocks=2,calibration_blocks=1,reference_questions=2,eval_limit=2,
        max_new_tokens=16,eval_max_new_tokens=16,eval_batch_size=2,learning_rate=.001,seed=4)
    result=module.run(args)
    assert result['n_blocks']==2 and result['no_controller_training']
    assert len({r['charged_training_generated_tokens'] for r in result['per_arm'].values()})==1
    assert all(r['evaluation_questions']==4 for r in result['per_arm'].values())
    manifest=json.loads((args.output/'manifest.json').read_text())
    pools=[set(manifest[k]) for k in ('reference_ids','calibration_ids','validation_ids','eval_ids')]
    assert all(not a&b for i,a in enumerate(pools) for b in pools[i+1:])
    costs=result['costs']
    assert costs['actual_total_generated_tokens']==sum((costs['reference']['rollout_tokens'],
        costs['candidate_collection']['rollout_tokens'],costs['evaluation']['eval_tokens']))
    assert len((args.output/'samples.jsonl').read_text().splitlines())>10
    assert json.loads((args.output/'status.json').read_text())['status']=='completed'
    with pytest.raises(FileExistsError):module.run(args)
