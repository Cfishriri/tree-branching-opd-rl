"""FP32 on-policy four-sibling GRPO with exact generation budgets on MATH."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model

from .answers import verify_rational
from .backend import Backend
from .candidates import VERSION, step_candidates
from .core import Ledger, grpo_loss, probability_audit, relative_advantages
from .gpu_admission import PROJECT, admit_gpu
from .gpu_queue import atomic_json
from .hard_math_probe import SmokeTokenizer
from .process_progress import ProcessProgress
from .rollout import Sample
from .train import sequence_logps, tiny_model


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_scorer_identity(path,actor,cap,train,evaluation=()):
    info=json.loads((path/'scorer.json').read_text(encoding='utf-8'))
    if Path(info['actor_model_path']).resolve()!=actor.resolve() or info['response_cap']!=cap:
        raise ValueError('Scorer actor identity or response cap differs from policy')
    if {r['id'] for r in list(train)+list(evaluation)}&set(info['excluded_question_ids']):
        raise ValueError('Actor training or evaluation overlaps scorer label questions')
    return info


def check_tokenizer_identity(actor,scorer):
    if actor.get_vocab()!=scorer.get_vocab() or set(actor.all_special_ids)!=set(scorer.all_special_ids):
        raise ValueError('Scorer tokenizer vocabulary differs from actor token IDs')
    if any(getattr(actor,k,None)!=getattr(scorer,k,None) for k in ('bos_token_id','eos_token_id','pad_token_id')):
        raise ValueError('Scorer tokenizer special token IDs differ from actor')


def collect(backend, tokenizer, prompt, args, rng, scorer=None):
    """Only fresh same-parent siblings receive policy gradients."""
    cap = args.max_new_tokens
    if args.method == 'grpo':
        draws = backend.sample(prompt, 4, cap)
        return [Sample(prompt,d.tokens,0,d.logps,d.ended) for d in draws], dict(candidates=[],selected=None)
    mains = backend.sample(prompt,1,cap)
    if not mains:
        return [],dict(candidates=[],selected=None)
    main = mains[0]
    options = dict(first=4,gap=4,tail=4) if args.smoke else {}
    candidates = step_candidates(main.tokens,tokenizer,ended=main.ended,maximum=4,**options)
    metadata = dict(main_tokens=main.tokens,main_ended=main.ended,main_cached_logps=main.logps,
                    candidates=candidates,selected=None,untrained_main_tokens=len(main.tokens))
    if not candidates or not backend.ledger.remaining:
        draws = backend.sample(prompt,4,cap)
        return [Sample(prompt,d.tokens,0,d.logps,d.ended) for d in draws],dict(metadata,fallback_independent=True)
    if args.method == 'random':
        scores = [rng.random() for _ in candidates]
    elif args.method == 'entropy':
        scores = [sum(main.entropies[max(0,c['node']-32):c['node']])/min(c['node'],32) for c in candidates]
    else:
        backend.sync()
        started = time.perf_counter()
        scores = scorer.score(prompt,main.tokens,candidates,cap,backend.ledger)
        backend.sync()
        backend.scoring_seconds += time.perf_counter()-started
    if len(scores) != len(candidates) or not all(np.isfinite(scores)):
        raise FloatingPointError('Invalid selector scores')
    choice = max(range(len(candidates)),key=lambda i:(scores[i],-candidates[i]['node']))
    node = candidates[choice]['node']
    draws = backend.sample(prompt+main.tokens[:node],4,cap-node)
    samples = [Sample(prompt,main.tokens[:node]+d.tokens,node,d.logps,d.ended) for d in draws]
    return samples,dict(metadata,scores=scores,selected=node)


def checked_update(model,optimizer,samples,rewards,ledger,clip=.2):
    """Audit true sampling denominators before a single optimizer step."""
    advantages = relative_advantages(rewards) if len(samples)==4 else torch.zeros(0)
    if len(samples)!=4:
        return dict(updated=False,loss=0.,grad_norm=0.,audit_tokens=0,reason=
                    'incomplete_group')
    mixed = bool(advantages.abs().any())
    model.train()
    optimizer.zero_grad(set_to_none=True)
    deltas,signs,losses = [],[],[]
    try:
        for sample,advantage in zip(samples,advantages):
            if sample.loss_tokens<=0 or len(sample.old_logps)!=sample.loss_tokens:
                raise ValueError('Suffix log-probability mask mismatch')
            with torch.set_grad_enabled(mixed):
                new = sequence_logps(model,sample)
            old = torch.tensor(sample.old_logps,device=new.device,dtype=new.dtype)
            delta = new.detach()-old
            if not torch.isfinite(new).all() or not torch.isfinite(old).all():
                raise FloatingPointError('Nonfinite behavior or training probability')
            deltas.append(delta.cpu())
            signs.append(torch.full_like(delta,float(advantage)).cpu())
            audit = probability_audit(torch.cat(deltas),torch.cat(signs),clip)
            maximum = float(torch.cat(deltas).abs().max())
            if audit['abs_logp_p99']>.02 or maximum>.10 or audit['ratio_outside_fraction']!=0:
                raise FloatingPointError('Initial on-policy ratio audit failed: '+json.dumps(dict(audit,max_delta=maximum)))
            ledger.train_forward_tokens += len(sample.prompt)+len(sample.completion)
            if mixed:
                loss = grpo_loss(new,old,advantage.to(new.device),clip)/4
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite GRPO loss')
                loss.backward()
                losses.append(float(loss.detach()))
                ledger.train_loss_tokens += sample.loss_tokens
        if not mixed:
            return dict(updated=False,loss=0.,grad_norm=0.,audit_tokens=sum(d.numel() for d in deltas),
                max_logp_delta=float(torch.cat(deltas).abs().max()),
                abs_logp_max=float(torch.cat(deltas).abs().max()),reason='constant_rewards',**audit)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm) or float(norm)==0:
            raise FloatingPointError('Nonfinite or zero mixed-group gradient')
        optimizer.step()
        return dict(updated=True,loss=sum(losses),grad_norm=float(norm),audit_tokens=sum(d.numel() for d in deltas),
            max_logp_delta=float(torch.cat(deltas).abs().max()),
            abs_logp_max=float(torch.cat(deltas).abs().max()),**audit)
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.eval()


def load(args):
    if args.smoke:
        torch.set_num_threads(2)
        base,tokenizer,eos = tiny_model().float(),SmokeTokenizer(),[]
        train = [dict(id=f'synthetic/train/{i}',prompt=[1,4+i%4,3],answer='#### 1') for i in range(20)]
        evaluation = [dict(id=f'synthetic/dev/{i}',prompt=[1,8+i,3],answer='#### 1') for i in range(4)]
        data = dict(contract='A',kind='synthetic_plumbing_only')
    else:
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from .data import load_math_partition
        tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        train,data = load_math_partition(args.data_manifest,'actor_train',tokenizer)
        evaluation,_ = load_math_partition(args.data_manifest,'dev',tokenizer)
        if len(evaluation)<256:
            raise ValueError('Need the complete independent 256-question development evaluation')
        base = AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,torch_dtype=torch.bfloat16,
            attn_implementation='sdpa').float().to('cuda')
        eos = base.generation_config.eos_token_id
        eos = [eos] if isinstance(eos,int) else list(eos or [])
    model = get_peft_model(base,LoraConfig(r=8 if not args.smoke else 4,lora_alpha=16 if not args.smoke else 8,
        lora_dropout=0.,target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    model.eval()
    scorer = None
    if args.method=='utility':
        if args.smoke:
            class SmokeScorer:
                def score(self,prompt,main,candidates,cap,ledger):
                    ledger.weak_forward_tokens += sum(len(prompt)+c['node'] for c in candidates)
                    return [float(c['node']) for c in candidates]
            scorer = SmokeScorer()
        else:
            from .utility_scorer import UtilityScorer
            info=check_scorer_identity(args.scorer_path,args.model,args.max_new_tokens,train,evaluation)
            check_tokenizer_identity(tokenizer,AutoTokenizer.from_pretrained(info['base_model'],local_files_only=True))
            scorer = UtilityScorer.load(args.scorer_path,device='cuda',head=args.scorer_head)
    return model,scorer,tokenizer,eos,train,evaluation,data


def sealed_examples(path,tokenizer):
    """Read the complete fixed original-test partition solely after training."""
    from .data import MATH_REVISION
    manifest=json.loads(path.read_text(encoding='utf-8'))
    if manifest['revision']!=MATH_REVISION:
        raise ValueError('Unexpected MATH source revision')
    asset=manifest['partitions']['sealed_test']
    source=(path.parent/asset['file']).resolve()
    if not source.is_relative_to(path.parent.resolve()) or sha(source)!=asset['sha256']:
        raise ValueError('Sealed-test path/hash mismatch')
    rows=[json.loads(s) for s in source.read_text(encoding='utf-8').splitlines()]
    if len(rows)!=asset['questions'] or any(r['original_split']!='test' for r in rows):
        raise ValueError('Sealed-test count or original split mismatch')
    if len({r['source_id'] for r in rows})!=len(rows) or len({r['problem_sha256'] for r in rows})!=len(rows):
        raise ValueError('Sealed-test duplicates')
    for row in rows:
        row['id']=row['source_id']
        row['prompt']=tokenizer.apply_chat_template([
            dict(role='system',content='Solve the problem step by step. End with one final \\boxed{answer}. '
                 'Use a single exact real constant; write fractions as integer ratios.'),
            dict(role='user',content=row['problem'])],tokenize=True,add_generation_prompt=True)
    return rows,dict(path=str(source),sha256=asset['sha256'],questions=len(rows))


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    started = time.perf_counter()
    progress = ProcessProgress(args.method,args.total_tokens)
    state = dict(status='loading',method=args.method,rollout_tokens=0,updates=0,groups=0,
                 mixed_rate_is_gate=False,actor_reward='verified correctness 0/1',actor_group_weight=1.)
    def save(**kwargs):
        state.update(kwargs,wall_seconds=time.perf_counter()-started)
        atomic_json(args.output/'status.json',state)
        progress.update(state)
    save()
    engine = None
    ledger = Ledger(args.total_tokens)
    try:
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model,scorer,tokenizer,eos,train,evaluation,data = load(args)
        if args.dev_limit:
            evaluation=evaluation[:args.dev_limit]
        random.Random(args.seed).shuffle(train)
        if set(r['id'] for r in train)&set(r['id'] for r in evaluation):
            raise ValueError('Actor training and evaluation overlap')
        if ({r['problem_sha256'] for r in train if 'problem_sha256' in r}
                &{r['problem_sha256'] for r in evaluation if 'problem_sha256' in r}):
            raise ValueError('Actor training and evaluation problem hashes overlap')
        if data['contract']=='B':
            from .sympy_verifier import SymbolicVerifier
            engine = SymbolicVerifier()
        def verify(tokens,answer):
            if args.smoke:
                return dict(reward=float(sum(tokens)%2==0),status='synthetic_parity')
            text = tokenizer.decode(tokens,skip_special_tokens=True)
            result = engine.verify(text,answer) if engine else verify_rational(text,answer)
            if result.status in ('verifier_error','timeout','unknown'):
                raise RuntimeError('Unresolved verifier result; raw tokens retained, no update')
            return dict(reward=float(result.reward),**asdict(result))
        backend = Backend(model,ledger,eos,args.seed)
        rng = random.Random(args.seed+1)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.learning_rate,weight_decay=0)
        manifest = dict(kind='synthetic_smoke' if args.smoke else 'math_scalar_development_rl',
            args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            command_argv=list(progress.original_argv),
            actor_precision='fp32 arithmetic from BF16 pretrained weights; fresh FP32 behavior rollouts',
            actor_reward='correctness 0/1; no reward reweighting',actor_group_weight=1.,
            loss='same-parent four-fresh-sibling clipped GRPO; one update/group; beta=0; suffix-only',
            candidate_version=VERSION,candidate_maximum=4,
            train_ids=[r['id'] for r in train],eval_ids=[r['id'] for r in evaluation],
            data_manifest_sha256=None if args.smoke else sha(args.data_manifest),
            source_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
            data=data,scorer_path=str(args.scorer_path) if args.scorer_path else None,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            limitations=['Development curves are not final sealed-test evaluation',
                'Equal generated tokens do not imply equal FLOPs; scorer and labeling costs separate',
                'All-correct and all-wrong retained as scorer supervision; no relative actor advantage',
                'Four draws are noisy outcomes, not exact node success probabilities',
                '15% mixed-rate gate explicitly removed by user; numeric/reward/ledger checks retained'])
        atomic_json(args.output/'manifest.json',manifest)
        setup_seconds = time.perf_counter()-started
        groups=updates=audit_tokens=0
        maximum_delta=maximum_p99=initial_clip=0.
        evaluation_seconds=training_seconds=0.
        fields=['method','seed','kind','rollout_tokens','eval_tokens','total_generated_tokens','accuracy','accuracy_low',
            'accuracy_high','eval_n','eval_truncated_rate','wall_seconds','end_to_end_seconds','setup_seconds',
            'training_seconds','evaluation_seconds','generation_seconds','scoring_seconds','strong_forward_tokens',
            'weak_forward_tokens','train_forward_tokens','train_loss_tokens','groups','updates','peak_cuda_gib']
        with ((args.output/'metrics.csv').open('x',newline='',encoding='utf-8') as metrics,
                (args.output/'train.jsonl').open('x',encoding='utf-8') as log):
            writer=csv.DictWriter(metrics,fieldnames=fields); writer.writeheader()
            def evaluate_pool(pool,filename):
                nonlocal evaluation_seconds
                tick=time.perf_counter(); correct=ended=0
                before=ledger.eval_tokens
                save(status='running',phase='final_sealed_test' if filename=='final_test.jsonl' else 'development_evaluation',
                    evaluation_processed=0,evaluation_target=len(pool),
                    rollout_tokens=ledger.rollout_tokens,eval_tokens=ledger.eval_tokens,groups=groups,updates=updates)
                with (args.output/filename).open('a',encoding='utf-8') as stream:
                    for offset in range(0,len(pool),args.eval_batch_size):
                        part=pool[offset:offset+args.eval_batch_size]
                        draws=backend.greedy_batch([r['prompt'] for r in part],args.eval_max_new_tokens)
                        atomic_json(args.output/'pending_eval_batch.json',dict(filename=filename,
                            rollout_tokens=ledger.rollout_tokens,eval_tokens=ledger.eval_tokens,
                            samples=[dict(example_id=item['id'],tokens=draw.tokens,ended=draw.ended)
                                     for item,draw in zip(part,draws)]))
                        for item,draw in zip(part,draws):
                            result=verify(draw.tokens,item['answer'])
                            correct+=result['reward']; ended+=draw.ended
                            stream.write(json.dumps(dict(example_id=item['id'],rollout_tokens=ledger.rollout_tokens,
                                tokens=draw.tokens,ended=draw.ended,verification=result))+'\n')
                        stream.flush()
                        save(status='running',phase='final_sealed_test' if filename=='final_test.jsonl' else 'development_evaluation',
                            evaluation_processed=min(offset+len(part),len(pool)),evaluation_target=len(pool),
                            rollout_tokens=ledger.rollout_tokens,eval_tokens=ledger.eval_tokens,groups=groups,updates=updates)
                evaluation_seconds+=time.perf_counter()-tick
                from .hard_math_probe import wilson
                low,high=wilson(correct,len(pool))
                return dict(accuracy=correct/len(pool),accuracy_low=low,accuracy_high=high,
                    eval_n=len(pool),eval_truncated_rate=1-ended/len(pool),
                    generated_tokens=ledger.eval_tokens-before,seconds=time.perf_counter()-tick)
            def checkpoint():
                result=evaluate_pool(evaluation,'eval.jsonl')
                row=dict(method=args.method,seed=args.seed,kind=manifest['kind'],
                    **{k:v for k,v in asdict(ledger).items() if k!='limit'},
                    total_generated_tokens=ledger.total_generated_tokens,
                    **{k:v for k,v in result.items() if k not in ('generated_tokens','seconds')},
                    wall_seconds=time.perf_counter()-started,
                    end_to_end_seconds=time.perf_counter()-started,setup_seconds=setup_seconds,
                    training_seconds=training_seconds,evaluation_seconds=evaluation_seconds,
                    generation_seconds=backend.generation_seconds,scoring_seconds=backend.scoring_seconds,
                    groups=groups,updates=updates,
                    peak_cuda_gib=0. if args.smoke else torch.cuda.max_memory_allocated()/2**30)
                writer.writerow(row); metrics.flush()
                model.save_pretrained(args.output/f'adapter_tokens_{ledger.rollout_tokens}')
                save(status='running',rollout_tokens=ledger.rollout_tokens,eval_tokens=ledger.eval_tokens,groups=groups,updates=updates)
                print(json.dumps(dict(event='evaluation',**row)),flush=True)
            checkpoint()
            while ledger.rollout_tokens<args.total_tokens:
                ledger.limit=min(args.total_tokens,ledger.rollout_tokens+args.eval_every_tokens)
                while ledger.remaining:
                    tick=time.perf_counter(); before=ledger.rollout_tokens
                    item=train[groups%len(train)]
                    samples,metadata=collect(backend,tokenizer,item['prompt'],args,rng,scorer)
                    if ledger.rollout_tokens<=before:
                        raise RuntimeError('Collector made no generation-budget progress')
                    record=dict(group=groups+1,example_id=item['id'],rollout_tokens=ledger.rollout_tokens,
                        group_generated_tokens=ledger.rollout_tokens-before,
                        prompt_tokens=item['prompt'],samples=[asdict(s) for s in samples],**metadata)
                    atomic_json(args.output/'pending_group.json',record)
                    verification=[verify(s.completion,item['answer']) for s in samples]
                    rewards=[v['reward'] for v in verification]
                    atomic_json(args.output/'pending_group.json',dict(record,rewards=rewards,verification=verification))
                    stats=checked_update(model,optimizer,samples,rewards,ledger,args.clip)
                    audit_tokens+=stats['audit_tokens']
                    maximum_delta=max(maximum_delta,stats.get('max_logp_delta',0.))
                    maximum_p99=max(maximum_p99,stats.get('abs_logp_p99',0.))
                    initial_clip=max(initial_clip,stats.get('ratio_outside_fraction',0.))
                    groups+=1; updates+=int(stats['updated'])
                    training_seconds+=time.perf_counter()-tick
                    log.write(json.dumps(dict(record,rewards=rewards,verification=verification,
                        empirical_success_rate=sum(rewards)/len(rewards) if rewards else None,
                        actor_group_weight=1.,**stats))+'\n'); log.flush()
                    save(status='running',phase='training',rollout_tokens=ledger.rollout_tokens,eval_tokens=ledger.eval_tokens,
                        groups=groups,updates=updates,last_update=stats,ledger=asdict(ledger))
                    print(json.dumps(dict(event='group',group=groups,updates=updates,rollout_tokens=ledger.rollout_tokens,
                        rewards=rewards,**stats)),flush=True)
                checkpoint()
            if not args.skip_final_test and not args.smoke:
                final,identity=sealed_examples(args.data_manifest,tokenizer)
                if ({r['id'] for r in final}&{r['id'] for r in train+evaluation}
                        or {r['problem_sha256'] for r in final}&{r['problem_sha256'] for r in train+evaluation}):
                    raise ValueError('Sealed-test identity overlaps training/development')
                result=evaluate_pool(final,'final_test.jsonl')
                atomic_json(args.output/'final_test.json',dict(result,partition=identity,
                    rollout_tokens=ledger.rollout_tokens,checkpoint='fixed final; no test-based selection'))
                manifest['final_test']=dict(result,partition=identity)
        if ledger.rollout_tokens!=args.total_tokens:
            raise RuntimeError('Final exploration-token mismatch')
        manifest.update(ledger=asdict(ledger),scoring_seconds=backend.scoring_seconds,
            generated_tokens=ledger.rollout_tokens,optimizer_updates=updates,
            evaluation_seconds=evaluation_seconds,training_seconds=training_seconds)
        atomic_json(args.output/'manifest.json',manifest)
        save(status='completed',phase='completed',rollout_tokens=ledger.rollout_tokens,eval_tokens=ledger.eval_tokens,
             groups=groups,updates=updates,ledger=asdict(ledger),preflight_passed=(updates>0) if args.preflight else None,
             total_generated_tokens=ledger.total_generated_tokens,numerics_passed=audit_tokens>0,
             finite_gradients=True,
             validation=dict(training_path_validated=updates>0,probability_audit_passed=audit_tokens>0,
                max_logp_delta=maximum_delta,max_abs_logp_p99=maximum_p99,initial_clip_fraction=initial_clip,
                audit_tokens=audit_tokens,finite_gradients=True,validated_gradient_updates=updates))
        return state
    except Exception as error:
        save(status='failed',error=str(error),ledger=asdict(ledger))
        raise
    finally:
        if engine: engine.close()


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['grpo','random','entropy','utility'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path)
    p.add_argument('--data-manifest',type=Path)
    p.add_argument('--scorer-path',type=Path)
    p.add_argument('--scorer-head',choices=['utility_unweighted','utility_weighted'],default='utility_unweighted')
    p.add_argument('--total-tokens',type=int,default=524288)
    p.add_argument('--eval-every-tokens',type=int,default=262144)
    p.add_argument('--max-new-tokens',type=int,default=2048)
    p.add_argument('--eval-max-new-tokens',type=int,default=2048)
    p.add_argument('--eval-batch-size',type=int,default=8)
    p.add_argument('--learning-rate',type=float,default=1e-5)
    p.add_argument('--clip',type=float,default=.2)
    p.add_argument('--seed',type=int,default=20261126)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--dev-limit',type=int,default=0)
    p.add_argument('--skip-final-test',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args(argv)
    if args.smoke:
        args.total_tokens=256; args.eval_every_tokens=128
        args.max_new_tokens=args.eval_max_new_tokens=16
        args.eval_batch_size=2; args.learning_rate=1e-3
    if min(args.total_tokens,args.eval_every_tokens,args.max_new_tokens,args.eval_max_new_tokens,args.eval_batch_size)<=0:
        p.error('Budgets, lengths and evaluation batch must be positive')
    if not args.smoke and (not args.model or not args.data_manifest or args.method=='utility' and not args.scorer_path):
        p.error('Need local model/data and utility scorer artifact')
    if args.learning_rate<=0 or not 0<args.clip<1:
        p.error('Invalid learning rate or clip')
    if args.dev_limit<0 or (args.dev_limit or args.skip_final_test) and not (args.preflight or args.smoke):
        p.error('Development truncation/final-test skipping are restricted to engineering preflight')
    return args


def main():
    args=arguments()
    if args.smoke: run(args)
    else:
        paths=[args.output,args.data_manifest]+([args.scorer_path] if args.scorer_path else [])
        with admit_gpu(paths,root=PROJECT): run(args)


if __name__=='__main__':
    main()
