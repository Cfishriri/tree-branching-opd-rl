"""Outcome-derived node utility heads on frozen prefix features; no actor reward change."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from .frozen_math_scorer import representations, split_questions
from .gpu_queue import atomic_json
from .hard_math_merge import digest, read


def targets(rewards):
    if len(rewards) != 4 or any(r not in (0, 1) for r in rewards):
        raise ValueError('Require exactly four binary branch returns')
    p = sum(rewards)/4
    utility = 4*p*(1-p)
    return p, utility, 1+utility


def load_features(features, labels):
    """Bind saved frozen features to exact hash-checked branch outcomes."""
    features, labels = Path(features).resolve(), Path(labels).resolve()
    manifest, status = read(features/'manifest.json'), read(features/'status.json')
    if (status.get('status') != 'completed' or status.get('generated_tokens') != 0
            or status.get('formal_training_ready') is not False
            or manifest.get('formal_training_ready') is not False
            or status.get('actor_optimizer_updates') != 0
            or manifest.get('actor_optimizer_updates') != 0
            or manifest.get('scorer_generated_tokens') != 0):
        raise ValueError('Require completed frozen feature extraction with zero actor updates')
    for field in ('input_sha256','model_sha256'):
        if not manifest.get(field):
            raise ValueError('Missing frozen feature provenance')
        for path, sha in manifest[field].items():
            if digest(path) != sha:
                raise ValueError('Frozen input/model hash mismatch: '+path)
    for name in ('manifest.json','status.json','questions.jsonl'):
        path = labels/name
        if manifest['input_sha256'].get(str(path)) != digest(path):
            raise ValueError('Labels differ from the frozen feature provenance')
    if read(labels/'status.json').get('status') != 'completed':
        raise ValueError('Need completed branch labels')
    raw = [json.loads(s) for s in (labels/'questions.jsonl').read_text(encoding='utf-8').splitlines()]
    rows = {}
    cap = manifest['response_cap']
    for question in raw:
        for branch in question['branches']:
            node = branch['node']
            key = (question['example_id'],node)
            if key in rows:
                raise ValueError('Duplicate node outcomes')
            p, utility, weight = targets(branch['rewards'])
            rows[key] = dict(question_id=key[0],node=node,depth=[node/cap,math.log1p(node)],
                success_rate=p,utility=utility,utility_weight=weight,mixed=int(0<p<1))
    order = [(r['question_id'],r['node']) for r in manifest['feature_order']]
    if len(set(order)) != len(order) or set(order) != set(rows):
        raise ValueError('Frozen feature/order and branch label coverage differs')
    tensors = torch.load(features/'features_and_heads.pt',map_location='cpu',weights_only=True)
    hidden = tensors['hidden']
    if hidden.ndim != 2 or hidden.shape[0] != len(order) or not torch.isfinite(hidden).all():
        raise ValueError('Invalid frozen feature tensor')
    return [rows[key] for key in order],hidden,manifest


def fit_head(x, target, penalty, weights=None):
    """Only utility fitting may receive outcome-dependent sample weights."""
    head = nn.Linear(x.shape[1],1,dtype=torch.float64)
    weights = torch.ones_like(target) if weights is None else weights
    with torch.no_grad():
        head.weight.zero_()
        mean = (target*weights).sum()/weights.sum()
        head.bias.fill_(torch.logit(mean.clamp(1e-6,1-1e-6)))
    optimizer = torch.optim.LBFGS(head.parameters(),max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(head(x).flatten(),target,reduction='none')
        objective = (loss*weights).sum()/weights.sum()+penalty*head.weight.square().sum()/2
        objective.backward()
        return objective
    optimizer.step(closure)
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise FloatingPointError('Nonfinite utility head')
    return head.requires_grad_(False).eval()


def evaluate(records, scores, target_name):
    target = torch.tensor([r[target_name] for r in records],dtype=torch.float64)
    grouped = defaultdict(list)
    for row, score in zip(records,scores):
        grouped[row['question_id']].append((row,float(score)))
    selected = [max(group,key=lambda pair:(pair[1],-pair[0]['node']))[0] for group in grouped.values()]
    out = dict(nodes=len(records),questions=len(grouped),target_mse=float(((scores-target)**2).mean()),
        selected_mean_empirical_utility=sum(r['utility'] for r in selected)/len(selected),
        selected_mixed_rate=sum(r['mixed'] for r in selected)/len(selected),
        selected=[dict(question_id=r['question_id'],node=r['node'],utility=r['utility'],
            success_rate=r['success_rate']) for r in selected])
    if target_name == 'success_rate':
        # Mean branch-level Brier includes empirical Bernoulli variance; MSE alone does not.
        out['branch_brier'] = float((scores.square()-2*scores*target+target).mean())
        out['calibration_bins'] = []
        for low,high in [(0.,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1.000001)]:
            mask = (scores >= low)&(scores < high)
            if bool(mask.any()):
                out['calibration_bins'].append(dict(low=low,high=min(1.,high),nodes=int(mask.sum()),
                    predicted=float(scores[mask].mean()),empirical=float(target[mask].mean())))
    return out


def fit_and_evaluate(records, hidden, seed):
    splits = split_questions(sorted({r['question_id'] for r in records}),seed)
    indices = {s:[i for i,r in enumerate(records) if splits[r['question_id']]==s]
        for s in ('train','validation','test')}
    depth = torch.tensor([r['depth'] for r in records],dtype=torch.float64)
    full = torch.cat([hidden.double(),depth],dim=1)
    yy = {name:torch.tensor([r[name] for r in records],dtype=torch.float64)
        for name in ('success_rate','utility','utility_weight')}
    heads,metrics,predictions = {},{},[]
    for name,target_name,weighted,x in [
        ('p_success','success_rate',False,full),
        ('utility_unweighted','utility',False,full),
        ('utility_weighted','utility',True,full),
        ('depth_utility','utility',False,depth)]:
        mean = x[indices['train']].mean(0)
        std = x[indices['train']].std(0,unbiased=False).clamp_min(1e-6)
        normalized = (x-mean)/std
        candidates = []
        for penalty in (.01,.1,1.,10.):
            weight = yy['utility_weight'][indices['train']] if weighted else None
            fitted = fit_head(normalized[indices['train']],yy[target_name][indices['train']],penalty,weight)
            val = fitted(normalized[indices['validation']]).flatten().sigmoid()
            mse = float(((val-yy[target_name][indices['validation']])**2).mean())
            candidates.append((mse,penalty,fitted))
        mse,penalty,fitted = min(candidates,key=lambda row:(row[0],row[1]))
        scores = fitted(normalized).flatten().sigmoid()
        heads[name] = dict(mean=mean,std=std,weight=fitted.weight,bias=fitted.bias,l2=penalty)
        metrics[name] = dict(target=target_name,weighted=weighted,selected_l2=penalty,
            validation_mse=mse,training_weight_min=1.,training_weight_max=2. if weighted else 1.,
            validation_candidates=[dict(mse=m,l2=p) for m,p,_ in candidates],
            test=evaluate([records[i] for i in indices['test']],scores[indices['test']],target_name))
        for row,score in zip(records,scores):
            predictions.append(dict(head=name,question_id=row['question_id'],node=row['node'],
                split=splits[row['question_id']],prediction=float(score),target=row[target_name],
                utility=row['utility'],success_rate=row['success_rate']))
    grouped = defaultdict(list)
    for i in indices['test']:
        grouped[records[i]['question_id']].append(records[i])
    metrics['random'] = dict(questions=len(grouped),selected_mean_empirical_utility=
        sum(sum(r['utility'] for r in group)/len(group) for group in grouped.values())/len(grouped),
        selected_mixed_rate=sum(sum(r['mixed'] for r in group)/len(group)
            for group in grouped.values())/len(grouped))
    for name,target_name in [('train_prior_success','success_rate'),('train_prior_utility','utility')]:
        prior = float(yy[target_name][indices['train']].mean())
        scores = torch.full((len(indices['test']),),prior,dtype=torch.float64)
        metrics[name] = dict(training_prior=prior,target=target_name,
            test=evaluate([records[i] for i in indices['test']],scores,target_name))
    metrics['splits'] = {s:dict(questions=sum(v==s for v in splits.values()),nodes=len(ii),
        question_ids=sorted(q for q,v in splits.items() if v==s),
        target_histogram={str(value):sum(records[i]['utility']==value for i in ii) for value in (0.,.75,1.)})
        for s,ii in indices.items()}
    return heads,metrics,predictions


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    started = time.perf_counter()
    try:
        atomic_json(args.output/'status.json',dict(status='checking_inputs',generated_tokens=0,
            actor_optimizer_updates=0,scorer_forward_tokens=0))
        torch.set_num_threads(2)
        records,hidden,source = load_features(args.features,args.labels)
        input_check_seconds = time.perf_counter()-started
        fit_started = time.perf_counter()
        heads,metrics,predictions = fit_and_evaluate(records,hidden,args.seed)
        head_fit_and_evaluation_seconds = time.perf_counter()-fit_started
        torch.save(heads,args.output/'heads.pt')
        atomic_json(args.output/'metrics.json',metrics)
        with (args.output/'predictions.jsonl').open('x',encoding='utf-8') as stream:
            for row in predictions:
                print(json.dumps(row),file=stream)
        inputs = {str(p.resolve()):digest(p) for p in [args.features/'manifest.json',
            args.features/'status.json',args.features/'features_and_heads.pt',
            args.labels/'questions.jsonl',args.labels/'manifest.json',args.labels/'status.json']}
        info = dict(base_model=source['args']['model'],response_cap=source['response_cap'],
            model_sha256=source['model_sha256'],actor_model_path=source['actor_model_path'],
            head_sha256=digest(args.output/'heads.pt'),seed=args.seed,
            available_heads=list(heads),default_head='utility_unweighted',
            question_ids=source['original_question_ids'],excluded_question_ids=source['original_question_ids'],
            split_question_ids={s:row['question_ids'] for s,row in metrics['splits'].items()},
            input_sha256=inputs,
            feature_source_sha256=source['source_sha256'],source_sha256=digest(__file__),
            target_definition='empirical utility=4*p_hat*(1-p_hat), four binary siblings',
            weight_definition='utility_weighted only: w=1+utility; p_success always unweighted',
            probability_calibration='p_success unweighted binomial soft-label BCE; weighted utility is not a success probability',
            limitations=['Four returns give noisy p_hat; endpoint utility0 is not proof true p=0/1',
                'Empirical utility is a sampling-signal proxy, not measured policy learning gain',
                'Development probes and holdout already inspected; no confirmatory effect claim',
                'Source G2 diagnostic decision preserved; mixed-rate threshold does not authorize/block RL'],
            source_gate_passed=source['source_gate_passed'],
            label_generated_tokens=read(args.labels/'manifest.json')['generated_tokens'],
            reused_feature_forward_tokens=source['scorer_forward_tokens'],
            actor_optimizer_updates=0,generated_tokens=0,scorer_forward_tokens=0,
            input_check_seconds=input_check_seconds,
            head_fit_and_evaluation_seconds=head_fit_and_evaluation_seconds,
            scorer_fit_wall_seconds=time.perf_counter()-started)
        atomic_json(args.output/'scorer.json',info)
        atomic_json(args.output/'manifest.json',info)
        atomic_json(args.output/'status.json',dict(status='completed',nodes=len(records),
            generated_tokens=0,actor_optimizer_updates=0,scorer_forward_tokens=0,
            wall_seconds=time.perf_counter()-started))
        return info
    except Exception as error:
        atomic_json(args.output/'status.json',dict(status='failed',error=str(error)))
        raise


class UtilityScorer:
    def __init__(self, model, head, cap, batch_tokens=8192):
        self.model,self.head,self.cap = model,head,cap
        self.batch_tokens = batch_tokens
        self.forward_tokens = self.forward_slots = 0

    @classmethod
    def load(cls,path,device='cuda',head='utility_unweighted'):
        from transformers import AutoModel
        path = Path(path)
        info = read(path/'scorer.json')
        if head not in ('utility_unweighted','utility_weighted'):
            raise ValueError('Selection requires an empirical utility head')
        if digest(path/'heads.pt') != info['head_sha256']:
            raise ValueError('Utility head hash mismatch')
        for source,sha in info['model_sha256'].items():
            if digest(source) != sha:
                raise ValueError('Frozen scorer model hash mismatch')
        model = AutoModel.from_pretrained(info['base_model'],local_files_only=True,
            torch_dtype=torch.float32 if device=='cpu' else torch.bfloat16,
            attn_implementation='sdpa').to(device).requires_grad_(False).eval()
        heads = torch.load(path/'heads.pt',map_location='cpu',weights_only=True)
        return cls(model,heads[head],info['response_cap'])

    @torch.no_grad()
    def score(self,prompt,main,candidates,cap,ledger):
        if cap != self.cap:
            raise ValueError('Utility scorer response cap differs from training features')
        main = main.tokens if hasattr(main,'tokens') else main
        nodes = [n['node'] if isinstance(n,dict) else n for n in candidates]
        if not nodes:
            return []
        if any(not isinstance(n,int) or n<1 or n>len(main) for n in nodes):
            raise ValueError('Node must lie inside the available prefix')
        records = [dict(tokens=list(prompt)+list(main[:n])) for n in nodes]
        hidden,cost = representations(self.model,records,self.batch_tokens)
        self.forward_tokens += cost['scorer_forward_tokens']
        self.forward_slots += cost['scorer_forward_slots']
        ledger.weak_forward_tokens += cost['scorer_forward_tokens']
        depth = torch.tensor([[n/cap,math.log1p(n)] for n in nodes],dtype=torch.float64)
        x = torch.cat([hidden.double(),depth],dim=1)
        h = self.head
        logits = ((x-h['mean'])/h['std'])@h['weight'].t()+h['bias']
        return logits.flatten().sigmoid().tolist()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('features','labels','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,default=20261126)
    run(parser.parse_args())
