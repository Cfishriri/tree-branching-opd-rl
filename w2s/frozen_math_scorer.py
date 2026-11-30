"""Frozen prefix representations and regularized heads; development evidence only."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from .data import load_math_partition
from .gpu_admission import PROJECT, admit_gpu
from .gpu_queue import atomic_json
from .hard_math_merge import digest, read, record_tokens
from .hard_math_probe import probe_summary


def split_questions(ids, seed):
    ordered = sorted(ids, key=lambda q: hashlib.sha256(f'{seed}:{q}'.encode()).hexdigest())
    n = len(ordered)
    if n < 10 or len(set(ids)) != n:
        raise ValueError('Need at least ten distinct question IDs')
    return {q: ('train' if i < int(.6*n) else 'validation' if i < int(.8*n) else 'test')
            for i, q in enumerate(ordered)}


def checked_inputs(labels, data_manifest, actor_tokenizer):
    """Reconstruct exact train-side prompts and check saved adjudication provenance."""
    labels, data_manifest = Path(labels).resolve(), Path(data_manifest).resolve()
    manifest, status = read(labels/'manifest.json'), read(labels/'status.json')
    if (status.get('status') != 'completed' or manifest.get('stage') != 'g2_boundary_extension'
            or manifest.get('optimizer_updates') != 0 or manifest.get('formal_training_ready') is not False
            or manifest.get('data_manifest_sha256') != digest(data_manifest)):
        raise ValueError('Need completed frozen boundary adjudication with matching data hash')
    prior = Path(manifest['prior']).resolve()
    sources = [dict(path=str(prior), **{k+'_sha256': manifest['prior_'+k+'_sha256']
                for k in ('manifest', 'status', 'questions')}), *manifest['reserve_inputs']]
    expected, provenance = [], {}
    for source in sources:
        source_path = Path(source['path']).resolve()
        if not source_path.is_relative_to(labels.parents[1]):
            raise ValueError('Evidence source escapes the project runs directory')
        for key, suffix in [('manifest','.json'), ('status','.json'), ('questions','.jsonl')]:
            path = source_path/(key+suffix)
            if digest(path) != source[key+'_sha256']:
                raise ValueError('Evidence hash mismatch: '+str(path))
            provenance[str(path)] = source[key+'_sha256']
        if read(source_path/'status.json').get('status') != 'completed':
            raise ValueError('Evidence source is not completed')
        expected.extend(json.loads(s) for s in (source_path/'questions.jsonl').read_text().splitlines())
    expected = {r['example_id']: r for r in expected}
    raw = [json.loads(s) for s in (labels/'questions.jsonl').read_text().splitlines()]
    ids = [r['example_id'] for r in raw]
    if len(ids) != 256 or len(set(ids)) != 256 or ids != manifest['question_ids']:
        raise ValueError('Need all 256 distinct adjudicated questions in declared order')
    if {r['example_id']:r for r in raw} != expected:
        raise ValueError('Adjudicated outputs differ from hash-checked source records')
    prior_manifest = read(prior/'manifest.json')
    original_plan = prior.parent/'plan.json'
    if digest(original_plan) != manifest['original_plan_sha256']:
        raise ValueError('Original actor launch plan hash mismatch')
    argv = read(original_plan)['jobs'][0]['argv']
    if argv.count('--model') != 1:
        raise ValueError('Original actor model identity is ambiguous')
    actor_model_path = str(Path(argv[argv.index('--model')+1]).resolve())
    provenance[str(original_plan)] = digest(original_plan)
    cap = prior_manifest['response_cap']
    actual = sum(record_tokens(r, cap) for r in raw)
    summary, failures = probe_summary(raw, 'g2')
    if (actual != manifest['generated_tokens'] or actual != manifest['ledger']['rollout_tokens']
            or status['generated_tokens'] != actual or status['questions'] != 256
            or summary != status['summary'] or failures != status['gate_failures']):
        raise ValueError('Adjudicated token ledger or summary does not reproduce')
    lookup = {}
    for partition in ('g2', 'g2_reserve'):
        rows, _ = load_math_partition(data_manifest, partition, actor_tokenizer)
        for row in rows:
            if row['id'] in lookup:
                raise ValueError('Probe partitions overlap')
            lookup[row['id']] = row
    if set(lookup) != set(ids):
        raise ValueError('Probe questions do not match the two fixed train-side partitions')
    records = []
    for row in raw:
        for branch in row['branches']:
            node = branch['node']
            # Feature allow-list excludes gold, future tokens, main correctness and final length.
            records.append(dict(question_id=row['example_id'], node=node,
                tokens=lookup[row['example_id']]['prompt'] + row['main_tokens'][:node],
                depth=[node/cap, math.log1p(node)], mixed=int(branch['mixed']),
                suffix_cost=sum(map(len,branch['suffix_tokens'])), main_cost=len(row['main_tokens'])))
    for name in ('manifest.json','status.json','questions.jsonl'):
        provenance[str(labels/name)] = digest(labels/name)
    provenance[str(data_manifest)] = digest(data_manifest)
    return records, dict(input_sha256=provenance, response_cap=cap, source_gate_passed=status['gate_passed'],
        source_gate_failures=status['gate_failures'], actor_model_path=actor_model_path,
        original_question_ids=ids)


def batches(records, token_budget):
    if token_budget < 1:
        raise ValueError('Token batch budget must be positive')
    current = []
    for index in sorted(range(len(records)), key=lambda i:len(records[i]['tokens'])):
        width = len(records[index]['tokens'])
        if current and width*(len(current)+1) > token_budget:
            yield current
            current = []
        current.append(index)
    if current:
        yield current


@torch.no_grad()
def representations(model, records, token_budget, progress=None):
    model.requires_grad_(False).eval()
    device = next(model.parameters()).device
    result = torch.empty(len(records), model.config.hidden_size, dtype=torch.float32)
    real = slots = processed = 0
    for indices in batches(records, token_budget):
        sequences = [records[i]['tokens'] for i in indices]
        width = max(map(len,sequences))
        pad = model.config.pad_token_id or 0
        ids = torch.tensor([s+[pad]*(width-len(s)) for s in sequences],device=device)
        lengths = torch.tensor(list(map(len,sequences)),device=device)
        mask = torch.arange(width,device=device)[None,:] < lengths[:,None]
        hidden = model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        result[indices] = hidden[torch.arange(len(indices),device=device),lengths-1].float().cpu()
        real += int(lengths.sum())
        slots += ids.numel()
        processed += len(indices)
        if progress:
            progress(processed,real,slots)
    if not torch.isfinite(result).all():
        raise FloatingPointError('Nonfinite frozen representations')
    return result, dict(scorer_forward_tokens=real, scorer_forward_slots=slots)


def average_precision(predictions, labels):
    positives = int(labels.sum())
    if not positives:
        return None
    order = torch.argsort(predictions,descending=True,stable=True)
    yy, pp = labels[order], predictions[order]
    # Group tied predictions: constant predictors have AP equal to prevalence.
    ends = torch.cat([torch.nonzero(pp[:-1] != pp[1:]).flatten(), torch.tensor([len(pp)-1])])
    tp = yy.cumsum(0)[ends]
    recall = tp / positives
    precision = tp / (ends+1)
    increments = recall-torch.cat([torch.zeros(1),recall[:-1]])
    return float((increments*precision).sum())


def evaluate(records, scores):
    labels = torch.tensor([r['mixed'] for r in records],dtype=torch.float64)
    grouped = defaultdict(list)
    for record, score in zip(records,scores):
        grouped[record['question_id']].append((record,float(score)))
    selected = [max(group,key=lambda x:(x[1],-x[0]['node']))[0] for group in grouped.values()]
    hits = sum(r['mixed'] for r in selected)
    return dict(nodes=len(records),questions=len(grouped),positive_nodes=int(labels.sum()),
        brier=float(((scores-labels)**2).mean()),average_precision=average_precision(scores,labels),
        selected_mixed_rate=hits/len(selected),selected_mixed_per_1000_tokens=
            1000*hits/sum(r['main_cost']+r['suffix_cost'] for r in selected),
        selected=[dict(question_id=r['question_id'],node=r['node'],mixed=r['mixed']) for r in selected])


def fit_head(x, labels, regularization):
    head = nn.Linear(x.shape[1],1,dtype=torch.float64)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(torch.logit(labels.mean().clamp(1e-6,1-1e-6)))
    optimizer = torch.optim.LBFGS(head.parameters(),max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(head(x).flatten(),labels)
        loss = loss + regularization*head.weight.square().sum()/2
        loss.backward()
        return loss
    optimizer.step(closure)
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise FloatingPointError('Nonfinite fitted head')
    return head.requires_grad_(False).eval()


def fit_and_evaluate(records, hidden, seed):
    splits = split_questions(sorted({r['question_id'] for r in records}),seed)
    indices = {s:[i for i,r in enumerate(records) if splits[r['question_id']]==s]
               for s in ('train','validation','test')}
    yy = torch.tensor([r['mixed'] for r in records],dtype=torch.float64)
    if len(torch.unique(yy[indices['train']])) != 2:
        raise ValueError('Fixed training split contains only one label class')
    depth = torch.tensor([r['depth'] for r in records],dtype=torch.float64)
    output, checkpoints, predictions = {}, {}, []
    for name,x in [('depth_only',depth),('frozen_prefix_and_depth',torch.cat([hidden.double(),depth],dim=1))]:
        mean, std = x[indices['train']].mean(0), x[indices['train']].std(0,unbiased=False).clamp_min(1e-6)
        normalized = (x-mean)/std
        candidates = []
        for penalty in (.01,.1,1.,10.):
            head = fit_head(normalized[indices['train']], yy[indices['train']],penalty)
            val = head(normalized[indices['validation']]).flatten().sigmoid()
            candidates.append((float(((val-yy[indices['validation']])**2).mean()),penalty,head))
        best, penalty, head = min(candidates,key=lambda z:(z[0],z[1]))
        scores = head(normalized).flatten().sigmoid()
        output[name] = dict(selected_l2=penalty,validation_brier=best,
            head_parameters=x.shape[1]+1,
            regularization_candidates=[dict(l2=p,validation_brier=b) for b,p,_ in candidates],
            test=evaluate([records[i] for i in indices['test']],scores[indices['test']]))
        checkpoints[name] = dict(mean=mean,std=std,weight=head.weight,bias=head.bias,l2=penalty)
        for i,r in enumerate(records):
            predictions.append(dict(question_id=r['question_id'],node=r['node'],split=splits[r['question_id']],
                head=name,mixed=r['mixed'],probability=float(scores[i])))
    test_records = [records[i] for i in indices['test']]
    prior = float(yy[indices['train']].mean())
    output['train_prior'] = evaluate(test_records,torch.full((len(test_records),),prior,dtype=torch.float64))
    grouped = defaultdict(list)
    for r in test_records:
        grouped[r['question_id']].append(r)
    output['random'] = dict(selected_mixed_rate=sum(sum(r['mixed'] for r in group)/len(group)
        for group in grouped.values())/len(grouped),questions=len(grouped))
    latest = [max(group,key=lambda r:r['node']) for group in grouped.values()]
    output['latest'] = dict(selected_mixed_rate=sum(r['mixed'] for r in latest)/len(latest),
        questions=len(latest),selected=[dict(question_id=r['question_id'],node=r['node'],mixed=r['mixed']) for r in latest])
    output['splits'] = {s:dict(questions=sum(v==s for v in splits.values()),nodes=len(ii),
        positives=int(yy[ii].sum()),question_ids=sorted(q for q,v in splits.items() if v==s)) for s,ii in indices.items()}
    return output,checkpoints,predictions


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    started = time.perf_counter()
    state = dict(status='loading',formal_training_ready=False,generated_tokens=0,actor_optimizer_updates=0)
    def save(**kwargs):
        state.update(kwargs,wall_seconds=time.perf_counter()-started)
        atomic_json(args.output/'status.json',state)
    try:
        from transformers import AutoModel,AutoTokenizer
        torch.manual_seed(args.seed)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        actor_tokenizer = AutoTokenizer.from_pretrained(args.actor_model,local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        if (actor_tokenizer.get_vocab() != tokenizer.get_vocab()
                or actor_tokenizer.all_special_ids != tokenizer.all_special_ids):
            raise ValueError('Actor/scorer tokenizer token-ID or special-token mapping differs')
        records,provenance = checked_inputs(args.labels,args.data_manifest,actor_tokenizer)
        if str(args.actor_model.resolve()) != provenance['actor_model_path']:
            raise ValueError('Actor tokenizer path differs from the original actor launch model')
        split = split_questions(sorted({r['question_id'] for r in records}),args.seed)
        if {r['mixed'] for r in records if split[r['question_id']]=='train'} != {0,1}:
            raise ValueError('Fixed training split contains only one label class')
        model = AutoModel.from_pretrained(args.model,local_files_only=True,torch_dtype=torch.bfloat16,
            attn_implementation='sdpa').to('cuda').requires_grad_(False).eval()
        loaded_seconds = time.perf_counter()-started
        features_started = time.perf_counter()
        hidden,cost = representations(model,records,args.batch_tokens,
            lambda done,real,slots:save(status='running',phase='frozen_features',processed_nodes=done,
                target_nodes=len(records),scorer_forward_tokens=real,scorer_forward_slots=slots))
        peak = torch.cuda.max_memory_allocated()/2**30
        feature_seconds = time.perf_counter()-features_started
        del model
        torch.cuda.empty_cache()
        save(status='running',phase='cpu_heads',**cost)
        fit_started = time.perf_counter()
        metrics,heads,predictions = fit_and_evaluate(records,hidden,args.seed)
        head_fit_seconds = time.perf_counter()-fit_started
        torch.save(dict(hidden=hidden,heads=heads),args.output/'features_and_heads.pt')
        with (args.output/'predictions.jsonl').open('x',encoding='utf-8') as stream:
            for prediction in predictions:
                print(json.dumps(prediction),file=stream)
        atomic_json(args.output/'metrics.json',metrics)
        model_path = Path(args.model)
        model_hashes = {str(p):digest(p) for p in sorted(model_path.iterdir())
            if p.is_file() and (p.suffix=='.safetensors' or p.name in
                ('config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json'))}
        atomic_json(args.output/'manifest.json',dict(provenance,args={k:str(v) for k,v in vars(args).items()},
            model_sha256=model_hashes,source_sha256=digest(__file__),**cost,scorer_generated_tokens=0,
            actor_optimizer_updates=0,formal_training_ready=False,selection_score='predicted mixed probability only',
            load_and_input_check_seconds=loaded_seconds,feature_seconds=feature_seconds,
            head_fit_and_evaluation_seconds=head_fit_seconds,
            feature_order=[dict(question_id=r['question_id'],node=r['node']) for r in records],
            limitations=['Reused and previously inspected development probes; no confirmatory test claim',
                'Original G2 gate failure remains unchanged; no automatic policy training',
                'Only sampled nodes have labels; no complete-candidate ranking claim',
                'Prefix hidden state and absolute node/cap features only; no future outcomes in inputs',
                'Head regularization selected using validation Brier; final test evaluated once per baseline',
                'Constant predictor selected-node ties choose the earlier sampled node']))
        save(status='completed',phase='development_scorer',nodes=len(records),**cost,peak_cuda_gib=peak,
            test=metrics['frozen_prefix_and_depth']['test'])
        return state
    except Exception as error:
        save(status='failed',error=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('labels','data-manifest','model','actor-model','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--batch-tokens',type=int,default=8192)
    parser.add_argument('--seed',type=int,default=20261126)
    args = parser.parse_args()
    with admit_gpu([args.labels,args.data_manifest,args.output],root=PROJECT):
        run(args)


if __name__ == '__main__':
    main()
