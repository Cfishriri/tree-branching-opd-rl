"""Selected mixed-node engineering probe, never a method-comparison run."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from .backend import Backend
from .core import Ledger, exact_reward, probability_audit, relative_advantages
from .gpu_queue import atomic_json
from .rollout import Sample
from .train import load_models, sequence_logps, update


def has_mixed_rewards(rewards):
    return len(rewards) == 4 and set(rewards) == {0., 1.}


@torch.no_grad()
def audit_group(model, samples, rewards):
    model.eval()
    deltas = [sequence_logps(model, s) - torch.tensor(s.old_logps, device=next(model.parameters()).device)
              for s in samples]
    advantages = relative_advantages(rewards)
    signs = [torch.full_like(d, float(a)) for d, a in zip(deltas, advantages)]
    return dict(probability_audit(torch.cat(deltas), torch.cat(signs), .2),
                max_abs_logp_error=max(float(d.abs().max()) for d in deltas),
                audited_forward_tokens=sum(len(s.prompt) + len(s.completion) for s in samples))


def checked_update(model, optimizer, samples, rewards, ledger):
    if not has_mixed_rewards(rewards):
        raise ValueError('This diagnostic requires four genuinely mixed binary rewards')
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    result = update(model, optimizer, samples, rewards, ledger, .2)
    changes = {n: float((p.detach() - before[n]).abs().max())
               for n, p in model.named_parameters() if n in before}
    result.update(changed_tensors=sum(value > 0 for value in changes.values()),
                  maximum_parameter_change=max(changes.values()))
    if not result['updated'] or result['grad_norm'] <= 0 or not result['changed_tensors']:
        raise RuntimeError('No finite nonzero gradient and actual trainable parameter change')
    return result


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status_path = args.output / 'status.json'
    atomic_json(status_path, dict(status='loading', kind='selected_mixed_node_diagnostic'))
    try:
        snapshot = json.loads(args.snapshot.read_text())
        entries = snapshot['entries']
        if len(entries) != 4 or len({e['record']['example_id'] for e in entries}) != 4:
            raise ValueError('Require four question-distinct snapshot entries')
        for entry in entries:
            record = entry['record']
            if record['split'] != 'train' or not has_mixed_rewards(record['evidence']['branch_rewards']):
                raise ValueError('Snapshot must contain mixed TRAIN nodes only')
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        setup = SimpleNamespace(smoke=False, strong_model=snapshot['strong_model'], strong_revision='main',
                                lora_rank=16, device='cuda', method='random')
        model, _, tokenizer, eos = load_models(setup)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=0)
        limit = sum(4 * e['record']['features']['remaining_limit'] for e in entries)
        ledger = Ledger(limit)
        backend = Backend(model, ledger, eos, args.seed)
        atomic_json(args.output / 'manifest.json', dict(
            kind='selected_mixed_node_diagnostic', strong_model=snapshot['strong_model'], seed=args.seed,
            snapshot_sha256=hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
            selected_ids=[e['record']['example_id'] for e in entries],
            maximum_generated_tokens=limit, selection='four preselected observed-mixed TRAIN nodes',
            formal_training_ready=False, diagnostic_adapter_only=True,
            source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}))
        first_mixed = None
        audits = []
        with (args.output / 'fresh_groups.jsonl').open('x') as file:
            for entry in entries:
                record, answer = entry['record'], entry['answer']
                f = record['features']
                for suffix, expected in zip(record['evidence']['suffix_tokens'], record['evidence']['branch_rewards']):
                    actual = exact_reward(tokenizer.decode(f['prefix_tokens'] + suffix, skip_special_tokens=True), answer)
                    if actual != expected:
                        raise ValueError('Stored reward does not reproduce under the current verifier')
                draws = backend.sample(f['prompt_tokens'] + f['prefix_tokens'], 4, f['remaining_limit'])
                samples = [Sample(f['prompt_tokens'], f['prefix_tokens'] + d.tokens,
                                  len(f['prefix_tokens']), d.logps, d.ended) for d in draws]
                rewards = [exact_reward(tokenizer.decode(s.completion, skip_special_tokens=True), answer) for s in samples]
                audit = audit_group(model, samples, rewards)
                audits.append(audit)
                result = dict(example_id=record['example_id'], node=f['node'], rewards=rewards,
                              mixed=has_mixed_rewards(rewards), audit=audit, ended=[d.ended for d in draws],
                              suffix_tokens=[d.tokens for d in draws], cached_logps=[d.logps for d in draws],
                              generated_tokens=ledger.rollout_tokens)
                file.write(json.dumps(result) + chr(10))
                file.flush()
                if result['mixed'] and first_mixed is None:
                    first_mixed = (samples, rewards, record['example_id'])
                atomic_json(status_path, dict(status='running', phase='fresh_sampling_and_audit',
                            groups=len(audits), generated_tokens=ledger.rollout_tokens,
                            wall_seconds=time.perf_counter() - started))
                print(json.dumps({k: v for k, v in result.items() if k not in ['suffix_tokens', 'cached_logps']}), flush=True)
        replay_forward_tokens = 0
        if first_mixed is not None:
            samples, rewards, selected_id = first_mixed
            update_source = 'fresh_on_policy_mixed_group'
        else:
            record = entries[0]['record']
            f = record['features']
            samples = [Sample(f['prompt_tokens'], f['prefix_tokens'] + suffix, len(f['prefix_tokens']), [], ended)
                       for suffix, ended in zip(record['evidence']['suffix_tokens'], record['evidence']['ended'])]
            rewards, selected_id = record['evidence']['branch_rewards'], record['example_id']
            model.eval()
            with torch.no_grad():
                for sample in samples:
                    sample.old_logps = sequence_logps(model, sample).cpu().tolist()
                    replay_forward_tokens += len(sample.prompt) + len(sample.completion)
            update_source = 'stored_real_rewards_recomputed_reference_NOT_behavior_ratio_validation'
        atomic_json(status_path, dict(status='running', phase='backward_update_check', update_source=update_source))
        update_started = time.perf_counter()
        stats = checked_update(model, optimizer, samples, rewards, ledger)
        torch.cuda.synchronize()
        update_seconds = time.perf_counter() - update_started
        model.save_pretrained(args.output / 'diagnostic_adapter_DO_NOT_USE_FOR_MAIN_RUNS')
        result = dict(status='completed', kind='selected_mixed_node_diagnostic', formal_training_ready=False,
                      update_source=update_source, updated_question=selected_id, update=stats,
                      groups=len(audits), ledger=asdict(ledger), audit_forward_tokens=sum(a['audited_forward_tokens'] for a in audits),
                      replay_reference_forward_tokens=replay_forward_tokens, audits=audits,
                      wall_seconds=time.perf_counter() - started, update_seconds=update_seconds,
                      generation_seconds=backend.generation_seconds, peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30)
        atomic_json(status_path, result)
        print(json.dumps(result), flush=True)
    except Exception as error:
        atomic_json(status_path, dict(status='failed', error=str(error)))
        raise


def validate_probe(output):
    output = Path(output)
    state = json.loads((output / 'status.json').read_text())
    assert state['status'] == 'completed' and state['update']['updated']
    assert state['update']['changed_tensors'] > 0 and state['formal_training_ready'] is False
    rows = [json.loads(line) for line in (output / 'fresh_groups.jsonl').read_text().splitlines()]
    assert len(rows) == 4 and all(len(r['rewards']) == 4 for r in rows)
    assert sum(sum(map(len, r['suffix_tokens'])) for r in rows) == state['ledger']['rollout_tokens']
    assert state['ledger']['eval_tokens'] == 0
    return {k: state[k] for k in ['update_source', 'update', 'wall_seconds', 'peak_cuda_gib']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1729)
    run(parser.parse_args())
