"""Reproducible fixed-label analysis; aggregate scorer facts are not per-node scores."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from w2s.answers import verify_rational
from w2s.candidates import step_candidates
from w2s.core import candidate_nodes
from w2s.hard_math_probe import cluster_interval


def ranking_metrics(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    positive, negative = scores[labels == 1], scores[labels == 0]
    auc = float(((positive[:, None] > negative).sum() + .5 * (positive[:, None] == negative).sum()) /
                (len(positive) * len(negative))) if len(positive) and len(negative) else None
    order = np.argsort(-scores, kind='stable')
    labels, scores = labels[order], scores[order]
    total, tp, ap = int(labels.sum()), 0, 0.
    for end in range(len(labels)):
        tp += labels[end]
        if end + 1 == len(labels) or scores[end + 1] != scores[end]:
            start = end
            while start and scores[start - 1] == scores[end]:
                start -= 1
            if total:
                ap += labels[start:end + 1].sum() / total * tp / (end + 1)
    return dict(auroc=auc, pr_auc_average_precision=float(ap) if total else None)


def logistic_fit(x, y):
    x = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        hessian = (x.T * (p * (1 - p))) @ x + np.eye(x.shape[1]) * 1e-4
        step = np.linalg.solve(hessian, x.T @ (y - p) - 1e-4 * beta)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def analyze(raw, tokenizer_path, output):
    output.mkdir(parents=True, exist_ok=False)
    expected = json.loads((raw / 'download_manifest.json').read_text(encoding='utf-8'))
    for name, asset in expected.items():
        assert hashlib.sha256((raw / name).read_bytes()).hexdigest() == asset['sha256']
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    for name, digest in json.loads((tokenizer_path / 'sha256.json').read_text()).items():
        assert hashlib.sha256((tokenizer_path / name).read_bytes()).hexdigest() == digest
    questions = [json.loads(x) for x in (raw / 'labels/questions.jsonl').read_text().splitlines()]
    nodes = [json.loads(x) for x in (raw / 'labels/nodes.jsonl').read_text().splitlines()]
    state = json.loads((raw / 'labels/status.json').read_text())
    assert state['status'] == 'completed' and len(questions) == 512 and len(nodes) == state['nodes']
    by_question = defaultdict(list)
    qmap = {q['example_id']: q for q in questions}
    assert len(qmap) == 512
    for node in nodes:
        q = qmap[node['example_id']]
        assert node['features']['prefix_tokens'] == q['main_tokens'][:node['features']['node']]
        assert node['labels']['mixed_group'] == int(0 < sum(node['evidence']['branch_rewards']) < 4)
        assert node['split'] == q['split']
        assert node['labels']['branch_generated_tokens'] == sum(map(len, node['evidence']['suffix_tokens']))
        by_question[node['example_id']].append(node)
    assert all(len(by_question[q['example_id']]) == q['nodes_collected'] for q in questions)
    generated = sum(len(q['main_tokens']) for q in questions) + sum(n['labels']['branch_generated_tokens'] for n in nodes)
    assert generated == state['generated_tokens']
    coverage = defaultdict(Counter)
    for q in questions:
        length = len(q['main_tokens']) - int(q['main_ended'])
        rules = dict(original_collected=q['nodes_collected'],
                     grid32_tail64=len(candidate_nodes(length, 32, 16, 64)),
                     grid32_tail32=len(candidate_nodes(length, 32, 16, 32)))
        for gap in (32, 48, 64):
            rules[f'step_gap{gap}_tail64'] = len(step_candidates(q['main_tokens'], tokenizer,
                                                        ended=q['main_ended'], gap=gap))
        for name, count in rules.items():
            coverage[name][str(min(count, 4))] += 1
    coverage_report = {name: dict(histogram=dict(hist), at_least_two=sum(v for k, v in hist.items() if int(k) >= 2) / 512,
                           at_least_four=hist['4'] / 512, no_nodes=hist['0'] / 512) for name, hist in coverage.items()}
    selection = {}
    for split in ('validation', 'test'):
        for multi in (False, True):
            train = [n for n in nodes if n['split'] == 'train' and (not multi or len(by_question[n['example_id']]) >= 2)]
            held = [n for n in nodes if n['split'] == split and (not multi or len(by_question[n['example_id']]) >= 2)]
            ids = sorted({n['example_id'] for n in held})
            if not held:
                continue
            y = np.array([n['labels']['mixed_group'] for n in held])
            train_y = np.array([n['labels']['mixed_group'] for n in train])
            prior, test_prior = float(train_y.mean()), float(y.mean())
            baseline = float(np.mean((y - prior) ** 2))
            results = {}
            for name in ('Random', 'Entropy', 'Earliest', 'Latest', 'Depth-only', 'Cost-only_train_depth_proxy'):
                def feature(n):
                    return n['features']['strong_features'][0] if name == 'Entropy' else n['features']['node'] / 2048
                train_x = np.array([feature(n) for n in train])
                held_x = np.array([feature(n) for n in held])
                beta = logistic_fit(train_x, train_y)
                probabilities = 1 / (1 + np.exp(-np.clip(beta[0] + beta[1] * held_x, -30, 30)))
                if name == 'Random':
                    scores = np.zeros(len(held)); probabilities = np.full(len(held), prior)
                elif name == 'Depth-only':
                    scores = probabilities.copy()
                elif name == 'Cost-only_train_depth_proxy':
                    cost_beta = np.linalg.lstsq(np.column_stack([np.ones(len(train)), train_x]),
                        np.array([n['labels']['branch_generated_tokens'] for n in train]), rcond=None)[0]
                    scores = -(cost_beta[0] + cost_beta[1] * held_x)
                    # Cost is not a probability prediction; use train prior for Brier.
                    probabilities = np.full(len(held), prior)
                else:
                    scores = -held_x if name == 'Earliest' else held_x
                    if (name == 'Earliest' and beta[1] > 0) or (name != 'Earliest' and beta[1] < 0):
                        probabilities = np.full(len(held), prior)
                selected_y, selected_cost = [], []
                for question_id in ids:
                    indices = [i for i, n in enumerate(held) if n['example_id'] == question_id]
                    if name == 'Random':
                        chosen = indices
                    else:
                        best = max(scores[i] for i in indices)
                        # Expected uniform choice among exact score ties.
                        chosen = [i for i in indices if scores[i] == best]
                    selected_y.append(float(np.mean([y[i] for i in chosen])))
                    selected_cost.append(float(np.mean([len(qmap[question_id]['main_tokens']) + held[i]['labels']['branch_generated_tokens'] for i in chosen])))
                hits = sum(selected_y)
                brier = float(np.mean((probabilities - y) ** 2))
                results[name] = dict(questions=len(ids), nodes=len(held), selected_mixed_rate=hits / len(ids),
                    expected_selected_mixed=hits, mixed_per_1000_tokens=1000 * hits / sum(selected_cost),
                    selected_rate_question_bootstrap95=cluster_interval(selected_y),
                    brier=brier, brier_improvement_vs_train_prior=baseline - brier,
                    **ranking_metrics(y, scores))
            selection[split + ('_multinode' if multi else '_all')] = dict(train_prior=prior, heldout_base_rate=test_prior,
                hindsight_prior_brier=test_prior * (1 - test_prior), deployable_train_prior_brier=baseline, baselines=results)
    scorer = json.loads((raw / 'scorer_batched/status.json').read_text())
    aggregate = scorer['test']
    all_test_q = [q for q in questions if q['split'] == 'test' and q['nodes_collected']]
    single = [q for q in all_test_q if q['nodes_collected'] == 1]
    hits_all = round(aggregate['selected_mixed_rate'] * aggregate['questions'])
    hits_single = sum(by_question[q['example_id']][0]['labels']['mixed_group'] for q in single)
    tokens_all = round(1000 * hits_all / aggregate['selected_mixed_per_1000_tokens'])
    tokens_single = sum(len(q['main_tokens']) + by_question[q['example_id']][0]['labels']['branch_generated_tokens'] for q in single)
    n_multi = len(all_test_q) - len(single)
    scorer_multinode = dict(questions=n_multi, selected_mixed=hits_all - hits_single,
        selected_mixed_rate=(hits_all - hits_single) / n_multi,
        selected_generation_tokens=tokens_all - tokens_single,
        mixed_per_1000_tokens=1000 * (hits_all - hits_single) / (tokens_all - tokens_single),
        basis='Exact count and integer token sum reconstructed by subtracting forced singleton choices from aggregate test metrics',
        unavailable=['per-question paired bootstrap', 'PR-AUC', 'AUROC', 'multinode Brier', 'predicted cost-only head selection'])
    main_disagreements = []
    for q in questions:
        result = verify_rational(tokenizer.decode(q['main_tokens'], skip_special_tokens=True), q['answer'])
        if result.reward != q['main_reward']:
            main_disagreements.append(dict(example_id=q['example_id'], old_reward=q['main_reward'], new_status=result.status))
    disagreements, corrected_mixed, original_mixed_changed = [], Counter(), []
    for n in nodes:
        q = qmap[n['example_id']]
        corrected = []
        for i, (suffix, old) in enumerate(zip(n['evidence']['suffix_tokens'], n['evidence']['branch_rewards'])):
            result = verify_rational(tokenizer.decode(n['features']['prefix_tokens'] + suffix, skip_special_tokens=True), q['answer'])
            corrected.append(result.reward)
            if result.status in ('verifier_error', 'timeout') or result.reward != old:
                disagreements.append(dict(example_id=n['example_id'], node=n['features']['node'], branch=i,
                                          old_reward=old, new_status=result.status))
        mixed = int(min(corrected) < max(corrected))
        corrected_mixed[n['split']] += mixed
        if mixed != n['labels']['mixed_group']:
            original_mixed_changed.append(dict(example_id=n['example_id'], node=n['features']['node'],
                split=n['split'], old_mixed=n['labels']['mixed_group'], new_mixed=mixed,
                old_rewards=n['evidence']['branch_rewards'], new_rewards=corrected))
    report = dict(status='analyzed', questions=512, nodes=len(nodes), generated_tokens=generated,
        mixed_nodes=sum(n['labels']['mixed_group'] for n in nodes), coverage=coverage_report, selection=selection,
        scorer_best=dict(selected_epoch=json.loads((raw / 'scorer_batched/best/scorer.json').read_text())['selected_epoch'],
                         aggregate_test=aggregate, multinode_test=scorer_multinode),
        strict_verifier_disagreements=disagreements,
        strict_verifier_main_disagreements=main_disagreements,
        strict_verifier_mixed_counts=dict(corrected_mixed), changed_mixed_nodes=original_mixed_changed,
        limitation='No per-node best-scorer predictions were saved; aggregate Brier cannot establish multinode ranking/calibration. Cost-only uses a train-fit depth cost proxy, not the unavailable scorer cost head.',
        input_manifest_sha256=hashlib.sha256((raw / 'download_manifest.json').read_bytes()).hexdigest())
    (output / 'analysis.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('questions', 'nodes', 'mixed_nodes', 'coverage', 'scorer_best')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.raw, args.tokenizer, args.output)
