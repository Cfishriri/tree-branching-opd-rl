"""Read-only analysis of completed frozen G1/G2 evidence. No model calls."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent

def load(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines()]

def quantiles(values):
    return {k: float(v) for k, v in zip(['min', 'p10', 'p25', 'p50', 'p75', 'p90', 'max'],
        np.quantile(values, [0, .1, .25, .5, .75, .9, 1]))} | {'mean': float(np.mean(values))}

def ci(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261125)
    means = np.concatenate([values[rng.integers(0, len(values), (1000, len(values)))].mean(1)
                            for _ in range(10)])
    return np.quantile(means, [.025, .975]).tolist()

def wilson(successes, count):
    z = 1.959963984540054
    p = successes / count
    center = (p + z*z/(2*count))/(1 + z*z/count)
    radius = z*np.sqrt(p*(1-p)/count + z*z/(4*count*count))/(1 + z*z/count)
    return [float(center-radius), float(center+radius)]

g1 = load(ROOT / 'raw/g1_questions.jsonl')
g2 = load(ROOT / 'raw/g2_questions.jsonl')
metadata_path = Path('runs/old_takeover_20261126/data/math/B_g2.jsonl')
metadata = {r['source_id']: r for r in load(metadata_path)}
evidence = [ROOT/'raw/g1_questions.jsonl', ROOT/'raw/g2_questions.jsonl', metadata_path,
    Path('runs/dual_g2_20261126_v1/final_g1_status.json'),
    Path('runs/dual_g2_20261126_v1/final_g2_status.json'),
    Path('runs/dual_g2_20261126_v1/final_g2_manifest.json')]
hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence}
manifest = json.loads(evidence[-1].read_text(encoding='utf-8-sig'))
assert len(g1) == 200 and len(g2) == 128
assert len({r['example_id'] for r in g1 + g2}) == 328
assert {r['example_id'] for r in g2} == set(manifest['question_ids'])
for r in g1 + g2:
    assert len(r['main_tokens']) == len(r['main_cached_logps']) and np.isfinite(r['main_cached_logps']).all()
    for b in r['branches']:
        assert len(b['suffix_tokens']) == len(b['cached_logps']) == 4
        for tokens, logps in zip(b['suffix_tokens'], b['cached_logps']):
            assert len(tokens) == len(logps) and np.isfinite(logps).all()

def main_summary(rows):
    return dict(questions=len(rows), correct=sum(r['verification']['status']=='correct' for r in rows),
        accuracy_wilson95=wilson(sum(r['verification']['status']=='correct' for r in rows),len(rows)),
        verification_states=dict(Counter(r['verification']['status'] for r in rows)),
        truncated=sum(not r['main_ended'] for r in rows),
        generated_tokens=sum(len(r['main_tokens']) for r in rows),
        main_token_length=quantiles([len(r['main_tokens']) for r in rows]),
        candidate_count=quantiles([len(r['candidates']) for r in rows]),
        candidate_histogram=dict(sorted(Counter(len(r['candidates']) for r in rows).items())),
        multinode_questions=sum(len(r['candidates']) >= 2 for r in rows))

nodes = []
for row in g2:
    assert len(row['branches']) == 2
    for b in row['branches']:
        successes = sum(s == 'correct' for s in b['verification_states'])
        assert len(b['rewards']) == 4 and len(b['suffix_tokens']) == 4
        assert b['mixed'] == int(0 < successes < 4)
        nodes.append(dict(question=row['example_id'], node=b['node'],
            depth=b['node']/(len(row['main_tokens'])-int(row['main_ended'])),
            mixed=b['mixed'], successes=successes,
            suffix_tokens=sum(len(x) for x in b['suffix_tokens']),
            invalid=any(s=='format_invalid' for s in b['verification_states']),
            invalid_siblings=sum(s=='format_invalid' for s in b['verification_states']),
            truncated=any(not e for e in b['ended']),
            truncated_siblings=sum(not e for e in b['ended']),
            main_correct=row['verification']['status']=='correct',
            topic=metadata[row['example_id']]['topic'], level=metadata[row['example_id']]['level']))

mixed_means = [sum(b['mixed'] for b in r['branches'])/2 for r in g2]
selection = {}
for label in ['random', 'earliest_of_two', 'latest_of_two', 'observed_label_oracle_of_two']:
    means, costs = [], []
    for row in g2:
        branches = sorted(row['branches'], key=lambda b:b['node'])
        if label == 'random':
            chosen = branches
        elif label == 'earliest_of_two':
            chosen = branches[:1]
        elif label == 'latest_of_two':
            chosen = branches[-1:]
        else:
            best = max(b['mixed'] for b in branches)
            chosen = [b for b in branches if b['mixed']==best]
        means.append(sum(b['mixed'] for b in chosen)/len(chosen))
        costs.append(sum(sum(len(x) for x in b['suffix_tokens']) for b in chosen)/len(chosen))
    selection[label] = dict(expected_mixed_questions=float(sum(means)), mixed_rate=float(np.mean(means)),
        question_cluster95=ci(means), mean_four_sibling_tokens=float(np.mean(costs)),
        expected_mixed_per_1000_suffix_tokens=float(sum(means)/sum(costs)*1000),
        expected_mixed_per_1000_with_main=float(sum(means)/(sum(costs)+sum(len(r['main_tokens']) for r in g2))*1000))

groups = {}
for key, fn in [('main_correct', lambda n: str(n['main_correct'])),
                ('relative_depth', lambda n: 'early_0_to_1third' if n['depth'] < 1/3 else
                 'middle_1third_to_2thirds' if n['depth'] < 2/3 else 'late_2thirds_to_1'),
                ('topic', lambda n:n['topic']), ('level', lambda n:str(n['level']))]:
    grouped = defaultdict(list)
    for n in nodes:
        grouped[fn(n)].append(n)
    groups[key] = {}
    for name, ns in sorted(grouped.items()):
        question_ids = set(n['question'] for n in ns)
        selected_questions = [r for r in g2 if r['example_id'] in question_ids]
        groups[key][name] = dict(questions=len(set(n['question'] for n in ns)), nodes=len(ns),
            mixed=sum(n['mixed'] for n in ns), node_weighted_rate=sum(n['mixed'] for n in ns)/len(ns),
            main_correct_questions=sum(r['verification']['status']=='correct' for r in selected_questions),
            main_accuracy=sum(r['verification']['status']=='correct' for r in selected_questions)/len(selected_questions),
            questions_with_mixed=len(set(n['question'] for n in ns if n['mixed'])),
            mean_four_sibling_tokens=float(np.mean([n['suffix_tokens'] for n in ns])),
            mixed_per_1000_suffix_tokens=sum(n['mixed'] for n in ns)/sum(n['suffix_tokens'] for n in ns)*1000)

sensitivity = {}
for label, predicate in [('invalid', lambda n:n['invalid']), ('truncated', lambda n:n['truncated']),
                         ('invalid_or_truncated', lambda n:n['invalid'] or n['truncated'])]:
    affected = [n for n in nodes if predicate(n)]
    clean = [n for n in nodes if not predicate(n)]
    sensitivity[label] = dict(affected_nodes=len(affected), affected_mixed=sum(n['mixed'] for n in affected),
        clean_mixed=sum(n['mixed'] for n in clean), original_denominator=256,
        conservative_rate_original_denominator=sum(n['mixed'] for n in clean)/256,
        clean_only_rate=sum(n['mixed'] for n in clean)/len(clean))

main_tokens = sum(len(r['main_tokens']) for r in g2)
suffix_tokens = sum(n['suffix_tokens'] for n in nodes)
assert main_tokens + suffix_tokens == 446252
assert main_tokens + suffix_tokens == manifest['ledger']['rollout_tokens'] == manifest['generated_tokens']
assert sum(n['mixed'] for n in nodes) == 38
assert np.allclose(ci(mixed_means), [.1015625, .19921875])
report = dict(kind='completed frozen development probes; not formal RL comparison',
    evidence_sha256=hashes,
    integrity_checks='distinct IDs, finite aligned main/sibling logps, manifest IDs and generated ledger matched',
    g1=main_summary(g1), g2=main_summary(g2),
    g2_nodes=dict(nodes=len(nodes), siblings=4*len(nodes),
        successes_histogram=dict(sorted(Counter(n['successes'] for n in nodes).items())),
        mixed=38, question_macro_mixed_rate=float(np.mean(mixed_means)), cluster95=ci(mixed_means),
        question_mixed_count_histogram=dict(sorted(Counter(sum(b['mixed'] for b in r['branches']) for r in g2).items())),
        main_tokens=main_tokens, suffix_tokens=suffix_tokens, total_generated_tokens=main_tokens+suffix_tokens,
        sibling_length=quantiles([len(x) for r in g2 for b in r['branches'] for x in b['suffix_tokens']]),
        invalid_siblings=sum(n['invalid_siblings'] for n in nodes),
        truncated_siblings=sum(n['truncated_siblings'] for n in nodes)),
    observed_selection=selection, grouped_exploration=groups, sensitivity=sensitivity,
    limitations=['Selection comparisons use only two sampled nodes, not all candidates.',
        'Oracle uses the same noisy four-sibling outcomes for selection and measurement; optimistic observed-label bound.',
        'Depth/topic/level summaries are exploratory associations, not causal selector effects.',
        'Cluster resampling uses independent question IDs; sibling nodes are not treated as independent.',
        'Different question pools and candidate rules prevent causal attribution of GSM8K-vs-MATH changes.',
        'No specialized scorer was evaluated on this hard-MATH probe.'])
(ROOT/'g2_review.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
question_rows = [dict(stage=stage, question=r['example_id'],
    correct=int(r['verification']['status']=='correct'), verification=r['verification']['status'],
    main_tokens=len(r['main_tokens']), main_truncated=int(not r['main_ended']),
    candidates=len(r['candidates']), sampled_nodes=len(r['branches']),
    mixed_nodes=sum(b['mixed'] for b in r['branches']),
    suffix_tokens=sum(len(x) for b in r['branches'] for x in b['suffix_tokens']))
    for stage, records in [('g1',g1),('g2',g2)] for r in records]
strata_rows = [dict(grouping=grouping, stratum=stratum, **metrics)
    for grouping, strata in groups.items() for stratum, metrics in strata.items()]
for filename, rows in [('nodes.csv',nodes),('questions.csv',question_rows),('strata.csv',strata_rows)]:
    with (ROOT/filename).open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
lines=['# 已完成 G1/G2 原始数据复算', '',
       '范围：冻结 14B，G1 200 题与 G2 128 题；只读复算，无模型调用。', '',
       f'G1 正确 {report["g1"]["correct"]}/200；G2 正确 {report["g2"]["correct"]}/128。',
       'G2 38/256 节点混合，题级 cluster bootstrap 95% 区间 [10.16%, 19.92%]。',
       f'每题混合节点数 0/1/2 分布：{report["g2_nodes"]["question_mixed_count_histogram"]}。',
       f'节点四次分支成功数 0/1/2/3/4 分布：{report["g2_nodes"]["successes_histogram"]}。', '',
       '两个已采节点内：随机选一的混合率 14.84%；观测标签 oracle 24.22%，多 9.375 个百分点。',
       '该 oracle 仅覆盖两点且使用同一批含噪结果选与评，不能代表全候选理想上限，也不是可部署评分器效果。', '',
       f'格式/截断敏感性：{json.dumps(sensitivity, ensure_ascii=False)}', '',
       f'精确 Token：主链 {main_tokens} + 分支 {suffix_tokens} = {main_tokens+suffix_tokens}。', '',
       '深度与题型的探索统计见 g2_review.json；不作选择器因果比较。']
(ROOT/'g2_review.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
