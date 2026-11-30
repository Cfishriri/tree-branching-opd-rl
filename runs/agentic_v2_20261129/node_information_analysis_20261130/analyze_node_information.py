"""CPU-only analysis of saved confirmation paths. No model/environment imports."""
import collections
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = OUT.parent / 'results_dev_dual_v2_20261130/confirm_v2/episodes.jsonl'
ARMS = ['N_X', 'T_rule', 'H4', 'D3_1B', 'D_no_fork']
METRICS = ['E', 'unique_history_edges', 'valid_history_edges', 'unique_public_views',
           'valid_unique_public_views_excluding_root', 'valid_unique_public_transitions',
           'multi_valid_action_prefix_nodes', 'multi_valid_action_prefix_nodes_root',
           'multi_valid_action_prefix_nodes_nonroot', 'multi_valid_action_prefix_nodes_depth3',
           'multi_valid_action_prefix_nodes_depth6', 'multi_legal_action_prefix_nodes',
           'multi_legal_action_prefix_nodes_root', 'multi_legal_action_prefix_nodes_nonroot',
           'multi_legal_action_prefix_nodes_depth3', 'multi_legal_action_prefix_nodes_depth6',
           'multi_valid_action_public_view_nodes',
           'multi_valid_distinct_response_prefix_nodes',
           'ledger_invalid_fraction', 'history_revisit_fraction', 'wall_seconds',
           'valid_views_per_E', 'valid_transitions_per_E', 'best_same_path_level']
CI_METRICS = ['valid_unique_public_views_excluding_root', 'valid_unique_public_transitions',
              'multi_valid_action_prefix_nodes']


def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def load_features():
    path = OUT.parent / 'analysis_20261130/analyze_v2.py'
    spec = importlib.util.spec_from_file_location('saved_analysis_helpers', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.branch_features, path


def view(step, flags=False):
    value = (step['obs'], tuple(sorted(step['admissible'])))
    return value + (step['raw_env_done'],) if flags else value


def record_metrics(row, branch_features):
    nodes, stored_actions, stored_steps, digest_checks = {}, 0, 0, 0
    for b in row['branches']:
        assert len(b['steps']) == len(b['actions']) + 1
        stored_actions += len(b['actions']); stored_steps += len(b['steps'])
        for t, step in enumerate(b['steps']):
            assert step['t'] == t
            payload = dict(obs_raw=step['obs'], admissible=step['admissible'],
                           raw_env_done=step['raw_env_done'],
                           local_step_limit_reached=step['local_step_limit_reached'], moves=step['moves'])
            assert stable(payload) == step['step_digest']
            digest_checks += 1
            key = tuple(b['actions'][:t])
            if key in nodes:
                assert nodes[key] == step, 'Same exact action prefix has conflicting records'
            else:
                nodes[key] = step
    root = view(nodes[()])
    all_views = {view(s) for s in nodes.values()}
    rawdone_views = {view(s, True) for s in nodes.values()}
    boundary_views = {(view(s), s['raw_env_done'], s['local_step_limit_reached']) for s in nodes.values()}
    valid_views, transitions, valid_transitions, invalid_transitions = set(), set(), set(), set()
    by_prefix, valid_by_prefix, legal_by_prefix = collections.defaultdict(dict), collections.defaultdict(dict), collections.defaultdict(dict)
    by_view, valid_by_view = collections.defaultdict(dict), collections.defaultdict(dict)
    valid_edges = 0; invalid_edges = 0; nothing_edges = 0; illegal_edges = 0; no_change_edges = 0
    valid_no_change_edges = 0
    for prefix, after in nodes.items():
        if not prefix:
            continue
        action = prefix[-1]; before = nodes[prefix[:-1]]
        prior, response = view(before), view(after)
        illegal = action == 'INVALID' or action not in before['admissible']
        nothing = after['obs'].strip().casefold() == 'nothing happens.'
        valid = not (illegal or nothing)
        transition = (prior, action, response)
        transitions.add(transition); by_prefix[prefix[:-1]][action] = response
        if not illegal:legal_by_prefix[prefix[:-1]][action] = response
        by_view[prior].setdefault(action, set()).add(response)
        illegal_edges += illegal; nothing_edges += nothing
        no_change_edges += prior == response
        if valid:
            valid_edges += 1; valid_views.add(response); valid_transitions.add(transition)
            valid_by_prefix[prefix[:-1]][action] = response
            valid_by_view[prior].setdefault(action, set()).add(response)
            valid_no_change_edges += prior == response
        else:
            invalid_edges += 1; invalid_transitions.add(transition)
    E = row['cost']['E']; edges = len(nodes) - 1
    assert edges <= E
    assert E == row['cost']['live_steps'] + row['cost']['spec_steps']
    features = [branch_features(row, b) for b in row['branches']]
    best_level = max(f['level'] for f in features)
    result = {k: row[k] for k in ['unit_id', 'task_id', 'task_type', 'scene_group', 'seed', 'arm', 'Y_commit']}
    result.update(E=E, live_steps=row['cost']['live_steps'], spec_steps=row['cost']['spec_steps'],
        P=row['cost']['P'], wall_seconds=row['wall_seconds'], branches=len(row['branches']),
        stored_actions=stored_actions, stored_steps=stored_steps, digest_checks=digest_checks,
        unique_history_nodes=len(nodes), unique_history_edges=edges, valid_history_edges=valid_edges,
        invalid_history_edges=invalid_edges, illegal_history_edges=illegal_edges, nothing_history_edges=nothing_edges,
        no_public_change_history_edges=no_change_edges, valid_no_public_change_history_edges=valid_no_change_edges,
        unique_public_views=len(all_views), unique_public_views_rawdone=len(rawdone_views),
        unique_public_views_rawdone_local_limit=len(boundary_views),
        valid_unique_public_views_including_root=len(valid_views | {root}),
        valid_unique_public_views_excluding_root=len(valid_views - {root}),
        unique_public_transitions=len(transitions), valid_unique_public_transitions=len(valid_transitions),
        invalid_unique_public_transitions=len(invalid_transitions), observed_decision_prefix_nodes=len(by_prefix),
        multi_action_prefix_nodes=sum(len(x) >= 2 for x in by_prefix.values()),
        multi_valid_action_prefix_nodes=sum(len(x) >= 2 for x in valid_by_prefix.values()),
        multi_valid_action_prefix_nodes_root=int(len(valid_by_prefix.get((),{}))>=2),
        multi_valid_action_prefix_nodes_nonroot=sum(len(x)>=2 and len(p)>0 for p,x in valid_by_prefix.items()),
        multi_valid_action_prefix_nodes_depth3=sum(len(x)>=2 and len(p)>=3 for p,x in valid_by_prefix.items()),
        multi_valid_action_prefix_nodes_depth6=sum(len(x)>=2 and len(p)>=6 for p,x in valid_by_prefix.items()),
        multi_legal_action_prefix_nodes=sum(len(x)>=2 for x in legal_by_prefix.values()),
        multi_legal_action_prefix_nodes_root=int(len(legal_by_prefix.get((),{}))>=2),
        multi_legal_action_prefix_nodes_nonroot=sum(len(x)>=2 and len(p)>0 for p,x in legal_by_prefix.items()),
        multi_legal_action_prefix_nodes_depth3=sum(len(x)>=2 and len(p)>=3 for p,x in legal_by_prefix.items()),
        multi_legal_action_prefix_nodes_depth6=sum(len(x)>=2 and len(p)>=6 for p,x in legal_by_prefix.items()),
        multi_valid_distinct_response_prefix_nodes=sum(len(x) >= 2 and len(set(x.values())) >= 2 for x in valid_by_prefix.values()),
        valid_prefix_fanout_mean=float(np.mean([len(x) for x in valid_by_prefix.values()])) if valid_by_prefix else 0.,
        valid_prefix_fanout_max=max(map(len, valid_by_prefix.values()), default=0),
        multi_valid_action_public_view_nodes=sum(len(x) >= 2 for x in valid_by_view.values()),
        ledger_invalid_steps=row['cost']['invalid_steps'], ledger_invalid_fraction=row['cost']['invalid_steps']/E,
        ledger_null_steps=row['cost']['null_steps'], history_revisit_fraction=1-edges/E,
        valid_views_per_E=len(valid_views-{root})/E, valid_transitions_per_E=len(valid_transitions)/E,
        best_same_path_level=best_level, milestone_seen=best_level>=1, milestone_taken=best_level>=2,
        milestone_processed=best_level>=3, milestone_placed=best_level>=4, milestone_full_ordered_chain=best_level>=5)
    assert edges == valid_edges + invalid_edges
    assert len(transitions) == len(valid_transitions | invalid_transitions)
    valid_history_set={p for p in nodes if p and p[-1]!='INVALID' and p[-1] in nodes[p[:-1]]['admissible']
                       and nodes[p]['obs'].strip().casefold()!='nothing happens.'}
    transition_set={(stable(v1),a,stable(v2)) for v1,a,v2 in valid_transitions}
    return result, nodes, valid_history_set, transition_set


def aggregate(rows):
    result = {}
    for arm in ARMS:
        rs = [r for r in rows if r['arm'] == arm]
        result[arm] = dict(n=len(rs), successes=sum(r['Y_commit'] for r in rs))
        if not rs:
            continue
        for metric in METRICS:
            a = np.array([r[metric] for r in rs], dtype=float)
            result[arm][metric] = dict(mean=float(a.mean()), median=float(np.median(a)), total=float(a.sum()))
        result[arm]['milestone_coverage'] = {k: sum(r[k] for r in rs) for k in
            ['milestone_seen', 'milestone_taken', 'milestone_processed', 'milestone_placed', 'milestone_full_ordered_chain']}
    return result


def paired(rows, subset):
    keyed = {(r['task_id'], r['seed'], r['arm']): r for r in rows}
    pairs = sorted({(r['task_id'], r['seed']) for r in rows})
    output = {}
    for baseline in [a for a in ARMS if a != 'D3_1B']:
        selected = [p for p in pairs if (*p, 'D3_1B') in keyed and (*p, baseline) in keyed]
        if subset == 'pair_both_E160':
            selected = [p for p in selected if keyed[*p, 'D3_1B']['E'] == keyed[*p, baseline]['E'] == 160]
        if not selected:
            continue
        groups = sorted({keyed[*p, 'D3_1B']['scene_group'] for p in selected})
        group_counts = np.array([sum(keyed[*p, 'D3_1B']['scene_group'] == g for p in selected) for g in groups])
        weights = np.random.default_rng(20261130).multinomial(len(groups), [1/len(groups)]*len(groups), size=2000)
        result = dict(task_seed_pairs=len(selected), tasks=len({p[0] for p in selected}), scene_clusters=len(groups), metrics={})
        for metric in METRICS:
            diffs = {p: keyed[*p, 'D3_1B'][metric] - keyed[*p, baseline][metric] for p in selected}
            value = dict(difference=float(np.mean(list(diffs.values()))))
            if metric in CI_METRICS:
                sums = np.array([sum(v for p, v in diffs.items() if keyed[*p, 'D3_1B']['scene_group'] == g) for g in groups])
                samples = (weights@sums)/(weights@group_counts)
                value['descriptive_cluster_ci95'] = np.quantile(samples,[.025,.975]).tolist()
            result['metrics'][metric] = value
        output['D3_1B_minus_'+baseline] = result
    return output


def validate_milestones(branch_features):
    fixture_path = OUT.parent/'trajectory_review_20261130/selected_traces.json'
    data = json.loads(fixture_path.read_text(encoding='utf8'))
    checked=[]
    for case in data['cases']:
        for item in case['episodes']:
            row=item['episode']
            for b in row['branches']:
                if b['branch_id'] in ['8ed2671df29404e14d72','521683cf066d17f1793e','1001ac6bf08bf1ad7467'] and row['arm']=='D3_1B':
                    f=branch_features(row,b)
                    if 'CreditCard' in row['task_id']:
                        assert any(m[0]==18 and m[1]=='place' and 'creditcard 1' in m[2] for m in f['milestones'])
                        assert not any('cd 2' in m[2] for m in f['milestones'])
                    elif 'cool' in row['task_id']:
                        assert not any('cup 1' in m[2] for m in f['milestones'])
                    else:
                        assert f['processed'] and not f['placed']
                    checked.append(dict(task_id=row['task_id'],branch_id=b['branch_id'],level=f['level']))
    assert len(checked)==3
    return checked, fixture_path


def main():
    features, helper_path=load_features()
    fixtures, fixture_path=validate_milestones(features)
    rows=[]; source_hash=hashlib.sha256();content={};cross_prefix={};cross_checks=0
    with SOURCE.open('rb') as f:
        for line, raw in enumerate(f,1):
            source_hash.update(raw);row=json.loads(raw);r,nodes,hset,tset=record_metrics(row,features)
            pair=(r['task_id'],r['seed'])
            for prefix,step in nodes.items():
                key=(*pair,prefix);fingerprint=stable(view(step))
                if key in cross_prefix:
                    assert cross_prefix[key]==fingerprint,'Cross-arm identical prefix public-view conflict'
                    cross_checks+=1
                else:cross_prefix[key]=fingerprint
            content[*pair,r['arm']]=(hset,tset)
            r.update(source_line=line,source_line_sha256=hashlib.sha256(raw).hexdigest())
            rows.append(r)
    assert len(rows)==900 and len({r['unit_id'] for r in rows})==900
    assert collections.Counter(r['arm'] for r in rows)==collections.Counter(dict.fromkeys(ARMS,180))
    by_pair=collections.defaultdict(list)
    for r in rows:by_pair[r['task_id'],r['seed']].append(r)
    assert len(by_pair)==180 and all(len(rs)==5 for rs in by_pair.values())
    hard={p for p,rs in by_pair.items() if all(r['Y_commit']==0 and r['E']==160 for r in rs)}
    hard_rows=[r for r in rows if (r['task_id'],r['seed']) in hard]
    for r in rows:r['all_five_failed_E160']=(r['task_id'],r['seed']) in hard
    summary=dict(date='2026-11-30',mode='validate',verification='ANALYZED',source_sha256=source_hash.hexdigest(),
        n=len(rows),task_seed_pairs=len(by_pair),tasks=len({r['task_id'] for r in rows}),
        scenes=len({r['scene_group'] for r in rows}),all_five_failed_pairs=len(hard),
        all_endpoint=aggregate(rows),all_five_failed_E160=aggregate(hard_rows),
        by_task_type={kind:dict(all_endpoint=aggregate([r for r in rows if r['task_type']==kind]),
                     all_five_failed_E160=aggregate([r for r in hard_rows if r['task_type']==kind]))
                     for kind in sorted({r['task_type'] for r in rows})},
        paired_all_endpoint=paired(rows,'all'),paired_all_five_failed_E160=paired(hard_rows,'hard'),
        paired_both_E160=paired(rows,'pair_both_E160'))
    overlap={}
    for subset,pairs in [('all_endpoint',set(by_pair)),('all_five_failed_E160',hard)]:
        overlap[subset]={}
        for baseline in [a for a in ARMS if a!='D3_1B']:
            pair_rows=[]
            for task,seed in sorted(pairs):
                entry=dict(task_id=task,seed=seed)
                for i,label in enumerate(['valid_exact_history_edges','valid_public_transitions']):
                    a=content[task,seed,'D3_1B'][i];b=content[task,seed,baseline][i];union=len(a|b)
                    entry[label]=dict(d3_only=len(a-b),baseline_only=len(b-a),intersection=len(a&b),
                                      union=union,jaccard=len(a&b)/union if union else 1.,empty_union=not union)
                pair_rows.append(entry)
            aggregate_overlap={}
            for label in ['valid_exact_history_edges','valid_public_transitions']:
                aggregate_overlap[label]={k:dict(mean=float(np.mean([r[label][k] for r in pair_rows])),
                    total=float(sum(r[label][k] for r in pair_rows)))
                    for k in ['d3_only','baseline_only','intersection','union','jaccard','empty_union']}
            overlap[subset]['D3_1B_vs_'+baseline]=dict(n=len(pair_rows),aggregate=aggregate_overlap,pairs=pair_rows)
    write('content_overlap.json',overlap)
    write('summary.json',summary)
    with (OUT/'episode_metrics.jsonl').open('w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    with (OUT/'episode_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_hash.hexdigest()
    write('verification.json',dict(passed=True,rows=len(rows),prefix_conflicts=0,digest_mismatches=0,
        steps_digest_checked=sum(r['digest_checks'] for r in rows),source_unchanged=True,
        cross_arm_shared_prefix_checks=cross_checks,cross_arm_public_view_conflicts=0,
        unique_history_edges=sum(r['unique_history_edges'] for r in rows),total_E=sum(r['E'] for r in rows),
        fixture_checks=fixtures,scope='Recorded-data CPU analysis only; no environment/model rerun'))
    write('manifest.json',dict(date='2026-11-30',timezone='Asia/Shanghai',
        origin_skill='academic-research-suite/experiment-agent',mode='validate',verification='ANALYZED',
        inputs=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                for p in [SOURCE,helper_path,fixture_path,OUT/'METRIC_PLAN.md']],
        numpy_version=np.__version__,bootstrap_draws=2000,bootstrap_seed=20261130))
    print(json.dumps(dict(rows=len(rows),scenes=summary['scenes'],hard_pairs=len(hard),
          source_sha256=source_hash.hexdigest()),ensure_ascii=False))


if __name__=='__main__':main()
