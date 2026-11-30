"""Read-only, exact-prefix continuation outcome audit of saved confirmation paths."""
import collections
import hashlib
import json
from pathlib import Path
import tarfile

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'results_dev_dual_v2_20261130/confirm_v2/episodes.jsonl'
ARCHIVE=OUT.parent/'task2_release.tar.gz'
H=12
ARMS=['N_X','T_rule','H4','D3_1B','D_no_fork']

def stable(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def write(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def public(s):return s['obs'],tuple(sorted(s['admissible']))

def maximal_paths(records):
    paths={};duplicates=0
    for row,line,rawhash,b in records:
        actions=tuple(b['actions'])
        ref=dict(source_line=line,source_line_sha256=rawhash,unit_id=row['unit_id'],arm=row['arm'],
                 branch_id=b['branch_id'],stop_reason=b['stop_reason'],y=b['y'],raw_env_done=b['steps'][-1]['raw_env_done'],
                 local_step_limit_reached=b['steps'][-1]['local_step_limit_reached'])
        if actions in paths:
            duplicates+=1;p=paths[actions]
            assert p['y']==b['y'] and p['raw_env_done']==b['steps'][-1]['raw_env_done']
            assert all(public(x)==public(y) for x,y in zip(p['steps'],b['steps']))
            p['sources'].append(ref)
        else:
            paths[actions]=dict(actions=actions,steps=b['steps'],y=b['y'],raw_env_done=b['steps'][-1]['raw_env_done'],sources=[ref])
    ancestors=set()
    for actions in paths:
        ancestors.update(actions[:d] for d in range(len(actions)) if actions[:d] in paths)
    maximal=[p for actions,p in paths.items() if actions not in ancestors]
    excluded=[dict(actions=list(p['actions']),sources=p['sources'],reason='strict_ancestor_of_longer_observed_path')
              for actions,p in paths.items() if actions in ancestors]
    return maximal,dict(stored_records=len(records),unique_paths=len(paths),duplicate_records=duplicates,
                        excluded_ancestor_paths=len(ancestors),maximal_paths=len(maximal)),excluded

def pairs_with_different_actions(candidates,label_key,positive,negative):
    pos=[c for c in candidates if c[label_key]==positive];neg=[c for c in candidates if c[label_key]==negative]
    return any(a['first_action']!=b['first_action'] for a in pos for b in neg)

def groups_for(records,scope,key):
    paths,audit,excluded=maximal_paths(records);by_prefix=collections.defaultdict(list)
    for p in paths:
        actions=p['actions']
        for d in range(len(actions)):
            by_prefix[actions[:d]].append(p)
    groups=[]
    for prefix,desc in by_prefix.items():
        if len(desc)<2:continue
        depth=len(prefix);parent=desc[0]['steps'][depth]
        assert all(public(p['steps'][depth])==public(parent) for p in desc)
        candidates=[];windows={}
        for p in desc:
            suffix=p['actions'][depth:];action=suffix[0];after=p['steps'][depth+1]
            valid=action!='INVALID' and action in parent['admissible'] and after['obs'].strip().casefold()!='nothing happens.'
            label='success' if p['raw_env_done'] and p['y']==1 else 'terminal_failure' if p['raw_env_done'] and p['y']==0 else 'censored_non_success'
            window=suffix[:H]
            horizon_label='success_1' if label=='success' and len(suffix)<=H else 'budgeted_0' if len(suffix)>=H or label=='terminal_failure' else 'censored'
            endpoint=dict(path_id=stable([key,p['actions']]),suffix_actions=list(suffix),suffix_length=len(suffix),
                first_action=action,first_action_valid_feedback=valid,endpoint_label=label,y=p['y'],
                L50_label='success_1' if label=='success' else 'task_budget_0' if len(p['actions'])==50 and p['steps'][-1]['local_step_limit_reached'] and p['y']==0 else 'censored',
                raw_env_done=p['raw_env_done'],stop_reasons=sorted({r['stop_reason'] for r in p['sources']}),sources=p['sources'])
            candidates.append(endpoint)
            if window not in windows:
                windows[window]=dict(suffix_actions=list(window),window_length=len(window),first_action=action,
                    first_action_valid_feedback=valid,h12_label=horizon_label,endpoint_path_ids=[],source_refs=[])
            else:assert windows[window]['h12_label']==horizon_label,'Same h12 suffix has conflicting outcome labels'
            windows[window]['endpoint_path_ids'].append(endpoint['path_id'])
            windows[window]['source_refs'].extend(p['sources'])
        h12=list(windows.values());valid_h12=[c for c in h12 if c['first_action_valid_feedback']]
        valid_end=[c for c in candidates if c['first_action_valid_feedback']]
        labels={c['h12_label'] for c in valid_h12};endlabels={c['endpoint_label'] for c in valid_end}
        mixed='success_1' in labels and 'budgeted_0' in labels
        all_labels={c['h12_label'] for c in h12}
        broad='success' in endlabels and 'censored_non_success' in endlabels
        strict='success' in endlabels and 'terminal_failure' in endlabels
        same_action_mixed=any({'success_1','budgeted_0'} <= {c['h12_label'] for c in valid_h12 if c['first_action']==a}
                              for a in {c['first_action'] for c in valid_h12})
        group=dict(group_id=stable([scope,key,prefix]),scope=scope,task_id=key[0],seed=key[1],
            arm=key[2] if scope=='within_arm' else 'POOLED',task_type=records[0][0]['task_type'],scene_group=records[0][0]['scene_group'],
            prefix_actions=list(prefix),depth=depth,parent_public_view_sha256=stable(public(parent)),
            distinct_maximal_endpoints=len(candidates),distinct_h12_windows=len(h12),valid_h12_windows=len(valid_h12),
            h12_label_counts=dict(collections.Counter(c['h12_label'] for c in valid_h12)),
            all_first_action_h12_label_counts=dict(collections.Counter(c['h12_label'] for c in h12)),
            distinct_valid_first_actions=len({c['first_action'] for c in valid_h12}),
            strict_terminal_mixed=strict,h12_observed_mixed=mixed,
            all_first_action_h12_observed_mixed='success_1' in all_labels and 'budgeted_0' in all_labels,
            all_first_action_h12_mixed_different_first_action=pairs_with_different_actions(h12,'h12_label','success_1','budgeted_0'),
            all_first_action_broad_success_vs_censored=any(c['endpoint_label']=='success' for c in candidates) and any(c['endpoint_label']=='censored_non_success' for c in candidates),
            h12_mixed_different_first_action=pairs_with_different_actions(valid_h12,'h12_label','success_1','budgeted_0'),
            h12_mixed_same_first_action=same_action_mixed,broad_success_vs_censored=broad,
            L50_label_counts=dict(collections.Counter(c['L50_label'] for c in valid_end)),
            all_first_action_L50_label_counts=dict(collections.Counter(c['L50_label'] for c in candidates)),
            L50_observed_mixed={'success_1','task_budget_0'} <= {c['L50_label'] for c in valid_end},
            all_first_action_L50_observed_mixed={'success_1','task_budget_0'} <= {c['L50_label'] for c in candidates},
            L50_mixed_different_first_action=pairs_with_different_actions(valid_end,'L50_label','success_1','task_budget_0'),
            all_first_action_L50_mixed_different_first_action=pairs_with_different_actions(candidates,'L50_label','success_1','task_budget_0'),
            L50_mixed_same_first_action=any({'success_1','task_budget_0'} <= {c['L50_label'] for c in valid_end if c['first_action']==a} for a in {c['first_action'] for c in valid_end}),
            h12_windows=h12,maximal_endpoints=candidates)
        groups.append(group)
    return groups,audit,excluded

def summarize(groups):
    result={}
    for depth_name,predicate in [('all_depths',lambda g:True),('root',lambda g:g['depth']==0),
                                 ('nonroot',lambda g:g['depth']>0),('depth_ge6',lambda g:g['depth']>=6)]:
        gs=[g for g in groups if predicate(g)]
        out=dict(observed_multi_suffix_groups=len(gs),valid_multi_suffix_groups=sum(g['valid_h12_windows']>=2 for g in gs))
        for name in ['strict_terminal_mixed','h12_observed_mixed','h12_mixed_different_first_action',
                     'L50_observed_mixed','all_first_action_L50_observed_mixed','L50_mixed_different_first_action',
                     'all_first_action_L50_mixed_different_first_action','L50_mixed_same_first_action',
                     'all_first_action_h12_observed_mixed','all_first_action_h12_mixed_different_first_action','all_first_action_broad_success_vs_censored',
                     'h12_mixed_same_first_action','broad_success_vs_censored']:
            selected=[g for g in gs if g[name]]
            out[name]=dict(groups=len(selected),task_seed_pairs=len({(g['task_id'],g['seed']) for g in selected}),
                tasks=len({g['task_id'] for g in selected}),scenes=len({g['scene_group'] for g in selected}),
                episode_units=len({(g['task_id'],g['seed'],g['arm']) for g in selected}))
        out['valid_h12_window_labels_nested_counts']=dict(sum((collections.Counter(g['h12_label_counts']) for g in gs),collections.Counter()))
        out['all_first_action_h12_window_labels_nested_counts']=dict(sum((collections.Counter(g['all_first_action_h12_label_counts']) for g in gs),collections.Counter()))
        out['valid_L50_endpoint_labels_nested_counts']=dict(sum((collections.Counter(g['L50_label_counts']) for g in gs),collections.Counter()))
        out['all_first_action_L50_endpoint_labels_nested_counts']=dict(sum((collections.Counter(g['all_first_action_L50_label_counts']) for g in gs),collections.Counter()))
        result[depth_name]=out
    return result

def main():
    by_episode=collections.defaultdict(list);by_pair=collections.defaultdict(list);stops=collections.Counter();h=hashlib.sha256();frozen={}
    with tarfile.open(ARCHIVE,'r:gz') as archive:
        for name in ['tree_runner.py','env_adapter.py']:
            frozen[name]=hashlib.sha256(archive.extractfile('w2s/agentic/'+name).read()).hexdigest()
    manifest=json.loads((SOURCE.parent/'manifest.json').read_text(encoding='utf8'))
    assert all(manifest['config']['code_sha256'][name]==value for name,value in frozen.items())
    success_support=collections.defaultdict(list);decode_totals=collections.Counter();success_eps=0
    with SOURCE.open('rb') as f:
        for line,raw in enumerate(f,1):
            h.update(raw);row=json.loads(raw);rawhash=hashlib.sha256(raw).hexdigest()
            successes=[b for b in row['branches'] if b['y']==1]
            assert len(successes)<=1 and len(successes)==row['Y_commit']
            decode_totals[row['arm']]+=row['cost']['executor_decode']
            if successes:
                success_eps+=1;success_support[row['arm']].append((row['task_id'],row['scene_group']))
            for b in row['branches']:
                entry=(row,line,rawhash,b);by_episode[row['task_id'],row['seed'],row['arm']].append(entry)
                by_pair[row['task_id'],row['seed']].append(entry);stops[b['stop_reason'],b['y'],b['steps'][-1]['raw_env_done']]+=1
    all_groups=[];audits=[];excluded=[]
    for scope,mapping in [('within_arm',by_episode),('cross_arm_pooled',by_pair)]:
        for key,records in mapping.items():
            groups,audit,removed=groups_for(records,scope,key);all_groups.extend(groups)
            audits.append(dict(scope=scope,key=list(key),**audit));excluded.extend(dict(scope=scope,key=list(key),**r) for r in removed)
    write('TRAINING_SIGNAL_SUMMARY.json',dict(date='2026-11-30',horizon=H,source_sha256=h.hexdigest(),
        mode='validate',verification='ANALYZED',rows=len(by_episode),task_seed_pairs=len(by_pair),frozen_source_sha256=frozen,
        stop_classes=[dict(stop_reason=k[0],y=k[1],raw_env_done=k[2],n=v) for k,v in sorted(stops.items())],
        within_arm={arm:summarize([g for g in all_groups if g['scope']=='within_arm' and g['arm']==arm]) for arm in ARMS},
        cross_arm_pooled=summarize([g for g in all_groups if g['scope']=='cross_arm_pooled']),
        success_leaf_support={arm:dict(success_leaves=len(success_support[arm]),tasks=len({p[0] for p in success_support[arm]}),
                                      scenes=len({p[1] for p in success_support[arm]})) for arm in ARMS},
        executor_decode_description={arm:dict(actual_executor_decode=decode_totals[arm],
            all_first_h12_mixed_groups_per_1000_decode=1000*sum(g['all_first_action_h12_observed_mixed'] for g in all_groups if g['scope']=='within_arm' and g['arm']==arm)/decode_totals[arm],
            valid_first_h12_mixed_groups_per_1000_decode=1000*sum(g['h12_observed_mixed'] for g in all_groups if g['scope']=='within_arm' and g['arm']==arm)/decode_totals[arm]) for arm in ARMS},
        by_task_type={kind:{arm:summarize([g for g in all_groups if g['scope']=='within_arm' and g['arm']==arm and g['task_type']==kind])
                      for arm in ARMS} for kind in sorted({g['task_type'] for g in all_groups})},
        path_dedup_audits=audits,boundary='Mixed finite-horizon observed continuations are not absorbing failure labels or IID samples; nested prefixes are dependent.'))
    with (OUT/'TRAINING_SIGNAL_GROUPS.jsonl').open('w',encoding='utf8') as f:
        for group in all_groups:f.write(json.dumps(group,ensure_ascii=False,separators=(',',':'))+'\n')
    with (OUT/'TRAINING_SIGNAL_EXCLUDED_ANCESTORS.jsonl').open('w',encoding='utf8') as f:
        for item in excluded:f.write(json.dumps(item,ensure_ascii=False,separators=(',',':'))+'\n')
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==h.hexdigest()
    write('TRAINING_SIGNAL_VERIFICATION.json',dict(passed=True,source_unchanged=True,source_sha256=h.hexdigest(),
        frozen_archive_sources_match_manifest=True,groups=len(all_groups),within_arm_episodes=len(by_episode),
        cross_arm_task_seed_pairs=len(by_pair),same_exact_path_label_conflicts=0,same_h12_window_label_conflicts=0,
        shared_prefix_public_view_conflicts=0,scope='Recorded-path grouping only; no environment/model rerun',
        successful_episodes=success_eps,successful_leaves=sum(len(x) for x in success_support.values()),max_success_leaves_per_episode=1,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        plan_sha256=hashlib.sha256((OUT/'TRAINING_SIGNAL_PLAN.md').read_bytes()).hexdigest()))
    print(json.dumps(dict(groups=len(all_groups),within_arm=sum(g['scope']=='within_arm' for g in all_groups),
                         pooled=sum(g['scope']=='cross_arm_pooled' for g in all_groups)),ensure_ascii=False))

if __name__=='__main__':main()
