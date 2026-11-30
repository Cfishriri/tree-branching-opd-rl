"""Independent path-set audit of stored continuation groups and examples."""
import collections
import hashlib
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'results_dev_dual_v2_20261130/confirm_v2/episodes.jsonl'

def main():
    rows={};pool=collections.defaultdict(dict);episode=collections.defaultdict(dict);raw_hashes={}
    for n,raw in enumerate(SOURCE.open('rb'),1):
        r=json.loads(raw);rows[n]=r;raw_hashes[n]=hashlib.sha256(raw).hexdigest()
        for b in r['branches']:
            actions=tuple(b['actions']);episode[r['task_id'],r['seed'],r['arm']][actions]=b
            pool[r['task_id'],r['seed']][actions]=b
    maximal={}
    for scope,mapping in [('within_arm',episode),('cross_arm_pooled',pool)]:
        for key,paths in mapping.items():
            parents={p[:i] for p in paths for i in range(len(p))}
            maximal[scope,key]={p:b for p,b in paths.items() if p not in parents}
    group_count=0;window_count=0;endpoint_count=0;aggregate=collections.Counter()
    for raw in (OUT/'TRAINING_SIGNAL_GROUPS.jsonl').open(encoding='utf8'):
        g=json.loads(raw);key=(g['task_id'],g['seed'],g['arm']) if g['scope']=='within_arm' else (g['task_id'],g['seed'])
        paths=maximal[g['scope'],key];prefix=tuple(g['prefix_actions']);d=len(prefix)
        descendants={p:b for p,b in paths.items() if len(p)>d and p[:d]==prefix}
        assert len(descendants)==g['distinct_maximal_endpoints']
        expected_windows={};valid_windows={};L50=[];valid_L50=[]
        for p,b in descendants.items():
            suffix=p[d:];success=b['y']==1 and b['steps'][-1]['raw_env_done']
            task_zero=len(p)==50 and b['steps'][-1]['local_step_limit_reached'] and b['y']==0
            label='success_1' if success else 'task_budget_0' if task_zero else 'censored'
            L50.append((suffix[0],label))
            valid=suffix[0]!='INVALID' and suffix[0] in b['steps'][d]['admissible'] and b['steps'][d+1]['obs'].strip().casefold()!='nothing happens.'
            if valid:valid_L50.append((suffix[0],label))
            w=suffix[:12]
            label12='success_1' if success and len(suffix)<=12 else 'budgeted_0' if len(suffix)>=12 or (b['steps'][-1]['raw_env_done'] and b['y']==0) else 'censored'
            expected_windows[w]=label12
            if valid:valid_windows[w]=label12
        assert len(expected_windows)==g['distinct_h12_windows']
        assert {'success_1','task_budget_0'} <= {x[1] for x in L50} if g['all_first_action_L50_observed_mixed'] else not ({'success_1','task_budget_0'} <= {x[1] for x in L50})
        def mixed(values,zero):return {'success_1',zero} <= {x[1] for x in values}
        def different(values,zero):return any(a[0]!=b[0] for a in values if a[1]=='success_1' for b in values if b[1]==zero)
        assert mixed(valid_L50,'task_budget_0')==g['L50_observed_mixed']
        assert different(valid_L50,'task_budget_0')==g['L50_mixed_different_first_action']
        assert different(L50,'task_budget_0')==g['all_first_action_L50_mixed_different_first_action']
        wh=[(p[0],label) for p,label in expected_windows.items()]
        wv=[(p[0],label) for p,label in valid_windows.items()]
        assert mixed(wv,'budgeted_0')==g['h12_observed_mixed']
        assert mixed(wh,'budgeted_0')==g['all_first_action_h12_observed_mixed']
        assert different(wv,'budgeted_0')==g['h12_mixed_different_first_action']
        assert different(wh,'budgeted_0')==g['all_first_action_h12_mixed_different_first_action']
        for w in g['h12_windows']:
            assert expected_windows[tuple(w['suffix_actions'])]==w['h12_label'];window_count+=1
        for c in g['maximal_endpoints']:
            full=prefix+tuple(c['suffix_actions']);assert full in descendants
            for ref in c['sources']:
                row=rows[ref['source_line']];b=next(x for x in row['branches'] if x['branch_id']==ref['branch_id'])
                assert tuple(b['actions'])==full and row['unit_id']==ref['unit_id']
                assert ref['source_line_sha256']==raw_hashes[ref['source_line']]
            endpoint_count+=1
        if g['scope']=='within_arm':
            aggregate[g['arm'],'L50all']+=g['all_first_action_L50_observed_mixed']
            aggregate[g['arm'],'L50valid']+=mixed(valid_L50,'task_budget_0')
        group_count+=1
    s=json.loads((OUT/'TRAINING_SIGNAL_SUMMARY.json').read_text(encoding='utf8'))
    for arm,summary in s['within_arm'].items():
        assert summary['all_depths']['all_first_action_L50_observed_mixed']['groups']==aggregate[arm,'L50all']
        assert summary['all_depths']['L50_observed_mixed']['groups']==aggregate[arm,'L50valid']
    examples=json.loads((OUT/'TRAINING_SIGNAL_EXAMPLES.json').read_text(encoding='utf8'))
    for e in examples:
        for c in e['continuations']:
            ref=c['source'];row=rows[ref['source_line']];b=next(x for x in row['branches'] if x['branch_id']==ref['branch_id'])
            d=e['depth'];assert b['steps'][:d+1]==e['common_prefix_steps']
            assert b['actions'][:d]==e['common_prefix_actions']
            assert b['actions'][d:d+len(c['suffix_actions'])]==c['suffix_actions']
            assert b['steps'][d:d+len(c['suffix_actions'])+1]==c['suffix_steps']
    result=dict(passed=True,independent_group_checks=group_count,h12_window_checks=window_count,
        maximal_endpoint_checks=endpoint_count,full_examples_checked=len(examples),
        valid_first_flags_independently_recomputed=True,L50_and_h12_mixed_and_different_first_flags_checked=True,
        summary_L50_counts_match=True,scope='Independent raw path sets; no model/environment rerun')
    (OUT/'TRAINING_SIGNAL_INDEPENDENT_VERIFICATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
