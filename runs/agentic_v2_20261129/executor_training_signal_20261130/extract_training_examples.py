"""Extract exact recorded actor-prefix examples with complete public paths."""
import hashlib
import json
from pathlib import Path
import tarfile

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'results_dev_dual_v2_20261130/confirm_v2/episodes.jsonl'

def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    targets=[dict(arm='D3_1B',contains='SoapBar-None-Cabinet-403',depth=18,mode='L50'),
             dict(arm='D3_1B',contains='SoapBar-None-Cabinet-403',depth=6,mode='h12'),
             dict(arm='D3_1B',contains='CreditCard-None-Desk-307',depth=None,mode='broad'),
             dict(arm='N_X',contains='HandTowel-None-Toilet-409',depth=None,mode='broad')]
    groups=[json.loads(line) for line in (OUT/'TRAINING_SIGNAL_GROUPS.jsonl').open(encoding='utf8')]
    rows={i:json.loads(raw) for i,raw in enumerate(SOURCE.open('rb'),1)}
    examples=[]
    for spec in targets:
        possible=[g for g in groups if g['scope']=='within_arm' and g['arm']==spec['arm'] and spec['contains'] in g['task_id']
                  and g['depth']>0 and (spec['depth'] is None or g['depth']==spec['depth'])]
        selected=None
        for g in sorted(possible,key=lambda x:-x['depth']):
            cs=g['h12_windows'] if spec['mode']=='h12' else g['maximal_endpoints']
            key='h12_label' if spec['mode']=='h12' else 'L50_label' if spec['mode']=='L50' else 'endpoint_label'
            good='success_1' if spec['mode'] in ['h12','L50'] else 'success'
            bad='budgeted_0' if spec['mode']=='h12' else 'task_budget_0' if spec['mode']=='L50' else 'censored_non_success'
            for a in cs:
                for b in cs:
                    if a[key]==good and b[key]==bad and a['first_action']!=b['first_action'] and a['first_action_valid_feedback']:
                        selected=(g,a,b);break
                if selected:break
            if selected:break
        if not selected:continue
        g,a,b=selected;trajectories=[];payloads=[]
        for candidate in [a,b]:
            refs=candidate.get('source_refs',candidate.get('sources'))
            ref=refs[0];row=rows[ref['source_line']];branch=next(x for x in row['branches'] if x['branch_id']==ref['branch_id'])
            depth=g['depth'];suffix=candidate['suffix_actions'];assert branch['actions'][:depth]==g['prefix_actions']
            assert branch['actions'][depth:depth+len(suffix)]==suffix
            prefix_steps=branch['steps'][:depth+1]
            payload=dict(goal=branch['goal'],obs=prefix_steps[-1]['obs'],admissible=prefix_steps[-1]['admissible'],
                public_history=dict(actions=branch['actions'][:depth],steps=prefix_steps))
            payloads.append(payload)
            trajectories.append(dict(label=candidate[key],
                suffix_actions=suffix,suffix_steps=branch['steps'][depth:depth+len(suffix)+1],source=ref,
                branch_full_path_length=len(branch['actions']),branch_stop_reason=branch['stop_reason'],branch_y=branch['y'],
                branch_final_raw_env_done=branch['steps'][-1]['raw_env_done']))
        assert payloads[0]==payloads[1]
        examples.append(dict(mode=spec['mode'],task_id=g['task_id'],seed=g['seed'],arm=g['arm'],group_id=g['group_id'],
            depth=g['depth'],common_prefix_actions=g['prefix_actions'],common_prefix_steps=payloads[0]['public_history']['steps'],
            goal=payloads[0]['goal'],same_public_actor_history=True,public_actor_history_sha256=digest(payloads[0]),
            actual_actor_serialized_input_reconstructed=False,
            caveat='Architecture X base actor inputs derive from common goal/public history. Final logs lack original serialized model prompts, sampling keys and O candidate provenance; controller inputs may differ.',
            continuations=trajectories))
    assert len(examples)>=2 and any(e['mode']=='h12' for e in examples) and any(e['mode']=='broad' for e in examples)
    (OUT/'TRAINING_SIGNAL_EXAMPLES.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps([dict(task=e['task_id'],arm=e['arm'],depth=e['depth'],mode=e['mode']) for e in examples],ensure_ascii=False))

if __name__=='__main__':main()
