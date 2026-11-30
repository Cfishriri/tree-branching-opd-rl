"""Metadata freezing, stage coverage, clustered inference and no-GPU queue checks."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest

from scripts import agentic_v2_queue as queue
from w2s.agentic.controllers import V2_MAIN_ARMS
from w2s.agentic.data_manifest import TASK_TYPES, build_v2_manifest, digest, select_v2_diverse, validate_v2_isolation
from w2s.agentic.ledger import Cost
from w2s.agentic.models import AgenticModelBackend
from w2s.agentic.mve_runner import main
from w2s.agentic.v2_runner import (load_v2_tasks, task_units, summarize_v2, frozen_configuration,
    validate_previous_stage, validate_v2_admission, protocol_gate)
from w2s.agentic.v2_validation import run_noninterference_audit


@pytest.fixture
def frozen(tmp_path):
    source=tmp_path/'source';source.mkdir()
    manifest=dict(kind='synthetic_smoke_v1',partitions={})
    for partition,count in (('train_smoke',1),('train_dev',4),('train_sealed',15)):
        rows=[]
        for kind in TASK_TYPES:
            for index in range(count):
                game=f'synthetic://{kind}/{partition}-{index}'
                rows.append(dict(task_id=f'{partition}/{kind}/{index}',partition=partition,task_type=kind,
                    scene_group=f'{partition}-scene-{index}',game_file=game,
                    game_sha256=hashlib.sha256(game.encode()).hexdigest(),seed=9,
                    hidden_score=999,goal='must not be copied into metadata'))
        path=source/(partition+'.jsonl')
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        manifest['partitions'][partition]=dict(file=path.name,count=len(rows),sha256=digest(path))
    path=source/'source.json';path.write_text(json.dumps(manifest),encoding='utf-8')
    build_v2_manifest(path,tmp_path/'frozen')
    return tmp_path/'frozen/alfworld_v2_manifest.json'


def test_frozen_diverse_selection_no_goal_outcome_access_and_cardinality(frozen):
    manifest,subsets=load_v2_tasks(frozen)
    assert [len(task_units(manifest,subsets,s)) for s in ('preflight_v2','dev_v2','confirm_v2')]==[30,168,900]
    for rows in subsets.values():
        assert not any('goal' in r or 'hidden_score' in r for r in rows)
    rows=subsets['confirm_v2_90']
    assert all(len({r['scene_group'] for r in rows if r['task_type']==kind})==15 for kind in TASK_TYPES)
    assert manifest['partitions']['confirm_v2_90']['unique_scene_groups']==15
    units=task_units(manifest,subsets,'confirm_v2')
    assert len({u['unit_id'] for u in units})==900
    shards=[units[i::3] for i in range(3)]
    assert all(len(shard)==300 for shard in shards)
    assert all({u['task']['task_type'] for u in shard}==set(TASK_TYPES) and
               {u['arm'] for u in shard}==set(V2_MAIN_ARMS) for shard in shards)
    assert set.union(*({u['unit_id'] for u in shard} for shard in shards))=={u['unit_id'] for u in units}
    with pytest.raises(FileExistsError):build_v2_manifest(frozen,frozen.parent)


def test_each_type_distinct_scene_precedes_repetition():
    rows=[]
    for kind in TASK_TYPES:
        for i in range(40):
            rows.append(dict(task_id=kind+str(i),task_type=kind,scene_group=str(i%17)))
    selected=select_v2_diverse(rows,15,3,require_unique=True)
    assert all(len({r['scene_group'] for r in selected if r['task_type']==kind})==15 for kind in TASK_TYPES)
    for row in rows:row['scene_group']='one'
    with pytest.raises(ValueError,match='unique scene underfill'):
        select_v2_diverse(rows,15,3,require_unique=True)


def test_manifest_tampering_and_unique_scene_violation_fail(frozen):
    entry=json.loads(frozen.read_text())['partitions']['confirm_v2_90']
    path=frozen.parent/entry['file'];path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError,match='SHA-256'):load_v2_tasks(frozen)


def test_training_isolation_honors_frozen_scene_or_trial_contract():
    pools={'dev':[dict(task_id='a',game_sha256='x',scene_group='same',isolation_group='trial:a')],
           'sealed':[dict(task_id='b',game_sha256='y',scene_group='same',isolation_group='trial:b')]}
    assert validate_v2_isolation(pools,'trial_id') is None
    with pytest.raises(ValueError,match='scene_group'):validate_v2_isolation(pools,'scene_group')
    pools['sealed'][0]['isolation_group']='trial:a'
    with pytest.raises(ValueError,match='isolation_group'):validate_v2_isolation(pools,'trial_id')


def test_cluster_pairing_averages_seeds_and_uses_simultaneous_intervals():
    rows=[]
    for task in range(6):
        for seed in (1,2):
            for arm in V2_MAIN_ARMS:
                y=int(arm=='D3_1B' and seed==1)
                rows.append(dict(task_id=str(task),scene_group=str(task//2),task_type=TASK_TYPES[task],seed=seed,arm=arm,
                    Y_commit=y,Y_any=y,episode_stop_reason='public_success' if y else 'exploration_exhausted',
                    public_success_E=10 if y else None,cost=dict(E=10 if y else 160,K_eff=[],
                        live_steps=10 if y else 160,spec_steps=0,replay_steps=0,reset_calls=1,
                        executor_seconds=0,controller_seconds=0,wall_seconds=1)))
    summary=summarize_v2(rows,samples=200,confirm=True)
    for arm,comparison in summary['comparisons'].items():
        assert comparison['difference']==.5 and comparison['tasks']==6 and comparison['scene_clusters']==3
        assert comparison['seeds_averaged_within_task']==2
        assert comparison['alpha']==pytest.approx(.05 if arm=='D_no_fork' else .05/3)
    with pytest.raises(ValueError,match='Incomplete'):
        summarize_v2(rows[:-1],samples=200,confirm=True)


def test_full_public_noninterference_receipt_all_nine_arms():
    receipt=run_noninterference_audit()
    assert receipt['passed'] and len(receipt['arms'])==9
    assert 'expert_plan' in receipt['tampered_fields']


def test_three_stage_cpu_smoke_pipeline_exact_30_168_900(frozen,tmp_path):
    previous=None
    for stage,count in (('preflight_v2',30),('dev_v2',168),('confirm_v2',900)):
        output=tmp_path/stage
        argv=['--stage',stage,'--data-manifest',str(frozen),'--output',str(output),'--smoke']
        if previous:argv+=['--previous-stage',str(previous)]
        assert main(argv)==0,(output/'status.json').read_text()
        status=json.loads((output/'status.json').read_text())
        assert status['status']=='completed' and status['gate_passed'] and status['processed_episodes']==count
        previous=output/'status.json'
    summary=json.loads((tmp_path/'confirm_v2/summary.json').read_text())
    assert set(summary['comparisons'])=={'N_X','T_rule','H4','D_no_fork'}
    assert main(argv)==1  # Outputs are never reused/retried.


def test_stage_refuses_missing_previous_gate_or_unverified_probe(frozen,tmp_path):
    output=tmp_path/'blocked'
    assert main(['--stage','dev_v2','--data-manifest',str(frozen),'--output',str(output),'--smoke'])==1
    assert 'previous stage' in json.loads((output/'status.json').read_text())['error']


def test_previous_stage_rejects_frozen_config_charge_and_unit_tampering(frozen,tmp_path):
    from w2s.agentic.mve_runner import build_parser
    output=tmp_path/'preflight'
    argv=['--stage','preflight_v2','--data-manifest',str(frozen),'--output',str(output),'--smoke']
    assert main(argv)==0
    args=build_parser().parse_args(argv)
    manifest,subsets=load_v2_tasks(frozen);config=frozen_configuration(args,manifest)
    assert validate_previous_stage(output/'status.json','preflight_v2',config,manifest,subsets)
    changed=dict(config,h=11)
    with pytest.raises(ValueError,match='different frozen configuration'):
        validate_previous_stage(output/'status.json','preflight_v2',changed,manifest,subsets)
    path=output/'episodes.jsonl';original=path.read_text(encoding='utf-8')
    rows=[json.loads(line) for line in original.splitlines()]
    rows[0]['scene_group']='different'
    with pytest.raises(ValueError,match='metadata'):
        protocol_gate(rows,task_units(manifest,subsets,'preflight_v2'))
    rows=[json.loads(line) for line in original.splitlines()]
    rows[0]['cost']['executor_prefill']+=1
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
    with pytest.raises(ValueError,match='Charge-log cost mismatch'):
        validate_previous_stage(output/'status.json','preflight_v2',config,manifest,subsets)


def test_real_worker_rejects_unmanaged_entry_before_model_load(monkeypatch,tmp_path):
    from w2s.agentic import v2_runner
    monkeypatch.setattr(v2_runner,'__file__',str(tmp_path/'v2_runner.py'))
    with pytest.raises(RuntimeError,match='independent new-server release'):
        validate_v2_admission(None)


def tiny_cpu_backend():
    import torch
    from transformers import Qwen3Config,Qwen3ForCausalLM
    torch.manual_seed(9)
    config=Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,head_dim=16,max_position_embeddings=128,
        eos_token_id=39,pad_token_id=0)
    model=Qwen3ForCausalLM(config).eval()
    backend=AgenticModelBackend(smoke=True)
    backend.smoke=False;backend.models['executor']=model
    class Tokenizer:
        def apply_chat_template(self,*args,**kwargs):return [1,2,3]
        def encode(self,text,**kwargs):return [4+(ord(c)%30) for c in text]
    backend.tokenizers['executor']=Tokenizer()
    return backend,model


def test_HF_constrained_scoring_full_actions_and_all_forward_tokens():
    import torch
    backend,model=tiny_cpu_backend()
    calls=[];outputs=[];cache_lengths=[]
    def before(_,args,kwargs):
        calls.append(kwargs['input_ids'].shape[1])
        assert kwargs['use_cache'] and 'attention_mask' in kwargs and 'cache_position' in kwargs
        if 'past_key_values' in kwargs:cache_lengths.append(kwargs['past_key_values'].get_seq_length())
    hook=model.register_forward_pre_hook(before,with_kwargs=True)
    after=model.register_forward_hook(lambda _,args,output:outputs.append(output.logits.detach().clone()))
    try:
        result=backend.select_legal_action([{'role':'user','content':'paid public actor history'}],
            ['inventory','open cabinet 10'],key=('task',1,'prefix','supplement',0))
    finally:hook.remove();after.remove()
    assert result.texts[0] in ('inventory','open cabinet 10')
    assert len(calls)==3 and len(result.token_ids)==2
    assert result.cost.executor_prefill==calls[0] and cache_lengths==[calls[0]]*2
    assert result.cost.executor_prefill+result.scored_action_tokens==sum(calls)
    assert result.cost.executor_decode==0 and result.forward_tokens==sum(calls)
    assert result.scored_action_tokens==sum(map(len,result.token_ids))
    assert all(len(tokens)>0 for tokens in result.token_ids)
    assert result.cost.executor_cached==calls[0]*2
    prefix=backend._tokens([], 'executor')+backend.tokenizers['executor'].encode('Thought: Select a legal action.\nAction:')
    errors=[];scores=[]
    with torch.inference_mode():
        for i,ids in enumerate(result.token_ids):
            full=model(input_ids=torch.tensor([prefix+list(ids)]),use_cache=False).logits
            reference=full[0,len(prefix)-1:len(prefix)+len(ids)-1].float().log_softmax(-1)
            cached=torch.cat((outputs[0][0,-1:],outputs[i+1][0,:-1])).float().log_softmax(-1)
            target=torch.tensor(ids)[:,None]
            errors.append(float((cached.gather(-1,target)-reference.gather(-1,target)).abs().max()))
            scores.append(float(reference.gather(-1,target).sum()))
    assert max(errors)<1e-4
    assert result.texts==(sorted(['inventory','open cabinet 10'])[max(range(2),key=lambda i:scores[i])],)


@pytest.fixture
def queue_plan(frozen,tmp_path):
    root=tmp_path;code=root/'releases/v2';code.mkdir(parents=True)
    (code/'w2s').mkdir();shutil.copyfile('w2s/__init__.py',code/'w2s/__init__.py')
    shutil.copytree('w2s/agentic',code/'w2s/agentic',ignore=shutil.ignore_patterns('__pycache__'))
    asset=root/'asset';asset.write_text('pinned')
    return dict(schema_version=2,protocol='v2',local_test=True,working_dir=str(root),code_dir=str(code),
        run_dir=str(root/'runs/queue'),state_dir=str(root/'runs/queue/state'),python=sys.executable,
        data_manifest=str(frozen),assets=[dict(path=str(asset),sha256=digest(asset))],max_parallel_gpus=2,
        min_free_mib=65536,confirm_delay_seconds=0,auto_confirm=True)


def gpu(uuid):
    return dict(uuid=uuid,index=0,name='A800',used_mib=0,free_mib=81920,total_mib=81920,
                util_percent=0,processes_known=True,processes=[])


def test_queue_multi_gpu_cpu_smoke_barriers_and_all_units_once(queue_plan):
    inventory=lambda:[gpu('GPU-test-a'),gpu('GPU-test-b')]
    assert queue.run_queue(queue_plan,local_test=True,idle_seconds=0,poll_seconds=.05,query=inventory)==0
    state=json.loads((Path(queue_plan['state_dir'])/'status.json').read_text(encoding='utf-8'))
    assert state['status']=='completed' and len(state['jobs'])==6
    for stage,count in (('preflight_v2',30),('dev_v2',168),('confirm_v2',900)):
        status=json.loads((Path(queue_plan['run_dir'])/stage/'status.json').read_text())
        assert status['processed_episodes']==status['target_episodes']==count
        assert status['gate_passed']
    assert set(state['revised_estimates'])=={'dev_v2','confirm_v2'}
    assert queue.run_queue(queue_plan,local_test=True,idle_seconds=0,poll_seconds=.05,query=inventory)==1


@pytest.mark.parametrize('no_wait',[False,True])
def test_queue_STOP_preserved_and_no_process_started(queue_plan,no_wait):
    queue_plan['iteration_no_idle_wait']=no_wait
    run=Path(queue_plan['run_dir']);run.mkdir(parents=True);(run/'STOP').write_text('historical stop')
    assert queue.run_queue(queue_plan,local_test=True,idle_seconds=0,poll_seconds=.05,
        query=lambda:pytest.fail('STOP must precede GPU query'),popen=lambda *a,**k:pytest.fail('STOP must prevent launch'))==0
    assert (run/'STOP').read_text()=='historical stop'


@pytest.mark.parametrize('no_wait',[False,True])
def test_queue_failure_no_retry_or_peer_signals(queue_plan,no_wait):
    queue_plan['iteration_no_idle_wait']=no_wait
    calls=[]
    class Failed:
        returncode=1;pid=123
        def poll(self):return 1
    def spawn(*args,**kwargs):calls.append(args);return Failed()
    assert queue.run_queue(queue_plan,local_test=True,idle_seconds=0,poll_seconds=.01,
        query=lambda:[gpu('GPU-failure')],popen=spawn)==1
    assert len(calls)==1
    assert not (Path(queue_plan['run_dir'])/'dev_v2').exists()


@pytest.mark.parametrize('no_wait',[False,True])
def test_queue_second_admission_detects_external_process(queue_plan,no_wait):
    queue_plan['iteration_no_idle_wait']=no_wait
    calls=[0]
    def query():
        calls[0]+=1
        assert calls[0]<20, 'Synthetic queue never reached final admission'
        value=gpu('GPU-race')
        if (Path(queue_plan['working_dir'])/'deployment/locks/GPU-race.lock').exists():
            value['processes']=[{'pid':999}]
        return [value]
    assert queue.run_queue(queue_plan,local_test=True,idle_seconds=0,poll_seconds=.01,
        query=query,popen=lambda *a,**kw:pytest.fail('External process must prevent dispatch'))==1
    state=json.loads((Path(queue_plan['state_dir'])/'status.json').read_text(encoding='utf-8'))
    assert 'admission changed after UUID lock' in state['error']


def test_queue_asset_mismatch_and_path_escape_fail_before_dispatch(queue_plan):
    Path(queue_plan['assets'][0]['path']).write_text('tampered')
    with pytest.raises(ValueError,match='Asset hash mismatch'):queue.check_plan(queue_plan,local_test=True)
    queue_plan['assets'][0]['sha256']=digest(queue_plan['assets'][0]['path'])
    queue_plan['state_dir']=str(Path(queue_plan['working_dir']).parent/'escape')
    with pytest.raises(ValueError,match='escapes permitted root'):queue.check_plan(queue_plan,local_test=True)
