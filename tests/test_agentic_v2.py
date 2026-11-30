"""V2 behavior acceptance, exact-prefix replay and hidden-state noninterference."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from w2s.agentic import env_adapter
from w2s.agentic.controllers import V2_ARMS, V2_MAIN_ARMS, V2_DIAGNOSTIC_ARMS, v2_feasible, v2_review_gate
from w2s.agentic.env_adapter import AlfworldAdapter, DeterminismError, SealedEvaluator, StepRecord, stable_digest
from w2s.agentic.ledger import Cost, V2Ledger
from w2s.agentic.models import AgenticModelBackend, ProposalBatch, SamplingKeys, controlled_exclusion
from w2s.agentic.tree_runner import V2Branch, V2TreeRunner
from w2s.agentic.world_memory import ActorView, Signals, WorldMemory, prefix_hash


class LoopBackend(AgenticModelBackend):
    def __init__(self, decision='continue'):
        super().__init__(smoke=True)
        self.decision, self.messages_seen = decision, []

    def sample_proposals(self, messages, count, max_new_tokens=96, temperature=.8, *, role='executor'):
        self.messages_seen.append((role, messages))
        text = json.dumps({'decision': self.decision}) if role == 'controller' else 'Action: look'
        return ProposalBatch((text,)*count, Cost(**{role+'_prefill': 1, role+'_decode': count*2}))

    def select_legal_action(self, messages, admissible, *, key):
        choice = 'inventory' if 'inventory' in admissible else sorted(admissible)[0]
        return ProposalBatch((choice,), Cost(executor_prefill=1, executor_decode=1))


def run_loop(arm='D3_1B', E=160, decision='continue', adapter=None, factory=None, config=None):
    adapter = adapter or AlfworldAdapter('synthetic://pick_and_place_simple/0', protocol='v2')
    ledger, backend = V2Ledger(E), LoopBackend(decision)
    runner = V2TreeRunner(adapter, backend, arm, ledger, config, adapter_factory=factory)
    return runner.run(), runner, backend


def test_remote_raw_done_evidence_and_exact_L_boundary():
    root = Path('runs/agentic_v2_20261129')
    first = json.loads((root/'remote_raw_done_probe.json').read_text(encoding='utf-8'))
    success = json.loads((root/'remote_raw_done_policy_probe_v2.json').read_text(encoding='utf-8'))
    assert first['port'] == success['port'] == 34591
    assert success['cuda_visible_devices'] == '' and success['partition_accessed'] == ['train_smoke']
    assert success['public_success_contract_verified'] and len(success['samples']) == 6
    assert all(s['success_at_L50'] and s['raw_done_equivalence'] for s in success['samples'])
    assert all(s['invalid']['moves'] == s['invalid']['moves_before'] and not s['invalid']['raw_done']
               and s['look_steps'] == 60 and not s['look_terminal'] for s in first['samples'])
    assert 'self.state["lost"] = False' in success['frozen_sources']['PddlEnv']


def test_raw_done_never_infers_hidden_won_lost_or_moves_limit():
    adapter = AlfworldAdapter('fake.tw-pddl', protocol='v2')
    state = dict(feedback='same public observation', admissible_commands=['look'], moves=999,
                 won=True, lost=True, reward=100, score=100, expert_plan=['secret'])
    record = adapter._record(state, False)
    assert not record.raw_env_done and not record.done and not record.local_step_limit_reached
    other = AlfworldAdapter('fake.tw-pddl', protocol='v2')._record({**state, 'won':False, 'lost':False, 'score':-9},False)
    assert record == other
    adapter.actions = ['INVALID']*50
    record = adapter._record({**state, 'moves':0},False)
    assert not record.raw_env_done and record.local_step_limit_reached and record.done


class BoundaryAdapter(AlfworldAdapter):
    def __init__(self, *, tamper=False, success_at=50):
        super().__init__('synthetic://pick_and_place_simple/boundary', protocol='v2')
        self.tamper, self.success_at = tamper, success_at

    def _load(self):
        if self._env is not None:
            return
        outer = self
        class Env:
            def reset(self):
                self.n = 0
                return self.state()
            def state(self):
                return dict(obs_raw='You see cabinet '+str(self.n+1)+'.',
                    admissible_commands=('look','inventory'), goal='Put a mug on table 1.',
                    done=self.n == outer.success_at, won=(not (self.n == outer.success_at) if outer.tamper else self.n == outer.success_at),
                    moves=self.n, lost=outer.tamper, score=-99 if outer.tamper else 0, reward=123 if outer.tamper else 0,
                    expert_plan=['hidden tampered plan'] if outer.tamper else [])
            def step(self, action):
                self.n += 1
                return self.state()
            def close(self):
                pass
        self._env = Env()


def test_L50_public_success_has_absolute_priority():
    result, runner, _ = run_loop(adapter=BoundaryAdapter(),factory=BoundaryAdapter)
    assert result.public_success_E == 50 and result.episode_stop_reason == 'public_success'
    assert len(result.chosen.actions) == 50
    assert result.chosen.steps[-1].raw_env_done and result.chosen.steps[-1].local_step_limit_reached
    assert result.y_commit == 1 and runner.ledger.E == 50


@pytest.mark.parametrize('arm,decision', [('N_X','continue'),('D3_1B','continue'),('D3_1B','abandon_branch'),
                                        ('D_no_fork','abandon_branch'),('T_rule','continue'),('H4','continue')])
def test_local_cycle_invalid_abandon_never_early_kill(arm, decision):
    result, runner, _ = run_loop(arm, decision=decision)
    assert result.cost['E'] == 160 and result.episode_stop_reason == 'exploration_exhausted'
    assert result.cost['reset_calls'] < result.cost['R_guard']
    assert result.y_commit == result.y_any == 0
    runner.ledger.assert_conservation()
    assert len(result.cost['six_categories']) == 6


def test_single_remaining_E_executes_continue_and_no_supplement():
    result, _, backend = run_loop(E=1, decision='fork')
    assert result.cost['E'] == 1 and result.cost['draft_count'] == 1
    assert result.cost['constrained_supplement_count'] == 0
    assert len([1 for role,_ in backend.messages_seen if role=='executor']) == 1


def test_global_stop_and_malformed_json_fall_back_to_original_draft():
    class InvalidController(LoopBackend):
        def sample_proposals(self,*args,role='executor',**kwargs):
            if role=='controller':return ProposalBatch((self.decision,),Cost(controller_decode=1))
            return super().sample_proposals(*args,role=role,**kwargs)
    for text in ('{"decision":"stop"}','{broken'):
        backend=InvalidController(text);ledger=V2Ledger(7)
        result=V2TreeRunner(AlfworldAdapter('synthetic://pick_and_place_simple/0',protocol='v2'),
            backend,'D3_1B',ledger).run()
        assert result.cost['E']==7 and result.cost['controller_parse_failures']>0
        assert result.cost['draft_count']==7
        assert result.cost['natural_supplement_count']==result.cost['constrained_supplement_count']==0


def test_O_reuses_then_stops_natural_early_and_constrains_complete_difference():
    ledger, draws = V2Ledger(), []
    def natural():
        draws.append(1)
        return 'LOOK.'
    called=[]
    result=controlled_exclusion('look', [], ('look','inventory','open cabinet 1'),natural,
        lambda actions: called.append(actions) or 'inventory',ledger)
    assert result.actions == ('look','inventory') and len(draws)==2
    assert called == [('inventory','open cabinet 1')]
    assert ledger.metrics['natural_supplement_count']==2 and ledger.metrics['constrained_supplement_count']==1
    ledger=V2Ledger()
    assert controlled_exclusion('look',['inventory'],('look','inventory'),lambda:pytest.fail('extra sampling'),
        lambda _:pytest.fail('extra constraint'),ledger).actions == ('look','inventory')
    result=controlled_exclusion('look',[],('look',),lambda:pytest.fail('empty supplement'),
        lambda _:pytest.fail('empty constraint'),ledger)
    assert result.degenerated and ledger.metrics['fork_degenerated']==1
    assert controlled_exclusion('look',[],('look','LOOK.'),lambda:pytest.fail('canonical duplicate'),
        lambda _:pytest.fail('canonical duplicate'),ledger).degenerated
    with pytest.raises(RuntimeError,match='complete legal difference'):
        controlled_exclusion('look',[],('look','inventory'),lambda:'look',lambda _: 'look',V2Ledger())


def test_feasible_actions_forbid_zero_step_abandon_and_no_fork_has_no_implicit_restore():
    assert v2_feasible('D3_1B',160,0)==('continue','fork')
    assert v2_feasible('D3_1B',1,0)==('continue',)
    assert 'abandon_branch' in v2_feasible('D3_1B',160,1)
    result, _, _ = run_loop('D_no_fork',decision='abandon_branch')
    assert not any(e['category']=='restore' or e['category']=='fork' for e in result.events)
    for event in result.events:
        if event['category']=='control' and event['decision']=='abandon_branch':
            assert 'abandon_branch' in event['feasible_actions']


def test_memory_sibling_physics_provenance_and_exact_prefix_tried_actions():
    env=AlfworldAdapter('synthetic://pick_and_place_simple/0',protocol='v2')
    root=env.reset()
    memory=WorldMemory();memory.register('root',root)
    memory.register('a',root,parent='root');memory.register('b',root,parent='root')
    rec=replace(root,obs='You open cabinet 1. It contains mug 1.',t=1)
    memory.observe('a',[],'open cabinet 1',rec)
    memory.observe('a',['open cabinet 1'],'take mug 1 from cabinet 1',replace(rec,obs='You take mug 1.',t=2))
    a,b=memory.branches['a'],memory.branches['b']
    assert a.physical['held','mug 1'].value=='true' and ('held','mug 1') not in b.physical
    fact=next(f for f in memory.discoveries.values() if f.subject=='mug 1')
    assert fact.source_branch=='a' and fact.source_step==1 and fact.value=='cabinet 1'
    assert 'open cabinet 1' in memory.tried[prefix_hash([])]
    assert 'take mug 1 from cabinet 1' not in memory.tried[prefix_hash([])]
    branch=V2Branch('b',[],[root],goal=env.goal)
    actor=memory.actor_view(branch,env.goal)
    assert set(asdict(actor))=={'goal','obs','admissible','history_messages'}
    control=memory.control_view(branch,env.goal,E_remaining=160,L=50,frontier=[],draft='look',feasible_actions=('continue',))
    assert any(f.source_branch=='a' for f in dict(control.world_memory)['historical_discoveries'])
    env.close()


def test_successful_info_actions_not_invalid_or_stalled_and_failed_put_not_milestone():
    root=StepRecord(0,'You see cabinet 1.',('open cabinet 1',),False,0,'root')
    memory=WorldMemory();memory.register('a',root)
    signals=memory.observe('a',[],'open cabinet 1',replace(root,obs='You open cabinet 1. It contains mug 1.',t=1))
    assert signals.info_gathering and signals.new_facts and not signals.consecutive_invalid and not signals.low_yield_steps
    memory.observe('a',['open cabinet 1'],'put mug 1 in/on table 1',replace(root,obs='Nothing happens.',t=2))
    assert not memory.branches['a'].milestones
    assert v2_review_gate(0,Signals()) and v2_review_gate(3,Signals()) and v2_review_gate(1,Signals(consecutive_invalid=2))


def test_sealed_outcome_survives_handle_reuse_and_stays_closed_before_commit(monkeypatch):
    monkeypatch.setattr(env_adapter,'_IDLE_PDDL_ENVS',[])
    env=BoundaryAdapter(success_at=1);root=env.reset();step=env.step('look')
    branch=V2Branch('old',['look'],[root,step],goal=env.goal)
    vault=SealedEvaluator();vault.capture(env.seal('old'));env.close()
    env.tamper=True;env.reset();env.step('look')
    with pytest.raises(RuntimeError,match='submission'):
        vault.evaluate_explored(branch)
    vault.mark_committed(branch)
    assert vault.evaluate_committed(branch)==1
    with pytest.raises(RuntimeError):vault.mark_committed(branch)
    env.close()


def test_replay_mismatch_fails_closed_once(monkeypatch):
    original=AlfworldAdapter.step
    calls=[]
    def step(self,action):
        record=original(self,action)
        if calls and self is not calls[0]:
            return replace(record,step_digest='tampered')
        if not calls:calls.append(self)
        return record
    monkeypatch.setattr(AlfworldAdapter,'step',step)
    class LateFork(LoopBackend):
        def sample_proposals(self,messages,count,*args,role='executor',**kwargs):
            if role=='controller':
                depth=json.loads(messages[-1]['content'])['current_branch']['depth']
                return ProposalBatch((json.dumps({'decision':'fork' if depth>=3 else 'continue'}),),Cost())
            return super().sample_proposals(messages,count,*args,role=role,**kwargs)
    with pytest.raises(DeterminismError):
        V2TreeRunner(BoundaryAdapter(),LateFork(), 'D3_1B',V2Ledger(40),adapter_factory=BoundaryAdapter).run()


def test_hidden_noninterference_end_to_end_and_raw_terminal_is_public():
    a,ar,ab=run_loop(adapter=BoundaryAdapter(),factory=BoundaryAdapter)
    b,br,bb=run_loop(adapter=BoundaryAdapter(tamper=True),factory=lambda:BoundaryAdapter(tamper=True))
    assert a.chosen.actions==b.chosen.actions and a.chosen.branch_id==b.chosen.branch_id
    assert a.episode_stop_reason==b.episode_stop_reason=='public_success'
    assert ab.messages_seen==bb.messages_seen
    assert ar.memory.discoveries==br.memory.discoveries
    assert [e for e in a.events if e['category']=='control']==[e for e in b.events if e['category']=='control']
    assert a.y_commit!=b.y_commit  # Hidden labels may alter post-submission evaluation only.
    c,_,_=run_loop(adapter=BoundaryAdapter(success_at=49),factory=lambda:BoundaryAdapter(success_at=49))
    assert c.public_success_E==49 and len(c.chosen.actions)==49


def test_unverified_raw_terminal_uses_conservative_local_end_and_full_budget():
    result,_,_=run_loop(E=8,adapter=BoundaryAdapter(success_at=2),factory=lambda:BoundaryAdapter(success_at=2),
                        config={'public_success_verified':False})
    assert result.cost['E']==8 and result.episode_stop_reason=='exploration_exhausted'
    assert any(e['reason']=='unverified_raw_terminal' for e in result.local_end_reasons)


def test_rng_purpose_isolation_and_exact_sampling_key():
    one,two=SamplingKeys('task',9),SamplingKeys('task',9)
    assert one.next('prefix','actor')==('task',9,'prefix','actor',0)
    one.next('prefix','controller');one.next('prefix','supplement')
    two.next('prefix','actor')
    assert one.next('prefix','actor')==two.next('prefix','actor')


@pytest.mark.parametrize('arm',V2_ARMS)
def test_all_nine_arms_smoke_run_without_gpu(arm):
    ledger=V2Ledger(160)
    result=V2TreeRunner(AlfworldAdapter('synthetic://pick_clean_then_place_in_recep/0',protocol='v2'),
        AgenticModelBackend(smoke=True),arm,ledger).run()
    assert result.cost['E']==160 or result.episode_stop_reason=='public_success'
    assert result.ledger_conserved and result.leakage_audit_passed
    assert len(V2_MAIN_ARMS)==5 and len(V2_DIAGNOSTIC_ARMS)==4


def test_H4_four_natural_candidates_and_no_controller_inside_lookahead():
    result,_,backend=run_loop('H4',E=15)
    assert result.cost['draft_count'] > result.cost['actor_calls']
    result,_,_=run_loop('D3_1B',E=25,decision='fork')
    assert result.cost['K_eff'] and result.cost['spec_steps']>0
    inside=False
    for event in result.events:
        if event['category']=='lookahead_start':inside=True
        if event['category']=='lookahead_end':inside=False
        if inside:assert event['category']!='control'


def test_PDDL_pool_bounds_quarantine_and_sealed_game_identity(monkeypatch):
    import sys
    import weakref
    monkeypatch.setattr(env_adapter,'_IDLE_PDDL_ENVS',[])
    monkeypatch.setattr(env_adapter,'_ACTIVE_PDDL_ENVS',weakref.WeakSet())
    monkeypatch.setattr(env_adapter,'_QUARANTINED_PDDL_ENVS',[])
    loaded=[]
    class Native:
        def __init__(self,path):self.load(path)
        def load(self,path):
            if path=='broken':raise RuntimeError('load failed')
            self.path=path;loaded.append(path)
        def seed(self,seed):pass
        def reset(self):return dict(feedback='same',admissible_commands=['look'],won=False,moves=0)
        def step(self,action):return dict(feedback='same',admissible_commands=['look'],won=self.path=='first',moves=1),0,self.path=='first'
        def close(self):pass
    monkeypatch.setitem(sys.modules,'textworld',SimpleNamespace(EnvInfos=lambda **kwargs:kwargs,
        start=lambda path,**kwargs:Native(path)))
    monkeypatch.setitem(sys.modules,'alfworld.agents.environment.alfred_tw_env',
        SimpleNamespace(AlfredDemangler=object,AlfredInfos=object))
    a=AlfworldAdapter('first',protocol='v2',max_active_envs=1)
    root=a.reset();record=a.step('look');branch=V2Branch('a',['look'],[root,record])
    vault=SealedEvaluator();vault.capture(a.seal('a'))
    with pytest.raises(RuntimeError,match='Maximum active'):
        AlfworldAdapter('second',protocol='v2',max_active_envs=1).reset()
    a.close()
    b=AlfworldAdapter('second',protocol='v2',max_active_envs=1);b.reset();b.step('look')
    vault.mark_committed(branch);assert vault.evaluate_committed(branch)==1
    assert loaded==['first','second'] and b.peak_active_envs==1
    b.close()
    with pytest.raises(RuntimeError,match='load failed'):
        AlfworldAdapter('broken',protocol='v2',max_active_envs=1).reset()
    assert not env_adapter._IDLE_PDDL_ENVS and not env_adapter._ACTIVE_PDDL_ENVS
    assert len(env_adapter._QUARANTINED_PDDL_ENVS)==1


def test_repeated_invalid_steps_still_exhaust_E():
    class Invalid(LoopBackend):
        def sample_proposals(self,*args,role='executor',**kwargs):
            if role=='executor':return ProposalBatch(('teleport',),Cost(executor_decode=1))
            return super().sample_proposals(*args,role=role,**kwargs)
    ledger=V2Ledger()
    result=V2TreeRunner(AlfworldAdapter('synthetic://pick_and_place_simple/0',protocol='v2'),
        Invalid(),'D3_1B',ledger).run()
    assert result.cost['E']==160 and result.cost['invalid_steps']==160


def test_D3_1A_all_invalid_natural_drafts_continue_and_are_not_empty_difference():
    class Invalid(LoopBackend):
        def sample_proposals(self,*args,role='executor',**kwargs):
            if role=='executor':return ProposalBatch(('Action: teleport',),Cost(executor_decode=1))
            return super().sample_proposals(*args,role=role,**kwargs)
        def select_legal_action(self,*args,**kwargs):
            pytest.fail('No legal draft: constrained supplement must not run')
    result=V2TreeRunner(AlfworldAdapter('synthetic://pick_and_place_simple/0',protocol='v2'),
        Invalid('fork'),'D3_1A',V2Ledger()).run()
    assert result.cost['E']==result.cost['invalid_steps']==160
    assert result.cost['natural_draft_invalid']>0
    assert result.cost['fork_degenerated']==result.cost['constrained_supplement_count']==0
    assert result.cost['natural_supplement_count']==2*result.cost['natural_draft_invalid']
    assert result.cost['six_categories']['actor']['natural_draft_invalid']==result.cost['natural_draft_invalid']
    assert all(action=='INVALID' for branch in result.branches for action in branch.actions)


@pytest.mark.parametrize('feedback,status',[
    ('You arrive at countertop 1. You see a mug 1 and an apple 2.','opened_partial'),
    ('You arrive at countertop 1. It contains mug 1.','opened_partial'),
    ('You arrive at countertop 1. You see nothing.','observed_empty'),
    ('You arrive at cabinet 1. It is closed.','visited_unopened')])
def test_go_to_visible_surface_records_observed_contents(feedback,status):
    root=StepRecord(0,'You see countertop 1 and cabinet 1.',('look',),False,0,'root')
    memory=WorldMemory();memory.register('a',root)
    target='cabinet 1' if 'cabinet' in feedback else 'countertop 1'
    memory.observe('a',[],'go to '+target,replace(root,obs=feedback,t=1))
    assert memory.branches['a'].containers[target].value==status
    if status=='opened_partial':
        assert any(f.subject=='mug 1' and f.value==target for f in memory.discoveries.values())


@pytest.mark.parametrize('text,accepted',[
    ('  {"decision":"fork"} \n',True),
    ('  ```json\n{"decision":"fork"}\n```  ',True),
    ('```\n{"decision":"fork"}\n```',True),
    ('Explanation: {"decision":"fork"}',False),
    ('{"decision":"fork"} {"decision":"continue"}',False),
    ('```json\n{"decision":"fork"}\n```\nextra',False),
    ('```json\n```json\n{"decision":"fork"}\n```\n```',False),
    ('```json\n{"decision":"stop"}\n```',False)])
def test_V2_controller_single_optional_JSON_fence_is_strict(text,accepted):
    from w2s.agentic.controllers import V2Controller
    class JSONBackend(LoopBackend):
        def sample_proposals(self,*args,**kwargs):return ProposalBatch((text,),Cost())
    root=StepRecord(0,'You see cabinet 1.',('look','inventory'),False,0,'root')
    memory=WorldMemory();memory.register('a',root)
    branch=V2Branch('a',[],[root],goal='Find a mug.')
    view=memory.control_view(branch,branch.goal,E_remaining=160,L=50,frontier=[],draft='look',
        feasible_actions=('continue','fork'))
    ledger=V2Ledger()
    decision=V2Controller('D3_1B',JSONBackend(),ledger,SamplingKeys('task',1)).decide(view)
    assert decision.decision==('fork' if accepted else 'continue')
    assert ledger.metrics['controller_parse_failures']==int(not accepted)


def test_horizon_is_resumable_and_first_child_reuses_live_interpreter():
    result,_,_=run_loop(E=45,decision='fork',adapter=BoundaryAdapter(),factory=BoundaryAdapter)
    assert result.cost['E']==45 and result.cost['K_eff']==[2,2]
    assert any(e['category']=='restore' and e['replay_steps']==12 for e in result.events)
    assert result.cost['reset_calls']==4  # root; second sibling; resume; second sibling at depth12
    assert result.cost['P']==24 and result.cost['P']!=result.cost['E']


def test_incremental_two_step_fork_and_continue_reuses_original_draft():
    result,_,_=run_loop(E=2,decision='fork',adapter=BoundaryAdapter(),factory=BoundaryAdapter)
    assert result.cost['E']==2 and result.cost['K_eff']==[2]
    result,_,_=run_loop(E=20)
    assert result.cost['draft_count']==20
    assert result.cost['natural_supplement_count']==result.cost['constrained_supplement_count']==0


@pytest.mark.parametrize('failure',['seed','reset'])
def test_seed_reset_failures_quarantine_interpreter(monkeypatch,failure):
    import sys,weakref
    monkeypatch.setattr(env_adapter,'_IDLE_PDDL_ENVS',[])
    monkeypatch.setattr(env_adapter,'_ACTIVE_PDDL_ENVS',weakref.WeakSet())
    monkeypatch.setattr(env_adapter,'_QUARANTINED_PDDL_ENVS',[])
    class Broken:
        def seed(self,seed):
            if failure=='seed':raise RuntimeError('seed failure')
        def reset(self):raise RuntimeError('reset failure')
    monkeypatch.setitem(sys.modules,'textworld',SimpleNamespace(EnvInfos=lambda **kwargs:kwargs,start=lambda *a,**kw:Broken()))
    monkeypatch.setitem(sys.modules,'alfworld.agents.environment.alfred_tw_env',SimpleNamespace(AlfredDemangler=object,AlfredInfos=object))
    adapter=AlfworldAdapter('broken',protocol='v2')
    with pytest.raises(RuntimeError,match=failure):adapter.reset()
    assert not env_adapter._IDLE_PDDL_ENVS and not env_adapter._ACTIVE_PDDL_ENVS
    assert len(env_adapter._QUARANTINED_PDDL_ENVS)==1
    with pytest.raises(RuntimeError,match='cannot be reopened'):adapter.reset()
