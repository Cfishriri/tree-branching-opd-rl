"""Scientific identities and real tiny CPU Qwen3; no pretrained assets or GPU."""
from dataclasses import asdict
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from w2s.agentic_grpo_info.protocol import Config, CORE_ARMS, MECHANISM_ARMS, COMPARISONS, digest, metadata_matching, file_sha
from w2s.agentic_grpo_info.ledger import Event, Leaf, Forest, Ledger, prefix_replay, ArtifactWriter
from w2s.agentic_grpo_info.models import Draw, HFActor, HFController, actor_messages
from w2s.agentic_grpo_info.sampler import Sampler, positive_probabilities, rng
from w2s.agentic_grpo_info.gradients import (GradientEvaluator, attach_lora, event_coefficients, ht_coefficients,
    ht_estimate, risk, delta_risk, risk_decomposition, reference_projection_se, weight_manifest)
from w2s.agentic_grpo_info.analysis import compare, holm, nine_cells
from w2s.agentic_grpo_info.runner import load_tasks, job_units, audit_artifacts
from scripts import agentic_grpo_info_queue as queue

@pytest.fixture(autouse=True,scope="module")
def cpu_threads():
    previous=torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)

def tiny_model(seed=7):
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=19,hidden_size=16,intermediate_size=24,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=8,
        max_position_embeddings=128,attention_dropout=0.0,bos_token_id=1,eos_token_id=18)).eval()

def event(model,index,tokens=None):
    ids=tokens or [3+index%7,4]; prefix=[1,2]
    with torch.no_grad():
        lp=(model(input_ids=torch.tensor([prefix+ids]),use_cache=False).logits[0,1:1+len(ids)].float()/.8).log_softmax(-1)
        lps=lp.gather(1,torch.tensor(ids)[:,None]).squeeze(1).tolist()
    return Event("train/test","s",0,0,str(index),None,ids,lps,"prompt",index,[index],"actor",None,"natural_execution","restore",prefix,[1.]*len(ids),[True]*len(ids))

def leaf(ids,reward,steps=1):
    return Leaf(list(ids),["look"]*steps,["r"]*(steps+1),True,False,bool(reward),reward)

def forest_for_gradient(model):
    events=[event(model,i) for i in range(5)]
    leaves=[leaf([events[0].event_id,events[i+1].event_id],y,2) for i,y in enumerate((0,1,1,0))]
    return Forest("train/test","s",0,0,"F",leaves,events,1)

def test_failed_selection_counterexample():
    prior=np.array([.5,.5]); success=np.array([.9,.1]); score=np.array([.5,-.5])
    original=float(np.sum(prior*success*score))
    selected=prior*(1-success); selected/=selected.sum()
    assert original==pytest.approx(.2)
    assert selected.tolist()==pytest.approx([.1,.9])
    assert np.sum(selected*success*score)==pytest.approx(0,abs=1e-16)

def test_shared_prefix_exact_cancellation_and_event_identity():
    leaves=[leaf(["shared",f"suffix{i}"],y,2) for i,y in enumerate((0,0,1,1))]
    coeff=event_coefficients(leaves)
    assert coeff["shared"]==0
    assert coeff["suffix0"]==-.125 and coeff["suffix3"]==.125
    # Identical text in different sampling events never merges their IDs.
    assert len(coeff)==5

@pytest.mark.parametrize("standardize",[False,True])
def test_real_qwen3_unique_vs_expanded_gradients(standardize):
    model=tiny_model(); attach_lora(model); f=forest_for_gradient(model)
    evaluator=GradientEvaluator(model); unique=evaluator.forest(f,standardize=standardize)
    expanded=evaluator.expanded(f,standardize=standardize)
    assert torch.allclose(unique,expanded,atol=2e-7,rtol=2e-5)
    assert torch.count_nonzero(unique)>0
    evaluator.verify_unchanged()

def test_real_qwen3_zero_b_policy_chain_and_second_seed():
    model=tiny_model(); ids=torch.tensor([[1,2,3,4]])
    with torch.no_grad(): original=model(input_ids=ids).logits.clone()
    base_before=weight_manifest(model); manifest=attach_lora(model,11)
    with torch.no_grad(): adapted=model(input_ids=ids).logits
    assert torch.equal(original,adapted)
    assert torch.equal(original.float().log_softmax(-1),adapted.float().log_softmax(-1))
    assert len(manifest)==4 and all(m["B_zero"] and m["A_row_rank"]==8 for m in manifest)
    evaluator=GradientEvaluator(model); f=forest_for_gradient(model); gradient=evaluator.forest(f)
    assert gradient.dtype==torch.float32 and torch.count_nonzero(gradient)>0
    assert all(p.grad is not None and not torch.count_nonzero(p.grad) for n,p in model.named_parameters() if n.endswith(".A"))
    evaluator.verify_unchanged()
    # All original model weights retain their byte hashes (base Linear is nested).
    renamed={n.replace(".base.","."):h for n,h in weight_manifest(model).items() if not n.endswith((".A",".B"))}
    assert renamed==base_before
    model2=tiny_model(); manifest2=attach_lora(model2,12)
    evaluator2=GradientEvaluator(model2); alternate=evaluator2.forest(f)
    assert any(a["A_sha256"]!=b["A_sha256"] for a,b in zip(manifest,manifest2))
    assert not torch.allclose(gradient,alternate)
    evaluator2.verify_unchanged()

def test_gradient_distribution_temperature_and_drift_fail_closed():
    model=tiny_model(); attach_lora(model); e=event(model,1); evaluator=GradientEvaluator(model)
    e.behavior_logprob=[x+1 for x in e.behavior_logprob]
    with pytest.raises(ValueError,match="logprob"): evaluator.coefficients([e],{e.event_id:1})
    with pytest.raises(ValueError): GradientEvaluator(model,temperature=1)
    with torch.no_grad(): evaluator.B[0][1].add_(.01)
    with pytest.raises(ValueError,match="Weights changed"): evaluator.verify_unchanged()

def test_ht_finite_enumeration_recovers_gradient_and_positivity():
    # Two timesteps, Bernoulli actions with p=.3/.7; reward a0+2*a1.
    p=[.3,.7]; true=np.array([p[0]*(1-p[0]),2*p[1]*(1-p[1])])
    expectation=np.zeros(2); uncorrected=np.zeros(2)
    q=positive_probabilities([-.7,1.2])
    for t in range(2):
        paths=list(itertools.product((0,1),repeat=2)); probs=[np.prod([p[j] if a[j] else 1-p[j] for j in range(2)]) for a in paths]
        for choices in itertools.product(range(4),repeat=4):
            rewards=[paths[i][0]+2*paths[i][1] for i in choices]
            scores=[np.array([paths[i][0]-p[0],0]) if t==0 else np.array([0,paths[i][1]-p[1]]) for i in choices]
            probability=q[t]*np.prod([probs[i] for i in choices])
            g=ht_estimate(rewards,scores,q[t]); expectation+=probability*g; uncorrected+=probability*g*q[t]
    assert expectation==pytest.approx(true,abs=1e-14)
    assert not np.allclose(uncorrected,true)
    assert min(positive_probabilities([-1e9,1e9]))>0
    with pytest.raises(ValueError): ht_estimate([0,1],[[1],[2]],0)

def test_i8_six_sevenths_alignment_enumerated():
    # At p=.25 both estimators have target .75*p*(1-p).
    def expectation(n,scale):
        total=0
        for ys in itertools.product((0,1),repeat=n):
            prob=np.prod([.25 if y else .75 for y in ys]); mean=sum(ys)/n
            total+=prob*scale*sum((y-mean)*(y-.25) for y in ys)/n
        return total
    assert expectation(4,1)==pytest.approx(.75*.25*.75)
    assert expectation(8,6/7)==pytest.approx(expectation(4,1))
    model=tiny_model(); attach_lora(model); ev=GradientEvaluator(model)
    e=[event(model,i) for i in range(8)]
    fs=[Forest("train/test","s",0,j,"I4",[leaf([x.event_id],i%2) for i,x in enumerate(e[j*4:j*4+4])],e[j*4:j*4+4]) for j in range(2)]
    expected=ev.coefficients(e,event_coefficients(fs[0].leaves+fs[1].leaves,scale=6/7))
    assert torch.allclose(ev.i8(fs),expected)
    with pytest.raises(ValueError): ev.i8(fs[:1])

def test_independent_double_reference_unbiased_risk_and_decomposition():
    mu=np.array([1.,-2.]); bias=np.array([.3,-.1]); noise=np.array([.2,.4]); ref=np.array([.7,-.8])
    gs=[mu+bias+s*noise for s in (-1,1)]
    values=[risk(g,mu+a*ref,mu+b*ref) for g in gs for a in (-1,1) for b in (-1,1)]
    assert np.mean(values)==pytest.approx(bias@bias+noise@noise)
    for g in gs:
        assert delta_risk(g,mu,mu+ref,mu-ref)==pytest.approx(risk(g,mu+ref,mu-ref)-risk(mu,mu+ref,mu-ref))
    # Independent repeat enumeration includes all pairs, rather than conditioning opposite noise.
    bias_est=[]; variance_est=[]
    for r,s in itertools.product((-1,1),repeat=2):
        d=risk_decomposition([mu+bias+r*noise,mu+bias+s*noise],mu,mu)
        bias_est.append(d["squared_bias"]); variance_est.append(d["variance"])
        assert d["Risk"]==pytest.approx(d["squared_bias"]+d["variance"])
    assert np.mean(bias_est)==pytest.approx(bias@bias)
    assert np.mean(variance_est)==pytest.approx(noise@noise)
    assert reference_projection_se([1,0],[[0,0],[2,0]],[[0,0],[2,0]])==pytest.approx(math.sqrt(2))
    assert risk([0],[1],[-1])==-1  # Never clip negative finite-sample Risk.

class FakeEnv:
    def __init__(self,task,done_at=4,success_at=2,break_replay=False):
        self.done_at,self.success_at,self.break_replay=done_at,success_at,break_replay
        self.goal="place mug"; self._won=False; self.records=[]
    def record(self):
        return SimpleNamespace(t=len(self.actions),obs="room",admissible=("look",),
            raw_env_done=len(self.actions)>=self.done_at,digest=digest([self.actions,"bad" if self.break_replay else "ok"]))
    def reset(self):
        self.actions=[]; self._won=False; self.records=[self.record()]; return self.records[-1]
    def step(self,action):
        self.actions.append(action); self._won=len(self.actions)==self.success_at or len(self.actions)>=self.done_at
        self.records.append(self.record()); return self.records[-1]
    def replay(self,actions,digests):
        self.reset()
        if self.records[-1].digest!=digests[0]: raise ValueError("Replay digest mismatch")
        for i,a in enumerate(actions):
            r=self.step(a)
            if r.digest!=digests[i+1]: raise ValueError("Replay digest mismatch")
        return self.records
    def close(self): pass

class FakeActor:
    vocab_size=19
    def __init__(self,length=1): self.calls=[]; self.length=length; self.entropy_calls=[]
    def sample(self,messages,key,max_new_tokens=96):
        self.calls.append((messages,key)); n=self.length
        return Draw("Thought: inspect\nAction: look",[3]*n,[1,2],[-1.]*n,[float(key[4][1])+1]*n,[True]*n)
    def first_entropy(self,messages): self.entropy_calls.append(messages); return math.log(self.vocab_size)

class FakeController:
    def __init__(self): self.payloads=[]
    def score(self,payload,key):
        self.payloads.append(payload)
        return {d:float(d) for d in payload["candidate_depths"]}

TASK=dict(task_id="train/example",scene_group="scene",task_type="kind",game_file="synthetic://pick_and_place_simple/0",seed=0)

@pytest.mark.parametrize("arm",CORE_ARMS+MECHANISM_ARMS)
def test_all_arms_complete_natural_leaves_and_costs(arm):
    actor=FakeActor(); controller=FakeController(); ledger=Ledger(100000,24000 if arm.startswith("HT") else 20736)
    sampler=Sampler(actor,ledger,controller=controller,env_factory=lambda t:FakeEnv(t,done_at=18))
    f=sampler.forest(TASK,0,0,arm)
    assert len(f.leaves)==4 and all(l.raw_done and len(l.actions)==18 for l in f.leaves)
    assert all(l.actions==["look"]*18 for l in f.leaves)  # Repetitions never rejected.
    assert len({tuple(json.dumps(e.rng_key)) for e in ledger.events})==len(ledger.events)
    assert ledger.actual==sum(len(e.raw_token_ids) for e in f.events)
    prompts={digest(key):digest(messages) for messages,key in actor.calls}
    assert all(e.prompt_digest==prompts[e.event_id] for e in f.events)
    if arm=="A":
        assert ledger.summary()["B_probe_discard"]==12
        assert not {e.event_id for e in f.events if e.purpose=="probe"}&set(i for l in f.leaves for i in l.ancestry)
    if arm=="F": assert f.selected_depth==16
    if arm.startswith("HT"):
        coeff=ht_coefficients(f); assert len(coeff)==4 and f.q_t>0
        assert not set(coeff)&set(f.trunk.ancestry)
        assert set(f.diagnostics["selection_probabilities"])==set(range(18))
    if controller.payloads:
        has_reward="y_trunk" in controller.payloads[0]
        assert has_reward==(arm in ("P+Y","HT+Y"))
        assert "final_reward" not in json.dumps(controller.payloads)
        nodes=controller.payloads[0]["candidate_nodes"]
        if arm.startswith("HT"): assert all(set(n)=={"depth","admissible_count"} for n in nodes)
        else: assert all("admissible" in n for n in nodes)
    assert all("y_trunk" not in json.dumps(m) and "successes" not in json.dumps(m) and "remaining" not in json.dumps(m) for m,_ in actor.calls)

def test_abs_depth_fifty_and_no_success_early_stop():
    ledger=Ledger(100000); sampler=Sampler(FakeActor(),ledger,env_factory=lambda t:FakeEnv(t,done_at=100,success_at=2))
    f=sampler.forest(TASK,0,0,"F")
    assert f.selected_depth==16
    assert all(len(l.actions)==50 and l.L_stop and not l.raw_done for l in f.leaves)
    assert all(l.ever_success and not l.final_reward for l in f.leaves)
    assert len(f.events)==50+3*34

def test_short_trunk_fallback_and_restore_failure():
    sampler=Sampler(FakeActor(),Ledger(100000),env_factory=lambda t:FakeEnv(t,done_at=2))
    f=sampler.forest(TASK,0,0,"F")
    assert f.selected_depth==0 and len(set(l.ancestry[0] for l in f.leaves))==4
    calls=[0]
    def factory(t): calls[0]+=1; return FakeEnv(t,done_at=18,break_replay=calls[0]>1)
    sampler=Sampler(FakeActor(),Ledger(100000),env_factory=factory)
    with pytest.raises(ValueError,match="digest"): sampler.forest(TASK,0,0,"F")

def test_partial_failed_decode_is_charged_and_preserved(tmp_path):
    class Broken(FakeActor):
        def sample(self,*args):
            e=RuntimeError("decode failed"); e.partial_draw=Draw("partial",[7,8],[1],[-1.,-1.],[1,1],[False,False]); raise e
    ledger=Ledger(100000); writer=ArtifactWriter(tmp_path/"artifact",{},[TASK])
    sampler=Sampler(Broken(),ledger,writer=writer,env_factory=lambda t:FakeEnv(t))
    with pytest.raises(RuntimeError): sampler.forest(TASK,0,0,"I4")
    assert ledger.actual==2 and ledger.summary()["B_error_discard"]==2
    assert len((writer.path/"generation_events.jsonl").read_text().splitlines())==1

def test_budget_boundary_coverage_probe_conservation_and_prefix():
    actor=FakeActor(length=96); ledger=Ledger(100000)
    sampler=Sampler(actor,ledger,env_factory=lambda t:FakeEnv(t,done_at=10))
    result=sampler.repeat([TASK],0,"A")
    assert 100000-20736<result["B_actual"]<=100000
    assert result["B_actual"]==result["B_buffer_unique"]+result["B_probe_discard"]+result["B_error_discard"]
    assert result["B_probe_discard"]>0 and result["coverage"][TASK["task_id"]]>=2
    replay,used=prefix_replay(ledger.forests,100000-20736)
    assert used<=100000-20736 and len(replay)<len(ledger.forests)
    assert 100000-2*20736<used
    with pytest.raises(ValueError): ledger.finish(["missing"])
    with pytest.raises(ValueError): Ledger(100000).finish([TASK["task_id"]])

def test_i8_insufficient_budget_rejected_without_dropping_task():
    ledger=Ledger(20736); sampler=Sampler(FakeActor(length=96),ledger,env_factory=lambda t:FakeEnv(t,done_at=50))
    with pytest.raises(ValueError,match="coverage"): sampler.repeat([TASK],0,"I4")
    assert len(ledger.forests)==1

def test_exact_metadata_joint_assignment_and_infeasibility():
    rows=[dict(task_id=f"t{t}_{s}",task_type=f"k{t}",scene_group=f"s{s}") for t in range(2) for s in range(4)]
    selected=metadata_matching(rows,1,1)
    assert selected["K_main"]==2 and selected["K_pilot"]==2 and selected["scene_overlap"]==0
    assert selected==metadata_matching(list(reversed(rows)),1,1)
    overlap=[dict(task_id=f"t{t}_{i}",task_type=f"k{t}",scene_group="shared") for t in range(2) for i in range(2)]
    forced=metadata_matching(overlap,1,1)
    assert forced["K_main"]==forced["K_pilot"]==forced["scene_overlap"]==1
    with pytest.raises(ValueError,match="infeasible"): metadata_matching(rows,4,1)

def test_metadata_pilot_diversity_precedes_minimum_overlap():
    rows=[dict(task_id=f"{kind}{scene}",task_type=kind,scene_group=str(scene))
        for kind,scenes in (("a",(0,1)),("b",(0,1,2))) for scene in scenes]
    result=metadata_matching(rows,1,1)
    # Minimizing overlap first would assign both Pilot tasks to scene 0.
    assert (result["K_main"],result["K_pilot"],result["scene_overlap"])==(2,2,1)
    assert not {r["task_id"] for r in result["main"]}&{r["task_id"] for r in result["pilot"]}
    assert result["objective_order"]==["maximize_Main_K","maximize_Pilot_K","minimize_scene_intersection","seeded_task_priority"]
    assert result==metadata_matching(rows[::-1],1,1)

def test_scene_bootstrap_all_twelve_comparisons_and_holm():
    tasks=[dict(task_id=str(i),task_type=str(i%2),scene_group=str(i//2)) for i in range(6)]
    gradients={a:{t["task_id"]:np.ones((2,2))*(i+1) for t in tasks} for i,a in enumerate(CORE_ARMS+("I8",))}
    refs={t["task_id"]:{s:np.ones((8,2)) for s in ("A","B")} for t in tasks}
    result=compare(tasks,gradients,refs,samples=40)
    assert len(result)==len(COMPARISONS)==12
    assert all(r["scene_clusters"]==3 and r["bootstrap_samples"]==40 for r in result.values())
    assert all(r["p_Holm"]>=r["p_approx"] for r in result.values())
    assert holm(dict(a=.01,b=.04,c=.03))==pytest.approx(dict(a=.03,b=.06,c=.06))

def make_plan(tmp_path):
    root=tmp_path; code=root/"releases/info"; code.mkdir(parents=True); run=root/"runs/info"
    tasks=[dict(TASK,task_id=f"train/t{i}",task_type=f"k{i//2}",scene_group=f"s{i}",game_file=str(root/"game")) for i in range(12)]
    (root/"game").write_text("fake frozen game"); tasks_file=root/"tasks.json"
    tasks_file.write_text(json.dumps(dict(source_partition="train_dev",stage="pilot_grpo_info",tasks=tasks,tasks_sha256=digest(tasks))))
    import sys
    return dict(protocol="agentic_grpo_info_v1",schema_version=1,local_test=True,stage="pilot_grpo_info",
        working_dir=str(root),code_dir=str(code),run_dir=str(run),state_dir=str(run/"queue"),python=sys.executable,
        tasks_file=str(tasks_file),assets=[dict(path=str(tasks_file),sha256=file_sha(tasks_file))],
        iteration_no_idle_wait=True,max_parallel_gpus=2,confirm_delay_seconds=0,stop_paths=[])

def gpu(uuid="GPU-aa"): return dict(uuid=uuid,index=0,name="A800",free_mib=80000,used_mib=0,util_percent=0,processes=[],processes_known=True)

def test_queue_stop_preserved_and_no_launch(tmp_path):
    plan=make_plan(tmp_path); stop=tmp_path/"STOP"; stop.touch(); plan["stop_paths"]=[str(stop)]
    assert queue.run_queue(plan,local_test=True,query=lambda:pytest.fail("STOP must precede query"))==0
    assert stop.exists() and not (Path(plan["run_dir"])/"pilot_grpo_info").exists()

def test_queue_recheck_changed_gpu_fails_no_retry(tmp_path):
    plan=make_plan(tmp_path); calls=[]
    def query():
        calls.append(1); g=gpu()
        if len(calls)>1: g["processes"]=[{"pid":1}]
        return [g]
    assert queue.run_queue(plan,local_test=True,query=query,sleep=lambda s:None)==1
    assert len(calls)==2 and not (Path(plan["run_dir"])/"pilot_grpo_info").exists()

@pytest.mark.parametrize("fail",[False,True])
def test_queue_one_stage_failure_no_retry_and_pilot_review(tmp_path,fail):
    plan=make_plan(tmp_path); calls=[]; merges=[]
    class Child:
        pid=1
        def __init__(self): self.returncode=1 if fail else 0
        def poll(self): return self.returncode
    def popen(argv,**kwargs): calls.append((argv,kwargs)); return Child()
    result=queue.run_queue(plan,local_test=True,query=lambda:[gpu("GPU-aa"),gpu("GPU-bb")],
        sleep=lambda s:None,popen=popen,merger=lambda *x:merges.append(x))
    assert result==int(fail) and len(calls)==2
    status=json.loads((Path(plan["state_dir"])/"status.json").read_text())
    assert status["status"]==("failed" if fail else "awaiting_review")
    assert len(merges)==int(not fail)
    assert not (Path(plan["run_dir"])/"main_grpo_info").exists()
    assert queue.run_queue(plan,local_test=True)==1  # Existing output cannot retry.

def test_queue_lock_preemption_and_assets_fail_closed(tmp_path):
    plan=make_plan(tmp_path); locks=tmp_path/"deployment/locks"; locks.mkdir(parents=True)
    h=queue.queue_lock(locks/"queue.lock")
    try:
        with pytest.raises(RuntimeError,match="owned"): queue.run_queue(plan,local_test=True)
    finally: h.close()
    Path(plan["tasks_file"]).write_text("{}")
    with pytest.raises((KeyError,ValueError)): queue.check_plan(plan,local_test=True)

def test_task_seal_and_protocol_gates(tmp_path):
    plan=make_plan(tmp_path); tasks=load_tasks(plan["tasks_file"],"pilot_grpo_info")
    units=job_units(tasks,"pilot_grpo_info")
    assert len({u["unit_id"] for u in units})==len(units)
    assert sorted(u["unit_id"] for i in range(4) for u in units[i::4])==sorted(u["unit_id"] for u in units)
    doc=json.loads(Path(plan["tasks_file"]).read_text()); doc["source_partition"]="train_sealed"
    Path(plan["tasks_file"]).write_text(json.dumps(doc))
    with pytest.raises(ValueError,match="train_dev"): load_tasks(plan["tasks_file"],"pilot_grpo_info")
    with pytest.raises(ValueError): Config(temperature=1)

class MiniTokenizer:
    def apply_chat_template(self,messages,**kwargs): return [1,2]
    def decode(self,ids,**kwargs): return "Action: "+"look"*len(ids)

@pytest.mark.parametrize("text,expected,valid",[
    ("Action: LOOK.","look",True),("Action: 'LoOk'","look",True),
    ('{"action": "LOOK!"}',"look",True),("Action: teleport.","teleport.",False)])
def test_interface_action_normalization_never_rejects_or_resamples(text,expected,valid):
    class Actor(FakeActor):
        def sample(self,*args):
            d=super().sample(*args); d.text=text; return d
    actor=Actor(); ledger=Ledger(100000)
    f=Sampler(actor,ledger,env_factory=lambda t:FakeEnv(t,done_at=1)).forest(TASK,0,0,"I4")
    assert len(actor.calls)==4 and ledger.actual==4
    assert all(e.action==expected and e.valid==valid and e.text==text for e in f.events)
    assert all(l.actions==[expected] for l in f.leaves)

@pytest.mark.parametrize("response,failed",[('{"0":2,"1":-1}',False),
    ('bad json',True),('{"0":1}',True),('{"0":NaN,"1":2}',True),
    ('[1,2]',True),('{"0":true,"1":2}',True)])
def test_controller_greedy_and_deterministic_recorded_parse_fallback(response,failed,monkeypatch):
    class Tokenizer(MiniTokenizer):
        def decode(self,ids,**kwargs): return response
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.weight=torch.nn.Parameter(torch.ones(1)); self.calls=0
            self.generation_config=SimpleNamespace(eos_token_id=2)
        def forward(self,input_ids,**kwargs):
            self.calls+=1
            return SimpleNamespace(logits=torch.tensor([[[0.,1.,2.]]]),past_key_values=None)
    monkeypatch.setattr(torch,"multinomial",lambda *a,**k:pytest.fail("Controller must be greedy"))
    costs=Ledger(100000).costs; model=Model(); controller=HFController(model,Tokenizer(),costs)
    result=controller.score(dict(candidate_depths=[0,1]),["key"])
    assert model.calls==1 and costs["controller_decode"]==1
    assert result==({0:0.,1:0.} if failed else {0:2.,1:-1.})
    assert costs["controller_parse_failures"]==int(failed)
    if failed:
        assert costs["controller_parse_events"][0]["fallback"]=="uniform_scores"
        assert positive_probabilities(list(result.values()))==[.5,.5]

def test_real_qwen3_checkpoint_last_logits_matches_full_baseline_and_restores(monkeypatch):
    model=tiny_model(); attach_lora(model); e=event(model,3); before=weight_manifest(model)
    params=sorted((n,p) for n,p in model.named_parameters() if n.endswith(".B"))
    model.zero_grad(set_to_none=True)
    ids=torch.tensor([e.prompt_ids+e.raw_token_ids]); start=len(e.prompt_ids)-1
    logits=model(input_ids=ids,use_cache=False).logits[0,start:-1].float()/.8
    logits.log_softmax(-1).gather(1,torch.tensor(e.raw_token_ids)[:,None]).sum().backward()
    baseline=torch.cat([p.grad.flatten().clone() for _,p in params])
    evaluator=GradientEvaluator(model); assert evaluator.last_logits_only
    observed=[]; original=model.forward
    def forward(*args,**kwargs):
        observed.append((kwargs.get("logits_to_keep"),model.training,model.is_gradient_checkpointing,kwargs["use_cache"]))
        return original(*args,**kwargs)
    monkeypatch.setattr(model,"forward",forward)
    actual=evaluator.coefficients([e],{e.event_id:1})
    assert float((actual-baseline).abs().max())<1e-6
    assert observed==[(len(e.raw_token_ids)+1,True,True,False)]
    assert not model.training and not model.is_gradient_checkpointing and model.config.use_cache
    assert weight_manifest(model)==before
    e.behavior_logprob=[0.]*len(e.raw_token_ids)
    with pytest.raises(ValueError,match="logprob"): evaluator.coefficients([e],{e.event_id:1})
    assert not model.training and not model.is_gradient_checkpointing

def test_gradient_full_logits_fallback_without_forward_keyword():
    base=tiny_model(); attach_lora(base); e=event(base,2)
    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.model=base
        def forward(self,input_ids,use_cache): return self.model(input_ids=input_ids,use_cache=use_cache)
    evaluator=GradientEvaluator(Wrapper()); assert not evaluator.last_logits_only
    result=evaluator.coefficients([e],{e.event_id:1})
    assert torch.count_nonzero(result)>0

def test_real_cpu_full_vocab_sampling_reproducible_and_behavior_audited():
    model=tiny_model(); attach_lora(model); costs=Ledger(100000).costs
    actor=HFActor(model,MiniTokenizer(),costs); messages=actor_messages(dict(t=0,goal="x",obs="x",admissible=["look"],history_messages=[]))
    a=actor.sample(messages,["same"],4); b=actor.sample(messages,["same"],4)
    assert a.ids==b.ids and a.logprobs==pytest.approx(b.logprobs)
    entropy=actor.first_entropy(messages)
    with torch.no_grad():
        lp=(model(input_ids=torch.tensor([[1,2]])).logits[0,-1].float()/.8).log_softmax(-1)
    assert entropy==pytest.approx(float(-(lp.exp()*lp).sum()))
    e=event(model,0); e.raw_token_ids=a.ids; e.behavior_logprob=a.logprobs
    evaluator=GradientEvaluator(model); evaluator.coefficients([e],{e.event_id:1})
    assert evaluator.max_logprob_error<2e-5

def test_online_hazard_expands_before_trunk_action_and_q_is_recorded():
    actor=FakeActor(); sampler=Sampler(actor,Ledger(100000),env_factory=lambda t:FakeEnv(t,done_at=4))
    f=sampler.forest(TASK,0,0,"T_online")
    assert actor.calls[0][1][5]==1  # Immediate sibling, before trunk action 0.
    assert f.q_t==1 and f.diagnostics["online_triggered"]
    assert len(actor.entropy_calls)==1

def test_native_terminal_at_fifty_takes_precedence_over_local_stop():
    sampler=Sampler(FakeActor(),Ledger(100000),env_factory=lambda t:FakeEnv(t,done_at=50))
    f=sampler.forest(TASK,0,0,"I4")
    assert all(l.raw_done and not l.L_stop for l in f.leaves)

def test_end_to_end_cpu_worker_artifacts_and_tamper_audit(tmp_path,monkeypatch):
    from w2s.agentic_grpo_info import runner
    plan=make_plan(tmp_path); tasks=load_tasks(plan["tasks_file"],plan["stage"])
    units=[dict(kind="reference",task_id=tasks[0]["task_id"],split="A",unit_id="reference"),
           dict(kind="sample",repeat=0,arm="I4",unit_id="sample")]
    monkeypatch.setattr(runner,"job_units",lambda *args:units)
    class Evaluator:
        def __init__(self,*args): self.costs={}
        def forest(self,f,**kwargs): return torch.tensor([sum(l.final_reward for l in f.leaves),float(f.forest)])
        def i8(self,fs,**kwargs): return torch.tensor([1.,2.])
        def verify_unchanged(self): return dict(weights_unchanged=True,optimizer_steps=0)
    monkeypatch.setattr(runner,"GradientEvaluator",Evaluator)
    original_sampler=runner.Sampler
    monkeypatch.setattr(runner,"Sampler",lambda actor,ledger,**kwargs:original_sampler(actor,ledger,env_factory=lambda t:FakeEnv(t,done_at=1),**kwargs))
    model=tiny_model(); attach_lora(model)
    assert runner.run_worker(plan,0,1,actor=FakeActor(96),model=model)==0
    output=Path(plan["run_dir"])/plan["stage"]/"shard_0"
    status,forests=audit_artifacts(output)
    assert len(forests)>24 and status["gate_passed"]
    metrics=json.loads((output/"gradient_metrics.json").read_text())
    assert metrics["second_A"]
    with (output/"generation_events.jsonl").open("a") as stream: stream.write("{}\n")
    with pytest.raises(ValueError,match="hash"): audit_artifacts(output)

def test_merge_requires_all_shards_and_paired_target_scaling(tmp_path,monkeypatch):
    from w2s.agentic_grpo_info import runner
    plan=make_plan(tmp_path); tasks=load_tasks(plan["tasks_file"],plan["stage"]); units=job_units(tasks,plan["stage"])
    directory=Path(plan["run_dir"])/plan["stage"]; directory.mkdir(parents=True)
    for shard in range(2):
        source=directory/("shard_"+str(shard)); source.mkdir()
        own=units[shard::2]; arrays={}
        for u in own:
            ids=[u["task_id"]] if u["kind"]=="reference" else [t["task_id"] for t in tasks]
            for tid in ids:
                key=u["unit_id"]+"/"+digest(tid); ref=u["kind"]=="reference"
                arrays[key+"/E0"]=np.ones((8,2)) if ref else np.ones(2)
                arrays[key+"/std"]=np.ones((8,2)) if ref else np.ones(2)
                if not ref:
                    arrays[key+"/prefix"]=np.ones(2)
                    if u["arm"]=="I4":
                        for suffix in ("I8","I8_std","I8_prefix"): arrays[key+"/"+suffix]=np.ones(2)
        np.savez(source/"gradients.npz",**arrays)
        (source/"protocol.json").write_text(json.dumps(dict(plan_sha256=digest(plan),shard_index=shard,shard_count=2)))
        (source/"cost_ledger.json").write_text("{}")
        (source/"status.json").write_text(json.dumps(dict(units=own)))
    monkeypatch.setattr(runner,"audit_artifacts",lambda source:(json.loads((source/"status.json").read_text()),[]))
    monkeypatch.setattr(runner,"compare",lambda *args,**kwargs:{"checked":True})
    result=runner.merge_stage(plan,2)
    assert len(result["primary"])==7 and result["prefix_sensitivity"]["evaluable"]
    assert result["mechanisms_exploratory"]["HT+Y"]["target"]=="PG/C"
    assert result["mechanisms_exploratory"]["HT+Y"]["metrics"]["macro_Risk"]==pytest.approx(2/9)
    assert json.loads((directory/"status.json").read_text())["status"]=="awaiting_review"
    with pytest.raises(FileExistsError): runner.merge_stage(plan,2)
