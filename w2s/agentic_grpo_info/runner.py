"""Offline-only worker and stage merger; Pilot never dispatches Main."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

from .analysis import all_risks, compare, diagnostics, nine_cells, shadow_summary
from .gradients import GradientEvaluator, attach_lora, seed_sensitivity, weight_manifest
from .ledger import ArtifactWriter, Event, Forest, Leaf, Ledger, prefix_replay
from .models import HFActor, HFController
from .protocol import Config, CORE_ARMS, MECHANISM_ARMS, PROTOCOL_VERSION, digest, file_sha, stage_config
from .sampler import Sampler

def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def load_tasks(path,stage):
    """Only an explicit frozen dev subset file; never load a partition catalogue."""
    document=read(path); tasks=document["tasks"]
    if document.get("source_partition")!="train_dev" or document.get("stage")!=stage:
        raise ValueError("Only the frozen train_dev stage subset may be opened")
    if len(tasks)!=stage_config(stage)["tasks"] or len({t["task_id"] for t in tasks})!=len(tasks):
        raise ValueError("Frozen task count/identity mismatch")
    counts=defaultdict(int)
    for task in tasks:
        if not {"task_id","task_type","scene_group","game_file","seed"}<=task.keys(): raise ValueError("Task fields missing")
        if not task["task_id"].startswith("train/"): raise ValueError("Non-training task")
        counts[task["task_type"]]+=1
    if len(counts)!=6 or set(counts.values())!={len(tasks)//6}: raise ValueError("Six type quotas required")
    if digest(tasks)!=document.get("tasks_sha256"): raise ValueError("Task ordering/hash mismatch")
    return tasks

def job_units(tasks,stage):
    spec=stage_config(stage); arms=CORE_ARMS+(MECHANISM_ARMS if spec["mechanisms"] else ())
    # A repeat/arm budget is indivisible: per-task shards would change its stopping rule.
    units=[dict(kind="reference",task_id=t["task_id"],split=s) for t in tasks for s in ("A","B")]
    units += [dict(kind="sample",repeat=r,arm=a) for r in range(spec["repeats"]) for a in arms]
    for u in units: u["unit_id"]=digest([stage,u])
    return units

def forest_from_dict(value,events):
    d=dict(value); d["leaves"]=[Leaf(**l) for l in d["leaves"]]
    if d.get("trunk"): d["trunk"]=Leaf(**d["trunk"])
    d["events"]=[events[e] for e in d["events"]]
    return Forest(**d)

def load_forests(path):
    events={e["event_id"]:Event(**e) for e in (json.loads(l) for l in (Path(path)/"generation_events.jsonl").read_text(encoding="utf-8").splitlines())}
    return [forest_from_dict(json.loads(line),events) for line in (Path(path)/"forests.jsonl").read_text(encoding="utf-8").splitlines()]

def audit_artifacts(path):
    path=Path(path); status=read(path/"status.json")
    if status.get("status")!="completed" or status.get("gate_passed") is not True: raise ValueError("Incomplete worker")
    for name,sha in status["artifact_sha256"].items():
        if file_sha(path/name)!=sha: raise ValueError("Worker artifact hash mismatch")
    forests=load_forests(path); event_ids=set(); totals=defaultdict(int)
    for f in forests:
        f.validate()
        for e in f.events:
            if e.event_id in event_ids: raise ValueError("Event reused across forests")
            event_ids.add(e.event_id); totals[e.category]+=len(e.raw_token_ids)
    ledger=read(path/"cost_ledger.json")
    for category in ("buffer_unique","probe_discard","error_discard"):
        if sum(c.get("B_"+category,0) for c in ledger["units"])!=totals[category]: raise ValueError("Stage event cost mismatch")
    for c in ledger["units"]:
        if c["B_actual"]!=sum(c.get("B_"+k,0) for k in ("buffer_unique","probe_discard","error_discard")): raise ValueError("Unit ledger conservation")
        if c["budget_mode"]=="common_cap_complete_forests" and (not c["B_cap"]-c["C_max"]<c["B_actual"]<=c["B_cap"] or any(v<2 for v in c["coverage"].values())):
            raise ValueError("Unit boundary/coverage gate failed")
    if len(event_ids)!=sum(1 for _ in (path/"generation_events.jsonl").open(encoding="utf-8")):
        raise ValueError("Unassigned event or duplicate ID")
    return status,forests

def run_worker(plan,shard_index,shard_count,*,actor=None,controller=None,model=None):
    import numpy as np
    import torch
    if plan.get('protocol')!=PROTOCOL_VERSION: raise ValueError('Worker protocol mismatch')
    if not 0<=shard_index<shard_count<=4: raise ValueError("Shard index/count mismatch")
    cfg=Config(**plan.get("config",{})); stage=plan["stage"]; spec=stage_config(stage)
    tasks=load_tasks(plan["tasks_file"],stage)
    worker_started=time.perf_counter()
    units=job_units(tasks,stage)[shard_index::shard_count]
    output=Path(plan["run_dir"])/stage/("shard_"+str(shard_index))
    writer=ArtifactWriter(output,dict(config=cfg.to_dict(),stage=stage,plan_sha256=digest(plan),
        shard_index=shard_index,shard_count=shard_count,unit_ids=[u["unit_id"] for u in units]),tasks)
    costs=[]; ledger=None; evaluator=None
    try:
        if actor is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            if not torch.cuda.is_available(): raise RuntimeError("Real 8B BF16 sampling requires admitted CUDA")
            model=AutoModelForCausalLM.from_pretrained(plan["actor_model"],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda:0").eval()
            tokenizer=AutoTokenizer.from_pretrained(plan["actor_model"],local_files_only=True)
            probe=torch.tensor([[tokenizer.bos_token_id or 1,2,3]],device="cuda:0")
            with torch.no_grad(): before=model(input_ids=probe).logits.detach().clone()
            lora=attach_lora(model,cfg.lora_seed)
            with torch.no_grad(): after=model(input_ids=probe).logits
            if not torch.equal(before,after): raise ValueError("Zero-B policy drift")
            writer.json("lora_manifest.json",lora)
            # Controller is optional on shards without P-family work.
            controller_model=controller_tokenizer=None
            if any(u.get("arm") in ("P_base","P_rich","P_rich+Y","HT_rich","HT_rich+Y") for u in units):
                controller_model=AutoModelForCausalLM.from_pretrained(plan["controller_model"],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda:0").eval()
                for p in controller_model.parameters(): p.requires_grad_(False)
                controller_tokenizer=AutoTokenizer.from_pretrained(plan["controller_model"],local_files_only=True)
            actor_factory=lambda costs:HFActor(model,tokenizer,costs)
            controller_factory=lambda costs:HFController(controller_model,controller_tokenizer,costs) if controller_model is not None else None
        else:
            actor_factory=lambda costs:actor
            controller_factory=lambda costs:controller
        evaluator=GradientEvaluator(model,cfg.loss_constant)
        arrays={}; costs=[]; diag={}; seed_inputs=[]; completed=[]
        for unit in units:
            ref=unit["kind"]=="reference"
            selected=[t for t in tasks if t["task_id"]==unit["task_id"]] if ref else tasks
            arm="ref_"+unit["split"] if ref else unit["arm"]
            repeat=0 if ref else unit["repeat"]
            cmax=cfg.ht_c_max if arm.startswith("HT") else cfg.c_max
            ledger=Ledger(cfg.reference_groups*cmax if ref else spec["b_cap"],cmax)
            sampler=Sampler(actor_factory(ledger.costs),ledger,controller=controller_factory(ledger.costs),config=cfg,writer=writer)
            if ref:
                for i in range(cfg.reference_groups): sampler.forest(selected[0],repeat,i,arm)
                cost=ledger.summary(); cost["budget_mode"]="fixed_independent_8_groups"
            else:
                cost=sampler.repeat(tasks,repeat,arm); cost["budget_mode"]="common_cap_complete_forests"
            cost["unit_id"]=unit["unit_id"]
            bytask=defaultdict(list)
            for f in ledger.forests: bytask[f.task].append(f)
            unit_metrics={}
            for tid,fs in bytask.items():
                raw=[evaluator.forest(f) for f in fs]
                std=[evaluator.forest(f,standardize=True) for f in fs] if not arm.startswith("HT") else []
                prefix=unit["unit_id"]+"/"+digest(tid)
                arrays[prefix+"/E0"]=torch.stack(raw).numpy() if ref else torch.stack(raw).mean(0).numpy()
                if std: arrays[prefix+"/std"]=torch.stack(std).numpy() if ref else torch.stack(std).mean(0).numpy()
                if arm=="I4":
                    arrays[prefix+"/I8"]=evaluator.i8(fs).numpy(); arrays[prefix+"/I8_std"]=evaluator.i8(fs,standardize=True).numpy()
                if not ref:
                    lower,spent=prefix_replay(ledger.forests,spec["b_cap"]-cmax,cmax)
                    subset=[f for f in lower if f.task==tid]
                    if len(subset)>=2:
                        arrays[prefix+"/prefix"]=torch.stack([evaluator.forest(f) for f in subset]).mean(0).numpy()
                        if arm=="I4": arrays[prefix+"/I8_prefix"]=evaluator.i8(subset).numpy()
                    unit_metrics[tid]=dict(prefix_coverage=len(subset),prefix_actual=spent,prefix_evaluable=len(subset)>=2)
                # Six predesignated Pilot tasks (first in frozen order within type).
                first=next(t for t in tasks if t["task_type"]==next(t for t in tasks if t["task_id"]==tid)["task_type"])
                if stage=="pilot_grpo_info" and tid==first["task_id"]:
                    seed_inputs.append((prefix,fs,raw))
            diag[unit["unit_id"]]=dict(diagnostics=diagnostics(ledger.forests,ledger),by_task=unit_metrics)
            costs.append(cost); completed.append(unit)
        receipt=evaluator.verify_unchanged()
        # No new decode: reinitialize A only after all primary gradients are frozen.
        second=[]
        if seed_inputs:
            primary_weights=weight_manifest(model)
            saved={n:p.detach().clone() for n,p in model.named_parameters() if n.endswith(".A")}
            with torch.no_grad():
                for name,module in model.named_modules():
                    if hasattr(module,"A") and hasattr(module,"B"):
                        generator=torch.Generator(device=module.A.device).manual_seed(int(digest([cfg.second_lora_seed,name])[:15],16))
                        torch.nn.init.kaiming_uniform_(module.A,a=5**.5,generator=generator)
            evaluator2=GradientEvaluator(model,cfg.loss_constant)
            for prefix,fs,raw in seed_inputs:
                alternate_groups=torch.stack([evaluator2.forest(f) for f in fs])
                alternate=alternate_groups.mean(0)
                arrays[prefix+"/second_A"]=(alternate_groups if fs[0].arm.startswith("ref_") else alternate).numpy()
                if fs[0].arm=="I4": arrays[prefix+"/I8_second_A"]=evaluator2.i8(fs).numpy()
                second.append(dict(key=prefix,**seed_sensitivity(torch.stack(raw).mean(0).numpy(),alternate.numpy())))
            evaluator2.verify_unchanged()
            with torch.no_grad():
                for name,p in model.named_parameters():
                    if name in saved: p.copy_(saved[name])
            if weight_manifest(model)!=primary_weights: raise ValueError("A sensitivity restoration failed")
            receipt=evaluator.verify_unchanged()
        np.savez_compressed(output/"gradients.npz",**arrays)
        writer.json("gradient_metrics.json",dict(receipt=receipt,diagnostics=diag,second_A=second,units=completed))
        writer.json("cost_ledger.json",dict(units=costs,measurement_costs=evaluator.costs,
            secondary_A_costs=evaluator2.costs if seed_inputs else {},
            worker_wall_seconds=time.perf_counter()-worker_started,
            peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if torch.cuda.is_available() else 0.,
            peak_reserved_cuda_gib=torch.cuda.max_memory_reserved()/2**30 if torch.cuda.is_available() else 0.,
            note="reference decode separate from method budgets; FLOPs null means unmeasured, never zero"))
        files=[p for p in output.iterdir() if p.is_file()]
        writer.json("status.json",dict(status="completed",gate_passed=True,units=completed,
            artifact_sha256={p.name:file_sha(p) for p in files}))
        audit_artifacts(output)
        return 0
    except Exception as exc:
        partial=ledger.summary() if ledger is not None else None
        writer.json("cost_ledger.json",dict(completed_units=costs,failed_unit_partial=partial,
            measurement_costs=evaluator.costs if evaluator else {},status="failed"))
        writer.json("status.json",dict(status="failed",gate_passed=False,error=type(exc).__name__+": "+str(exc),no_automatic_retry=True))
        raise

def merge_stage(plan,shards):
    import numpy as np
    if plan.get('protocol')!=PROTOCOL_VERSION: raise ValueError('Merge protocol mismatch')
    stage=plan["stage"]; tasks=load_tasks(plan["tasks_file"],stage); cfg=Config(**plan.get("config",{}))
    directory=Path(plan["run_dir"])/stage; observed=[]; all_forests=[]; vectors={}; cost=[]
    for i in range(shards):
        source=directory/("shard_"+str(i)); status,forests=audit_artifacts(source)
        proto=read(source/"protocol.json")
        if proto["plan_sha256"]!=digest(plan) or proto["shard_index"]!=i or proto["shard_count"]!=shards: raise ValueError("Shard identity mismatch")
        expected=job_units(tasks,stage)[i::shards]
        if status["units"]!=expected: raise ValueError("Shard units incomplete")
        observed.extend(status["units"]); all_forests.extend(forests); cost.append(read(source/"cost_ledger.json"))
        with np.load(source/"gradients.npz") as archive:
            for key in archive.files:
                if key in vectors: raise ValueError("Duplicate gradient ownership")
                vectors[key]=archive[key]
    if sorted(u["unit_id"] for u in observed)!=sorted(u["unit_id"] for u in job_units(tasks,stage)): raise ValueError("Missing/duplicate stage unit")
    gradients={a:defaultdict(list) for a in CORE_ARMS+("I8",)}; std={a:defaultdict(list) for a in gradients}; prefix={a:defaultdict(list) for a in gradients}
    refs=defaultdict(dict); refs_std=defaultdict(dict); mechanisms=defaultdict(lambda:defaultdict(list))
    second_refs=defaultdict(dict); second_gradients={a:defaultdict(list) for a in gradients}
    for unit in job_units(tasks,stage):
        ids=[unit["task_id"]] if unit["kind"]=="reference" else [t["task_id"] for t in tasks]
        for tid in ids:
            key=unit["unit_id"]+"/"+digest(tid)
            if unit["kind"]=="reference":
                refs[tid][unit["split"]]=vectors[key+"/E0"]; refs_std[tid][unit["split"]]=vectors[key+"/std"]
                if key+"/second_A" in vectors: second_refs[tid][unit["split"]]=vectors[key+"/second_A"]
            else:
                arm=unit["arm"]
                if arm in gradients:
                    gradients[arm][tid].append(vectors[key+"/E0"]); std[arm][tid].append(vectors[key+"/std"])
                    if key+"/second_A" in vectors: second_gradients[arm][tid].append(vectors[key+"/second_A"])
                    if key+"/prefix" in vectors: prefix[arm][tid].append(vectors[key+"/prefix"])
                    if arm=="I4":
                        gradients["I8"][tid].append(vectors[key+"/I8"]); std["I8"][tid].append(vectors[key+"/I8_std"])
                        if key+"/I8_second_A" in vectors: second_gradients["I8"][tid].append(vectors[key+"/I8_second_A"])
                        if key+"/I8_prefix" in vectors: prefix["I8"][tid].append(vectors[key+"/I8_prefix"])
                else: mechanisms[arm][tid].append(vectors[key+"/E0"])
    result=dict(primary=all_risks(tasks,gradients,refs),comparisons=compare(tasks,gradients,refs,samples=cfg.bootstrap_samples,seed=cfg.bootstrap_seed),
        standardized_sensitivity=all_risks(tasks,std,refs_std),standardized_comparisons=compare(tasks,std,refs_std,samples=cfg.bootstrap_samples,seed=cfg.bootstrap_seed),
        mechanisms_exploratory={},shadow=shadow_summary(all_forests),
        nine_cells={a:nine_cells([f for f in all_forests if f.arm=="I4"],[f for f in all_forests if f.arm==a]) for a in CORE_ARMS[1:]},
        endpoint="Risk at common cap; never divided by actual or cap tokens")
    for arm,values in mechanisms.items():
        result['mechanisms_exploratory'][arm]=dict(target='E0',
            metrics=all_risks(tasks,{arm:values},refs)[arm],
            caveat='HT unbiasedness is for fixed proposal counts; random token-cost stopping is diagnostic')
    eligible=all(len(prefix[a].get(t["task_id"],[]))==stage_config(stage)["repeats"] for a in prefix for t in tasks)
    result["prefix_sensitivity"]=dict(evaluable=eligible)
    if eligible: result["prefix_sensitivity"].update(risks=all_risks(tasks,prefix,refs),comparisons=compare(tasks,prefix,refs,samples=cfg.bootstrap_samples,seed=cfg.bootstrap_seed))
    second_tasks=[t for t in tasks if t["task_id"] in second_refs]
    if second_tasks:
        for t in second_tasks:
            tid=t["task_id"]
            if set(second_refs[tid])!={"A","B"} or any(len(second_gradients[a][tid])!=stage_config(stage)["repeats"] for a in second_gradients):
                raise ValueError("Second A seed coverage incomplete")
        primary_six=all_risks(second_tasks,gradients,refs); secondary_six=all_risks(second_tasks,second_gradients,second_refs)
        result["second_A_seed_sensitivity"]=dict(task_ids=[t["task_id"] for t in second_tasks],
            primary=primary_six,secondary=secondary_six,
            primary_rank=sorted(primary_six,key=lambda a:primary_six[a]["macro_Risk"]),
            secondary_rank=sorted(secondary_six,key=lambda a:secondary_six[a]["macro_Risk"]),
            interpretation="same decoded trajectories, independent fixed A seeds; no favorable-seed selection")
    for name,value in (("gradient_metrics.json",result),("cost_ledger.json",cost),("tasks.json",tasks),
        ("protocol.json",dict(config=cfg.to_dict(),stage=stage,plan_sha256=digest(plan))),
        ("status.json",dict(status="awaiting_review" if stage=="pilot_grpo_info" else "completed",gate_passed=True,stage=stage,units=observed))):
        path=directory/name
        if path.exists(): raise FileExistsError("No merge overwrite/retry")
        path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    return result

def main(argv=None):
    p=argparse.ArgumentParser(allow_abbrev=False); p.add_argument("--plan",required=True,type=Path)
    p.add_argument("--shard-index",required=True,type=int); p.add_argument("--shard-count",required=True,type=int)
    a=p.parse_args(argv); plan=read(a.plan)
    if not 0<=a.shard_index<a.shard_count<=4: raise ValueError("Shard count/index")
    # Workers are only executable from a verified inherited queue admission.
    from w2s.gpu_admission import validate_inherited
    validate_inherited(Path(plan["working_dir"]),os.environ.get("CUDA_VISIBLE_DEVICES",""))
    return run_worker(plan,a.shard_index,a.shard_count)

if __name__=="__main__": raise SystemExit(main())
