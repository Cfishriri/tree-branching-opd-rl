"""Paired scene-cluster inference, independently resampled reference groups."""
from collections import Counter
import numpy as np

from .gradients import delta_risk, event_coefficients, risk_decomposition, reference_projection_se
from .protocol import COMPARISONS

def holm(pvalues):
    names=sorted(pvalues,key=pvalues.get); previous=0.; result={}
    for rank,name in enumerate(names):
        previous=max(previous,min(1.,(len(names)-rank)*pvalues[name])); result[name]=previous
    return result

def macro(values,tasks):
    kinds=sorted({t["task_type"] for t in tasks})
    return float(np.mean([np.mean([v for v,t in zip(values,tasks) if t["task_type"]==kind]) for kind in kinds]))

def compare(tasks,gradients,references,*,samples=10000,seed=1130):
    if len(tasks)!=len({t["task_id"] for t in tasks}): raise ValueError("Duplicate analysis task")
    scenes=sorted({t["scene_group"] for t in tasks}); random=np.random.default_rng(seed)
    cluster_draws=random.choice(scenes,(samples,len(scenes)),replace=True)
    # All arms/comparisons use the same task-specific A/B resamples.
    reference_draws=random.integers(0,8,size=(samples,len(tasks),2,8))
    result={}; pvalues={}
    for method,baseline in COMPARISONS:
        values=[]; projections=[]; ses=[]
        for task in tasks:
            tid=task["task_id"]; gs=np.asarray(gradients[method][tid],dtype=np.float64)
            gi=np.asarray(gradients[baseline][tid],dtype=np.float64)
            a,b=(np.asarray(references[tid][k],dtype=np.float64) for k in ("A","B"))
            if gs.shape!=gi.shape or len(a)!=8 or len(b)!=8: raise ValueError("Frozen reference/repeat shape mismatch")
            delta=(gs-gi).mean(0); norm=float(np.mean(np.sum(gs*gs-gi*gi,axis=1)))
            pa,pb=a@delta,b@delta
            values.append(norm-pa.mean()-pb.mean()); projections.append((norm,pa,pb))
            ses.append(reference_projection_se(delta,a,b))
        observed=macro(values,tasks); boot=[]
        type_counts=Counter(t["task_type"] for t in tasks)
        fixed_weights=[1/(len(type_counts)*type_counts[t["task_type"]]) for t in tasks]
        for draw in range(samples):
            # Draw scene clusters intact, including all task types and repeats.
            chosen=cluster_draws[draw]
            ids=[i for scene in chosen for i,t in enumerate(tasks) if t["scene_group"]==scene]
            sampled=[]
            # One A/B group resample per task, shared across repeated copies of a cluster.
            refdraw={}
            for i in set(ids):
                norm,pa,pb=projections[i]
                refdraw[i]=norm-pa[reference_draws[draw,i,0]].mean()-pb[reference_draws[draw,i,1]].mean()
            # Fixed six-type macro weights: a missing resampled type contributes
            # zero cluster mass, rather than silently changing the estimand.
            boot.append(float(sum(fixed_weights[i]*refdraw[i] for i in ids)))
        boot=np.asarray(boot); centered=boot-observed
        p=float((1+np.count_nonzero(np.abs(centered)>=abs(observed)))/(samples+1))
        name=method+"_vs_"+baseline; pvalues[name]=p
        result[name]=dict(delta_Risk=observed,ci95=np.quantile(boot,[.025,.975]).tolist(),p_approx=p,
            reference_projection_SE_by_task=ses,scene_clusters=len(scenes),bootstrap_samples=samples,
            inferential_scope="finite development pool approximate scene-cluster bootstrap")
    for name,p in holm(pvalues).items(): result[name]["p_Holm"]=p
    return result

def all_risks(tasks,gradients,references):
    report={}
    for arm,bytask in gradients.items():
        rows={}
        for task in tasks:
            tid=task["task_id"]; ref=references[tid]
            rows[tid]=risk_decomposition(bytask[tid],np.mean(ref["A"],axis=0),np.mean(ref["B"],axis=0))
        report[arm]=dict(by_task=rows,macro_Risk=macro([rows[t["task_id"]]["Risk"] for t in tasks],tasks))
    return report

def diagnostics(forests,ledger):
    count=Counter(); nonzero=0; pieces=Counter(); reward_variance=0.
    for f in forests:
        ys=[l.final_reward for l in f.leaves]; p=sum(ys)/4
        count["groups"]+=1; count["leaves"]+=4; count["mixed"]+=int(0<p<1); reward_variance+=p*(1-p)
        coeff=event_coefficients(f.leaves) if not f.arm.startswith("HT") else {}
        for e in f.events:
            count["invalid"]+=int(not e.valid and e.category=="buffer_unique")
            count["truncated_generation"]+=int(e.truncated)
            count["parse_failed"]+=int(not any(e.action_mask))
            if coeff.get(e.event_id,0):
                nonzero+=len(e.raw_token_ids)
                segment="common_prefix" if e.depth<f.selected_depth else "fork_first_action" if e.depth==f.selected_depth else "later_suffix"
                pieces[segment]+=len(e.raw_token_ids)
        for l in f.leaves:
            count["raw_done"]+=int(l.raw_done); count["L_stop"]+=int(l.L_stop); count["successes"]+=l.final_reward
    B=ledger.actual
    controller=[f.diagnostics['controller'] for f in forests if 'controller' in f.diagnostics]
    return dict(counts=dict(count),per_1k_decode={k:1000*v/B for k,v in count.items()} if B else {},
        sum_p_one_minus_p=reward_variance,unique_nonzero_coefficient_tokens=nonzero,
        unique_nonzero_fraction=nonzero/B if B else None,segments=dict(pieces),shadow=shadow_summary(forests),
        controller_ITT=dict(requests=len(controller),parse_failures=sum(bool(c.get('parse_failure')) for c in controller),
            compression_failures=sum(bool(c.get('compression_failure')) for c in controller),
            failure_rate=sum(bool(c.get('parse_failure')) for c in controller)/len(controller) if controller else None,
            failures_retained=True))

def shadow_summary(forests):
    rows=[f.diagnostics['shadow'] for f in forests if f.arm=='P_rich' and 'shadow' in f.diagnostics]
    def summarize(items):
        if not items: return dict(count=0)
        mean=lambda key:float(np.mean([r[key] for r in items]))
        by_n={}
        for n in sorted({r['n'] for r in items}):
            subset=[r for r in items if r['n']==n]
            by_n[str(n)]={key:dict(Counter(str(r[key]) for r in subset)) for key in ('selected_depth','T','S_rule')}
        regret=[r['entropy_regret'] for r in items if r['entropy_regret'] is not None]
        return dict(count=len(items),exact_T=mean('exact_T'),exact_S_rule=mean('exact_S_rule'),
            in_T_tie_set=mean('in_T_tie_set'),uniform_chance=mean('uniform_chance'),depth_distribution_by_n=by_n,
            normalized_T_depth_difference=mean('normalized_T_depth_difference'),
            normalized_S_rule_depth_difference=mean('normalized_S_rule_depth_difference'),
            mean_entropy_regret=float(np.mean(regret)) if regret else None,missing_entropy_regret=len(items)-len(regret),
            selected_milestones=dict(Counter(k for r in items for k in r['selected_milestones'])),
            selected_stagnation={k:dict(Counter(str(r['selected_stagnation'][k]) for r in items))
                for k in ('invalid','consecutive_invalid','cycle','low_yield')})
    return dict(all=summarize(rows),n_one=summarize([r for r in rows if r['n']==1]),
        n_above_one=summarize([r for r in rows if r['n']>1]),
        interpretation='post-selection descriptive overlap only; no shadow branch Risk or causal mediation')

def nine_cells(independent,trees):
    def label(f):
        n=sum(l.final_reward for l in f.leaves)
        return "all_wrong" if n==0 else "all_right" if n==4 else "mixed"
    levels=("all_wrong","mixed","all_right"); result={i+"/"+t:0 for i in levels for t in levels}
    left={(f.task,f.repeat,f.forest):f for f in independent}
    for t in trees:
        key=(t.task,t.repeat,t.forest)
        if key in left: result[label(left[key])+"/"+label(t)]+=1
    return dict(cells=result,Hard_Rescue=result["all_wrong/mixed"],Easy_Split=result["all_right/mixed"],
        scope="paired observed forests only; unequal counts are unmatched, not causal counterfactuals")
