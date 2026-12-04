"""Frozen protocol and exact metadata-only joint scene assignment."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

PROTOCOL_VERSION = "agentic_grpo_info_v1_1"
CORE_ARMS = ("I4", "F", "R", "T", "P_base", "P_rich")
MECHANISM_ARMS = ("P_rich+Y", "HT_rich", "HT_rich+Y", "T_online", "S_rule")
COMPARISONS = tuple((a, b) for a in CORE_ARMS[1:] for b in ("I4", "I8")) + tuple(("P_rich", b) for b in ("F", "R", "T", "P_base"))

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode()).hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    return h.hexdigest()

@dataclass(frozen=True)
class Config:
    L: int = 50
    max_new_tokens: int = 96
    temperature: float = .8
    group_size: int = 4
    c_max: int = 19200
    ht_c_max: int = 24000
    reference_groups: int = 8
    seed: int = 20261130
    lora_seed: int = 20261130
    second_lora_seed: int = 20261131
    # Fixed constant, common to all events, tasks, arms and references.
    loss_constant: float = 1.0
    online_hazard_scale: float = 1.0
    bootstrap_seed: int = 1130
    bootstrap_samples: int = 10000
    protocol_version: str = PROTOCOL_VERSION

    def __post_init__(self):
        if (self.L,self.max_new_tokens,self.temperature,self.group_size,self.c_max,self.ht_c_max)!=(50,96,.8,4,19200,24000) or self.protocol_version!=PROTOCOL_VERSION:
            raise ValueError("Frozen on-policy protocol mismatch")
        if self.reference_groups!=8 or self.loss_constant<=0 or self.online_hazard_scale!=1:
            raise ValueError("Reference/constant/hazard must be frozen before sampling")
        if self.bootstrap_samples!=10000: raise ValueError("Frozen 10000 cluster resamples required")

    def to_dict(self): return asdict(self)

def stage_config(stage):
    if stage=="pilot_grpo_info": return dict(tasks=12,repeats=2,b_cap=196608,mechanisms=True)
    if stage=="main_grpo_info": return dict(tasks=24,repeats=4,b_cap=393216,mechanisms=False)
    raise ValueError("Unknown stage")

def metadata_matching(rows, main_per_type=4, pilot_per_type=2, seed=20261130):
    """Globally optimal lexicographic Main K, Pilot K, overlap, fixed ID priority.

    Binary MILP: each row allocated at most once; scene-presence indicators
    are exact ORs; intersection is exact AND. Solver must prove optimality.
    No model outcomes, descriptions or rewards are accepted by this function.
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    rows=[{k:r[k] for k in ("task_id","task_type","scene_group")} for r in rows]
    rows.sort(key=lambda r:digest([seed,r["task_id"]]))
    if len({r["task_id"] for r in rows})!=len(rows): raise ValueError("Duplicate task ID")
    types=sorted({r["task_type"] for r in rows}); scenes=sorted({r["scene_group"] for r in rows})
    n,k=len(rows),len(scenes); size=2*n+3*k
    constraints=[]; low=[]; high=[]
    def add(entries,lo,hi):
        a=np.zeros(size)
        for i,v in entries: a[i]+=v
        constraints.append(a); low.append(lo); high.append(hi)
    for i in range(n): add([(i,1),(n+i,1)],0,1)
    for arm,quota in enumerate((main_per_type,pilot_per_type)):
        for t in types: add([(arm*n+i,1) for i,r in enumerate(rows) if r["task_type"]==t],quota,quota)
    for s,scene in enumerate(scenes):
        ids=[i for i,r in enumerate(rows) if r["scene_group"]==scene]
        for arm in range(2):
            present=2*n+arm*k+s
            for i in ids: add([(arm*n+i,1),(present,-1)],-np.inf,0)
            add([(present,1)]+[(arm*n+i,-1) for i in ids],-np.inf,0)
        m,p,o=2*n+s,2*n+k+s,2*n+2*k+s
        add([(o,1),(m,-1)],-np.inf,0); add([(o,1),(p,-1)],-np.inf,0)
        add([(o,1),(m,-1),(p,-1)],-1,np.inf)
    def solve(objective):
        result=milp(objective,integrality=np.ones(size),bounds=Bounds(0,1),
            constraints=LinearConstraint(np.array(constraints),np.array(low),np.array(high)),
            options={"mip_rel_gap":0.0})
        if not result.success or result.status!=0: raise ValueError("Exact joint matching infeasible/unproven")
        return np.rint(result.x).astype(int)
    for indices,sign in ((range(2*n,2*n+k),-1),(range(2*n+k,2*n+2*k),-1),(range(2*n+2*k,size),1)):
        indices=list(indices); c=np.zeros(size); c[indices]=sign; x=solve(c)
        value=int(x[indices].sum()); add([(i,1) for i in indices],value,value)
    # Lexicographically prefer seeded row order, avoiding solver tie dependence.
    for i in range(2*n):
        c=np.zeros(size); c[i]=-1; x=solve(c); add([(i,1)],int(x[i]),int(x[i]))
    main=[r for i,r in enumerate(rows) if x[i]]; pilot=[r for i,r in enumerate(rows) if x[n+i]]
    ms={r["scene_group"] for r in main}; ps={r["scene_group"] for r in pilot}
    return dict(main=main,pilot=pilot,K_main=len(ms),K_pilot=len(ps),scene_overlap=len(ms&ps),
        total_scene_groups=k,seed=seed,optimality="proven_exact_lexicographic_milp",
        objective_order=["maximize_Main_K","maximize_Pilot_K","minimize_scene_intersection","seeded_task_priority"])
