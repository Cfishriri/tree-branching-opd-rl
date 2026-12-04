"""Exact decode accounting and append-only complete-forest artifacts."""
from collections import Counter
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time

from .protocol import digest

COST_FIELDS=("loss_tokens_expanded","actor_prefill","actor_cached","controller_prefill",
    "controller_decode","controller_parse_failures","compression_failures","controller_compression_seconds","lora_backward_seconds","lora_backward_flops","pddl_replay_seconds",
    "pddl_reset_seconds","pddl_steps","pddl_active_peak","pddl_mapping_peak","gpu_seconds","wall_seconds")

@dataclass
class Event:
    task: str
    scene: str
    repeat: int
    forest: int
    node: str
    parent: str | None
    raw_token_ids: list[int]
    behavior_logprob: list[float]
    prompt_digest: str
    depth: int
    rng_key: list
    purpose: str
    q_t: float | None
    accepted_or_discard_reason: str
    restore_digest: str
    prompt_ids: list[int] = field(default_factory=list)
    entropies: list[float] = field(default_factory=list)
    action_mask: list[bool] = field(default_factory=list)
    text: str = ""
    action: str = ""
    valid: bool = True
    truncated: bool = False
    category: str = "buffer_unique"
    event_id: str = ""

    def __post_init__(self):
        if not self.event_id: self.event_id=digest(self.rng_key)
        if self.category not in ("buffer_unique","probe_discard","error_discard"):
            raise ValueError("Decode must have one real cost class; no padding")
        if len(self.raw_token_ids)!=len(self.behavior_logprob): raise ValueError("Missing behavior token logprob")
        if self.action_mask and len(self.action_mask)!=len(self.raw_token_ids): raise ValueError("Mask shape")

@dataclass
class Leaf:
    ancestry: list[str]
    actions: list[str]
    digests: list[str]
    raw_done: bool
    L_stop: bool
    ever_success: bool
    final_reward: int
    masks: dict = field(default_factory=dict)
    loss_coeffs: dict = field(default_factory=dict)

@dataclass
class Forest:
    task: str
    scene: str
    repeat: int
    forest: int
    arm: str
    leaves: list[Leaf]
    events: list[Event]
    selected_depth: int = 0
    q_t: float | None = None
    trunk: Leaf | None = None
    diagnostics: dict = field(default_factory=dict)

    def validate(self,L=50):
        if len(self.leaves)!=4: raise ValueError("Forest requires four complete leaves")
        events={e.event_id:e for e in self.events}
        if len(events)!=len(self.events): raise ValueError("Repeated generation event ID")
        for leaf in self.leaves+([self.trunk] if self.trunk else []):
            if len(leaf.actions)>L or not (leaf.raw_done or leaf.L_stop): raise ValueError("Incomplete leaf")
            if leaf.L_stop != (not leaf.raw_done and len(leaf.actions)==L): raise ValueError("Absolute depth mismatch")
            if not set(leaf.ancestry)<=set(events) or len(leaf.actions)!=len(leaf.ancestry):
                raise ValueError("Broken ancestry")
            if leaf.final_reward not in (0,1): raise ValueError("Reward must be terminal binary")

class Ledger:
    def __init__(self,b_cap,c_max=19200):
        if type(b_cap)!=int or b_cap<c_max or c_max not in (19200,24000): raise ValueError("Invalid cap")
        self.b_cap,self.c_max=b_cap,c_max
        self.events=[]; self.forests=[]; self.ids=set(); self.committed_ids=set(); self.coverage=Counter(); self._actual=0
        self.costs={k:0 for k in COST_FIELDS}; self.started=time.perf_counter()

    @property
    def actual(self): return self._actual

    @property
    def remaining(self): return self.b_cap-self.actual

    def can_start(self): return self.remaining>=self.c_max

    def add_event(self,event):
        if event.event_id in self.ids: raise ValueError("RNG/event reused")
        self.ids.add(event.event_id); self.events.append(event); self._actual+=len(event.raw_token_ids)
        if self.actual>self.b_cap: raise ValueError("Hard decode cap breached; stop, preserve events")

    def commit(self,forest):
        forest.validate()
        cost=sum(len(e.raw_token_ids) for e in forest.events)
        if cost>self.c_max: raise ValueError("Forest exceeds reserved upper bound")
        if not all(e.event_id in self.ids for e in forest.events): raise ValueError("Uncharged forest events")
        if self.committed_ids.intersection(e.event_id for e in forest.events): raise ValueError("Forest event already committed")
        self.committed_ids.update(e.event_id for e in forest.events)
        self.forests.append(forest); self.coverage[forest.task]+=1
        lengths={e.event_id:len(e.raw_token_ids) for e in forest.events}
        self.costs["loss_tokens_expanded"]+=sum(sum(lengths[i] for i in l.ancestry) for l in forest.leaves)

    def finish(self,tasks,minimum=2):
        if self.can_start() or not self.b_cap-self.c_max<self.actual<=self.b_cap:
            raise ValueError("Abnormal budget stop")
        if any(self.coverage[t]<minimum for t in tasks): raise ValueError("I8 minimum coverage infeasible at this cap")
        self.costs["wall_seconds"]=time.perf_counter()-self.started
        return self.summary()

    def summary(self):
        classes={k:sum(len(e.raw_token_ids) for e in self.events if e.category==k) for k in
            ("buffer_unique","probe_discard","error_discard")}
        if sum(classes.values())!=self.actual: raise ValueError("Decode conservation failure")
        return dict(B_cap=self.b_cap,C_max=self.c_max,B_actual=self.actual,unspent=self.remaining,
            **{"B_"+k:v for k,v in classes.items()},coverage=dict(self.coverage),**self.costs)

def prefix_replay(forests,b_cap,c_max=19200):
    """Replay the same boundary rule, never interpolate or remove paid source cost."""
    used=0; selected=[]
    for f in forests:
        if b_cap-used<c_max: break
        cost=sum(len(e.raw_token_ids) for e in f.events)
        if cost>c_max: raise ValueError("Invalid complete forest bound")
        used+=cost; selected.append(f)
    if b_cap-used>=c_max: raise ValueError("Source run too short for replay cap")
    return selected,used

class ArtifactWriter:
    def __init__(self,directory,protocol,tasks):
        self.path=Path(directory); self.path.mkdir(parents=True,exist_ok=False)
        self.json("protocol.json",protocol); self.json("tasks.json",tasks)
        for name in ("generation_events.jsonl","forests.jsonl"):
            (self.path/name).touch(exist_ok=False)

    def json(self,name,value):
        (self.path/name).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")

    def append(self,name,value):
        with (self.path/name).open("a",encoding="utf-8") as f:
            f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+"\n"); f.flush()

    def event(self,event): self.append("generation_events.jsonl",asdict(event))
    def forest(self,forest):
        value=asdict(forest); value["events"]=[e.event_id for e in forest.events]
        self.append("forests.jsonl",value)
