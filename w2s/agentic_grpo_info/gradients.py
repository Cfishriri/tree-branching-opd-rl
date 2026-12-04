"""Exact initial LoRA B ascent gradient; no optimizer exists in this package."""
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import inspect
import math
import time

from .protocol import digest

def tensor_sha(tensor):
    import torch
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def weight_manifest(model): return {n:tensor_sha(p) for n,p in model.named_parameters()}

def attach_lora(model,seed=20261130):
    import torch
    from torch import nn
    class ZeroLoRALinear(nn.Module):
        def __init__(self,base,name):
            super().__init__(); self.base=base; self.rank=8; self.scale=1.0
            device=base.weight.device
            self.A=nn.Parameter(torch.empty((8,base.in_features),dtype=torch.float32,device=device))
            self.B=nn.Parameter(torch.zeros((base.out_features,8),dtype=torch.float32,device=device))
            generator=torch.Generator(device=device).manual_seed(int(digest([seed,name])[:15],16))
            nn.init.kaiming_uniform_(self.A,a=math.sqrt(5),generator=generator)
        def forward(self,x):
            return self.base(x)+(x.float()@self.A.t()@self.B.t()).to(x.dtype)
    if any(n.endswith(".A") or n.endswith(".B") for n,_ in model.named_parameters()):
        raise ValueError("Model already has adapters")
    for p in model.parameters(): p.requires_grad_(False)
    names=[n for n,m in model.named_modules() if n.split(".")[-1] in ("q_proj","v_proj") and isinstance(m,nn.Linear)]
    if not names or len(names)!=2*model.config.num_hidden_layers: raise ValueError("All transformer q/v projections required")
    manifest=[]
    for name in sorted(names):
        parent_name,attribute=name.rsplit(".",1); parent=model.get_submodule(parent_name)
        module=ZeroLoRALinear(getattr(parent,attribute),name); setattr(parent,attribute,module)
        manifest.append(dict(name=name,A_shape=list(module.A.shape),B_shape=list(module.B.shape),
            scale=module.scale,rank=8,alpha=8,seed=seed,module_seed=int(digest([seed,name])[:15],16),
            A_sha256=tensor_sha(module.A),B_sha256=tensor_sha(module.B),
            A_row_norms=module.A.detach().norm(dim=1).cpu().tolist(),
            A_row_rank=int(torch.linalg.matrix_rank(module.A.detach())),B_zero=not bool(torch.count_nonzero(module.B))))
    model.eval()
    return manifest

def event_coefficients(leaves,constant=1.0,*,standardize=False,scale=1.0):
    if len(leaves) not in (4,8) or constant<=0: raise ValueError("E0 G=4 or derived G=8 required")
    rewards=[l.final_reward for l in leaves]; mean=sum(rewards)/len(rewards)
    sd=math.sqrt(sum((y-mean)**2 for y in rewards)/len(rewards))
    coeff=defaultdict(float)
    for leaf,y in zip(leaves,rewards):
        a=(y-mean)/(sd+1e-8) if standardize else y-mean
        value=scale*a/(len(leaves)*constant)
        leaf.loss_coeffs={e:value for e in leaf.ancestry}
        for event in leaf.ancestry: coeff[event]+=value
    return dict(coeff)

def ht_coefficients(forest,constant=1.0):
    q=forest.q_t
    if q is None or not 0<q<=1: raise ValueError("HT positivity failed")
    if len(forest.leaves)!=4: raise ValueError("Four fresh continuations required")
    if forest.trunk is None: raise ValueError("Separate proposal trunk required")
    suffix=[l.ancestry[forest.selected_depth] for l in forest.leaves]
    if len(set(suffix))!=4 or set(suffix)&set(forest.trunk.ancestry): raise ValueError("HT reused trunk continuation")
    rewards=[l.final_reward for l in forest.leaves]; total=sum(rewards)
    # A complete first decision response includes Thought, Action and EOS.
    # Subsequent responses are excluded, avoiding repeated suffix credit.
    return {e:.75*(y-(total-y)/3)/(4*q*constant) for e,y in zip(suffix,rewards)}

def ht_estimate(rewards,first_action_scores,q,constant=1.0):
    import numpy as np
    if not 0<q<=1 or len(rewards)!=4 or len(rewards)!=len(first_action_scores) or constant<=0: raise ValueError("HT positivity/shape")
    y=np.asarray(rewards); s=np.asarray(first_action_scores); n=len(y)
    advantages=y-(y.sum()-y)/(n-1)
    return .75*(advantages[:,None]*s.reshape(n,-1)).mean(0)/(q*constant)

class GradientEvaluator:
    def __init__(self,model,constant=1.0,temperature=.8,costs=None):
        if temperature!=.8 or constant<=0: raise ValueError("Behavior/gradient distribution mismatch")
        self.model,self.constant,self.temperature=model,constant,temperature
        self.costs=costs if costs is not None else {}
        self.before=weight_manifest(model)
        self.B=sorted((n,p) for n,p in model.named_parameters() if n.endswith(".B"))
        if not self.B: raise ValueError("Zero-B LoRA not attached")
        self.max_logprob_error=0.0
        self.last_logits_only="logits_to_keep" in inspect.signature(model.forward).parameters

    @contextmanager
    def backward_mode(self):
        # Qwen3 checkpoints only while training. Its zero dropout preserves the
        # eval policy; restore every module's mode and checkpoint state afterward.
        modules=list(self.model.modules())
        modes=[m.training for m in modules]
        states=[(m,m.gradient_checkpointing,getattr(m,"_gradient_checkpointing_func",None))
            for m in modules if hasattr(m,"gradient_checkpointing")]
        enabled=callable(getattr(self.model,"gradient_checkpointing_enable",None))
        try:
            if enabled:
                if getattr(self.model.config,"attention_dropout",0)!=0:
                    raise ValueError("Checkpoint gradient requires zero attention dropout")
                self.model.train()
                # Keep explicit dropout modules in eval even for generic models.
                for m in modules:
                    if m.__class__.__name__.startswith("Dropout"): m.eval()
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            yield
        finally:
            for m,active,fn in states:
                m.gradient_checkpointing=active
                if fn is not None: m._gradient_checkpointing_func=fn
                elif hasattr(m,"_gradient_checkpointing_func"): delattr(m,"_gradient_checkpointing_func")
            for m,training in zip(modules,modes): m.training=training

    def logprob(self,event,audit=True):
        import torch
        if not event.prompt_ids or not event.raw_token_ids: raise ValueError("Missing exact token history")
        device=next(self.model.parameters()).device
        ids=torch.tensor([event.prompt_ids+event.raw_token_ids],device=device)
        start=len(event.prompt_ids)-1; end=start+len(event.raw_token_ids)
        kwargs={"logits_to_keep":len(event.raw_token_ids)+1} if self.last_logits_only else {}
        output=self.model(input_ids=ids,use_cache=False,**kwargs).logits
        logits=(output[0,:-1] if self.last_logits_only else output[0,start:end]).float()/self.temperature
        lp=logits.log_softmax(-1).gather(1,ids[0,len(event.prompt_ids):,None]).squeeze(1)
        if audit:
            actual=lp.detach().cpu(); expected=torch.tensor(event.behavior_logprob)
            error=float((actual-expected).abs().max()); self.max_logprob_error=max(self.max_logprob_error,error)
            tolerance=.05 if next(self.model.parameters()).dtype==torch.bfloat16 else 2e-5
            if error>tolerance: raise ValueError("Behavior logprob mismatch")
        return lp.sum()

    def coefficients(self,events,coefficients,*,audit=True):
        import torch
        device=next(self.model.parameters()).device
        if device.type=="cuda": torch.cuda.synchronize(device)
        start=time.perf_counter(); self.model.zero_grad(set_to_none=True)
        lookup={e.event_id:e for e in events}
        if not set(coefficients)<=set(lookup): raise ValueError("Coefficient refers to unknown generation")
        # Each distinct generation is differentiated once; fp32 B grads accumulate.
        with self.backward_mode():
            for event_id,c in coefficients.items():
                if c: (self.logprob(lookup[event_id],audit=audit)*c).backward()
        g=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().flatten().cpu() for _,p in self.B])
        if not torch.isfinite(g).all(): raise ValueError("Nonfinite exact B gradient")
        if device.type=="cuda": torch.cuda.synchronize(device)
        elapsed=time.perf_counter()-start
        self.costs["lora_backward_seconds"]=self.costs.get("lora_backward_seconds",0)+elapsed
        if device.type=="cuda": self.costs["gpu_seconds"]=self.costs.get("gpu_seconds",0)+elapsed
        # FLOPs are unavailable without a hardware profiler; no fabricated estimate.
        self.costs["lora_backward_flops"]=None
        return g

    def forest(self,forest,*,standardize=False):
        coefficients=ht_coefficients(forest,self.constant) if forest.arm.startswith("HT") else event_coefficients(forest.leaves,self.constant,standardize=standardize)
        return self.coefficients(forest.events,coefficients)

    def expanded(self,forest,*,standardize=False):
        import torch
        self.model.zero_grad(set_to_none=True)
        lookup={e.event_id:e for e in forest.events}
        rewards=[l.final_reward for l in forest.leaves]; mean=sum(rewards)/len(rewards)
        sd=math.sqrt(sum((y-mean)**2 for y in rewards)/len(rewards))
        with self.backward_mode():
            for leaf,y in zip(forest.leaves,rewards):
                a=(y-mean)/(sd+1e-8) if standardize else y-mean
                for eid in leaf.ancestry:
                    (self.logprob(lookup[eid])*a/(len(rewards)*self.constant)).backward()
        return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().flatten().cpu() for _,p in self.B])

    def i8(self,forests,*,standardize=False):
        import torch
        if any(f.arm!="I4" for f in forests): raise ValueError("I8 must use I4 raw roots only")
        if len(forests)<2: raise ValueError("I8 coverage infeasible")
        groups=[]
        for i in range(0,len(forests)-1,2):
            a,b=forests[i:i+2]
            if (a.task,a.repeat)!=(b.task,b.repeat): raise ValueError("Cross-task/repeat I8 grouping")
            leaves=a.leaves+b.leaves
            groups.append(self.coefficients(a.events+b.events,event_coefficients(leaves,self.constant,standardize=standardize,scale=6/7)))
        return torch.stack(groups).mean(0)

    def verify_unchanged(self):
        if weight_manifest(self.model)!=self.before: raise ValueError("Weights changed despite zero-step protocol")
        return dict(weights_unchanged=True,max_behavior_logprob_error=self.max_logprob_error,optimizer_steps=0)

def risk(g,reference_a,reference_b):
    import numpy as np
    g,a,b=map(lambda x:np.asarray(x,dtype=np.float64),(g,reference_a,reference_b))
    return float(np.dot(g-a,g-b))

def delta_risk(g,baseline,a,b):
    import numpy as np
    g,i,a,b=map(lambda x:np.asarray(x,dtype=np.float64),(g,baseline,a,b))
    return float(g@g-i@i-(g-i)@(a+b))

def risk_decomposition(repeats,a,b):
    import numpy as np
    gs=np.asarray(repeats,dtype=np.float64)
    if len(gs)<2: raise ValueError("Independent repeats required for bias decomposition")
    total=float(np.mean([risk(g,a,b) for g in gs]))
    bias=float(np.mean([np.dot(gs[r]-a,gs[s]-b) for r in range(len(gs)) for s in range(len(gs)) if r!=s]))
    a,b=np.asarray(a),np.asarray(b)
    return dict(Risk=total,squared_bias=bias,variance=total-bias,S=float(a@b),D=float((a-b)@(a-b)))

def reference_projection_se(delta,groups_a,groups_b):
    import numpy as np
    delta=np.asarray(delta,dtype=np.float64)
    a=np.asarray(groups_a,dtype=np.float64)@delta; b=np.asarray(groups_b,dtype=np.float64)@delta
    if min(len(a),len(b))<2: raise ValueError("Reference group variance requires two groups")
    return float(np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b)))

def seed_sensitivity(primary,secondary):
    import numpy as np
    a,b=np.asarray(primary),np.asarray(secondary); denom=np.linalg.norm(a)*np.linalg.norm(b)
    return dict(cosine=float(a@b/denom) if denom else None,primary_norm=float(np.linalg.norm(a)),secondary_norm=float(np.linalg.norm(b)))
