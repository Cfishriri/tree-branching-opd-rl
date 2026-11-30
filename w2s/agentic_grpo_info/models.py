"""Unfiltered keyed full-vocabulary sampling, with exact behavior logprob/entropy."""
from dataclasses import dataclass
import json
import math
import re
import time

from .protocol import digest

ACTOR_SYSTEM="Choose a legal household action. Return Thought: (at most 48 tokens), then Action: command."

def actor_messages(public):
    # The same schema and prompt are used at every arm and reference node.
    allowed=("t","goal","obs","admissible","history_messages")
    if set(public)!=set(allowed): raise ValueError("Actor public projection mismatch")
    return [{"role":"system","content":ACTOR_SYSTEM},
            {"role":"user","content":json.dumps(public,ensure_ascii=False,sort_keys=True)}]

def parse_action(text):
    match=re.search(r"(?:^|\n)\s*Action\s*:\s*([^\n]+)",text,re.I)
    if match: return match.group(1).strip()
    try:
        value=json.loads(text)
        if isinstance(value,dict) and isinstance(value.get("action"),str): return value["action"].strip()
    except ValueError: pass
    return text.strip()

@dataclass
class Draw:
    text: str
    ids: list[int]
    prompt_ids: list[int]
    logprobs: list[float]
    entropies: list[float]
    action_mask: list[bool]
    truncated: bool = False

class HFActor:
    def __init__(self,model,tokenizer,costs):
        self.model,self.tokenizer,self.costs=model,tokenizer,costs
        self.model.eval()
        self.vocab_size=model.config.vocab_size

    def tokens(self,messages):
        return list(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False))

    def first_entropy(self,messages):
        import torch
        ids=self.tokens(messages); device=next(self.model.parameters()).device
        start=time.perf_counter()
        with torch.no_grad():
            logits=self.model(input_ids=torch.tensor([ids],device=device),use_cache=False).logits[0,-1].float()/.8
            lp=logits.log_softmax(-1); result=float(-(lp.exp()*lp).sum())
        self.costs["actor_prefill"]+=len(ids)
        if device.type=="cuda": torch.cuda.synchronize(device); self.costs["gpu_seconds"]+=time.perf_counter()-start
        return result

    def sample(self,messages,key,max_new_tokens=96):
        import torch
        if not 1<=max_new_tokens<=96: raise ValueError("Decode cap")
        prefix=self.tokens(messages); device=next(self.model.parameters()).device
        gen=torch.Generator(device=device).manual_seed(int(digest(key)[:15],16))
        eos=self.model.generation_config.eos_token_id
        eos=set(eos if isinstance(eos,(list,tuple)) else [eos])
        ids=[]; lps=[]; ent=[]; started=time.perf_counter()
        self.costs["actor_prefill"]+=len(prefix)
        # no inference_mode: later LoRA differentiation uses the exact same model.
        try:
            with torch.no_grad():
                state=self.model(input_ids=torch.tensor([prefix],device=device),use_cache=True)
                for _ in range(max_new_tokens):
                    lp=(state.logits[0,-1].float()/.8).log_softmax(-1)
                    token=int(torch.multinomial(lp.exp(),1,generator=gen))
                    ids.append(token); lps.append(float(lp[token])); ent.append(float(-(lp.exp()*lp).sum()))
                    if token in eos or len(ids)==max_new_tokens: break
                    self.costs["actor_cached"]+=len(prefix)+len(ids)-1
                    state=self.model(input_ids=torch.tensor([[token]],device=device),past_key_values=state.past_key_values,use_cache=True)
        except Exception as exc:
            # Caller persists every successfully sampled token before fail-closed exit.
            exc.partial_draw=Draw(self.tokenizer.decode(ids,skip_special_tokens=True),ids,prefix,lps,ent,[False]*len(ids))
            raise
        finally:
            if device.type=="cuda": torch.cuda.synchronize(device); self.costs["gpu_seconds"]+=time.perf_counter()-started
        text=self.tokenizer.decode(ids,skip_special_tokens=True)
        match=re.search(r"(?:^|\n)\s*Action\s*:\s*([^\n]+)",text,re.I)
        mask=[]
        for i,token in enumerate(ids):
            a=len(self.tokenizer.decode(ids[:i],skip_special_tokens=True))
            b=len(self.tokenizer.decode(ids[:i+1],skip_special_tokens=True))
            mask.append(bool(match and token not in eos and b>match.start(1) and a<match.end(1)))
        return Draw(text,ids,prefix,lps,ent,mask,len(ids)==max_new_tokens and ids[-1] not in eos)

class HFController:
    """One public-trajectory call returns scores only; never mutates Actor input."""
    def __init__(self,model,tokenizer,costs):
        self.model,self.tokenizer,self.costs=model,tokenizer,costs
        self.model.eval()

    def score(self,payload,key):
        import torch
        messages=[{"role":"system","content":"Score each candidate branch point for useful reward contrast. Return only JSON mapping candidate depth strings to finite numeric scores. Never propose actions."},
                  {"role":"user","content":json.dumps(payload,ensure_ascii=False,sort_keys=True)}]
        ids=self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        device=next(self.model.parameters()).device
        eos=self.model.generation_config.eos_token_id; eos=set(eos if isinstance(eos,(list,tuple)) else [eos])
        out=[]; self.costs["controller_prefill"]+=len(ids)
        started=time.perf_counter()
        try:
            with torch.no_grad():
                state=self.model(input_ids=torch.tensor([ids],device=device),use_cache=True)
                for _ in range(512):
                    token=int(state.logits[0,-1].argmax())
                    out.append(token); self.costs["controller_decode"]+=1
                    if token in eos: break
                    state=self.model(input_ids=torch.tensor([[token]],device=device),past_key_values=state.past_key_values,use_cache=True)
        finally:
            if device.type=="cuda": torch.cuda.synchronize(device); self.costs["gpu_seconds"]+=time.perf_counter()-started
        text=self.tokenizer.decode(out,skip_special_tokens=True)
        text=re.sub(r"^```(?:json)?\s*|\s*```$","",text.strip())
        try:
            scores=json.loads(text)
            if not isinstance(scores,dict) or set(scores)!={str(d) for d in payload["candidate_depths"]} or any(type(v) not in (int,float) or not math.isfinite(v) for v in scores.values()):
                raise ValueError("Invalid controller score response")
        except (ValueError,TypeError) as exc:
            self.costs["controller_parse_failures"]=self.costs.get("controller_parse_failures",0)+1
            self.costs.setdefault("controller_parse_events",[]).append(dict(
                event="controller_parse_failure",rng_key=key,candidate_depths=list(payload["candidate_depths"]),
                response=text,error=type(exc).__name__,fallback="uniform_scores",retry=False))
            return {d:0.0 for d in payload["candidate_depths"]}
        return {int(k):float(v) for k,v in scores.items()}
