"""Unfiltered keyed full-vocabulary sampling, with exact behavior logprob/entropy."""
from dataclasses import dataclass
import json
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
            # Tokens straddling the delimiter or EOS are excluded from Action
            # features; full-response likelihoods still include every token.
            mask.append(bool(match and token not in eos and b>match.start(1) and b<=match.end(1) and
                (a>=match.start(1) or text[a:match.start(1)].isspace())))
        return Draw(text,ids,prefix,lps,ent,mask,len(ids)==max_new_tokens and ids[-1] not in eos)

def parse_selected_depth(text,candidates):
    def unique(pairs):
        result={}
        for k,v in pairs:
            if k in result: raise ValueError('duplicate_key')
            result[k]=v
        return result
    def nonfinite(value): raise ValueError('nonfinite_constant')
    value=json.loads(text,object_pairs_hook=unique,parse_constant=nonfinite)
    if not isinstance(value,dict) or set(value)!={'selected_depth'}: raise ValueError('exact_key_required')
    depth=value['selected_depth']
    if type(depth) is not int: raise ValueError('json_integer_required')
    if depth not in candidates: raise ValueError('depth_out_of_range')
    return depth

class HFController:
    """One bounded greedy top-1 call; format failure is retained in ITT."""
    def __init__(self,model,tokenizer,costs):
        from .context import ContextCompressor
        self.model,self.tokenizer,self.costs=model,tokenizer,costs
        self.model.eval()
        self.compressor=ContextCompressor(tokenizer)

    def select(self,payload,key,audit):
        import torch
        from .context import template_ids
        if payload is None:
            self.costs['compression_failures']=self.costs.get('compression_failures',0)+1
            return self.failure(key,audit,'',audit['failure_reason'])
        ids=template_ids(self.tokenizer,payload)
        if len(ids)>3072: raise ValueError('Unbounded Controller input')
        audit['prompt_token_count']=len(ids)
        device=next(self.model.parameters()).device
        eos=self.model.generation_config.eos_token_id; eos=set(eos if isinstance(eos,(list,tuple)) else [eos])
        out=[]; self.costs['controller_prefill']+=len(ids)
        started=time.perf_counter()
        try:
            with torch.no_grad():
                state=self.model(input_ids=torch.tensor([ids],device=device),use_cache=True)
                for _ in range(64):
                    token=int(state.logits[0,-1].argmax())
                    out.append(token); self.costs['controller_decode']+=1
                    if token in eos or len(out)==64: break
                    state=self.model(input_ids=torch.tensor([[token]],device=device),past_key_values=state.past_key_values,use_cache=True)
        finally:
            if device.type=='cuda': torch.cuda.synchronize(device); self.costs['gpu_seconds']+=time.perf_counter()-started
        text=self.tokenizer.decode(out,skip_special_tokens=True)
        audit.update(output_token_count=len(out),raw_output=text,output_sha256=digest(text))
        try:
            if out[-1] not in eos: raise ValueError('output_truncated_64')
            selected=parse_selected_depth(text,payload['candidate_depths'])
        except (ValueError,TypeError) as exc:
            return self.failure(key,audit,text,str(exc))
        audit.update(parse_failure=False,selected_depth=selected)
        return selected

    def failure(self,key,audit,text,reason):
        audit.update(parse_failure=True,failure_reason=reason,raw_output=text,retry=False)
        self.costs['controller_parse_failures']=self.costs.get('controller_parse_failures',0)+1
        self.costs.setdefault('controller_parse_events',[]).append(dict(
            event='controller_parse_failure',rng_key=key,response=text,reason=reason,
            fallback='uniform_D',retry=False,compression=bool(audit.get('compression_failure'))))
        return None
