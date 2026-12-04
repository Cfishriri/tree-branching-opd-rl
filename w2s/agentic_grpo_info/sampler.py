"""Complete leaves, single-level forests, exact-history restore, no rejection."""
import math
import random
import time

from w2s.agentic.env_adapter import AlfworldAdapter, ActionNormalizer
from .ledger import Event, Leaf, Forest
from .models import actor_messages, parse_action
from .context import entropy_features, public_states, rule_candidates, milestone_changes
from .protocol import Config, CORE_ARMS, MECHANISM_ARMS, digest

def rng(key): return random.Random(int(digest(key)[:15],16))

def positive_probabilities(selected,n):
    if type(n) is not int or not 1<=n<=50: raise ValueError('Candidate count')
    if selected is not None and (type(selected) is not int or not 0<=selected<n): raise ValueError('Top-1 range')
    q=[1/n]*n if selected is None else [.2/n+.8*(d==selected) for d in range(n)]
    if any(v<=0 for v in q) or not math.isclose(sum(q),1): raise ValueError('HT positivity failed')
    return q

def entropy_choice(events,key):
    features=entropy_features(events)
    scores={d:f['mean'] if f['mean']!='missing' else -1. for d,f in enumerate(features)}
    best=max(scores.values()); ties=[d for d in scores if scores[d]==best]
    return rng(key).choice(ties),ties,scores

def state_choice(states,key):
    candidates,reason=rule_candidates(states)
    return rng(key).choice(candidates),reason

def categorical(q,key):
    z=rng(key).random(); cumulative=0
    for i,p in enumerate(q):
        cumulative+=p
        if z<cumulative: return i
    return len(q)-1

class Sampler:
    def __init__(self,actor,ledger,*,controller=None,config=None,env_factory=None,writer=None):
        self.actor,self.ledger,self.controller=actor,ledger,controller
        self.config=config or Config(); self.writer=writer
        self.env_factory=env_factory or (lambda task:AlfworldAdapter(task["game_file"],task["seed"],max_steps=50,protocol="v2",max_active_envs=1))

    def key(self,task,repeat,forest,node,sibling,purpose):
        return [self.config.seed,task["task_id"],repeat,forest,node,sibling,purpose]

    def public(self,env,record,history):
        return dict(t=record.t,goal=env.goal,obs=record.obs,admissible=list(record.admissible),history_messages=list(history))

    def draw(self,task,repeat,forest,arm,depth,sibling,purpose,public,parent,restore,q=None):
        key=self.key(task,repeat,forest,[arm,depth],sibling,purpose)
        messages=actor_messages(public); error=None
        try: d=self.actor.sample(messages,key,self.config.max_new_tokens)
        except Exception as exc:
            if not hasattr(exc,"partial_draw"): raise
            d=exc.partial_draw; error=exc
        parsed=ActionNormalizer().normalize(d.text,public["admissible"])
        action=parsed.action if parsed.valid else parse_action(d.text)
        event=Event(task["task_id"],task["scene_group"],repeat,forest,str([arm,depth,sibling]),parent,
            list(d.ids),list(d.logprobs),digest(messages),depth,key,purpose,q,
            "failed_decode" if error else "discarded_entropy_probe" if purpose=="probe" else "natural_execution",
            restore,list(d.prompt_ids),list(d.entropies),list(d.action_mask),d.text,action,action in public["admissible"],d.truncated,
            "error_discard" if error else "probe_discard" if purpose=="probe" else "buffer_unique")
        try: self.ledger.add_event(event)
        finally:
            if self.writer: self.writer.event(event)
        if error: raise error
        if not d.ids: raise ValueError("Empty decode; no retry")
        return event

    def leaf(self,task,repeat,forest,arm,sibling,*,prefix=None,depth=0,purpose="actor",q=None,online=False,on_hazard=None):
        env=self.env_factory(task); events=[]; snapshots=[]; selected=None
        actions=list(prefix.actions[:depth]) if prefix else []
        ancestry=list(prefix.ancestry[:depth]) if prefix else []
        history=[]
        try:
            started=time.perf_counter()
            if prefix:
                records=env.replay(actions,prefix.digests[:depth+1]); self.ledger.costs["pddl_replay_seconds"]+=time.perf_counter()-started
            else:
                records=[env.reset()]; self.ledger.costs["pddl_reset_seconds"]+=time.perf_counter()-started
            for i,a in enumerate(actions): history.extend((("assistant",prefix.masks["texts"][i]),("user",records[i+1].obs)))
            digests=[r.digest for r in records]
            texts=list(prefix.masks["texts"][:depth]) if prefix else []
            ever=bool(prefix and any(prefix.masks["successes"][:depth]))
            successes=list(prefix.masks["successes"][:depth]) if prefix else []
            record=records[-1]
            if not actions and record.raw_env_done:
                raise ValueError('Initially terminal game has no candidate node')
            while len(actions)<self.config.L and not record.raw_env_done:
                d=len(actions); public=self.public(env,record,history)
                snapshots.append(public)
                if online and selected is None:
                    entropy=self.actor.first_entropy(actor_messages(public))
                    hazard=min(1.,max(0.,entropy/math.log(self.actor.vocab_size)))
                    if rng(self.key(task,repeat,forest,[arm,d],sibling,"online_hazard")).random()<hazard:
                        selected=(d,hazard)
                        if on_hazard:
                            partial=Leaf(list(ancestry),list(actions),list(digests),False,False,ever,int(env._won),
                                masks=dict(texts=list(texts),successes=list(successes)))
                            # Release the sole native interpreter before immediate siblings.
                            env.close(); on_hazard(partial,d,hazard)
                            env=self.env_factory(task); started=time.perf_counter()
                            records=env.replay(actions,digests); record=records[-1]
                            self.ledger.costs["pddl_replay_seconds"]+=time.perf_counter()-started
                event=self.draw(task,repeat,forest,arm,d,sibling,purpose,public,ancestry[-1] if ancestry else None,record.digest,q)
                events.append(event); ancestry.append(event.event_id); actions.append(event.action); texts.append(event.text)
                record=env.step(event.action); self.ledger.costs["pddl_steps"]+=1
                digests.append(record.digest); successes.append(bool(env._won)); ever=ever or bool(env._won)
                history.extend((("assistant",event.text),("user",record.obs)))
            # Labels are private terminal measurement only, never part of public().
            reward=int(env._won)
            leaf=Leaf(ancestry,actions,digests,record.raw_env_done,not record.raw_env_done and len(actions)==self.config.L,ever,reward,
                masks=dict(texts=texts,successes=successes,final_observation=record.obs))
            return leaf,events,snapshots,selected
        finally:
            if hasattr(env,"pool_metrics"):
                m=env.pool_metrics()
                self.ledger.costs["pddl_active_peak"]=max(self.ledger.costs["pddl_active_peak"],m["active_pddl_envs"])
                self.ledger.costs["pddl_mapping_peak"]=max(self.ledger.costs["pddl_mapping_peak"],m["pddl_library_mappings"])
            env.close()

    def forest(self,task,repeat,index,arm):
        if arm not in CORE_ARMS+MECHANISM_ARMS+("ref_A","ref_B"): raise ValueError("Unknown sampling arm")
        if not self.ledger.can_start(): raise ValueError("No worst-case forest reservation")
        online_leaves=[]; online_events=[]
        def expand_online(prefix,depth,probability):
            for sibling in range(1,4):
                l,e,_,_=self.leaf(task,repeat,index,arm,sibling,prefix=prefix,depth=depth,q=probability)
                online_leaves.append(l); online_events.extend(e)
        trunk,events,publics,online=self.leaf(task,repeat,index,arm,0,online=arm=="T_online",on_hazard=expand_online)
        leaves=[trunk]; depth=0; q=None; diagnostics={}
        independent=arm in ("I4","ref_A","ref_B")
        if not independent:
            if not publics: raise ValueError("Initially terminal game has no candidate node")
            ht=arm.startswith("HT")
            candidates=list(range(len(publics)))
            def selection_key(purpose): return self.key(task,repeat,index,arm,0,purpose)
            diagnostics['candidate_depths']=candidates
            if arm=='F': depth=16 if 16 in candidates else 0
            elif arm=='R': depth=rng(selection_key('uniform_select')).choice(candidates); q=1/len(candidates)
            elif arm=='T_online':
                depth,q=online if online else (0,None)
                diagnostics['online_triggered']=online is not None
                diagnostics['no_trigger_rule']='independent_root_siblings'
            elif arm=='T':
                depth,ties,scores=entropy_choice(events,selection_key('entropy_tie'))
                q=1/len(ties); diagnostics.update(tie_set=ties,selection_scores=scores)
            elif arm=='S_rule':
                states=public_states(publics,trunk.actions)
                depth,reason=state_choice(states,selection_key('state_rule'))
                diagnostics.update(rule_reason=reason,selected_milestones=milestone_changes(states,depth))
            else:
                if self.controller is None: raise ValueError('Controller required')
                started=time.perf_counter()
                payload,audit=self.controller.compressor.build(publics,trunk.actions,events,
                    rich=arm!='P_base',y_trunk=trunk.final_reward if arm.endswith('+Y') else None)
                self.ledger.costs['controller_compression_seconds']+=time.perf_counter()-started
                selected=self.controller.select(payload,selection_key('controller_top1'),audit)
                if selected is not None and (type(selected) is not int or selected not in candidates):
                    raise ValueError('Controller selection mismatch')
                diagnostics['controller']=audit
                if ht:
                    probs=positive_probabilities(selected,len(candidates))
                    depth=categorical(probs,selection_key('ht_draw')); q=probs[depth]
                    diagnostics.update(selection_probabilities=dict(zip(candidates,probs)),q_selected=q,controller_top1=selected)
                else:
                    depth=selected if selected is not None else rng(selection_key('controller_fallback')).choice(candidates)
                    q=1. if selected is not None else 1/len(candidates)
                if arm=='P_rich':
                    states=public_states(publics,trunk.actions)
                    shadow_t,ties,scores=entropy_choice(events,selection_key('shadow_entropy_tie'))
                    shadow_s,reason=state_choice(states,selection_key('shadow_state_rule'))
                    diagnostics['shadow']=dict(n=len(candidates),selected_depth=depth,T=shadow_t,S_rule=shadow_s,
                        tie_set=ties,in_T_tie_set=depth in ties,exact_T=depth==shadow_t,exact_S_rule=depth==shadow_s,
                        uniform_chance=1/len(candidates),normalized_T_depth_difference=abs(depth-shadow_t)/max(1,len(candidates)-1),
                        normalized_S_rule_depth_difference=abs(depth-shadow_s)/max(1,len(candidates)-1),
                        entropy_regret=max(scores.values())-scores[depth] if scores[depth]>=0 else None,
                        selected_milestones=milestone_changes(states,depth),
                        selected_stagnation={k:states[depth][k] for k in ('invalid','consecutive_invalid','cycle','low_yield')},
                        S_rule_reason=reason,extra_actor_decode=0)
            if ht: leaves=[]
        if online_leaves:
            leaves.extend(online_leaves); events.extend(online_events)
        for sibling in ([] if online_leaves else range(1,5 if arm.startswith("HT") else 4)):
            leaf,new,_,_=self.leaf(task,repeat,index,arm,sibling,prefix=None if independent else trunk,
                depth=0 if independent else depth,q=q)
            leaves.append(leaf); events.extend(new)
        forest=Forest(task["task_id"],task["scene_group"],repeat,index,arm,leaves,events,depth,q,
            trunk if arm.startswith("HT") else None,diagnostics)
        from .gradients import event_coefficients, ht_coefficients
        coeff=ht_coefficients(forest,self.config.loss_constant) if arm.startswith("HT") else event_coefficients(leaves,self.config.loss_constant)
        forest.diagnostics["unique_event_loss_coefficients"]=coeff
        lookup={e.event_id:e for e in events}
        for l in leaves:
            l.masks["generation_token_ids"]={eid:lookup[eid].raw_token_ids for eid in l.ancestry}
            l.masks["loss_token_mask"]={eid:[True]*len(lookup[eid].raw_token_ids) for eid in l.ancestry}
            if arm.startswith("HT"): l.loss_coeffs={eid:coeff.get(eid,0) for eid in l.ancestry}
        self.ledger.commit(forest)
        if self.writer: self.writer.forest(forest)
        return forest

    def repeat(self,tasks,repeat,arm):
        if not tasks: raise ValueError("No frozen tasks")
        index=0
        while self.ledger.can_start():
            self.forest(tasks[index%len(tasks)],repeat,index,arm); index+=1
        return self.ledger.finish([t["task_id"] for t in tasks])
