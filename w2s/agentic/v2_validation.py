"""CPU noninterference receipt, independent of models, labels and GPU execution."""
from dataclasses import fields

from .env_adapter import AlfworldAdapter
from .world_memory import ActorView, ControlView


def audit_v2_whitelists():
    if {f.name for f in fields(ActorView)} != {'goal','obs','admissible','history_messages'}:
        raise AssertionError('Architecture X actor whitelist changed')
    if {f.name for f in fields(ControlView)} != {'current_branch','world_memory','search_memory','resources_and_draft','signals'}:
        raise AssertionError('ControlView whitelist changed')
    if '__slots__' not in ActorView.__dict__ or '__slots__' not in ControlView.__dict__:
        raise AssertionError('Public views must be slotted')
    return True


def run_noninterference_audit():
    from .controllers import V2_ARMS
    from .ledger import V2Ledger
    from .models import AgenticModelBackend
    from .tree_runner import V2TreeRunner

    class AuditAdapter(AlfworldAdapter):
        def __init__(self, tamper=False):
            super().__init__('synthetic://pick_clean_then_place_in_recep/audit',protocol='v2')
            self.tamper=tamper
        def _record(self,state,done=None):
            if self.tamper:
                state={**state,'won':not state['won'],'lost':True,'score':-99,'reward':123,'expert_plan':['hidden']}
            return super()._record(state,done)

    class RecordingBackend(AgenticModelBackend):
        def __init__(self):
            super().__init__(smoke=True)
            self.messages_seen=[]
        def sample_proposals(self,messages,*args,**kwargs):
            self.messages_seen.append(messages)
            return super().sample_proposals(messages,*args,**kwargs)
        def select_legal_action(self,messages,*args,**kwargs):
            self.messages_seen.append(messages)
            return super().select_legal_action(messages,*args,**kwargs)

    audit_v2_whitelists()
    checked=[]
    for arm in V2_ARMS:
        signatures=[]
        for tamper in (False,True):
            backend=RecordingBackend()
            runner=V2TreeRunner(AuditAdapter(tamper),backend,arm,V2Ledger(16),
                adapter_factory=lambda:AuditAdapter(tamper))
            result=runner.run()
            signatures.append((backend.messages_seen,result.chosen.branch_id,result.chosen.actions,
                [(event['category'],event.get('decision'),event.get('feasible_actions')) for event in result.events
                 if event['category']=='control'],runner.memory.discoveries,
                runner.memory.branches,runner.memory.tried))
        if signatures[0]!=signatures[1]:
            raise AssertionError('Hidden state changed public decisions: '+arm)
        checked.append(arm)
    return dict(passed=True, arms=checked, tampered_fields=['won','lost','score','reward','expert_plan'],
                scope='fixed public trajectories and seeds; actor/controller messages, decisions, memory and submission invariant')
