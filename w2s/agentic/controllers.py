"""Controllers see only immutable, explicitly projected public observations."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import re

from .env_adapter import ActionNormalizer, NodeView
from .ledger import BudgetExceededError

ARMS = ("single_react", "independent_retry", "fixed_branch", "invalid_backtrack",
        "entropy_branch", "llm_dynamic", "live_only")
BASELINES = ARMS[:5]
DEFAULT_TRIGGER_CONFIG = {"fixed_steps": [2, 6], "proposal_interval": 3,
                          "proposal_count": 4, "entropy_threshold": 0.6,
                          "controller_waterline": 0.15, "k": 2, "horizon": 6}


@dataclass(frozen=True, slots=True)
class ControlAction:
    decision: str = "continue"
    k: int = 1
    horizon: int = 6


@dataclass(frozen=True, slots=True)
class CandidateView:
    branch_id: str
    actions: tuple[str, ...]
    observations: tuple[str, ...]
    progress_count: int
    invalid_count: int
    repeat_count: int
    completion: float


def project_candidate(branch):
    """Construct a whitelist; never pass the execution-layer Branch to a selector."""
    seen, progress, invalid, repeats = set(), 0, 0, 0
    for action, record in zip(branch.actions, branch.steps[1:]):
        obs = record.obs
        bad = obs.strip() == "Nothing happens."
        invalid += int(bad)
        key = (action, obs)
        repeats += int(key in seen)
        useful = not bad and action not in ("look", "inventory") and not action.startswith("close ")
        progress += int(useful and key not in seen)
        seen.add(key)
    # Public task-directed operations, not hidden evaluator outputs.
    completion = sum(action.startswith(("put ", "use lamp")) for action in branch.actions)
    return CandidateView(branch.branch_id, tuple(branch.actions), tuple(s.obs for s in branch.steps),
                         progress, invalid, repeats, float(completion))


class NonOracleSelector:
    @staticmethod
    def score(candidate: CandidateView):
        if not isinstance(candidate, CandidateView):
            raise TypeError("Selector accepts only CandidateView")
        return (candidate.completion, candidate.progress_count - 2 * candidate.invalid_count - candidate.repeat_count,
                -candidate.invalid_count, -candidate.repeat_count, -len(candidate.actions))

    def select(self, candidates):
        if not candidates:
            return None
        # Stable first-in-order tie break does not inspect branch ids or outcome labels.
        return max(range(len(candidates)), key=lambda i: self.score(candidates[i]))


def proposal_entropy(proposals, admissible):
    normalizer = ActionNormalizer()
    counts = Counter()
    for text in proposals:
        action = normalizer.normalize(text, admissible)
        if action.valid:
            counts[action.action] += 1
    total = sum(counts.values())
    return -sum((n / total) * math.log(n / total) for n in counts.values()) if total else 0.0


class MethodController:
    def __init__(self, arm, backend=None, ledger=None, config=None):
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm}")
        self.arm, self.backend, self.ledger = arm, backend, ledger
        self.config = {**DEFAULT_TRIGGER_CONFIG, **(config or {})}

    def needs_proposals(self, view):
        return (self.arm in ("entropy_branch", "llm_dynamic", "live_only")
                and (view.t % self.config["proposal_interval"] == 0
                     or view.steps_since_progress >= 2))

    def decide(self, view: NodeView, proposals=()):
        k, horizon = self.config["k"], self.config["horizon"]
        if self.arm in ("single_react", "independent_retry"):
            return ControlAction()
        if self.arm == "fixed_branch":
            return ControlAction("fork", k, horizon) if view.t in self.config["fixed_steps"] else ControlAction()
        if self.arm == "invalid_backtrack":
            return ControlAction("fork", k, horizon) if view.steps_since_progress >= 2 else ControlAction()
        entropy = proposal_entropy(proposals, view.admissible)
        if self.arm == "entropy_branch":
            return ControlAction("fork", k, horizon) if entropy >= self.config["entropy_threshold"] else ControlAction()
        trigger = (entropy > 0 or view.steps_since_progress >= 2
                   or view.t % self.config["proposal_interval"] == 0)
        if not trigger or not self.backend or not self.ledger:
            return ControlAction()
        messages = self.backend.messages(view, controller=True)
        worst = self.backend.worst_case(messages, 1, 64, "controller")
        # Even actor-only sensitivity requires a controller waterline for useful execution.
        if view.remaining_compute_units < self.config["controller_waterline"] + self.ledger.compute_units(worst):
            return ControlAction()
        try:
            reservation = self.ledger.reserve("controller", worst)
        except BudgetExceededError:
            return ControlAction()
        try:
            batch = self.backend.sample_proposals(messages, 1, 64, 0.0, role="controller")
        except Exception:
            self.ledger.release(reservation, worst)
            raise
        self.ledger.release(reservation, batch.cost)
        try:
            data = json.loads(batch.texts[0])
            if not isinstance(data, dict) or data.get("decision") not in ("continue", "fork", "stop"):
                raise ValueError("Invalid controller decision")
            width, depth = data.get("k", k), data.get("horizon", horizon)
            if type(width) is not int or type(depth) is not int or not 1 <= depth <= 15 or not 1 <= width <= 4:
                raise ValueError("Invalid controller allocation")
            if data["decision"] == "fork" and width < 2:
                raise ValueError("Fork requires two branches")
            return ControlAction(data["decision"], width, depth)
        except (ValueError, TypeError, KeyError, IndexError):
            self.ledger.append_event({"category": "controller_parse_failure"})
            return ControlAction()


V2_MAIN_ARMS = ("N_X", "T_rule", "H4", "D3_1B", "D_no_fork")
V2_DIAGNOSTIC_ARMS = ("D3_ctrl_raw", "D3_1A", "D3_O-natural", "N_Y")
V2_ARMS = V2_MAIN_ARMS + V2_DIAGNOSTIC_ARMS


def v2_review_gate(new_steps, signals):
    return new_steps == 0 or new_steps % 3 == 0 or signals.review


def v2_feasible(arm, E_remaining, steps_since_restore, *, legal_draft=True):
    if arm not in V2_ARMS:
        raise ValueError("Unknown V2 arm")
    actions = ["continue"]
    if arm not in ("N_X", "N_Y", "D_no_fork") and E_remaining >= 2 and legal_draft:
        actions.append("fork")
    if arm not in ("N_X", "N_Y") and steps_since_restore >= 1:
        actions.append("abandon_branch")
    return tuple(actions)


class V2Controller:
    def __init__(self, arm, backend, ledger, keys, *, entropy_threshold=.6):
        if arm not in V2_ARMS:
            raise ValueError("Unknown V2 arm")
        self.arm, self.backend, self.ledger, self.keys = arm, backend, ledger, keys
        self.entropy_threshold = entropy_threshold

    def decide(self, view, proposals=(), *, raw_archive=()):
        from dataclasses import asdict, is_dataclass
        resource = dict(view.resources_and_draft)
        feasible = resource["feasible_actions"]
        self.ledger.count("controller_triggers")
        if self.arm in ("N_X", "N_Y"):
            action = "continue"
        elif self.arm == "T_rule":
            action = "fork" if view.signals.review and "fork" in feasible else "continue"
        elif self.arm == "H4":
            if len(proposals) != 4:
                raise ValueError("H4 review requires exactly four natural proposals")
            admissible = dict(view.current_branch)["admissible"]
            action = "fork" if proposal_entropy(proposals, admissible) >= self.entropy_threshold and "fork" in feasible else "continue"
        else:
            payload = view.payload()
            if self.arm == "D3_ctrl_raw":
                payload.pop("world_memory")
                payload.pop("search_memory")
                payload["paid_raw_archive"] = raw_archive
            payload["protocol"] = "v2"
            messages = [{"role": "system", "content":
                'Return only JSON {"decision":"continue|fork|abandon_branch"}. '
                'Use only paid public evidence and choose an action in feasible_actions. '
                'Fork width is fixed at 2 and lookahead at 12; abandon only ends this local path.'},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False,
                    default=lambda value: asdict(value) if is_dataclass(value) else value)}]
            key = self.keys.next(dict(view.search_memory)["prefix_hash"], "controller")
            batch = self.backend.sample_keyed(messages, 1, key=key, max_new_tokens=64, temperature=0., role="controller")
            self.ledger.charge("controller", batch.cost)
            self.ledger.count("controller_calls")
            self.ledger.append_event({"category": "sampling_key", "role": "controller", "key": key})
            try:
                text = batch.texts[0].strip()
                if text.startswith("```"):
                    match = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, flags=re.DOTALL)
                    if not match:
                        raise ValueError("Invalid JSON fence")
                    text = match[1].strip()
                data = json.loads(text)
                if not isinstance(data, dict) or data.get("decision") not in feasible:
                    raise ValueError("Infeasible/global controller decision")
                action = data["decision"]
            except (ValueError, TypeError, IndexError):
                self.ledger.count("controller_parse_failures")
                self.ledger.append_event({"category": "controller_parse_failure"})
                action = "continue"
        self.ledger.count(action + "_count")
        self.ledger.append_event({"category": "control", "decision": action,
                                  "feasible_actions": feasible, "branch_id": dict(view.current_branch)["branch_id"]})
        return ControlAction(action, 2, 12)


class V2NonOracleSelector:
    """Only the shared public fact parser and native public terminal enter ranking."""
    def __init__(self, memory, *, public_success_verified=False):
        self.memory, self.public_success_verified = memory, public_success_verified

    def select(self, branches):
        if not branches:
            raise ValueError("Cannot select an empty branch set")
        return max(range(len(branches)), key=lambda i: self.memory.score(branches[i], public_success_verified=self.public_success_verified))
