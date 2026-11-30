"""Deterministic public memory. No evaluator state is accepted by this module."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import copy
import re

from .env_adapter import stable_digest


def prefix_hash(actions):
    return stable_digest(tuple(actions))


@dataclass(frozen=True, slots=True)
class PublicFact:
    kind: str
    subject: str
    value: str
    source_branch: str
    source_step: int


@dataclass(frozen=True, slots=True)
class ActorView:
    goal: str
    obs: str
    admissible: tuple[str, ...]
    history_messages: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class Signals:
    consecutive_invalid: int = 0
    cycle_repetitions: int = 0
    cycle_period: int = 0
    low_yield_steps: int = 0
    info_gathering: bool = False
    new_facts: int = 0
    milestone_progress: bool = False

    @property
    def review(self):
        return self.consecutive_invalid >= 2 or self.cycle_repetitions >= 2 or self.low_yield_steps >= 12

    @property
    def end_path(self):
        return self.cycle_repetitions >= 3


@dataclass(frozen=True, slots=True)
class FrontierView:
    branch_id: str
    status: str
    depth: int
    recent_evidence: str
    tried_actions: tuple[str, ...]
    L_remaining: int
    replay_steps: int


@dataclass(frozen=True, slots=True)
class ControlView:
    current_branch: tuple[tuple[str, object], ...]
    world_memory: tuple[tuple[str, tuple[PublicFact, ...]], ...]
    search_memory: tuple[tuple[str, object], ...]
    resources_and_draft: tuple[tuple[str, object], ...]
    signals: Signals

    def payload(self):
        return {"current_branch": dict(self.current_branch),
                "world_memory": {key: [asdict(f) for f in facts] for key, facts in self.world_memory},
                "search_memory": {key: ([asdict(f) for f in value] if key == "frontier" else value)
                                  for key, value in self.search_memory},
                "resources_and_draft": dict(self.resources_and_draft), "signals": asdict(self.signals)}


@dataclass
class BranchMemory:
    physical: dict = field(default_factory=dict)
    containers: dict = field(default_factory=dict)
    known: set = field(default_factory=set)
    observations: list = field(default_factory=list)
    milestones: set = field(default_factory=set)
    signals: Signals = field(default_factory=Signals)
    invalid_count: int = 0
    repeat_count: int = 0
    local_new_facts: int = 0


class WorldMemory:
    CONTAINERS = {"cabinet", "drawer", "fridge", "microwave", "table", "countertop", "shelf",
                  "sinkbasin", "bathtubbasin", "dresser", "desk", "sidetable", "coffeetable",
                  "garbagecan", "safe", "box", "diningtable", "toilet", "armchair", "sofa", "bed"}
    CONTAINER_STATES = {"unvisited", "visited_unopened", "opened_partial", "observed_empty", "stale"}

    def __init__(self):
        self.branches, self.discoveries, self.tried = {}, {}, {}

    def register(self, branch_id, root, *, parent=None):
        if branch_id in self.branches:
            raise ValueError("Duplicate memory branch")
        self.branches[branch_id] = (copy.deepcopy(self.branches[parent]) if parent else BranchMemory())
        if parent is None:
            self._parse(branch_id, 0, "", root.obs)

    def _fact(self, branch_id, step, kind, subject, value, *, historical=False):
        state = self.branches[branch_id]
        fact = PublicFact(kind, subject, value, branch_id, step)
        key = (kind, subject, value)
        novel = key not in state.known
        state.known.add(key)
        if historical:
            self.discoveries.setdefault(key, fact)
        else:
            previous = state.physical.get((kind, subject))
            novel = previous is None or previous.value != value
            state.physical[(kind, subject)] = fact
        return int(novel)

    def _parse(self, branch_id, step, action, obs):
        state = self.branches[branch_id]
        text = obs.casefold()
        bad = text.strip() == "nothing happens." or bool(re.search(r"\b(cannot|can't|unable to)\b", text))
        new, milestone = 0, False
        # Initial lists and later observations establish possible receptacles, never their contents.
        for name in re.findall(r"\b([a-z]+ \d+)\b", text):
            if name.split()[0] in self.CONTAINERS and name not in state.containers:
                state.containers[name] = PublicFact("container", name, "unvisited", branch_id, step)
                new += 1
        if bad:
            return new, milestone, bad
        confirmed = text.startswith("you ")
        location = re.search(r"you (?:arrive at|go to|are at) (?:the )?([a-z]+ \d+)", text)
        if location:
            new += self._fact(branch_id, step, "location", "agent", location[1])
        target = action.split(" ", 1)[1] if " " in action else ""
        if confirmed and action.startswith(("go to ", "open ", "close ")):
            container = action[6:] if action.startswith("go to ") else target
            if action.startswith("go to "):
                new += self._fact(branch_id, step, "location", "agent", container)
            status = ("observed_empty" if re.search(r"(?:contains nothing|see nothing|is empty)", text)
                      else "opened_partial" if action.startswith("open ") or (
                          action.startswith("go to ") and re.search(r"(?:you see|contains)\s+\S+", text))
                      else "stale" if action.startswith("close ") else "visited_unopened")
            previous = state.containers.get(container)
            if previous is None or previous.value != status:
                new += 1
            state.containers[container] = PublicFact("container", container, status, branch_id, step)
            if action.startswith(("open ", "close ")):
                new += self._fact(branch_id, step, "open", container, str(action.startswith("open ")).lower())
        # Only observed content phrases create historical location knowledge.
        content = re.search(r"(?:contains|you see)\s+(.+)", text)
        if content:
            location_fact = state.physical.get(("location", "agent"))
            container = target if action.startswith("open ") else location_fact.value if location_fact else "unknown"
            for obj in re.findall(r"\b[a-z]+ \d+\b", content[1]):
                if obj.split()[0] not in self.CONTAINERS:
                    new += self._fact(branch_id, step, "observed_at", obj, container, historical=True)
        if confirmed and action.startswith("take ") and re.search(r"you (?:take|pick up)", text):
            obj = action[5:].split(" from ")[0]
            new += self._fact(branch_id, step, "held", obj, "true")
            state.milestones.add(("take", obj))
            milestone = True
            if ' from ' in action:
                container = action.split(' from ', 1)[1]
                state.containers[container] = PublicFact('container', container, 'stale', branch_id, step)
        if confirmed and action.startswith("put ") and re.search(r"you (?:put|place|move)", text):
            obj = action[4:].split(" in/on ")[0]
            new += self._fact(branch_id, step, "held", obj, "false")
            new += self._fact(branch_id, step, "placed", obj, target.split(" in/on ")[-1])
            state.milestones.add(("put", obj))
            milestone = True
        for verb in ("clean", "heat", "cool"):
            if action.startswith(verb + " ") and confirmed and re.search(r"you " + verb + r"\b", text):
                obj = action.split(" ", 1)[1].split(" with ")[0]
                new += self._fact(branch_id, step, verb, obj, "true")
                state.milestones.add((verb, obj))
                milestone = True
        if action.startswith("use ") and confirmed and re.search(r"you (?:examine|use|turn on)", text):
            new += self._fact(branch_id, step, "use", target, "confirmed")
            state.milestones.add(("use", target))
            milestone = True
        if action == "inventory" and ("you carry " in text or "you are carrying " in text):
            contents = re.findall(r"\b[a-z]+ \d+\b", text)
            for obj in contents:
                new += self._fact(branch_id, step, "held", obj, "true")
            if "nothing" in text:
                for (kind, obj), fact in list(state.physical.items()):
                    if kind == "held" and fact.value == "true":
                        new += self._fact(branch_id, step, "held", obj, "false")
        return new, milestone, bad

    def observe(self, branch_id, actions_before, action, record, *, normalized=True):
        state = self.branches[branch_id]
        self.tried.setdefault(prefix_hash(actions_before), {})[action] = PublicFact(
            "tried_action", action, record.obs, branch_id, len(actions_before) + 1)
        new, milestone, bad = self._parse(branch_id, len(actions_before) + 1, action, record.obs)
        invalid = (not normalized or bad) and not (new or milestone)
        info = action in ("look", "inventory") or action.startswith(("open ", "close "))
        belief = stable_digest([(key, value.value) for key, value in sorted(state.physical.items())] +
                               [(name, fact.value) for name, fact in sorted(state.containers.items())])
        state.observations.append((belief, action, bool(new or milestone)))
        period, repetitions = 0, 0
        for width in (1, 2, 3):
            count = 1
            history = state.observations
            block = history[-width:]
            if len(block) != width or any(item[2] for item in block):
                continue
            while len(history) >= (count + 1) * width and history[-(count + 1)*width:-count*width] == block:
                count += 1
            if count > repetitions:
                repetitions, period = count, width
        previous = state.signals
        state.signals = Signals(previous.consecutive_invalid + 1 if invalid else 0,
            repetitions if repetitions >= 2 else 0, period if repetitions >= 2 else 0,
            0 if new or milestone else previous.low_yield_steps + 1, info, new, milestone)
        state.invalid_count += int(invalid)
        state.repeat_count += int(repetitions >= 2)
        state.local_new_facts += new
        return state.signals

    def actor_view(self, branch, goal):
        messages = [("user", branch.steps[0].obs)]
        for action, record in zip(branch.actions, branch.steps[1:]):
            messages.extend((("assistant", action), ("user", record.obs)))
        return ActorView(goal, branch.steps[-1].obs, branch.steps[-1].admissible, tuple(messages))

    def frontier(self, branches, L):
        return tuple(FrontierView(b.branch_id, b.status, len(b.actions), b.steps[-1].obs,
            tuple(sorted(self.tried.get(prefix_hash(b.actions), {}))), L-len(b.actions), len(b.actions))
            for b in sorted(branches, key=lambda b: (len(b.actions), b.branch_id))[:4])

    def control_view(self, branch, goal, *, E_remaining, L, frontier, draft, feasible_actions):
        state = self.branches[branch.branch_id]
        actor = self.actor_view(branch, goal)
        return ControlView(
            tuple(dict(branch_id=branch.branch_id, goal=goal, obs=actor.obs, admissible=actor.admissible,
                recent_history=actor.history_messages[-12:], depth=len(branch.actions), L_remaining=L-len(branch.actions),
                location=state.physical.get(("location", "agent"), PublicFact("location", "agent", "unknown", branch.branch_id, len(branch.actions)))).items()),
            (("branch_physical", tuple(state.physical[key] for key in sorted(state.physical))),
             ("containers", tuple(state.containers[key] for key in sorted(state.containers))),
             ("historical_discoveries", tuple(self.discoveries[key] for key in sorted(self.discoveries)))),
            (("tried_actions", tuple(asdict(f) for _, f in sorted(self.tried.get(prefix_hash(branch.actions), {}).items()))),
             ("prefix_hash", prefix_hash(branch.actions)), ("frontier", self.frontier(frontier, L))),
            tuple(dict(E_remaining=E_remaining, L_remaining=L-len(branch.actions), restore_feasible=True,
                draft=draft, draft_legal=draft in actor.admissible, feasible_actions=tuple(feasible_actions)).items()),
            state.signals)

    def score(self, branch, *, public_success_verified=False):
        state = self.branches[branch.branch_id]
        # A milestone must have successful public feedback on this branch, never a command count.
        goal = branch.goal.casefold()
        def mentioned(subject):
            kind = subject.split()[0]
            exact = re.findall(r'\b'+re.escape(kind)+r' \d+\b', goal)
            return subject in exact if exact else bool(re.search(r'\b'+re.escape(kind)+r's?\b', goal))
        relevant = 0
        for verb, obj in state.milestones:
            if verb == 'put' and mentioned(obj):
                placed = state.physical.get(('placed', obj))
                relevant += int(placed is not None and mentioned(placed.value))
            elif verb == 'use' and any(word in goal for word in ('examine', 'look')):
                relevant += int(any(mentioned(f.subject) and f.value == 'true' for (kind, _), f in state.physical.items() if kind == 'held'))
            elif verb in ('clean', 'heat', 'cool') and verb in goal and mentioned(obj):
                relevant += 1
        return (int(public_success_verified and branch.steps[-1].raw_env_done), relevant,
                int(branch.status in ("active", "suspended")),
                state.local_new_facts - 2*state.invalid_count - state.repeat_count,
                -len(branch.actions))
