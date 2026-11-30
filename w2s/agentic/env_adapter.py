"""Single-game adapter; hidden success never enters a policy projection."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import threading
import weakref

TASK_TYPES = ("pick_and_place_simple", "look_at_obj_in_light",
              "pick_clean_then_place_in_recep", "pick_heat_then_place_in_recep",
              "pick_cool_then_place_in_recep", "pick_two_obj_and_place")


def stable_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class DeterminismError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class NodeView:
    t: int
    goal: str
    obs: str
    admissible: tuple[str, ...]
    history_messages: tuple[tuple[str, str], ...]
    history_digest: str
    remaining_compute_units: float
    remaining_env_steps: int
    remaining_resets: int
    repeat_count: int
    invalid_count: int
    steps_since_progress: int
    config_hash: str


@dataclass(frozen=True, slots=True)
class NormalizedAction:
    raw: str
    action: str | None
    valid: bool


class ActionNormalizer:
    @staticmethod
    def canonical(text):
        return re.sub(r"\s+", " ", text).strip().strip(" .,!?:;`\"'[]()").casefold()

    def normalize(self, text, admissible_commands):
        raw = str(text)
        command = raw.strip()
        fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", command, flags=re.I).strip()
        try:
            data = json.loads(fenced)
            if isinstance(data, dict):
                command = data.get("action", data.get("Action", ""))
        except (ValueError, TypeError):
            match = re.search(r"(?:^|\n)\s*Action\s*:\s*(.+)", command, flags=re.I)
            if match:
                command = match.group(1).strip()
        if not isinstance(command, str):
            return NormalizedAction(raw, None, False)
        key = self.canonical(command)
        for admissible in admissible_commands:
            if self.canonical(admissible) == key:
                return NormalizedAction(raw, admissible, True)
        return NormalizedAction(raw, None, False)

    def deduplicate(self, proposals, admissible_commands):
        unique = {}
        for proposal in proposals:
            action = self.normalize(proposal, admissible_commands)
            if action.valid:
                unique.setdefault(self.canonical(action.action), action)
        return list(unique.values())

    def k_eff(self, proposals, admissible_commands):
        return len(self.deduplicate(proposals, admissible_commands))


@dataclass(frozen=True, slots=True)
class StepRecord:
    t: int
    obs: str
    admissible: tuple[str, ...]
    done: bool
    moves: int
    step_digest: str
    raw_env_done: bool = False
    local_step_limit_reached: bool = False

    @property
    def digest(self):
        return self.step_digest


class SyntheticALFWorldEnv:
    """Small partially observed household world, with six real multi-step goals."""
    def __init__(self, game_file="synthetic://pick_and_place_simple/0", seed=0, max_steps=50):
        self.game_file, self.seed, self.max_steps = game_file, seed, max_steps
        self.task_type = game_file.removeprefix("synthetic://").split("/")[0]
        if self.task_type not in TASK_TYPES or max_steps < 1:
            raise ValueError("Unknown task type or invalid max_steps")
        self.reset()

    def reset(self):
        self.moves, self.done, self.won = 0, False, False
        self.opened, self.held, self.placed, self.processed = set(), set(), set(), set()
        # Hidden locations are deterministic and independent of Python hash randomization.
        offset = int(stable_digest([self.game_file, self.seed])[:8], 16) % 3
        self.locations = {"mug 1": f"cabinet {offset + 1}"}
        if self.task_type == "pick_two_obj_and_place":
            self.locations["mug 2"] = f"cabinet {(offset + 1) % 3 + 1}"
        verbs = {"pick_and_place_simple": "Put a mug on table 1.",
                 "look_at_obj_in_light": "Examine a mug with lamp 1.",
                 "pick_clean_then_place_in_recep": "Put a clean mug on table 1.",
                 "pick_heat_then_place_in_recep": "Put a heated mug on table 1.",
                 "pick_cool_then_place_in_recep": "Put a cooled mug on table 1.",
                 "pick_two_obj_and_place": "Put two mugs on table 1."}
        self.goal = verbs[self.task_type]
        return self._state("You see cabinet 1, cabinet 2, cabinet 3, table 1, sinkbasin 1, microwave 1, fridge 1 and lamp 1.")

    def admissible_commands(self):
        if self.done:
            return ()
        commands = ["look", "inventory"]
        for i in range(1, 4):
            cabinet = f"cabinet {i}"
            if cabinet not in self.opened:
                commands.append(f"open {cabinet}")
            else:
                commands.append(f"close {cabinet}")
                commands += [f"take {obj} from {cabinet}" for obj, location in sorted(self.locations.items())
                             if location == cabinet and obj not in self.held and obj not in self.placed]
        for obj in sorted(self.held):
            commands += [f"put {obj} in/on table 1", f"clean {obj} with sinkbasin 1",
                         f"heat {obj} with microwave 1", f"cool {obj} with fridge 1",
                         f"use lamp 1 with {obj}"]
        return tuple(commands)

    def _state(self, obs):
        return {"obs_raw": obs, "admissible_commands": self.admissible_commands(),
                "done": self.done, "won": self.won, "moves": self.moves, "goal": self.goal}

    def step(self, action):
        if self.done:
            raise RuntimeError("Cannot step a terminated episode")
        legal = action in self.admissible_commands()
        self.moves += 1
        obs = "Nothing happens."
        if legal:
            if action.startswith("open "):
                cabinet = action[5:]
                self.opened.add(cabinet)
                contents = [obj for obj, loc in sorted(self.locations.items())
                            if loc == cabinet and obj not in self.held and obj not in self.placed]
                obs = f"You open {cabinet}. It contains {', '.join(contents) if contents else 'nothing'}."
            elif action.startswith("close "):
                self.opened.remove(action[6:])
                obs = f"You close {action[6:]}."
            elif action.startswith("take "):
                obj = action[5:].split(" from ")[0]
                self.held.add(obj)
                obs = f"You take {obj}."
            elif action.startswith("put "):
                obj = action[4:].split(" in/on ")[0]
                self.held.remove(obj)
                self.placed.add(obj)
                obs = f"You put {obj} on table 1."
            elif action.startswith(("clean ", "heat ", "cool ")):
                verb, rest = action.split(" ", 1)
                obj = rest.split(" with ")[0]
                self.processed.add((verb, obj))
                obs = f"You {verb} {obj}."
            elif action.startswith("use lamp"):
                self.processed.add(("examine", action.split(" with ")[1]))
                obs = "You examine the mug under the lamp."
            elif action == "inventory":
                obs = "You carry " + (", ".join(sorted(self.held)) or "nothing") + "."
            else:
                obs = "Open cabinets: " + ", ".join(sorted(self.opened)) + "."
        kind = self.task_type
        required = {"pick_clean_then_place_in_recep": "clean",
                    "pick_heat_then_place_in_recep": "heat", "pick_cool_then_place_in_recep": "cool"}
        if kind in required:
            self.won = any((required[kind], obj) in self.processed for obj in self.placed)
        elif kind == "look_at_obj_in_light":
            self.won = any(verb == "examine" for verb, _ in self.processed)
        else:
            self.won = len(self.placed) >= (2 if kind == "pick_two_obj_and_place" else 1)
        self.done = self.won or self.moves >= self.max_steps
        return self._state(obs)

    def close(self):
        pass


# Reuse closed PDDL interpreters: TextWorld's no-op close leaks copied libraries,
# while unloading/reloading Fast Downward can crash the native dynamic loader.
_IDLE_PDDL_ENVS = []
_ACTIVE_PDDL_ENVS = weakref.WeakSet()
_PDDL_POOL_LOCK = threading.RLock()
# Broken native interpreters are deliberately never reused or manually unloaded.
_QUARANTINED_PDDL_ENVS = []


@dataclass(frozen=True, slots=True)
class SealedOutcome:
    branch_id: str
    actions: tuple[str, ...]
    prefix_hash: str
    _payload: bytes = field(repr=False)


class SealedEvaluator:
    """Evaluation capability opens only after the unique public submission."""
    def __init__(self):
        self._records = {}
        self._committed = None

    def capture(self, outcome):
        if self._committed is not None:
            raise RuntimeError("Cannot change sealed outcomes after submission")
        key = (outcome.branch_id, outcome.prefix_hash)
        if outcome.prefix_hash != stable_digest(outcome.actions):
            raise DeterminismError("Sealed prefix hash does not match its exact actions")
        previous = self._records.get(key)
        if previous is not None and previous != outcome:
            raise DeterminismError("Conflicting sealed outcome for exact branch prefix")
        self._records[key] = outcome

    def mark_committed(self, branch):
        key = (branch.branch_id, stable_digest(tuple(branch.actions)))
        if self._committed is not None or key not in self._records:
            raise RuntimeError("Submission must uniquely identify an executed sealed branch")
        self._committed = key

    def evaluate_explored(self, branch):
        if self._committed is None:
            raise RuntimeError("Hidden evaluation requires final submission")
        record = self._records[(branch.branch_id, stable_digest(tuple(branch.actions)))]
        if record.actions != tuple(branch.actions):
            raise DeterminismError("Sealed action identity mismatch")
        return int(record._payload == b"1")

    def evaluate_committed(self, branch):
        if self._committed != (branch.branch_id, stable_digest(tuple(branch.actions))):
            raise RuntimeError("Branch is not the committed trajectory")
        return self.evaluate_explored(branch)


class AlfworldAdapter:
    def __init__(self, game_file, seed=0, max_steps=50, *, protocol="v1", max_active_envs=4):
        if protocol not in ("v1", "v2") or max_active_envs < 1:
            raise ValueError("Invalid adapter protocol or pool bound")
        self.protocol, self.max_active_envs = protocol, max_active_envs
        self.peak_active_envs = 0
        self._pool_registered, self._broken = False, False
        self._sealed = None
        self.game_file, self.seed, self.max_steps = str(game_file), seed, max_steps
        self._synthetic = self.game_file.startswith("synthetic://")
        self._env = None
        self.actions, self.records = [], []
        self._won = False
        self._committed = False
        self.goal = ""

    def _load(self):
        if self._env is not None:
            return
        if self._broken:
            raise RuntimeError("Failed interpreter cannot be reopened")
        if self._synthetic:
            self._env = SyntheticALFWorldEnv(self.game_file, self.seed,
                self.max_steps if self.protocol == "v1" else 2**63 - 1)
        else:
            with _PDDL_POOL_LOCK:
                if len(_ACTIVE_PDDL_ENVS) >= self.max_active_envs:
                    raise RuntimeError("Maximum active PDDL interpreters reached")
                _ACTIVE_PDDL_ENVS.add(self)
                self._pool_registered = True
                self.peak_active_envs = len(_ACTIVE_PDDL_ENVS)
            try:
                self._load_pddl()
            except Exception:
                self._quarantine()
                raise

    def _load_pddl(self):
        with _PDDL_POOL_LOCK:
            if _IDLE_PDDL_ENVS:
                self._env = _IDLE_PDDL_ENVS.pop()
                self._env.load(self.game_file)
            else:
                import textworld
                from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
                # ALFWorld JSON .tw-pddl requires its TextWorld wrappers, not a batch loader.
                infos = textworld.EnvInfos(admissible_commands=True, won=True, moves=True, extras=["goal"])
                self._env = textworld.start(self.game_file, request_infos=infos,
                                            wrappers=[AlfredDemangler, AlfredInfos])
            if hasattr(self._env, "seed"):
                self._env.seed(self.seed)

    def _quarantine(self):
        with _PDDL_POOL_LOCK:
            if self._env is not None:
                _QUARANTINED_PDDL_ENVS.append(self._env)
            self._env, self._broken = None, True
            _ACTIVE_PDDL_ENVS.discard(self)
            self._pool_registered = False

    def pool_metrics(self):
        mappings = set()
        maps = Path('/proc/self/maps')
        if maps.is_file():
            for line in maps.read_text().splitlines():
                if 'libdownward' in line:
                    mappings.add(line.split()[-1])
        return dict(active_pddl_envs=len(_ACTIVE_PDDL_ENVS), idle_pddl_envs=len(_IDLE_PDDL_ENVS),
                    pddl_library_mappings=len(mappings))

    def _record(self, state, done=None):
        if self._synthetic:
            raw = state["obs_raw"]
            admissible = state["admissible_commands"]
            done, won, moves = state["done"], state["won"], state["moves"]
            self.goal = state["goal"]
        else:
            raw = state.get("feedback", "")
            admissible = state.get("admissible_commands", ())
            won, moves = bool(state.get("won", False)), state.get("moves", len(self.actions))
            self.goal = state.get("extra.goal", state.get("objective", self.goal))
            if not self.goal:
                match = re.search(r"Your task is to:\s*([^\n]+)", raw, re.I)
                self.goal = match.group(1) if match else "Complete the household task described in the observation."
        admissible = tuple(sorted(admissible))
        self._won = bool(won)
        raw_done = bool(done)
        local_limit = len(self.actions) >= self.max_steps
        done = raw_done or local_limit
        digest = stable_digest({"obs_raw": raw, "admissible": admissible,
                                "raw_env_done": raw_done, "local_step_limit_reached": local_limit,
                                "moves": int(moves)})
        record = StepRecord(len(self.actions), raw, admissible, bool(done), int(moves), digest,
                            raw_done, local_limit)
        self.records.append(record)
        return record

    def reset(self):
        self._load()
        self.actions, self.records, self._committed = [], [], False
        self._sealed = None
        try:
            return self._record(self._env.reset(), False)
        except Exception:
            self._quarantine()
            raise

    def step(self, action):
        if not self.records or self.records[-1].done:
            raise RuntimeError("Reset required before stepping")
        self.actions.append(action)
        if self._synthetic:
            return self._record(self._env.step(action))
        state, _reward, done = self._env.step(action)
        return self._record(state, done)

    def replay(self, actions, expected_digests=None):
        actions = list(actions)
        if expected_digests is not None and len(expected_digests) not in (len(actions), len(actions) + 1):
            raise DeterminismError("Digest chain length mismatch")
        self.reset()
        includes_root = expected_digests is not None and len(expected_digests) == len(actions) + 1
        if includes_root and self.records[0].digest != expected_digests[0]:
            raise DeterminismError("Reset digest mismatch")
        for i, action in enumerate(actions):
            record = self.step(action)
            if expected_digests is not None and record.digest != expected_digests[i + int(includes_root)]:
                raise DeterminismError(f"Replay digest mismatch at step {i + 1}")
        return list(self.records)

    def mark_committed(self, branch):
        if tuple(branch.actions) != tuple(self.actions):
            raise ValueError("Committed branch does not match executed actions")
        self._committed = True
        if self._sealed is None:
            self._sealed = self.seal(branch.branch_id)

    def seal(self, branch_id):
        if not self.records:
            raise RuntimeError("Cannot seal an unexecuted branch")
        return SealedOutcome(branch_id, tuple(self.actions), stable_digest(tuple(self.actions)),
                             b"1" if self._won else b"0")

    def evaluate_committed(self, branch):
        if not self._committed or tuple(branch.actions) != tuple(self.actions):
            raise RuntimeError("Evaluation is only available after trajectory submission")
        return int(self._sealed._payload == b"1")

    def evaluate_explored(self):
        if not self._committed:
            raise RuntimeError("Post-hoc diagnostics require final submission")
        return int(self._sealed._payload == b"1")

    def close(self):
        if self._env is None:
            return
        env, self._env = self._env, None
        if self.records and self._sealed is None:
            self._sealed = SealedOutcome("unbound", tuple(self.actions), stable_digest(tuple(self.actions)),
                                         b"1" if self._won else b"0")
        try:
            env.close()
        except Exception:
            self._broken = True
            _QUARANTINED_PDDL_ENVS.append(env)
            raise
        finally:
            with _PDDL_POOL_LOCK:
                _ACTIVE_PDDL_ENVS.discard(self)
                self._pool_registered = False
        if not self._synthetic and not self._broken:
            with _PDDL_POOL_LOCK:
                _IDLE_PDDL_ENVS.append(env)
