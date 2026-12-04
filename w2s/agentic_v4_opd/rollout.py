"""Complete fresh forests with exact environment and full-text prefix replay."""
from dataclasses import dataclass
import random

from w2s.agentic.env_adapter import ActionNormalizer, AlfworldAdapter, DeterminismError
from .causal_memory import truncate_student_public
from .opd_loss import relative_advantages, selection_distribution
from .protocol import ALL_ARMS, Config, OPD_ARMS, digest, keyed_seed


@dataclass
class Event:
    public: dict
    draw: object
    before_digest: str
    after_digest: str
    after_record: object
    executed_action: str


@dataclass
class Trajectory:
    events: list
    won: int
    raw_done: bool
    L_stop: bool
    steps: int
    prefix_event_ids: tuple = ()


@dataclass
class Forest:
    arm: str
    task_id: str
    scout: object
    leaves: list
    depth: int
    scores: list
    selection_fallback: bool
    train_gen_tokens: int
    replay_digests: list

    def compact(self):
        return dict(arm=self.arm, task_id=self.task_id, depth=self.depth, scores=self.scores,
            selection_fallback=self.selection_fallback, train_gen_tokens=self.train_gen_tokens,
            rewards=[t.won for t in self.leaves], leaf_steps=[t.steps for t in self.leaves],
            scout_steps=self.scout.steps if self.scout else 0,
            suffix_events=[len(t.events) for t in self.leaves],
            resp_tokens=sum(len(e.draw.raw_token_ids) for t in ([self.scout] if self.scout else []) + self.leaves for e in t.events),
            action_tokens=sum(sum(e.draw.action_mask) for t in ([self.scout] if self.scout else []) + self.leaves for e in t.events),
            truncations=sum(e.draw.truncated for t in ([self.scout] if self.scout else []) + self.leaves for e in t.events),
            replay_digests=self.replay_digests)


def state_digest(record, history):
    return digest(dict(t=record.t, obs=record.obs, admissible=record.admissible,
        env_digest=record.digest, history=history))


def _history_after(history, draw, record):
    return history + [dict(role="assistant", content=draw.text), dict(role="user", content=record.obs)]


def run_trajectory(env, record, history, actor, tokenizer, ledger, key, *, cfg=Config(),
                   on_scout_step=None, prefix_event_ids=()):
    events = []
    history = list(history)
    while not record.raw_env_done and record.t < cfg.L:
        public = truncate_student_public(dict(t=record.t, goal=env.goal, obs=record.obs,
            admissible=list(record.admissible), history_messages=history), tokenizer, cfg.max_student_prompt_tokens)
        before = state_digest(record, history)
        event_id = digest((key, record.t))
        draw = actor(public, event_id, (key, record.t))
        if len(draw.raw_token_ids) > cfg.max_new_tokens or len(draw.raw_token_ids) == 0:
            raise ValueError("Invalid actor response length")
        if on_scout_step:
            on_scout_step(public, draw)
        parsed = ActionNormalizer().normalize(draw.text, public["admissible"])
        executed = parsed.action if parsed.valid else draw.action
        record = env.step(executed)
        ledger.counters["env_steps"] += 1
        if record.raw_env_done != env._won:
            raise RuntimeError("Frozen ALFWorld raw_done/won contract failed")
        history = _history_after(history, draw, record)
        events.append(Event(public, draw, before, state_digest(record, history), record, executed))
    outcome = env.seal(digest(key))
    won = int(outcome._payload == b"1")
    if not (record.raw_env_done or record.t == cfg.L):
        raise RuntimeError("Incomplete leaf")
    return Trajectory(events, won, record.raw_env_done, record.local_step_limit_reached, record.t, tuple(prefix_event_ids))


def replay_prefix(env, root, scout, depth, ledger):
    if not 0 <= depth < len(scout.events):
        raise ValueError("Nonterminal decision depth required")
    prefix = scout.events[:depth]
    records = env.replay([e.executed_action for e in prefix], [root.digest] + [e.after_record.digest for e in prefix])
    ledger.counters["replay_steps"] += depth
    history = []
    if state_digest(records[0], history) != scout.events[0].before_digest:
        raise DeterminismError("Root/public replay digest mismatch")
    for event, record in zip(prefix, records[1:]):
        history = _history_after(history, event.draw, record)
        if state_digest(record, history) != event.after_digest:
            raise DeterminismError("Full Thought/Action history replay digest mismatch")
    if state_digest(records[-1], history) != scout.events[depth].before_digest:
        raise DeterminismError("Fork observation/admissible/step/history mismatch")
    return records[-1], history


def collect_forest(task, arm, forest_index, actor, tokenizer, ledger, *, cfg=Config(),
                   remaining=None, scout_score=None, train_rl=None, env_factory=AlfworldAdapter):
    if arm not in ALL_ARMS:
        raise ValueError("Unknown arm")
    cap = cfg.c_max_b0 if arm == "B0" else cfg.c_max_tree
    if remaining is not None and remaining < cap:
        raise ValueError("Insufficient complete-forest reservation")
    if arm in OPD_ARMS and scout_score is None:
        raise ValueError("OPD arm requires one-pass trunk scorer")
    before_tokens = ledger.counters["actor_decode_tokens"]
    env = env_factory(task["game_file"], seed=cfg.data_seed, max_steps=cfg.L, protocol="v2", max_active_envs=1)
    scout, scores, leaves, checks = None, [], [], []
    key = (cfg.seed, task["task_id"], forest_index)
    try:
        root = env.reset()
        if root.done:
            raise RuntimeError("Task is terminal at reset")
        if arm != "B0":
            def score(public, draw):
                scores.append(scout_score(public, draw) if arm in OPD_ARMS else None)
            scout = run_trajectory(env, root, [], actor, tokenizer, ledger, (key, "scout"),
                cfg=cfg, on_scout_step=score)
        fallback, depth = False, 0
        rng = random.Random(keyed_seed(key, "selection"))
        if arm in ("B1", "M1"):
            depth = rng.randrange(len(scout.events))
        elif arm in ("M2", "C1"):
            probabilities, fallback = selection_distribution(scores)
            depth = rng.choices(range(len(scores)), weights=probabilities, k=1)[0]
        for j in range(4):
            if scout is not None:
                record, history = replay_prefix(env, root, scout, depth, ledger)
                prefix_ids = [e.draw.event_id for e in scout.events[:depth]]
                checks.append(state_digest(record, history))
            else:
                record, history, prefix_ids = env.reset(), [], []
                if record.digest != root.digest:
                    raise DeterminismError("Independent-root reset mismatch")
                checks.append(state_digest(record, history))
            leaves.append(run_trajectory(env, record, history, actor, tokenizer, ledger, (key, "fresh", j),
                cfg=cfg, prefix_event_ids=prefix_ids))
        if len(set(checks)) != 1:
            raise DeterminismError("Sibling initial state mismatch")
        advantages = relative_advantages([leaf.won for leaf in leaves])
        if train_rl:
            for leaf, advantage in zip(leaves, advantages):
                for event in leaf.events:
                    train_rl(event, advantage)
        used = ledger.counters["actor_decode_tokens"] - before_tokens
        forest = Forest(arm, task["task_id"], scout, leaves, depth, scores, fallback, used, checks)
        if used != forest.compact()["resp_tokens"] or used > cap:
            raise RuntimeError("Unique actor decode conservation failed")
        return forest
    finally:
        env.close()
