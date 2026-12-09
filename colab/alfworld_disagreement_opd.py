"""Self-contained Colab runner for ALFWorld disagreement + Action-OPD vs root GRPO."""

import argparse
from dataclasses import dataclass, field
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


STUDENT_MODEL = "Qwen/Qwen3-8B"
TEACHER_MODEL = "Qwen/Qwen3-14B"
SAME_BASE_PRIVILEGED = "SAME_BASE_PRIVILEGED"
TREATMENT = "disagreement_opd_grpo"
CONTROL = "root_grpo"
SEED = 20261206
LIMIT = 50
NEW_TOKENS = 96
TEMPERATURE = 0.8
VOCAB_ROWS = 8
PEAK_GIB = 72
VALIDATION_TOKENS = (0, 40_000, 80_000, 120_000, 160_000)
TASK_TYPES = (
    "pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_two_obj_and_place",
)
SYSTEM = ("You are acting in a household simulator. Complete the goal by choosing one legal command. "
          "Write Thought: with a brief plan, then Action: followed by one exact command on its own line. "
          "Stop after the command.")
THOUGHT = re.compile(r'(?:^|\n)[ \t]*Thought[ \t]*:', re.I)
ACTION = re.compile(r'(?:^|\n)[ \t]*Action[ \t]*:', re.I)
ACTOR_LINE = re.compile(r"(?:^|\n)[ \t]*Action[ \t]*:[ \t]*([^\r\n]+)", re.I)
OBSERVATION = re.compile(r"(?:^|\n)[ \t]*Observation\b|\bObservation[ \t]*:", re.I)
LOCATION_PREDICATES = {"inreceptacle", "inreceptacleobject"}


def action_span(text):
    match = ACTOR_LINE.search(text)
    observation = OBSERVATION.search(text)
    if match is None or (observation and observation.start() < match.start()):
        return None
    a, b = match.span(1)
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    if a == b or re.search(r'(?:Thought|Action|Observation)\s*:', text[a:b], re.I):
        return None
    if text[a:b].startswith((chr(96) * 3, '{')):
        return None
    return a, b


def response_masks(tokenizer, raw, eos, action_span):
    prefixes = [tokenizer.decode(raw[:i], skip_special_tokens=True) for i in range(len(raw) + 1)]
    text = prefixes[-1]
    action = action_span(text)
    marker = THOUGHT.search(text)
    action_marker = ACTION.search(text, marker.end()) if marker else None
    thought = None
    if marker:
        a, b = marker.end(), action_marker.start() if action_marker else len(text)
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            thought = (a, b)
    masks = dict(Action=[], Full=[], Thought=[])
    flags = dict(special=0, unstable=0, crossing=0, format=0)
    specials = set(tokenizer.all_special_ids) | set(eos)
    for index, (token, before, after) in enumerate(zip(raw, prefixes, prefixes[1:])):
        a, b = len(before), len(after)
        if token in specials:
            flags['special'] += 1
        elif not (text.startswith(before) and text.startswith(after) and b >= a):
            flags['unstable'] += 1
        elif (action and a < b <= action[1] and b > action[0]
              and (a >= action[0] or text[a:action[0]].isspace()) and text[a:b].strip()):
            masks['Action'].append(index)
        elif thought and thought[0] <= a < b <= thought[1]:
            masks['Thought'].append(index)
        else:
            crossing = a < b and any(span and a < span[1] and span[0] < b for span in (action, thought))
            flags['crossing' if crossing else 'format'] += 1
    masks['Full'] = sorted(set(masks['Action']) | set(masks['Thought']))
    strict = bool(marker and action and action_marker and not text[:marker.start()].strip())
    return text, masks, dict(flags, strict_format=strict, missing={key: not bool(value) for key, value in masks.items()})


def audit_action_rows(tokenizer, raw, eos, text, masks):
    span = action_span(text)
    observation = OBSERVATION.search(text)
    specials = set(tokenizer.all_special_ids) | set(eos)
    assert set(masks['Action']).isdisjoint(masks['Thought'])
    for idx in masks['Action']:
        before, after = (tokenizer.decode(raw[:end], skip_special_tokens=True) for end in (idx, idx + 1))
        a, b = len(before), len(after)
        assert raw[idx] not in specials and span and span[0] < b <= span[1]
        assert a >= span[0] or text[a:span[0]].isspace()
        assert observation is None or b <= observation.start()


def actor_rows(tokenizer, raw, eos, text):
    observation = OBSERVATION.search(text)
    specials = set(tokenizer.all_special_ids) | set(eos)
    if not observation:
        return [idx for idx, token in enumerate(raw) if token not in specials]
    return [idx for idx, token in enumerate(raw) if token not in specials and (
        (prefix := tokenizer.decode(raw[:idx + 1], skip_special_tokens=True))
        and text.startswith(prefix) and len(prefix) <= observation.start())]


def distribution_rows(student_logits, teacher_logits, temperature=TEMPERATURE):
    p = F.log_softmax(student_logits.float() / temperature, dim=-1)
    q = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)
    return (p.exp() * (p - q)).sum(-1), p, q


def disagreement_rows(student_logits, teacher_logits, temperature=TEMPERATURE):
    kl, p, q = distribution_rows(student_logits, teacher_logits, temperature)
    mixture = torch.logaddexp(p, q) - math.log(2)
    entropy = -(p.exp() * p).sum(-1)
    jsd = 0.5 * ((p.exp() * (p - mixture)).sum(-1) + (q.exp() * (q - mixture)).sum(-1))
    return torch.stack((kl, entropy, jsd), dim=-1)


def turn_disagreement(student_logits, teacher_logits, action_indices):
    """Dense-input entry point for testing the same action selection and row metric."""
    return disagreement_rows(student_logits[action_indices], teacher_logits[action_indices]).mean(0)


def select_turn(metrics, field="disagreement"):
    return max(metrics, key=lambda row: (row[field], -row["turn"]))["turn"] if metrics else 0


def ppo_rows(new_logp, old_logp, advantage):
    ratio = (new_logp - old_logp).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def keyed_seed(*parts):
    return int(digest(parts)[:15], 16)


@dataclass(frozen=True)
class Task:
    path: Path
    task_id: str
    kind: str
    object_kind: str


def game_root():
    root = Path(os.environ.get("ALFWORLD_DATA", Path.home() / ".cache/alfworld"))
    for directory in (root / "json_2.1.1", root):
        if (directory / "train").is_dir() and (directory / "valid_unseen").is_dir():
            return directory
    raise RuntimeError(f"Download ALFWorld train and valid_unseen to {root} with alfworld-download")


def roster(root, split, expected):
    tasks = []
    for path in sorted((root / split).glob("*/*/game.tw-pddl")):
        identity = path.relative_to(root).as_posix()
        kind, target, *_ = path.parent.parent.name.split('-')
        if kind not in TASK_TYPES:
            raise RuntimeError(f"Unexpected ALFWorld task type in {identity}")
        tasks.append(Task(path, identity, kind, target.casefold()))
    if len(tasks) != expected or {task.kind for task in tasks} != set(TASK_TYPES):
        raise RuntimeError(f"Expected {expected} official {split} games across all six types, got {len(tasks)}")
    return tasks


def stratified(tasks, seed):
    buckets = [sorted((task for task in tasks if task.kind == kind),
                      key=lambda task: (keyed_seed(seed, task.task_id), task.task_id)) for kind in TASK_TYPES]
    return [bucket[i] for i in range(max(map(len, buckets))) for bucket in buckets if i < len(bucket)]


def initial_locations(reset_state, object_kind):
    """The PddlEnv reset facts are freshly parsed from :init and already demangled."""
    locations = set()
    for fact in reset_state["facts"]:
        if fact.name.casefold() in LOCATION_PREDICATES and len(fact.arguments) == 2:
            obj, receptacle = (arg.name.strip().casefold() for arg in fact.arguments)
            if obj.rpartition(' ')[0] == object_kind or obj == object_kind:
                locations.add((obj, receptacle))
    if not locations:
        raise RuntimeError(f"No step-0 PDDL object locations for target {object_kind!r}")
    return tuple(f"{obj} is in/on {receptacle}." for obj, receptacle in sorted(locations))


class Game:
    def __init__(self):
        self.env = None

    def load(self, task, seed, privilege):
        if self.env is None:
            import textworld
            from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

            infos = textworld.EnvInfos(admissible_commands=True, won=True, facts=privilege)
            self.env = textworld.start(str(task.path), request_infos=infos, wrappers=[AlfredDemangler])
        else:
            self.env.request_infos.facts = privilege
            self.env.load(str(task.path))
        self.env.seed(seed)

    def close(self):
        if self.env is not None:
            self.env.close()


@dataclass(frozen=True)
class PublicState:
    observation: str
    admissible: tuple
    won: bool
    done: bool


def public_state(state, done=False):
    return PublicState(state["feedback"], tuple(sorted(state["admissible_commands"])),
                       bool(state["won"]), bool(done))


@dataclass
class Turn:
    prompt: list
    user_text: str
    raw: list
    old_logp: list
    actor: list
    action: list
    thought: list
    command: str
    following: PublicState


@dataclass
class Lane:
    game: Game
    current: PublicState
    initial: PublicState
    rng: object
    turns: list = field(default_factory=list)

    @property
    def complete(self):
        return self.current.done or len(self.turns) >= getattr(self, 'max_turns', LIMIT)

    def user_text(self):
        return json.dumps({"starting_observation": self.initial.observation,
                           "actions_already_taken": [turn.command for turn in self.turns],
                           "current_observation": self.current.observation,
                           "legal_commands": self.current.admissible}, ensure_ascii=False)


def reset_lane(game, task, seed, lane_seed, *, privilege=False, trunk=None, fork=0):
    game.load(task, seed, privilege)
    state = game.env.reset()
    start = public_state(state)
    if start.won:
        raise RuntimeError(f"Terminal ALFWorld reset: {task.task_id}")
    facts = initial_locations(state, task.object_kind) if privilege else ()
    if privilege:
        game.env.request_infos.facts = False
    rng = torch.Generator(device="cuda").manual_seed(lane_seed) if lane_seed is not None else None
    lane = Lane(game, start, start, rng)
    if trunk is not None:
        if start != trunk.initial:
            raise RuntimeError(f"Replay reset mismatch: {task.task_id}")
        for prior in trunk.turns[:fork]:
            state, _, done = game.env.step(prior.command)
            lane.current = public_state(state, done)
            if lane.current != prior.following:
                raise RuntimeError(f"Replay observation/state mismatch: {task.task_id}, turn {len(lane.turns)}")
            lane.turns.append(prior)
        if lane.user_text() != trunk.turns[fork].user_text:
            raise RuntimeError(f"Replay public context mismatch: {task.task_id}, turn {fork}")
    return lane, facts


def check_real_games(train, seed):
    game = Game()
    try:
        for task in train[:2]:
            _, facts = reset_lane(game, task, seed, None, privilege=True)
            print(f"Initial object locations at episode start | {task.task_id} | {' '.join(facts)}", flush=True)
    finally:
        game.close()


def check_mask():
    class Pieces:
        all_special_ids = [7]
        parts = ('Thought: ', 'inspect', '\nAction:', ' go', ' to cabinet 1', '\nObservation:', ' ignored', '')

        def decode(self, ids, skip_special_tokens=True):
            return ''.join(self.parts[i] for i in ids)

    raw = list(range(8))
    text, masks, _ = response_masks(Pieces(), raw, {7}, action_span)
    audit_action_rows(Pieces(), raw, {7}, text, masks)
    assert masks['Action'] == [3, 4] and masks['Thought'] == [1]
    print("Action mask excludes Thought, Observation, delimiters and EOS", flush=True)


class Policy:
    temperature = TEMPERATURE
    system = SYSTEM
    privilege_header = "Initial object locations at episode start:"
    omit_empty_think = False

    def __init__(self, model_name, seed, student_tokenizer=None, *, local_files_only=False,
                 quantization_config=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        if student_tokenizer is not None and self.tokenizer.get_vocab() != student_tokenizer.get_vocab():
            raise RuntimeError("Teacher and student must share the full token-ID mapping")
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16,
                                                    attn_implementation="sdpa", device_map={"": 0},
                                                    local_files_only=local_files_only,
                                                    quantization_config=quantization_config)
        base.requires_grad_(False)
        head = base.get_output_embeddings()
        head.weight = torch.nn.Parameter(head.weight.detach().to(dtype=torch.float32, copy=True),
                                         requires_grad=False)
        self.base = base
        self.model = base
        if student_tokenizer is None:
            from peft import LoraConfig, get_peft_model

            torch.manual_seed(seed)
            self.model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32,
                                                       lora_dropout=0.0, target_modules=["q_proj", "v_proj"]))
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            if not trainable or any(p.dtype != torch.float32 for p in trainable):
                raise RuntimeError("Expected trainable FP32 LoRA parameters")
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.eval()
        eos = base.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
        self.pad = self.tokenizer.pad_token_id
        if not self.eos or self.pad is None:
            raise RuntimeError("Qwen tokenizer must define EOS and padding IDs")

    def prompt(self, user_text, facts=()):
        if facts:
            user_text += "\n\n" + self.privilege_header + "\n" + "\n".join(facts)
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system}, {"role": "user", "content": user_text}],
            tokenize=not self.omit_empty_think, return_dict=False, add_generation_prompt=True,
            enable_thinking=False)
        if self.omit_empty_think:
            return self.tokenizer.encode(prompt.removesuffix("<think>\n\n</think>\n\n"),
                                         add_special_tokens=False)
        return prompt

    def project(self, hidden):
        assert 0 < len(hidden) <= VOCAB_ROWS
        return self.base.get_output_embeddings()(hidden.float())

    def hidden(self, prompt, raw, rows):
        # The hidden row at prompt_length - 1 + i predicts response token i.
        ids = torch.tensor([prompt + raw[:rows[-1]]], device="cuda")
        hidden = self.base.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        return hidden[len(prompt) - 1:][rows]

    @torch.no_grad()
    def decode(self, prompts, lanes, budget, greedy):
        self.model.eval()
        width = max(map(len, prompts))
        ids = torch.tensor([[self.pad] * (width - len(p)) + p for p in prompts], device="cuda")
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device="cuda")
        active = list(range(len(lanes)))
        raw, old_logp = [[] for _ in lanes], [[] for _ in lanes]
        finished = [False] * len(lanes)
        past = None
        limits = [getattr(lane, 'token_limit', NEW_TOKENS) for lane in lanes]
        for step in range(max(limits)):
            if budget is not None:
                active = active[:budget.remaining]
            if not active:
                break
            positions = mask.cumsum(-1).sub(1).clamp_min(0)[:, -ids.shape[1]:]
            result = self.base.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                     past_key_values=past, use_cache=True)
            past = result.past_key_values
            logits = self.project(result.last_hidden_state[active, -1])
            logp = F.log_softmax(logits / self.temperature, dim=-1)
            if greedy:
                chosen = logp.argmax(dim=-1)
            else:
                chosen = torch.cat([torch.multinomial(row.exp(), 1, generator=lanes[i].rng)
                                    for i, row in zip(active, logp)])
            for i, token, lp in zip(active, chosen.tolist(), logp.gather(-1, chosen[:, None]).flatten().tolist()):
                raw[i].append(token)
                old_logp[i].append(lp)
                finished[i] = token in self.eos or step + 1 == limits[i]
            if budget is not None:
                budget.remaining -= len(active)
            active = [i for i in active if not finished[i]]
            next_tokens = [self.pad] * len(lanes)
            next_mask = [0] * len(lanes)
            for i in active:
                next_tokens[i] = raw[i][-1]
                next_mask[i] = 1
            ids = torch.tensor(next_tokens, device="cuda")[:, None]
            mask = torch.cat((mask, torch.tensor(next_mask, device="cuda")[:, None]), dim=1)
            del result
        return zip(raw, old_logp, finished)


@dataclass
class Budget:
    total: int
    remaining: int

    @property
    def used(self):
        return self.total - self.remaining


def roll_out(student, lanes, budget=None, *, greedy=False):
    while lanes and (budget is None or budget.remaining):
        user_texts = [lane.user_text() for lane in lanes]
        prompts = [student.prompt(text) for text in user_texts]
        decoded = student.decode(prompts, lanes, budget, greedy)
        for lane, prompt, user_text, (raw, logp, finished) in zip(lanes, prompts, user_texts, decoded):
            if not finished:
                continue
            text, masks, _ = response_masks(student.tokenizer, raw, student.eos, action_span)
            audit_action_rows(student.tokenizer, raw, student.eos, text, masks)
            span = action_span(text)
            command = ' '.join(text[slice(*span)].casefold().split()) if span else '__invalid_action__'
            command = next((legal for legal in lane.current.admissible if legal.casefold() == command), command)
            state, _, done = lane.game.env.step(command)
            lane.current = public_state(state, done)
            actor = actor_rows(student.tokenizer, raw, student.eos, text)
            assert set(masks['Action']).issubset(actor)
            lane.turns.append(Turn(prompt, user_text, raw, logp, actor, masks['Action'], masks['Thought'],
                                   command, lane.current))
        lanes = [lane for lane in lanes if not lane.complete]


@torch.no_grad()
def teacher_hidden(student, teacher, turn, facts):
    if teacher is student:
        with student.model.disable_adapter():
            return student.hidden(student.prompt(turn.user_text, facts), turn.raw, turn.action)
    return teacher.hidden(teacher.prompt(turn.user_text, facts), turn.raw, turn.action)


@torch.no_grad()
def score_turn(student, teacher, turn, facts):
    assert turn.action and set(turn.action).isdisjoint(turn.thought)
    p = student.hidden(turn.prompt, turn.raw, turn.action)
    q = teacher_hidden(student, teacher, turn, facts)
    values = [disagreement_rows(student.project(p[i:i + VOCAB_ROWS]), teacher.project(q[i:i + VOCAB_ROWS]),
                                student.temperature)
              for i in range(0, len(p), VOCAB_ROWS)]
    return torch.cat(values).mean(0).tolist()


@dataclass
class Forest:
    task: Task
    leaves: list
    fork: int
    facts: tuple
    metrics: list
    selector_wall_seconds: float
    generated_tokens: int

    def weighted_turns(self):
        rewards = [int(leaf.current.won) for leaf in self.leaves]
        mean = statistics.mean(rewards)
        for turn in self.leaves[0].turns[:self.fork]:
            yield turn, statistics.mean(reward - mean for reward in rewards)
        for leaf, reward in zip(self.leaves, rewards):
            for turn in leaf.turns[self.fork:]:
                yield turn, reward - mean


def make_forest(student, teacher, games, task, index, seed, budget):
    start = budget.used
    env_seed = keyed_seed(seed, task.task_id) % (2 ** 32)
    lane_seeds = [keyed_seed(seed, index, leaf) for leaf in range(4)]
    trunk, facts = reset_lane(games[0], task, env_seed, lane_seeds[0], privilege=teacher is not None)
    fork, metrics, seconds = 0, [], 0.0
    if teacher is not None:
        roll_out(student, [trunk], budget)
        if not trunk.complete or not budget.remaining:
            return None
        start_selector = time.monotonic()
        for i, turn in enumerate(trunk.turns[:8]):
            if turn.action:
                d, h, jsd = score_turn(student, teacher, turn, facts)
                if not all(map(math.isfinite, (d, h, jsd))):
                    raise RuntimeError("Nonfinite Action disagreement metric")
                metrics.append(dict(turn=i, disagreement=d, entropy=h, jsd=jsd))
        fork = select_turn(metrics)
        seconds = time.monotonic() - start_selector
        lanes = [reset_lane(g, task, env_seed, lane_seed, trunk=trunk, fork=fork)[0]
                 for g, lane_seed in zip(games[1:], lane_seeds[1:])]
        expected_prompt = trunk.turns[fork].prompt
        if any(student.prompt(lane.user_text()) != expected_prompt for lane in lanes):
            raise RuntimeError(f"Replay token prompt mismatch: {task.task_id}, turn {fork}")
        roll_out(student, lanes, budget)
        leaves = [trunk, *lanes]
    else:
        leaves = [trunk] + [reset_lane(g, task, env_seed, lane_seed)[0]
                            for g, lane_seed in zip(games[1:], lane_seeds[1:])]
        roll_out(student, leaves, budget)
    if not all(leaf.complete for leaf in leaves):
        return None
    forest = Forest(task, leaves, fork, facts, metrics, seconds, budget.used - start)
    if forest.generated_tokens != sum(len(turn.raw) for turn, _ in forest.weighted_turns()):
        raise RuntimeError("Unique generation ledger mismatch")
    return forest


def action_kl_sum(student_logits, teacher_logits, temperature=TEMPERATURE):
    return distribution_rows(student_logits, teacher_logits, temperature)[0].sum()


def add_gradients(loss, parameters, destination, *, retain_graph=False):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    for dst, grad in zip(destination, gradients):
        if grad is not None:
            dst.add_(grad.detach())


def grad_norm(gradients):
    return float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients])))


def forest_gradients(student, teacher, forest, parameters, rl_total, opd_total):
    rl_count, action_count = 0, 0
    rl_value = torch.zeros((), device=parameters[0].device)
    opd_value = torch.zeros_like(rl_value)
    opd_forest = [torch.zeros_like(p) for p in parameters]
    student.model.train()
    for turn, advantage in forest.weighted_turns():
        actions = turn.action if teacher is not None else []
        actor = turn.actor if advantage else []
        rl_count += len(turn.actor)
        action_count += len(actions)
        if not actor and not actions:
            continue
        assert set(actions).issubset(turn.actor) and set(actions).isdisjoint(turn.thought)
        teacher_rows = teacher_hidden(student, teacher, turn, forest.facts) if actions else None
        rows = sorted(set(actor) | set(actions))
        by_index = {row: i for i, row in enumerate(rows)}
        hidden = student.hidden(turn.prompt, turn.raw, rows)
        if actor:
            def rl_chunk(h, targets, old, adv):
                logps = F.log_softmax(student.project(h) / getattr(student, 'temperature', TEMPERATURE), dim=-1)
                return ppo_rows(logps.gather(1, targets[:, None]).flatten(), old, adv).sum()

            rl = torch.zeros_like(rl_value)
            for off in range(0, len(actor), VOCAB_ROWS):
                indices = actor[off:off + VOCAB_ROWS]
                targets = torch.tensor([turn.raw[i] for i in indices], device=hidden.device)
                old = torch.tensor([turn.old_logp[i] for i in indices], device=hidden.device, dtype=torch.float32)
                adv = torch.full_like(old, advantage)
                rl = rl + checkpoint(rl_chunk, hidden[[by_index[i] for i in indices]], targets, old, adv,
                                     use_reentrant=False)
            rl_value += rl.detach()
            add_gradients(rl, parameters, rl_total, retain_graph=bool(actions))
        if actions:
            def opd_chunk(h, q):
                with torch.no_grad():
                    target = teacher.project(q)
                return action_kl_sum(student.project(h), target, getattr(student, 'temperature', TEMPERATURE))

            opd = torch.zeros_like(opd_value)
            for off in range(0, len(actions), VOCAB_ROWS):
                indices = actions[off:off + VOCAB_ROWS]
                opd = opd + checkpoint(opd_chunk, hidden[[by_index[i] for i in indices]],
                                       teacher_rows[off:off + VOCAB_ROWS], use_reentrant=False)
            opd_value += opd.detach()
            add_gradients(opd, parameters, opd_forest)
    student.model.eval()
    wins = sum(leaf.current.won for leaf in forest.leaves)
    opd_nonzero = wins == 0 and action_count > 0 and grad_norm(opd_forest) > 0
    for dst, src in zip(opd_total, opd_forest):
        dst.add_(src)
    return dict(rl_rows=rl_count, action_tokens_supervised=action_count, wins=wins,
                grpo_sum=float(rl_value), opd_sum=float(opd_value), k_zero_opd_nonzero=opd_nonzero)


def peak_vram():
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    if peak > PEAK_GIB:
        raise RuntimeError(f"Peak VRAM reserved {peak:.2f} GiB exceeded {PEAK_GIB} GiB")
    return peak


def pearson(rows):
    d = [row["disagreement"] for row in rows]
    h = [row["entropy"] for row in rows]
    return statistics.correlation(d, h) if len(d) > 1 and min(d) != max(d) and min(h) != max(h) else None


def optimize(student, teacher, pending, parameters, optimizer, opd_weight, *, apply):
    rl_sum = [torch.zeros_like(p) for p in parameters]
    opd_sum = [torch.zeros_like(p) for p in parameters]
    stats = [forest_gradients(student, teacher, forest, parameters, rl_sum, opd_sum) for forest in pending]
    rl_n = max(1, sum(row["rl_rows"] for row in stats))
    action_n = sum(row["action_tokens_supervised"] for row in stats)
    for rl, opd in zip(rl_sum, opd_sum):
        rl.div_(rl_n)
        opd.div_(max(1, action_n))
    grpo = sum(row["grpo_sum"] for row in stats) / rl_n
    opd = sum(row["opd_sum"] for row in stats) / max(1, action_n)
    rl_norm, opd_norm = grad_norm(rl_sum), grad_norm(opd_sum)
    if not all(map(math.isfinite, (grpo, opd, rl_norm, opd_norm))):
        raise RuntimeError("Nonfinite loss or component gradient")
    if apply:
        for param, rl_grad, opd_grad in zip(parameters, rl_sum, opd_sum):
            param.grad = rl_grad.add(opd_grad, alpha=opd_weight)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    candidate_rows = [row for forest in pending for row in forest.metrics]
    selected = [next((r for r in f.metrics if r["turn"] == f.fork), None) for f in pending]
    scored = [(f, row) for f, row in zip(pending, selected) if row is not None]
    forks = [dict(task_id=f.task.task_id, generated_tokens=f.generated_tokens,
                  selected_turn=f.fork if teacher is not None else None,
                  selected_disagreement=row["disagreement"] if row else None,
                  selected_entropy=row["entropy"] if row else None,
                  selected_jsd=row["jsd"] if row else None, candidates=f.metrics,
                  selector_wall_seconds=f.selector_wall_seconds, **stat)
             for f, row, stat in zip(pending, selected, stats)]
    return dict(
        mixed_rate=statistics.mean(0 < r["wins"] < 4 for r in stats),
        k_zero_rate=statistics.mean(r["wins"] == 0 for r in stats),
        k_full_rate=statistics.mean(r["wins"] == 4 for r in stats),
        selected_turn=[row["selected_turn"] for row in forks],
        selected_disagreement=[row["selected_disagreement"] for row in forks],
        selected_entropy=[row["selected_entropy"] for row in forks],
        disagreement_entropy_pearson_r=pearson(candidate_rows),
        same_turn_as_entropy_rate=statistics.mean(f.fork == select_turn(f.metrics, "entropy") for f, _ in scored)
        if scored else None,
        rl_grad_norm=rl_norm, opd_grad_norm=opd_norm,
        effective_grad_ratio=opd_weight * opd_norm / rl_norm if rl_norm else None,
        action_tokens_supervised=action_n, k_zero_opd_nonzero_count=sum(r["k_zero_opd_nonzero"] for r in stats),
        selector_wall_seconds=sum(f.selector_wall_seconds for f in pending), peak_vram_gb=peak_vram(),
        grpo_loss=grpo, opd_action_loss=opd, loss=grpo + opd_weight * opd, forests=forks,
    )


@torch.no_grad()
def evaluate(student, tasks, seed, label):
    rows = []
    game = Game()
    try:
        for index, task in enumerate(tasks, 1):
            env_seed = keyed_seed(seed, task.task_id) % (2 ** 32)
            lane, _ = reset_lane(game, task, env_seed, None)
            roll_out(student, [lane], greedy=True)
            rows.append(dict(task_id=task.task_id, task_type=task.kind, won=int(lane.current.won),
                             turns=len(lane.turns)))
            if index % 16 == 0 or index == len(tasks):
                print(f"{label} | {index}/{len(tasks)} games", flush=True)
    finally:
        game.close()
    wins = sum(row["won"] for row in rows)
    return dict(wins=wins, tasks=len(rows), success_rate=wins / len(rows), results=rows)


def atomic_write(path, text):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def json_line(row):
    return json.dumps(row, allow_nan=False, sort_keys=True) + '\n'


def restore_log(path, keep):
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
            if line.endswith('\n'):
                row = json.loads(line)
                if keep(row):
                    rows.append(row)
        atomic_write(path, ''.join(map(json_line, rows)))
    return rows


def append_log(path, row):
    with path.open('a', encoding="utf-8") as stream:
        stream.write(json_line(row))


def save_checkpoint(path, state, named, optimizer):
    temp = path.with_suffix('.tmp')
    torch.save(dict(state=state, adapter={n: p.detach().cpu() for n, p in named},
                    optimizer=optimizer.state_dict()), temp)
    temp.replace(path)


def run(args, train, unseen):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for training")
    device = torch.cuda.get_device_properties(0)
    print(f"{args.arm} | {device.name} | {device.total_memory / 2**30:.1f} GiB | budget {args.budget_tokens:,}",
          flush=True)
    treatment = args.arm == TREATMENT
    if treatment:
        check_mask()
        check_real_games(train, args.seed)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    val = stratified(unseen, keyed_seed(args.seed, "blind validation"))[:32]
    config = dict(arm=args.arm, seed=args.seed, budget_tokens=args.budget_tokens, opd_weight=args.opd_weight,
                  teacher_model=TEACHER_MODEL if treatment else None, student_model=STUDENT_MODEL,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  train_ids_sha256=digest([t.task_id for t in train]), validation_task_ids=[t.task_id for t in val])
    manifest = out / 'config.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != config:
        raise RuntimeError(f"Incompatible existing run at {out}")
    atomic_write(manifest, json_line(config))
    student = Policy(STUDENT_MODEL, args.seed)
    named = [(n, p) for n, p in student.model.named_parameters() if p.requires_grad]
    parameters = [p for _, p in named]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, betas=(0.9, 0.999), weight_decay=0)
    checkpoint_path = out / 'checkpoint.pt'
    state = dict(tokens=0, update=0, task_index=0, partial_forest_tokens=0, final_unpaired=None)
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        state = saved['state']
        with torch.no_grad():
            for name, param in named:
                param.copy_(saved['adapter'][name])
        optimizer.load_state_dict(saved['optimizer'])
        del saved
        print(f"Resumed from {state['tokens']:,} tokens and update {state['update']}", flush=True)
    budget = Budget(args.budget_tokens, args.budget_tokens - state['tokens'])
    blocks, forks, curve = (out / name for name in ('blocks.jsonl', 'fork_metrics.jsonl', 'val_curve.jsonl'))
    for log in (blocks, forks):
        restore_log(log, lambda row: row['update'] <= state['update'])
    evaluated = {r['train_gen_tokens'] for r in restore_log(curve, lambda row: row['train_gen_tokens'] <= budget.used)}
    milestones = [t for t in VALIDATION_TOKENS if t <= args.budget_tokens]
    teacher = None

    def training_teacher():
        nonlocal teacher
        if treatment and teacher is None:
            teacher = student if TEACHER_MODEL == SAME_BASE_PRIVILEGED else Policy(
                TEACHER_MODEL, args.seed, student_tokenizer=student.tokenizer)
        return teacher

    def validate(include_current):
        nonlocal teacher
        for mark in milestones:
            if mark in evaluated or not (mark < budget.used or (include_current and mark == budget.used)):
                continue
            teacher = None
            gc.collect()
            torch.cuda.empty_cache()
            result = evaluate(student, val, args.seed, f"Validation {mark:,} tokens")
            append_log(curve, dict(train_gen_tokens=mark, update=state['update'], **result))
            evaluated.add(mark)
            print(f"Validation {mark:,} | {result['wins']}/{result['tasks']}", flush=True)

    validate(True)
    games, pending = [Game() for _ in range(4)], []
    try:
        while budget.remaining:
            index = state['task_index']
            task = train[index % len(train)]
            before = budget.used
            forest = make_forest(student, training_teacher(), games, task, index, args.seed, budget)
            state.update(tokens=budget.used, task_index=index + 1)
            print(f"{args.arm} | forest {index + 1} | {task.kind} | {budget.used:,}/{budget.total:,} tokens",
                  flush=True)
            if forest is None:
                if budget.remaining:
                    raise RuntimeError("Incomplete forest before budget exhaustion")
                state['partial_forest_tokens'] = budget.used - before
            else:
                pending.append(forest)
            # A milestone crossed within generation uses the weights that generated those tokens.
            validate(False)
            if len(pending) == 2:
                metrics = optimize(student, training_teacher(), pending, parameters, optimizer, args.opd_weight,
                                   apply=True)
                pending.clear()
                state['update'] += 1
                row = dict(update=state['update'], train_gen_tokens=budget.used, arm=args.arm, **metrics)
                append_log(forks, row)
                append_log(blocks, {k: v for k, v in row.items() if k != 'forests'})
                print(f"Update {state['update']} | mixed {row['mixed_rate']:.2f} | "
                      f"GRPO grad {row['rl_grad_norm']:.5g} | OPD grad {row['opd_grad_norm']:.5g} | "
                      f"peak {row['peak_vram_gb']:.2f} GiB", flush=True)
                if state['update'] % 2 == 0:
                    save_checkpoint(checkpoint_path, state, named, optimizer)
            if not budget.remaining and pending:
                state['final_unpaired'] = optimize(student, training_teacher(), pending, parameters, optimizer,
                                                    args.opd_weight, apply=False)
                pending.clear()
            if not budget.remaining:
                save_checkpoint(checkpoint_path, state, named, optimizer)
            validate(True)
    finally:
        for game in games:
            game.close()
    teacher = None
    gc.collect()
    torch.cuda.empty_cache()
    final_path = out / 'valid_unseen_eval.json'
    if not final_path.is_file():
        result = evaluate(student, unseen, args.seed, "Official valid_unseen")
        atomic_write(final_path, json_line(dict(train_gen_tokens=budget.used, arm=args.arm, **result)))
    atomic_write(out / 'summary.json', json_line(dict(arm=args.arm, peak_vram_gb=peak_vram(), **state)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=[TREATMENT, CONTROL])
    parser.add_argument('--budget-tokens', type=int, default=160_000)
    parser.add_argument('--opd-weight', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=SEED)
    default_root = Path('/content/drive/MyDrive')
    if not default_root.is_dir():
        default_root = Path('/content')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.opd_weight != 0.25 or args.budget_tokens <= 0:
        parser.error('The Action-OPD coefficient is fixed at 0.25 and budget must be positive')
    if not args.self_check and args.arm is None:
        parser.error('--arm is required for training')
    root = game_root()
    train = stratified(roster(root, 'train', 3553), args.seed)
    if args.self_check:
        check_mask()
        check_real_games(train, args.seed)
    else:
        args.out_dir = args.out_dir or default_root / 'runs' / ('alfworld_' + args.arm)
        run(args, train, roster(root, 'valid_unseen', 134))


if __name__ == '__main__':
    main()
