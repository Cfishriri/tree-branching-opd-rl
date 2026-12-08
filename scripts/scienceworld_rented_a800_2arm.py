"""Standalone ScienceWorld disagreement + Action-OPD vs root Action-GRPO."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import statistics
import subprocess
import time
import traceback
from zoneinfo import ZoneInfo

TREATMENT, CONTROL = ARMS = ('sw_disagreement_opd_grpo', 'sw_root_grpo')
FAMILIES = ('boil', 'melt', 'use-thermometer', 'measure-melting-point-known-substance',
            'test-conductivity', 'chemistry-mix', 'chemistry-mix-paint-secondary-color',
            'inclined-plane-determine-angle', 'inclined-plane-friction-unnamed-surfaces', 'grow-plant')
FALLBACKS = ('test-conductivity-of-unknown-substances', 'grow-fruit')
SEED = 20261207
BUDGET = 160_000
TEMPERATURE = 0.8
LIMIT = 50
NEW = 96
CONTEXT = 4096
FACT_RESERVE = 768
ROWS = 8
GIB = 1 << 30
SYSTEM = ('You are acting in a science simulator. Choose one exact command from the legal commands '
          'to complete the task. Reply in exactly two lines.\nThought: A brief plan in one sentence.\n'
          'Action: one exact legal command\n'
          'When commands contain [a | b], substitute one option for each bracket group. '
          'End immediately after the command.')
THOUGHT = re.compile(r'(?:^|\n)[ \t]*Thought[ \t]*:', re.I)
ACTION = re.compile(r'(?:^|\n)[ \t]*Action[ \t]*:', re.I)
ACTOR_LINE = re.compile(r'(?:^|\n)[ \t]*Action[ \t]*:[ \t]*([^\r\n]+)', re.I)
OBSERVATION = re.compile(r'(?:^|\n)[ \t]*Observation\b|\bObservation[ \t]*:', re.I)


def action_span(text):
    match = ACTOR_LINE.search(text)
    observation = OBSERVATION.search(text)
    if match is None or (observation and observation.start() < match.start()):
        return None
    a, b = match.span(1)
    while a < b and text[a].isspace():
        a += 1
    while b > a and (text[b - 1].isspace() or text[b - 1] in '.,;:!?'):
        b -= 1
    if a == b or re.search(r'(?:Thought|Action|Observation)\s*:|[\[\]{}|]', text[a:b], re.I):
        return None
    if not text[a].isalnum() or chr(96) in text[a:b]:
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
    observation = OBSERVATION.search(text)
    for index, (token, before, after) in enumerate(zip(raw, prefixes, prefixes[1:])):
        a, b = len(before), len(after)
        if token in specials:
            flags['special'] += 1
        elif not (text.startswith(before) and text.startswith(after) and b >= a):
            flags['unstable'] += 1
        elif (action and a < b <= action[1] and b > action[0]
              and (a >= action[0] or text[a:action[0]].isspace()) and text[a:b].strip()
              and (observation is None or b <= observation.start())):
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
    forbidden = len(set(masks['Action']) & set(masks['Thought']))
    for idx in masks['Action']:
        before, after = (tokenizer.decode(raw[:end], skip_special_tokens=True) for end in (idx, idx + 1))
        a, b = len(before), len(after)
        on_payload = span and span[0] < b <= span[1] and (
            a >= span[0] or text[a:span[0]].isspace())
        forbidden += int(raw[idx] in specials or not on_payload or (
            observation is not None and b > observation.start()))
    return forbidden


def science_facts(tree, description):
    goal = ' '.join(description.replace('Task Description:', '', 1).split())
    words = set(re.findall(r'[a-z]{3,}', goal.lower())) - {
        'the', 'and', 'your', 'task', 'with', 'then', 'first', 'will', 'that', 'from', 'into', 'for',
        'which', 'this', 'some', 'you', 'one', 'are', 'use', 'using', 'take', 'has', 'have',
    }
    locations = set()

    def visit(node, parents):
        name = node.get('name', '')
        if not name or node.get('isDeleted'):
            return
        tokens = set(re.findall(r'[a-z]{3,}', name.lower()))
        material = (node.get('propMaterial') or {}).get('substanceName', '')
        if len(parents) >= 2 and (tokens & words or material.lower() in words):
            locations.add((name, ' > '.join(parents[1:])))
        for child in node.get('contents', {}).values():
            visit(child, (*parents, name))

    visit(tree, ())
    return (f'Task and subgoal targets: {goal}',
            *(f'Initial location: {name} in {path}.' for name, path in sorted(locations)[:31]))


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def json_text(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json_text(value) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def append_json(path, value):
    with path.open('a', encoding='utf-8') as output:
        print(json_text(value), file=output, flush=True)


def heartbeat(root, stage, **status):
    row = dict(timestamp_beijing=now(), pid=os.getpid(), stage=stage, retry=False, **status)
    atomic_json(root / 'heartbeat.json', row)
    print(json_text(row), flush=True)


def close_game(env):
    process = env._gateway.java_process
    try:
        env.close()
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def open_game(stack):
    from scienceworld import ScienceWorldEnv

    env = ScienceWorldEnv()
    stack.callback(close_game, env)
    return env


def freeze_manifest(path):
    from scienceworld import ScienceWorldEnv
    env = ScienceWorldEnv()
    fallback = iter(FALLBACKS)
    panels = dict(train=[], dev_curve=[], dev_final=[], test_final=[])
    official, substitutions = {}, {}
    try:
        available = set(env.get_task_names())
        for requested in FAMILIES:
            family = requested
            while True:
                splits = [[], [], []]
                if family in available:
                    env.load(family, 0, 'easy')
                    splits = [list(method()) for method in (
                        env.get_variations_train, env.get_variations_dev, env.get_variations_test)]
                    if len(set().union(*splits)) != sum(map(len, splits)):
                        raise RuntimeError(f'Overlapping official splits for {family}')
                if all(len(ids) >= n for ids, n in zip(splits, (8, 5, 6))):
                    break
                family = next(fallback, None)
                if family is None:
                    raise RuntimeError(f'Insufficient official splits and fallbacks for {requested}')
            if family != requested:
                substitutions[requested] = family
            official[family] = dict(zip(('train', 'dev', 'test'), map(sorted, splits)))
            for split, ids in zip(('train', 'dev', 'test'), splits):
                ids.sort()
                random.Random(f'{SEED}:{family}:{split}').shuffle(ids)
            train, dev, test = splits
            for name, ids in zip(panels, (train, dev[:1], dev[1:5], test[:6])):
                panels[name].append([(family, k) for k in ids])
    finally:
        close_game(env)
    for name, groups in panels.items():
        panels[name] = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
    if len(set().union(*(set(p) for p in panels.values()))) != sum(map(len, panels.values())):
        raise RuntimeError('Overlapping selected panels')
    manifest = dict(scienceworld='1.2.3', seed=SEED, mode='easy', official=official,
                    substitutions=substitutions, **panels)
    atomic_json(path, manifest)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class State:
    observation: str
    legal: tuple
    score: float
    done: bool


def state(observation, info, done):
    return State(observation, tuple(sorted(info['valid'])), float(info['score']), bool(done))


@dataclass
class Turn:
    blind: list
    privileged: list
    raw: list
    old: list
    action: list
    command: str
    before: State
    following: State
    forbidden_rows: int = 0


@dataclass
class Lane:
    env: object
    current: State
    goal: str
    rng: object
    turns: list = field(default_factory=list)

    @property
    def complete(self):
        return self.current.done or len(self.turns) == LIMIT


def reset_lane(env, task, index, leaf, privileged=False, trunk=None, fork=0):
    env.load(*task, 'easy')
    observation, info = env.reset()
    goal = info['taskDesc']
    facts = science_facts(env.getObjectTree(), goal) if privileged else ()
    rng = torch.Generator(device='cuda').manual_seed(SEED + 4 * index + leaf)
    lane = Lane(env, state(observation, info, False), goal, rng)
    if trunk is not None:
        if goal != trunk.goal or lane.current != trunk.turns[0].before:
            raise RuntimeError(f'Nonidentical replay reset for {task}')
        for turn in trunk.turns[:fork]:
            observation, _, done, info = env.step(turn.command)
            lane.current = state(observation, info, done)
            if lane.current != turn.following:
                raise RuntimeError(f'Replay mismatch for {task} at turn {len(lane.turns)}')
            lane.turns.append(turn)
    return lane, facts


def legal_text(commands):
    pairs = defaultdict(set)
    lines = set()
    relations = {'connect': ' to ', 'disconnect': ' from ', 'move': ' to ',
                 'pour': ' into ', 'dunk': ' into ', 'use': ' on '}
    for command in commands:
        verb, _, rest = command.partition(' ')
        if verb not in relations:
            lines.add(command)
            continue
        source, separator, target = rest.partition(relations[verb])
        if not (source and separator and target):
            lines.add(command)
            continue
        pairs[verb, source, separator].add(target)
    source_sets = defaultdict(list)
    for (verb, source, separator), targets in pairs.items():
        source_sets[verb, separator, tuple(sorted(targets))].append(source)

    def options(values):
        return values[0] if len(values) == 1 else '[' + ' | '.join(values) + ']'

    for (verb, separator, targets), sources in source_sets.items():
        lines.add(f'{verb} {options(sorted(sources))}{separator}{options(targets)}')
    return '\n'.join(sorted(lines))


def prompts(tokenizer, lane, facts=(), reserve=FACT_RESERVE):
    history = [f'Observation: {t.before.observation}\nAction: {t.command}' for t in lane.turns]
    live = f'Task: {lane.goal}\nCurrent observation: {lane.current.observation}\nLegal commands:\n'
    live += legal_text(lane.current.legal)
    private = '\n\nInitial object facts:\n' + '\n'.join(facts) if facts else ''

    def render(content):
        return tokenizer.apply_chat_template(
            [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content}],
            tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)

    for cutoff in range(len(history) + 1):
        public = '\n\n'.join([*history[cutoff:], live])
        blind = render(public)
        privileged = render(public + private) if facts else []
        if privileged and len(privileged) - len(blind) > reserve:
            raise RuntimeError('Reset-time facts exceed the common blind context reserve')
        if len(blind) + reserve + NEW <= CONTEXT:
            return blind, privileged
    raise RuntimeError('Mandatory ScienceWorld prompt and generation reserve exceed 4096 tokens')


@dataclass
class Budget:
    total: int = BUDGET
    used: int = 0
    on_curve: object = None

    @property
    def remaining(self):
        return self.total - self.used

    def debit(self, count):
        if not 0 <= count <= self.remaining:
            raise RuntimeError('Generation exceeded token budget')
        before = self.used
        self.used += count
        if self.on_curve and before < 80_000 <= self.used:
            self.on_curve()


def unique_turns(leaves, fork):
    for turn in leaves[0][:fork]:
        yield turn, None
    for leaf, turns in enumerate(leaves):
        for turn in turns[fork:]:
            yield turn, leaf


def grad_weight(rl, opd, previous):
    return rl / opd if rl > 0 and opd > 0 else previous


def gate_failure(updates, tokens):
    if any(not u['changed'] or u['opd_grad_norm'] <= 0 or u['parseable'] != u['turns'] or
           u['forbidden_rows'] != 0 or (u['grad_ratio'] is not None and not 0.9 <= u['grad_ratio'] <= 1.1)
           for u in updates[:8]):
        return 'invalid_update'
    if (len(updates) < 8 and tokens >= 40_000) or (len(updates) == 8 and tokens > 40_000):
        return 'eight_updates_missing_at_40k'
    return None


def without_grad(function):
    @wraps(function)
    def call(*args, **kwargs):
        with torch.no_grad():
            return function(*args, **kwargs)
    return call


class Policy:
    def __init__(self, path, tokenizer, student=False):
        from transformers import AutoModelForCausalLM

        self.tokenizer = tokenizer
        self.base = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation='sdpa',
            local_files_only=True, device_map={'': 0})
        self.base.requires_grad_(False)
        if self.base.config.vocab_size != 151936:
            raise RuntimeError('Unexpected Qwen3 model vocabulary width')
        if any(p.device != torch.device('cuda:0') for p in self.base.parameters()) or any(
                b.device != torch.device('cuda:0') for b in self.base.buffers()):
            raise RuntimeError('Model tensors are not fully resident on cuda:0')
        if self.base.hf_device_map != {'': 0}:
            raise RuntimeError(f'Unexpected model dispatch map: {self.base.hf_device_map}')
        self.model = self.base
        if student:
            from peft import LoraConfig, get_peft_model

            torch.manual_seed(SEED)
            self.model = get_peft_model(self.base, LoraConfig(
                task_type='CAUSAL_LM', r=16, lora_alpha=32, lora_dropout=0,
                target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.eval()
        eos = self.base.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (tuple, list)) else [eos]) - {None}
        if not self.eos or tokenizer.pad_token_id is None:
            raise RuntimeError('Missing Qwen3 EOS or padding ID')

    def project(self, hidden):
        assert 0 < len(hidden) <= ROWS
        return self.base.get_output_embeddings()(hidden).float()

    def hidden(self, prompt, raw, rows):
        ids = torch.tensor([prompt + raw[:rows[-1]]], device='cuda')
        hidden = self.base.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        return hidden[len(prompt) - 1:][rows]

    @property
    def parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    @without_grad
    def decode(self, inputs, lanes, budget, greedy):
        width = max(map(len, inputs))
        pad = self.tokenizer.pad_token_id
        device = self.base.device
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in inputs], device=device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in inputs], device=device)
        raw, old = [[] for _ in lanes], [[] for _ in lanes]
        finished = [False] * len(lanes)
        active, past = list(range(len(lanes))), None
        for step in range(NEW):
            if budget is not None:
                active = active[:budget.remaining]
            if not active:
                break
            positions = mask.cumsum(-1).sub(1).clamp_min(0)[:, -ids.shape[1]:]
            result = self.base.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                     past_key_values=past, use_cache=True)
            past = result.past_key_values
            logp = torch.log_softmax(self.project(result.last_hidden_state[active, -1]) / TEMPERATURE, dim=-1)
            if greedy:
                picked = logp.argmax(-1)
            else:
                picked = torch.cat([torch.multinomial(p.exp(), 1, generator=lanes[i].rng)
                                    for i, p in zip(active, logp)])
            tokens = picked.tolist()
            logps = logp.gather(1, picked[:, None]).flatten().tolist()
            for i, token, lp in zip(active, tokens, logps):
                raw[i].append(token)
                old[i].append(lp)
                finished[i] = token in self.eos or step + 1 == NEW
            if budget is not None:
                budget.debit(len(active))
            active = [i for i in active if not finished[i]]
            next_ids, next_mask = [pad] * len(lanes), [0] * len(lanes)
            for i in active:
                next_ids[i], next_mask[i] = raw[i][-1], 1
            ids = torch.tensor(next_ids, device=device)[:, None]
            mask = torch.cat((mask, torch.tensor(next_mask, device=device)[:, None]), dim=1)
            del result
        del past
        return zip(raw, old, finished)


def rollout(student, lanes, budget, facts=(), greedy=False):
    partial = []
    while lanes and (budget is None or budget.remaining):
        pairs = [prompts(student.tokenizer, lane, facts) for lane in lanes]
        for lane, (blind, priv), (raw, old, finished) in zip(
                lanes, pairs, student.decode([p[0] for p in pairs], lanes, budget, greedy)):
            if not finished:
                partial.append(len(raw))
                continue
            text, masks, _ = response_masks(student.tokenizer, raw, student.eos, action_span)
            forbidden = audit_action_rows(student.tokenizer, raw, student.eos, text, masks)
            if forbidden:
                raise RuntimeError(f'Action mask includes {forbidden} forbidden rows')
            span = action_span(text)
            command = ' '.join(text[slice(*span)].split()) if span else '__invalid_action__'
            legal = {a.casefold(): a for a in lane.current.legal}
            command = legal.get(command.casefold(), command)
            observation, _, done, info = lane.env.step(command)
            following = state(observation, info, done)
            lane.turns.append(Turn(blind, priv, raw, old, masks['Action'], command, lane.current, following,
                                   forbidden_rows=forbidden))
            lane.current = following
        lanes = [lane for lane in lanes if not lane.complete]
    return partial


def log_distributions(student_logits, teacher_logits):
    return (torch.log_softmax(student_logits.float() / TEMPERATURE, dim=-1),
            torch.log_softmax(teacher_logits.detach().float() / TEMPERATURE, dim=-1))


@without_grad
def score_turn(student, teacher, turn):
    rows = turn.action
    p_hidden = student.hidden(turn.blind, turn.raw, rows)
    q_hidden = teacher.hidden(turn.privileged, turn.raw, rows)
    scores = []
    for start in range(0, len(rows), ROWS):
        selection = slice(start, start + ROWS)
        p, q = log_distributions(student.project(p_hidden[selection]), teacher.project(q_hidden[selection]))
        m = torch.logaddexp(p, q) - math.log(2)
        raw_jsd = (0.5 * ((p.exp() * (p - m)).sum(-1) + (q.exp() * (q - m)).sum(-1))).clamp_min(0)
        kl = (p.exp() * (p - q)).sum(-1).clamp_min(0)
        ids = torch.tensor([turn.raw[i] for i in rows[selection]], device=p.device)[:, None]
        llr = (p.gather(-1, ids) - q.gather(-1, ids)).flatten()
        scores.append(torch.stack((raw_jsd.log1p(), raw_jsd, kl.log1p(), llr), dim=-1))
    values = torch.cat(scores).mean(0).tolist()
    if not all(map(math.isfinite, values)):
        raise RuntimeError('Nonfinite Action divergence')
    return dict(D_t=values[0], raw_jsd=values[1], log1p_kl=values[2], action_seq_llr=abs(values[3]))


def forest(student, teacher, envs, task, index, budget):
    start = budget.used
    trunk, facts = reset_lane(envs[0], task, index, 0, privileged=teacher is not None)
    leaves, partial, candidates = [trunk], [], []
    fork = 0
    if teacher is not None:
        partial = rollout(student, leaves, budget, facts)
        if trunk.complete and budget.remaining:
            for i, turn in enumerate(trunk.turns[:12]):
                if turn.action:
                    candidates.append(dict(turn=i, **score_turn(student, teacher, turn)))
            if candidates:
                fork = max(candidates, key=lambda item: (item['D_t'], -item['turn']))['turn']
            for leaf in range(1, 4):
                lane, _ = reset_lane(envs[leaf], task, index, leaf, trunk=trunk, fork=fork)
                if prompts(student.tokenizer, lane, facts)[0] != trunk.turns[fork].blind:
                    raise RuntimeError(f'Nonidentical replay prompt for {task} at fork {fork}')
                leaves.append(lane)
            partial += rollout(student, leaves[1:], budget, facts)
    else:
        leaves.extend(reset_lane(envs[i], task, index, i)[0] for i in range(1, 4))
        partial = rollout(student, leaves, budget)
    unique = list(unique_turns([lane.turns for lane in leaves], fork))
    generated = budget.used - start
    if generated != sum(len(turn.raw) for turn, _ in unique) + sum(partial):
        raise RuntimeError('Unique forest token ledger mismatch')
    complete = len(leaves) == 4 and all(lane.complete for lane in leaves)
    return leaves, unique, complete, dict(
        generated_tokens=generated, partial_response_tokens=sum(partial), complete_leaves=sum(
            lane.complete for lane in leaves), fork=fork if teacher is not None else None,
        candidates=candidates, student_action=trunk.turns[fork].command if teacher and trunk.turns else None,
        fork_mask_tokens=student.tokenizer.convert_ids_to_tokens(
            [trunk.turns[fork].raw[i] for i in trunk.turns[fork].action]) if teacher and trunk.turns else [],
    )



def gradient_norm(parts):
    return float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p) for p in parts])))


def optimize(student, teacher, unique, rewards, optimizer, previous_weight, apply=True):
    parameters = student.parameters
    rl_grad = [torch.zeros_like(p) for p in parameters]
    opd_grad = [torch.zeros_like(p) for p in parameters] if teacher is not None else []
    rl_rows = sum(len(t.action) for t, leaf in unique if leaf is not None)
    opd_rows = sum(len(t.action) for t, _ in unique) if teacher is not None else 0
    advantages = [r - statistics.mean(rewards) for r in rewards]
    rl_loss = torch.zeros((), device='cuda')
    opd_loss = torch.zeros_like(rl_loss)
    student.model.train()
    for turn, leaf in unique:
        rows = turn.action
        advantage = advantages[leaf] if leaf is not None else 0
        if not rows or not (advantage or teacher is not None):
            continue
        if teacher is not None:
            with torch.no_grad():
                q_hidden = teacher.hidden(turn.privileged, turn.raw, rows)
        hidden = student.hidden(turn.blind, turn.raw, rows)
        rl_term, opd_term = None, None
        for start in range(0, len(rows), ROWS):
            selection = slice(start, start + ROWS)
            logp = torch.log_softmax(student.project(hidden[selection]) / TEMPERATURE, dim=-1)
            if advantage:
                ids = torch.tensor([turn.raw[i] for i in rows[selection]], device='cuda')[:, None]
                old = torch.tensor([turn.old[i] for i in rows[selection]], device='cuda')
                ratio = (logp.gather(-1, ids).flatten() - old).exp()
                value = -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).sum() / rl_rows
                rl_term = value if rl_term is None else rl_term + value
            if teacher is not None:
                with torch.no_grad():
                    logq = torch.log_softmax(teacher.project(q_hidden[selection]) / TEMPERATURE, dim=-1)
                value = (logp.exp() * (logp - logq)).sum() / opd_rows
                opd_term = value if opd_term is None else opd_term + value
        for loss, grads, total, retain in ((rl_term, rl_grad, rl_loss, opd_term is not None),
                                           (opd_term, opd_grad, opd_loss, False)):
            if loss is not None:
                total.add_(loss.detach())
                for dst, gradient in zip(grads, torch.autograd.grad(loss, parameters, retain_graph=retain)):
                    dst.add_(gradient.detach())
    student.model.eval()
    r = gradient_norm(rl_grad)
    d = gradient_norm(opd_grad) if opd_grad else 0.0
    if not all(map(math.isfinite, (r, d, float(rl_loss), float(opd_loss)))):
        raise RuntimeError('Nonfinite loss or component gradient')
    weight = grad_weight(r, d, previous_weight)
    ratio = weight * d / r if r and d else None
    cosine = None
    if r and d:
        dot = torch.stack([torch.dot(a.flatten(), b.flatten()) for a, b in zip(rl_grad, opd_grad)]).sum()
        cosine = float(dot) / (r * d)
    preclip, postclip, changed = 0.0, 0.0, False
    if apply and (r or d):
        for i, (p, grad) in enumerate(zip(parameters, rl_grad)):
            p.grad = grad.add_(opd_grad[i], alpha=weight) if d else grad
        preclip = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
        postclip = gradient_norm([p.grad for p in parameters])
        # A full LoRA snapshot for the gate detects a real optimizer update.
        before = [p.detach().clone() for p in parameters]
        optimizer.step()
        changed = bool(torch.stack([(p.detach() != old).any() for p, old in zip(parameters, before)]).any())
        optimizer.zero_grad(set_to_none=True)
    return weight, dict(rl_grad_norm=r, opd_grad_norm=d, opd_weight=weight, grad_ratio=ratio,
                        gradient_cosine=cosine, preclip_grad_norm=preclip, postclip_grad_norm=postclip,
                        grpo_loss=float(rl_loss), opd_loss=float(opd_loss), grpo_rows=rl_rows,
                        opd_rows=opd_rows, changed=changed, parseable=sum(bool(t.action) for t, _ in unique),
                        turns=len(unique), forbidden_rows=sum(t.forbidden_rows for t, _ in unique),
                        K=sum(r == 1 for r in rewards),
                        reward_variance=statistics.pvariance(rewards))


def outcomes(lanes):
    scores = [lane.current.score for lane in lanes]
    return dict(raw_scores=scores, rewards=[max(0.0, s) / 100.0 for s in scores],
                negative_terminations=sum(l.current.done and l.current.score < 0 for l in lanes),
                completion_rate=sum(s == 100 for s in scores) / len(lanes),
                hit_turn_50_rate=sum(len(l.turns) == LIMIT for l in lanes) / len(lanes))


def evaluate(student, tasks, root, arm, split, budget):
    path = root / ('val_curve.jsonl' if split == 'dev_curve' else 'eval_final.jsonl')
    for index, task in enumerate(tasks):
        started = time.monotonic()
        with ExitStack() as stack:
            lane, _ = reset_lane(open_game(stack), task, index, 0)
            rollout(student, [lane], None, greedy=True)
        row = dict(arm=arm, split=split, task=task, train_gen_tokens=budget, turns=len(lane.turns),
                   eval_gen_tokens=sum(len(t.raw) for t in lane.turns), seconds=time.monotonic() - started,
                   **outcomes([lane]))
        append_json(path, row)
        heartbeat(root, 'eval', arm=arm, split=split, task=task, train_gen_tokens=budget,
                  eval_tasks_done=index + 1, eval_tasks_total=len(tasks))


def tokenizer_for(student_path, teacher_path, canonical_teacher_path):
    from transformers import AutoTokenizer

    student = AutoTokenizer.from_pretrained(student_path, local_files_only=True)
    teacher = AutoTokenizer.from_pretrained(teacher_path, local_files_only=True)
    canonical = AutoTokenizer.from_pretrained(canonical_teacher_path, local_files_only=True)
    if student.get_vocab() != teacher.get_vocab() or student.get_vocab() != canonical.get_vocab():
        raise RuntimeError('Teacher token IDs differ from the official student')
    if (canonical.special_tokens_map != student.special_tokens_map or
            canonical.chat_template != student.chat_template or
            canonical.all_special_ids != student.all_special_ids or
            canonical.pad_token_id != student.pad_token_id or canonical.eos_token_id != student.eos_token_id):
        raise RuntimeError('Official Qwen3 tokenizers differ in special tokens or chat template')
    if teacher.eos_token_id != student.eos_token_id:
        raise RuntimeError('Quantized teacher EOS differs from the official student')
    # Both policies use the official Qwen tokenizer and template after the ID check.
    # The NF4 publisher supplies custom chat and padding metadata for the same token IDs.
    return student, dict(token_ids=len(student.get_vocab()), model_vocab=151936, canonical_identity=True,
                         eos_id=student.eos_token_id, runtime_pad_id=student.pad_token_id,
                         publisher_pad_id=teacher.pad_token_id,
                         publisher_chat_template_matches=teacher.chat_template == student.chat_template,
                         runtime_chat_template_sha256=hashlib.sha256(student.chat_template.encode()).hexdigest())


def preflight(student, teacher, root, manifest, tokenizer_audit):
    from scienceworld import ScienceWorldEnv

    started = time.monotonic()
    env = ScienceWorldEnv()
    try:
        lane, facts = reset_lane(env, manifest['train'][0], 0, 0, privileged=True)
        blind, private = prompts(student.tokenizer, lane, facts)
        commands = [c for c in lane.current.legal if len(c) > 8][:3]
        if len(commands) < 2:
            raise RuntimeError('Insufficient legal actions for non-flat Action-JSD probe')
        records, turns, norm_errors = [], [], []
        for command in commands:
            raw = student.tokenizer.encode(f'Thought: I can examine the scene.\nAction: {command}',
                                           add_special_tokens=False) + [student.tokenizer.eos_token_id]
            text, masks, _ = response_masks(student.tokenizer, raw, student.eos, action_span)
            if audit_action_rows(student.tokenizer, raw, student.eos, text, masks):
                raise RuntimeError('Preflight Action mask includes forbidden rows')
            rows = masks['Action']
            if not rows:
                raise RuntimeError('Preflight command is missing Action rows')
            with torch.no_grad():
                p, q = log_distributions(student.project(student.hidden(blind, raw, rows[:ROWS])),
                                         teacher.project(teacher.hidden(private, raw, rows[:ROWS])))
                for lp in (p, q):
                    if not bool(lp.isfinite().all()):
                        raise RuntimeError('Nonfinite full-vocabulary log_softmax')
                    norm_errors.append(float((lp.exp().sum(-1) - 1).abs().max()))
                turn = Turn(blind, private, raw, [0.0] * len(raw), rows, command, lane.current, lane.current)
                records.append(score_turn(student, teacher, turn)['D_t'])
                turns.append(turn)
        if max(norm_errors) >= 1e-4 or max(records) - min(records) <= 1e-6:
            raise RuntimeError(f'Invalid full-vocab probe: norm_errors={norm_errors}, Action-JSD={records}')
        _, dry = optimize(student, teacher, [(turns[0], 0)], [0, 0, 0, 0], None, 1.0, apply=False)
        if dry['opd_grad_norm'] <= 0:
            raise RuntimeError('Dry backward produced zero Action-OPD gradient')
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        peak = torch.cuda.max_memory_reserved()
        allocated = torch.cuda.max_memory_allocated()
        headroom = min(free, total - peak - max(0, total - free - torch.cuda.memory_reserved()))
        result = dict(status='passed' if headroom >= 6 * GIB else 'failed', duration_seconds=time.monotonic() - started,
                      cuda_memory_total_bytes=total, cuda_memory_peak_reserved_bytes=peak,
                      cuda_memory_peak_allocated_bytes=allocated, cuda_headroom_bytes=headroom,
                      zero_cpu_disk_offload=True, prob_norm_max_error=max(norm_errors), action_jsd=records,
                      dry_backward_opd_grad_norm=dry['opd_grad_norm'], tokenizer=tokenizer_audit)
        atomic_json(root / 'preflight.json', result)
        if result['status'] != 'passed':
            raise RuntimeError(f'GPU headroom below 6 GiB: {headroom / GIB:.2f} GiB')
        return result
    finally:
        close_game(env)


def train_arm(student, teacher, root, arm, manifest):
    budget = Budget(on_curve=lambda: evaluate(student, manifest['dev_curve'], root,
                                              arm, 'dev_curve', 80_000))
    optimizer = torch.optim.AdamW(student.parameters, lr=1e-5, weight_decay=0.0)
    weight, gate = 1.0, []
    started = time.monotonic()
    for index in range(BUDGET):
        task = manifest['train'][index % len(manifest['train'])]
        heartbeat(root, 'forest', arm=arm, forest=index + 1, task=task, train_gen_tokens=budget.used)
        forest_start = time.monotonic()
        with torch.no_grad(), ExitStack() as stack:
            envs = [open_game(stack) for _ in range(4)]
            leaves, unique, complete, ledger = forest(student, teacher, envs, task, index, budget)
        row = dict(arm=arm, task=task, forest=index + 1, train_gen_tokens=budget.used,
                   complete=complete, sample_seconds=time.monotonic() - forest_start, **ledger)
        if complete:
            row.update(outcomes(leaves))
            weight, stats = optimize(student, teacher, unique, row['rewards'], optimizer, weight)
            row.update(stats)
        row.update(seconds=time.monotonic() - forest_start, cumulative_seconds=time.monotonic() - started)
        append_json(root / 'train_ledger.jsonl', row)
        heartbeat(root, 'forest_done', arm=arm, forest=index + 1, train_gen_tokens=budget.used, complete=complete)
        if teacher is not None and len(gate) < 8:
            if complete:
                gate.append(row)
            reason = gate_failure(gate, budget.used)
            if reason or len(gate) == 8:
                atomic_json(root / 'update8_gate.json', dict(status='failed' if reason else 'passed',
                            reason=reason, complete_updates=len(gate), train_gen_tokens=budget.used,
                            last_forest=row))
            if reason:
                raise RuntimeError(f'Update-8 gate failed: {reason}')
        if not budget.remaining:
            break
    student.model.save_pretrained(root / arm / 'adapter')
    for name in ('dev_final', 'test_final'):
        evaluate(student, manifest[name], root, arm, name, budget.used)
    heartbeat(root, 'arm_done', arm=arm, train_gen_tokens=budget.used)


class StopRequested(SystemExit):
    pass


def stop_requested(signum, _frame):
    raise StopRequested(128 + signum)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('manifest', 'preflight', 'run'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--student', type=Path)
    parser.add_argument('--teacher', type=Path)
    parser.add_argument('--official-teacher-tokenizer', type=Path)
    a = parser.parse_args()
    if a.mode == 'manifest':
        print(freeze_manifest(a.manifest), flush=True)
        return
    if not all((a.run_dir, a.student, a.teacher, a.official_teacher_tokenizer)):
        parser.error('preflight and run require a run directory, both models, and the official teacher tokenizer')
    global torch
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible GPU is required')
    root = a.run_dir
    root.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)
    try:
        manifest = json.loads(a.manifest.read_bytes())
        if a.mode == 'run':
            if (root / 'train_ledger.jsonl').exists():
                raise RuntimeError('Refusing to overwrite or resume a prior run')
            if json.loads((root / 'preflight.json').read_text())['status'] != 'passed':
                raise RuntimeError('A passed preflight is required')
        heartbeat(root, f'{a.mode}_loading_models', manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest())
        torch.cuda.reset_peak_memory_stats()
        tokenizer, audit = tokenizer_for(a.student, a.teacher, a.official_teacher_tokenizer)
        student = Policy(a.student, tokenizer, student=True)
        teacher = Policy(a.teacher, tokenizer)
        if not getattr(teacher.base, 'is_loaded_in_4bit', False):
            raise RuntimeError('Teacher did not load in 4-bit mode')
        if teacher.eos != student.eos:
            raise RuntimeError('Teacher and student generation EOS sets differ')
        if a.mode == 'preflight':
            result = preflight(student, teacher, root, manifest, audit)
            heartbeat(root, 'preflight_done', **result)
            return
        initial = [p.detach().cpu().clone() for p in student.parameters]
        student.model.save_pretrained(root / 'initial_adapter')
        evaluate(student, manifest['dev_curve'], root, 'shared_initial', 'dev_curve', 0)
        train_arm(student, teacher, root, TREATMENT, manifest)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        with torch.no_grad():
            for p, initial_value in zip(student.parameters, initial):
                p.copy_(initial_value)
        if not all(torch.equal(p.detach().cpu(), initial_value) for p, initial_value in zip(student.parameters, initial)):
            raise RuntimeError('Control reset differs from initial LoRA weights')
        heartbeat(root, 'teacher_released', cuda_free_bytes=torch.cuda.mem_get_info()[0])
        train_arm(student, None, root, CONTROL, manifest)
        heartbeat(root, 'complete', arms=list(ARMS))
    except StopRequested as err:
        heartbeat(root, 'stopped', exit_code=err.code)
        raise
    except Exception as err:
        atomic_json(root / 'failure.json', dict(error=str(err), traceback=traceback.format_exc(), retry=False))
        heartbeat(root, 'failed', error=str(err))
        raise


if __name__ == '__main__':
    main()
