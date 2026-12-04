"""Batched ALFWorld forests with exact shared-prefix replay and token accounting."""
from contextlib import ExitStack
from dataclasses import dataclass, field
import time

from w2s.agentic.env_adapter import ActionNormalizer, AlfworldAdapter
from w2s.agentic_v4_opd.causal_memory import student_messages, template_ids, truncate_student_public
from w2s.agentic_v4_opd.protocol import Config
from w2s.agentic_v5_stage0.roster import verify_game
from w2s.agentic_v4_opd.models import action_span
from .masks import response_masks
from .protocol import SEED, h, require
from .models import MAX_BATCH, MAX_PROMPT, MAX_RESPONSE


@dataclass
class Lane:
    env: object
    seed_key: tuple
    record: object
    history: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def public(self, tokenizer):
        return truncate_student_public(dict(t=self.record.t, goal=self.env.goal,
            obs=self.record.obs, admissible=list(self.record.admissible), history_messages=self.history),
            tokenizer, MAX_PROMPT)

    def advance(self, model, prompt, raw, logps, complete):
        text, masks, audit = response_masks(model.tokenizer, raw, model.eos, action_span)
        parsed = ActionNormalizer().normalize(text, self.record.admissible)
        span = action_span(text)
        action = parsed.action if parsed.valid else (text[slice(*span)] if span else '__invalid_action__')
        prev = self.record
        if complete:
            self.record = self.env.step(action)
            require(self.record.raw_env_done == self.env._won, 'raw_env_done/won mismatch')
            self.history.extend([dict(role='assistant', content=text), dict(role='user', content=self.record.obs)])
        self.events.append(dict(t=prev.t, prompt_ids=prompt, prompt_sha=h('prompt', prompt), env_digest=prev.digest,
            raw_ids=raw, behavior_logprobs=logps, masks=masks, strict=audit['strict_format'], valid=parsed.valid,
            mask_audit=audit, command=action, next_state_hash=self.record.digest if complete else None,
            raw_done=self.record.raw_env_done if complete else None,
            won=int(self.env._won) if complete else None, complete=complete,
            truncated=len(raw) == MAX_RESPONSE and raw[-1] not in model.eos,
            invalid_action=action not in prev.admissible or 'nothing happens' in self.record.obs.lower()))


def open_lane(stack, task, root, key, *, seed=SEED, checked=False):
    if not checked:
        verify_game(task, root)
    env = AlfworldAdapter(task['game_file'], seed=seed, max_steps=50, protocol='v2', max_active_envs=MAX_BATCH)
    stack.callback(env.close)
    record = env.reset()
    require(not record.done and not env._won, 'terminal root')
    return Lane(env, key, record)


def prompts_for(model, lanes):
    return [template_ids(model.tokenizer, student_messages(lane.public(model.tokenizer))) for lane in lanes]


def step(model, lanes, *, budget=None, greedy=False):
    prompts = prompts_for(model, lanes)
    res = model.decode(prompts, [(*lane.seed_key, lane.record.t) for lane in lanes], greedy=greedy, budget=budget)
    for lane, prompt, (raw, logps, complete) in zip(lanes, prompts, res):
        if raw:
            lane.advance(model, prompt, raw, logps, complete)


def outcome(lane):
    if not lane.record.done:
        return None
    require(lane.record.raw_env_done == lane.env._won and (lane.record.raw_env_done or lane.record.t == 50),
            'leaf terminal integrity')
    return dict(won=int(lane.env._won), raw_done=lane.record.raw_env_done,
                L_stop=lane.record.local_step_limit_reached, steps=lane.record.t)


def forest_batch(model, tasks, root, *, budget=None, stop=lambda: None):
    require(0 < len(tasks) <= 4, 'forest batch size')
    before = budget.generated if budget is not None else None
    with ExitStack() as stack:
        trunks = [open_lane(stack, task, root, (task['task_id'], index, 'prefix')) for index, task in tasks]
        for depth in range(6):
            ready = [lane for (_, task), lane in zip(tasks, trunks) if task['depth'] > depth and not lane.record.done]
            if ready and (budget is None or budget.remaining):
                stop()
                step(model, ready, budget=budget)
        forests, leaves = [], []
        for (index, task), trunk in zip(tasks, trunks):
            prefix = trunk.events
            terminal = outcome(trunk)
            group = []
            if terminal is not None:
                group = [trunk] * 4
            elif trunk.record.t == task['depth'] and (budget is None or budget.remaining):
                for j in range(4):
                    key = (task['task_id'], index, 'suffix', j)
                    if j == 0:
                        lane = Lane(trunk.env, key, trunk.record, list(trunk.history))
                    else:
                        lane = open_lane(stack, task, root, key, checked=True)
                        require(lane.record.digest == (prefix[0]['env_digest'] if prefix else trunk.record.digest),
                                'root replay mismatch')
                        if prefix:
                            chain = [prefix[0]['env_digest']] + [e['next_state_hash'] for e in prefix]
                            lane.record = lane.env.replay([e['command'] for e in prefix], chain)[-1]
                        lane.history = list(trunk.history)
                        require(lane.record.digest == trunk.record.digest, 'fork replay mismatch')
                    group.append(lane)
                leaves.extend(group)
            forests.append((task, prefix, terminal, group))
        while leaves and (budget is None or budget.remaining):
            stop()
            step(model, leaves, budget=budget)
            leaves = [lane for lane in leaves if not lane.record.done]
        result = []
        for task, prefix, terminal, group in forests:
            events = [([] if terminal is not None else lane.events) for lane in group]
            tails = [outcome(lane) for lane in group]
            complete = len(tails) == 4 and all(x is not None for x in tails)
            tokens = sum(len(e['raw_ids']) for e in prefix) + sum(len(e['raw_ids']) for leaf in events for e in leaf)
            divergences = [k for k, sibling in enumerate(zip(*events)) if len({e['command'] for e in sibling}) > 1]
            k_div = divergences[0] if divergences else None
            result.append(dict(task={k: task[k] for k in ('task_id', 'task_type', 'scene_group', 'template', 'depth')},
                prefix=prefix, suffixes=events, terminals=tails, complete=complete, tokens=tokens, k_div=k_div,
                first_divergent_step=task['depth'] + k_div if k_div is not None else None))
        if budget is not None:
            require(budget.generated - before == sum(r['tokens'] for r in result), 'unique generated token conservation')
        return result


def greedy_batch(model, tasks, root, *, stop=lambda: None, audit=False):
    require(len(tasks) == 1, 'official greedy evaluation requires one unpadded sequence')
    with ExitStack() as stack:
        cfg = Config()
        lanes = [open_lane(stack, task, root, (task['task_id'], 'eval'), seed=cfg.data_seed) for task in tasks]
        active = lanes
        started = time.perf_counter()
        if audit:
            from w2s.agentic_v4_opd.models import TokenLedger, greedy_action_step
            prompts = prompts_for(model, lanes)
            outputs = model.decode(prompts, [lane.seed_key for lane in lanes], greedy=True)
            for lane, prompt, (raw, _, complete) in zip(lanes, prompts, outputs):
                reference = greedy_action_step(model.model, model.tokenizer, lane.public(model.tokenizer),
                                               str(lane.seed_key), TokenLedger(), cfg)
                require(complete and reference.prompt_ids == prompt and reference.raw_token_ids == raw,
                        'V4.1 greedy/prompt parity')
        while active:
            stop()
            step(model, active, greedy=True)
            active = [lane for lane in active if not lane.record.done]
        return [dict(task_id=task['task_id'], task_type=task['task_type'], **outcome(lane),
                     resp_tokens=sum(len(e['raw_ids']) for e in lane.events),
                     action_tokens=sum(len(e['masks']['Action']) for e in lane.events),
                     invalid_actions=sum(e['invalid_action'] for e in lane.events),
                     truncations=sum(e['truncated'] for e in lane.events),
                     root_prompt_sha=lane.events[0]['prompt_sha'])
                for task, lane in zip(tasks, lanes)], time.perf_counter() - started
