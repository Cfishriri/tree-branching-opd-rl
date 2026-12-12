"""Resident two-arm student with one update per complete four-leaf forest."""
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
import json
from shutil import copyfile
import math
import os
from statistics import pvariance
import time
import warnings

import torch
import torch.nn.functional as F

from colab import alfworld_disagreement_opd as base
from scripts.scienceworld_rented_a800_2arm import SYSTEM as SCIENCE_SYSTEM, legal_text
from w2s.musique_frontier_pi.data import dump, file_sha, read
from w2s.unified_disagreement_opd.train import SEARCH_SYSTEM, reset_lane

from .action import parse_action
from .benchmarks import load, load_alfworld_full
from .ipc import CONTEXT, Client, ROWS
from .model import STUDENT, token_contract
from .optimization import TURN_MICRO_BATCH, gate_error, gate_hard_error, optimize

SEED, BUDGET = 20261207, 160_000
ARMS = ('adopd_grpo', 'root_grpo')
DEPTH = {'alfworld': 8, 'scienceworld': 12, 'musique': 7}
EVAL_BATCH_SIZE = 16
TRAIN_BATCH_SIZE = {'alfworld': 2, 'scienceworld': 2, 'musique': 8}
REPLAY_MISMATCHES = ('Non-deterministic prefix', 'Non-deterministic reset', 'Blind prompt changed')


class Student(base.Policy):
    def __init__(self, name, contract, *, seed=SEED):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        if torch.cuda.device_count() != 1:
            raise RuntimeError('Student must see exactly one GPU')
        self.tokenizer, fingerprint = token_contract(STUDENT)
        if fingerprint != contract['tokenizer_sha']:
            raise ValueError('Student tokenizer differs from staging')
        self.base = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map={'': 0}, local_files_only=True)
        self.base.requires_grad_(False)
        self.seed = seed
        torch.manual_seed(seed)
        self.model = get_peft_model(self.base, LoraConfig(task_type='CAUSAL_LM', r=16,
            lora_alpha=32, lora_dropout=0., target_modules=['q_proj', 'v_proj']))
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.eval()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.weight = self.base.get_output_embeddings().weight.detach().float()
        eos = self.base.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.pad = self.tokenizer.pad_token_id
        self.name = name
        self.temperature = 1.0 if name == 'musique' else .8
        self.system = {'scienceworld': SCIENCE_SYSTEM, 'musique': SEARCH_SYSTEM}.get(name, base.SYSTEM)

    def project(self, hidden):
        if len(hidden) > ROWS:
            return torch.cat([F.linear(block.float(), self.weight) for block in hidden.split(ROWS)])
        return F.linear(hidden.float(), self.weight)

    def hidden_batch(self, turns):
        sequences = [t.blind + t.raw[:t.rows[-1]] for t in turns]
        width = max(map(len, sequences))
        device = self.weight.device
        ids = torch.tensor([s + [self.pad] * (width - len(s)) for s in sequences], device=device)
        mask = torch.arange(width, device=device)[None, :] < torch.tensor(
            [len(s) for s in sequences], device=device)[:, None]
        positions = mask.long().cumsum(-1).sub(1).clamp_min(0).masked_fill(~mask, 0)
        hidden = self.base.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                 use_cache=False).last_hidden_state
        return [hidden[i, [len(t.blind) - 1 + row for row in t.rows]] for i, t in enumerate(turns)]

    @torch.inference_mode()
    def decode(self, *args):
        return super().decode(*args)

    def contexts(self, lane, facts):
        root = lane.initial.observation
        current = ''
        if not lane.search:
            heading = 'Current observation: ' + lane.current.observation + '\nLegal commands:\n'
            commands = legal_text(lane.current.legal)
            current = heading + commands

        def public_turn(turn):
            command = turn.command
            if lane.search:
                tag, payload = command
                command = f'<{tag}>{payload}</{tag}>'
            return f'{command}\n{turn.following.observation}'

        history = [public_turn(t) for t in lane.turns]
        # The latest search observation and the root question stay in both contexts.
        if lane.search and history:
            current = history.pop()

        def render(text):
            return self.tokenizer.apply_chat_template([dict(role='system', content=self.system),
                dict(role='user', content=text)], tokenize=True, return_dict=False,
                add_generation_prompt=True, enable_thinking=False)

        def pack(public, cut, legal_truncated=False):
            blind = render(public)
            if len(blind) + lane.token_limit + 768 > CONTEXT:
                return None
            privileged = render(public + '\n\nTraining-only initial evidence:\n' + '\n'.join(facts)) if facts else blind
            if len(privileged) + lane.token_limit > CONTEXT:
                raise RuntimeError('Privileged evidence exceeds context after public history cropping')
            return blind, privileged, cut, legal_truncated

        for cut in range(len(history) + 1):
            packed = pack('\n\n'.join([root, *history[cut:], current]), cut)
            if packed is not None:
                return packed
        if self.name == 'scienceworld' and not lane.search:
            lines = commands.splitlines()
            prefix = root + '\n\n' + heading
            packed = pack(prefix, len(history), legal_truncated=True)
            if packed is not None:
                lo, hi = 1, len(lines) - 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    candidate = pack(prefix + '\n'.join(lines[:mid]), len(history), legal_truncated=True)
                    if candidate is None:
                        hi = mid - 1
                    else:
                        packed = candidate
                        lo = mid + 1
                return packed
        raise RuntimeError(f'Required public context exceeds the shared {CONTEXT}-token limit')


@dataclass
class Turn:
    blind: list
    privileged: list
    raw: list
    old: list
    rows: tuple
    valid: bool
    command: object
    following: object
    forest: int
    identifier: int
    cropped: int
    legal_truncated: bool
    has_facts: bool = False
    is_teacher_intervention: bool = False
    intervention_contrast: float = 0.0


def stop(run):
    if (run / 'STOP').exists():
        raise InterruptedError('STOP')


def lane_for(bench, stack, task, index, leaf, *, privilege=False, trunk=None, fork=0, greedy=False, seed=SEED):
    game = bench.game()
    stack.callback(game.close)
    lane, facts = reset_lane(game, task, seed, None if greedy else base.keyed_seed(seed, index, leaf),
                             bench.search, privilege=privilege, trunk=trunk, fork=fork)
    lane.leaf = leaf
    lane.forest = index
    lane.facts = trunk.facts if trunk is not None else facts
    return lane


def rollout(run, policy, lanes, budget=None, *, greedy=False):
    tails = {}
    while lanes and (budget is None or budget.remaining):
        stop(run)
        contexts = [policy.contexts(lane, lane.facts) for lane in lanes]
        for lane, (blind, privileged, cropped, legal_truncated), (raw, old, complete) in zip(
                lanes, contexts, policy.decode([c[0] for c in contexts], lanes, budget, greedy)):
            if not complete:
                if raw:
                    tails.setdefault(lane.forest, []).append(dict(leaf=lane.leaf, turn=len(lane.turns), raw=raw))
                continue
            action = parse_action(policy.tokenizer, raw, policy.eos, benchmark=policy.name,
                                  legal=lane.current.legal, calls=getattr(lane.game, 'calls', 0))
            lane.current = lane.game.step(action.command)
            lane.tokens += len(raw)
            lane.turns.append(Turn(blind, privileged, raw, old, action.rows, action.valid, action.command,
                                   lane.current, lane.forest, lane.leaf * 50 + len(lane.turns), cropped,
                                   legal_truncated, bool(lane.facts)))
        lanes = [lane for lane in lanes if not lane.complete]
    return tails


def remote_teacher(run, contract, name, *, privileged=True, teacher_run=None, client_name=None):
    client = Client((teacher_run or run) / 'ipc' / 't.sock', contract, client_name or name)

    def query(turn, temperature):
        if not privileged:
            assert turn.privileged == turn.blind, 'Public-only teacher prompt must equal the blind prompt'
            if turn.has_facts:
                raise AssertionError('Public-only teacher received a turn marked with privileged facts')
        for rows, q, metrics in client.request('forward', turn.forest, turn.identifier,
                prompt=turn.privileged, raw=turn.raw, rows=list(turn.rows), temperature=temperature):
            started = time.monotonic()
            target = torch.from_numpy(q).to('cuda')
            base.append_log(run / name / 'teacher_ipc.jsonl', dict(forest=turn.forest, turn=turn.identifier,
                temperature=temperature, rows=len(rows), h2d_s=time.monotonic() - started, **metrics))
            yield rows, target

    return client, query


def local_frozen_self_teacher(policy):
    return _local_self_teacher(policy, freeze_adapter=True)


def local_dynamic_self_teacher(policy):
    return _local_self_teacher(policy, freeze_adapter=False)


def _local_self_teacher(policy, *, freeze_adapter):
    def query(turn, temperature):
        if turn.has_facts and turn.privileged == turn.blind:
            raise ValueError('Teacher prompt is missing privileged evidence')
        if not turn.rows:
            return
        was_training = policy.model.training
        try:
            policy.model.eval()
            with torch.inference_mode(), (policy.model.disable_adapter() if freeze_adapter else nullcontext()):
                hidden = policy.hidden(turn.privileged, turn.raw, list(turn.rows))
                targets = [(turn.rows[off:off + ROWS],
                            (policy.project(hidden[off:off + ROWS]) / temperature).log_softmax(-1))
                           for off in range(0, len(turn.rows), ROWS)]
        finally:
            policy.model.train(was_training)
        # Gradient checkpointing saves the target as an input during training.
        for rows, target in targets:
            yield rows, target if torch.is_inference_mode_enabled() else target.clone()

    return query


@torch.inference_mode()
def score_turn(policy, teacher, turn):
    hidden = policy.hidden(turn.blind, turn.raw, list(turn.rows))
    kl, jsd, llr = [], [], []
    off = 0
    for rows, q in teacher(turn, .8):
        p = (policy.project(hidden[off:off + len(rows)]) / .8).log_softmax(-1)
        m = torch.logaddexp(p, q) - math.log(2)
        j = .5 * ((p.exp() * (p - m)).sum(-1) + (q.exp() * (q - m)).sum(-1))
        jsd.extend(j.clamp_min(0).tolist())
        kl.extend((p.exp() * (p - q)).sum(-1).clamp_min(0).tolist())
        llr.extend((p - q)[range(len(rows)), [turn.raw[row] for row in rows]].tolist())
        off += len(rows)
    average = lambda xs: sum(xs) / len(xs)
    result = dict(disagreement=average(list(map(math.log1p, jsd))), raw_jsd=average(jsd),
                  log1p_kl=average(list(map(math.log1p, kl))), action_seq_llr=abs(average(llr)))
    if not all(map(math.isfinite, result.values())):
        raise RuntimeError('Nonfinite fork score')
    mask = [turn.raw[i] for i in turn.rows]
    return dict(**result, turn=turn.identifier, executed=turn.command, mask_ids=mask,
                mask_pieces=policy.tokenizer.convert_ids_to_tokens(mask))


def forests(run, policy, bench, tasks, start, budget, teacher, *, privileged=True, fork_mode='disagreement',
            seed=SEED, max_turns=None, intervene=None):
    use_facts = privileged and teacher is not None
    with ExitStack() as stack:
        if fork_mode == 'root':
            groups = []
            for index, task in enumerate(tasks, start):
                lanes = [lane_for(bench, stack, task, index, leaf, privilege=use_facts, seed=seed)
                         for leaf in range(4)]
                for lane in lanes:
                    if max_turns is not None:
                        lane.max_turns = max_turns
                groups.append(lanes)
            tails = rollout(run, policy, [lane for group in groups for lane in group if not lane.complete], budget)
            return [(0, [], group, tails.get(group[0].forest, []), None) for group in groups]
        trunks = [lane_for(bench, stack, task, index, 0, privilege=use_facts, seed=seed)
                  for index, task in enumerate(tasks, start)]
        for lane in trunks:
            if max_turns is not None:
                lane.max_turns = max_turns
        tails = {}
        if teacher:
            tails = rollout(run, policy, trunks, budget)
            if not budget.remaining:
                return [(0, [], [trunk], tails.get(trunk.forest, []), None) for trunk in trunks]
        groups, active = [], []
        for task, trunk in zip(tasks, trunks):
            candidates = []
            if teacher:
                candidates = [score_turn(policy, teacher, t) for t in trunk.turns[:DEPTH[bench.name]] if t.rows]
            fork = base.select_turn(candidates)
            mismatch_reason = None
            try:
                with ExitStack() as replay:
                    siblings = [lane_for(bench, replay, task, trunk.forest, leaf, trunk=trunk if teacher else None,
                                         fork=fork, seed=seed) for leaf in range(1, 4)]
                    if teacher:
                        for lane in siblings:
                            if not lane.complete and policy.contexts(lane, lane.facts)[0] != trunk.turns[fork].blind:
                                raise RuntimeError('Blind prompt changed at replay fork')
                            for i in range(fork):
                                prefix = lane.turns[:i]
                                before = replace(lane, turns=prefix, current=prefix[-1].following if prefix else lane.initial,
                                                 tokens=sum(len(t.raw) for t in prefix))
                                if policy.contexts(before, lane.facts)[0] != lane.turns[i].blind:
                                    raise RuntimeError('Blind prompt changed in replay prefix')
                    stack.enter_context(replay.pop_all())
            except RuntimeError as exc:
                if not teacher or bench.name != 'scienceworld' or not str(exc).startswith(REPLAY_MISMATCHES):
                    raise
                fork, mismatch_reason = 0, str(exc)
                siblings = [lane_for(bench, stack, task, trunk.forest, leaf, privilege=use_facts, seed=seed)
                            for leaf in range(1, 4)]
            for lane in siblings:
                if max_turns is not None:
                    lane.max_turns = max_turns
            if intervene is not None and candidates:
                intervene(trunk, siblings, fork)
            leaves = [trunk, *siblings]
            groups.append((fork, candidates, leaves, mismatch_reason))
            active.extend(lane for lane in (siblings if teacher else leaves) if not lane.complete)
        tails = rollout(run, policy, active, budget)
        return [(fork, candidates, leaves, tails.get(leaves[0].forest, []), mismatch_reason)
                for fork, candidates, leaves, mismatch_reason in groups]


@torch.inference_mode()
def evaluate(run, policy, bench, path, tasks, mark, observed):
    for start in range(0, len(tasks), EVAL_BATCH_SIZE):
        batch = tasks[start:start + EVAL_BATCH_SIZE]
        with ExitStack() as stack:
            lanes = [lane_for(bench, stack, task, i, 0, greedy=True) for i, task in enumerate(batch, start)]
            rollout(run, policy, lanes, greedy=True)
            for task, lane in zip(batch, lanes):
                result = dict(task_id=task.task_id, family=task.kind, split=task.split, tokens=lane.tokens,
                    reward=lane.current.reward, won=lane.current.won, mark=mark, observed_tokens=observed)
                if bench.search:
                    command = lane.turns[-1].command
                    result['f1'] = lane.game.result(command[1] if command[0] == 'answer' else None)[1]
                if bench.name == 'scienceworld':
                    result['raw_score'] = lane.current.raw_score
                    result['legal_truncated'] = any(t.legal_truncated for t in lane.turns)
                base.append_log(path, result)


def eval_checkpoint(root, run, output, source, contract, checkpoint_sha):
    """Evaluate a trained ALFWorld adapter using only the frozen public final panel."""
    stop(run)
    path = source / 'adopd_grpo/checkpoint.pt'
    if file_sha(path) != checkpoint_sha:
        raise ValueError('OPSD checkpoint SHA256 mismatch')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint['state']
    if state['train_gen_tokens'] != BUDGET or not 0 < state['updated_at'] <= BUDGET:
        raise ValueError('OPSD checkpoint does not cover the frozen training budget')
    torch.set_float32_matmul_precision('highest')
    policy = Student('alfworld', contract)
    bench = load('alfworld', root, run, policy.tokenizer, SEED)
    panel = [task.task_id for task in bench.final]
    if len(panel) != 134 or len(set(panel)) != 134 or panel != read(source / 'panels.json')['final']:
        raise ValueError('ALFWorld final panel differs from the frozen OPSD panel')
    params = {name: param for name, param in policy.model.named_parameters() if param.requires_grad}
    adapter = checkpoint['adapter']
    if not params or params.keys() != adapter.keys() or any(
            param.shape != adapter[name].shape or param.dtype != torch.float32 or adapter[name].dtype != param.dtype
            for name, param in params.items()):
        raise ValueError('OPSD checkpoint adapter differs from the policy parameter contract')
    if all(torch.equal(param.detach().cpu().contiguous().view(torch.int32), adapter[name].contiguous().view(torch.int32))
           for name, param in params.items()):
        raise ValueError('OPSD checkpoint adapter is bit-identical to initialization')
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(adapter[name])
    del checkpoint, adapter
    stop(run)
    output.mkdir(exist_ok=False)
    final = output / 'final.jsonl'
    evaluate(run, policy, bench, final, bench.final, BUDGET, state['updated_at'])
    with final.open(encoding='utf-8') as lines:
        rows = [json.loads(line) for line in lines]
    if [row['task_id'] for row in rows] != panel or any(row['mark'] != BUDGET or
            row['observed_tokens'] != state['updated_at'] or type(row['won']) is not bool for row in rows):
        raise RuntimeError('Deferred blind evaluation rows do not match the frozen panel or checkpoint')
    won = sum(row['won'] for row in rows)
    dump(output / 'summary.json', dict(final_count=len(rows), won=won, win_rate=won / len(rows),
         checkpoint_sha256=checkpoint_sha, state=state, eval_batch_size=EVAL_BATCH_SIZE, retry=False))


@contextmanager
def file_lock(path):
    if path is None:
        yield
        return
    import fcntl

    with path.open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def heavy_phase(path):
    with file_lock(path):
        try:
            yield
        finally:
            if path is not None:
                torch.cuda.empty_cache()


def evaluate_panels(run, policy, bench, output, panels, mark, observed, heavy_lock_path):
    for split, tasks in panels.items():
        final = output / f'{split}_{mark // 1000}k.jsonl'
        temporary = final.with_suffix('.jsonl.part')
        temporary.unlink(missing_ok=True)
        with heavy_phase(heavy_lock_path):
            evaluate(run, policy, bench, temporary, tasks, mark, observed)
        temporary.replace(final)


def train(run, policy, bench, output, named, teacher, *, privileged=True, fork_mode='disagreement', seed=SEED,
          budget=BUDGET, milestones=(), panels=None, turn_micro_batch=TURN_MICRO_BATCH, heavy_lock_path=None,
          save_every_update=False, initial_eval=None, resume_from=None):
    optimizer = torch.optim.AdamW([p for _, p in named], lr=1e-5, weight_decay=0)
    marks = [80_000] if bench.name == 'scienceworld' else [40_000, 80_000, 120_000]
    if milestones and (not panels or milestones[-1] != budget or list(milestones) != sorted(set(milestones))):
        raise ValueError('Milestones must increase through the exact final budget and have evaluation panels')
    total_budget, previous, full, updates, tasks = budget, None, 0, 0, []
    treatment = teacher is not None
    batch_size = TRAIN_BATCH_SIZE[bench.name]
    complete_batches = 0
    gate_cases = dict(k_zero=0, equal_reward=0, dual_signal=0)
    updated_at, spent = 0, 0
    completed = []
    gate_warnings = []

    def warn(message):
        entry = dict(level='WARNING', message=message, tokens=spent, updates=updates)
        gate_warnings.append(entry)
        base.append_log(output / 'warnings.jsonl', entry)
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    def write_gate(error=None):
        base.atomic_write(output / 'update8.json', base.json_line(dict(pass_gate=error is None,
            forest=full, batches=complete_batches, updates=updates, tokens=spent, error=error,
            cases=gate_cases, warnings=gate_warnings,
            **(dict(resumed_from=str(resume_from)) if resume_from else {}))))

    if resume_from is not None:
        checkpoint = torch.load(resume_from / 'latest_checkpoint.pt', map_location='cpu', weights_only=True)
        restored = checkpoint['state']
        if restored['seed'] != seed or restored['arm'] != (ARMS[0] if treatment else ARMS[1]):
            raise ValueError('Resume seed or arm differs from the checkpoint')
        adapter = checkpoint['adapter']
        if set(adapter) != {name for name, _ in named} or any(
                adapter[name].shape != param.shape or param.dtype != torch.float32 or
                adapter[name].dtype != torch.float32 or not torch.isfinite(adapter[name]).all()
                for name, param in named):
            raise ValueError('Resume adapter differs from the FP32 LoRA parameter contract')
        with torch.no_grad():
            for name, param in named:
                param.copy_(adapter[name])
        optimizer.load_state_dict(checkpoint['optimizer'])
        spent, updates, full = (restored[key] for key in ('train_gen_tokens', 'updates', 'full_forests'))
        tasks = list(restored['task_ids'])
        updated_at, previous = restored['updated_at'], restored['previous_weight']
        completed = list(restored['completed_milestones'])
        complete_batches = restored['complete_batches']
        gate_cases = dict(restored['gate_cases'])
        if not 0 <= spent <= total_budget or completed != [m for m in milestones if m <= spent]:
            raise ValueError('Resume token count or completed milestones differ from the run budget')
        expected = [bench.train[i % len(bench.train)].task_id for i in range(len(tasks))]
        if tasks != expected:
            raise ValueError('Resume task stream differs from the training panel')
        with (resume_from / 'forests.jsonl').open(encoding='utf-8') as source, (
                output / 'forests.jsonl').open('x', encoding='utf-8') as target:
            for line in source:
                if json.loads(line)['tokens'] <= spent:
                    target.write(line)
        for mark in completed:
            copyfile(resume_from / f'checkpoint_{mark // 1000}k.pt', output / f'checkpoint_{mark // 1000}k.pt')
            for split in panels or {}:
                copyfile(resume_from / f'{split}_{mark // 1000}k.jsonl', output / f'{split}_{mark // 1000}k.jsonl')
        torch.random.set_rng_state(restored['rng_state']['cpu'])
        if restored['rng_state'].get('cuda') is not None:
            torch.cuda.set_rng_state(restored['rng_state']['cuda'])
        dump(output / 'resume.json', dict(resumed_from=str(resume_from), tokens=spent, updates=updates,
             full_forests=full, previous_weight=previous, completed_milestones=completed))
        if updates >= 8:
            historical = [json.loads(line) for line in (output / 'forests.jsonl').read_text(encoding='utf-8').splitlines()]
            delivered = [row for row in historical if row.get('updated')]
            if not delivered:
                raise ValueError('Resume checkpoint has no delivered update audit rows')
            hard_error = gate_hard_error(delivered[-1])
            if hard_error:
                write_gate(hard_error)
                raise RuntimeError(hard_error)
            error = gate_error(delivered[-1], updates, benchmark=bench.name, fork_mode=fork_mode, budget=total_budget)
            if error:
                warn(error)
            write_gate()
        del checkpoint, adapter

    def state():
        return dict(train_gen_tokens=spent, updates=updates, full_forests=full, task_ids=tasks, updated_at=updated_at)

    def save(path):
        checkpoint = dict(state(), seed=seed, arm=ARMS[0] if treatment else ARMS[1], previous_weight=previous,
                          completed_milestones=completed, complete_batches=complete_batches, gate_cases=gate_cases,
                          rng_state=dict(cpu=torch.random.get_rng_state(),
                                         cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None))
        base.save_checkpoint(path, checkpoint, named, optimizer)

    while spent < total_budget:
        index, start = len(tasks), spent
        limit = (milestones[len(completed)] if milestones else total_budget) - spent
        window = base.Budget(limit, limit)
        batch = [bench.train[i % len(bench.train)] for i in range(index, index + batch_size)]
        tasks.extend(task.task_id for task in batch)
        groups = forests(run, policy, bench, batch, index, window, teacher,
                         privileged=privileged, fork_mode=fork_mode, seed=seed)
        spent += window.used
        rows, inputs = [], []
        accounted = 0
        for task, (fork, candidates, leaves, tails, mismatch_reason) in zip(batch, groups):
            unique = [(turn, i, i == 0 and j < fork) for i, lane in enumerate(leaves)
                      for j, turn in enumerate(lane.turns) if not i or j >= fork]
            used = sum(len(t.raw) for t, _, _ in unique) + sum(len(t['raw']) for t in tails)
            accounted += used
            complete = len(leaves) == 4 and all(leaf.complete for leaf in leaves)
            row = dict(task=task.task_id, tokens=spent, forest_tokens=used, complete=complete, fork=fork,
                       replay_mismatch_root_fallback=mismatch_reason is not None, mismatch_reason=mismatch_reason)
            rows.append(row)
            if not complete:
                row.update(tail_tokens=used, tail_chunks=tails, response_ids=[t.raw for t, _, _ in unique])
                continue
            full += 1
            rewards = [leaf.current.reward for leaf in leaves]
            row.update(forest=full, valid_turns=sum(t.valid for t, _, _ in unique), all_turns=len(unique),
                       legal_empty_masks=sum(t.valid and not t.rows for t, _, _ in unique),
                       cropped_rounds=sum(t.cropped for t, _, _ in unique), candidates=candidates,
                       root_fallback=fork_mode == 'disagreement' and treatment and
                       (not candidates or mismatch_reason is not None), rewards=rewards,
                       K=rewards.count(1.0), reward_variance=pvariance(rewards))
            if bench.name == 'scienceworld':
                row['legal_truncated'] = any(t.legal_truncated for t, _, _ in unique)
            inputs.append((unique, rewards))
        if spent - start != accounted or not accounted:
            raise RuntimeError('Incorrect unique generated token accounting')
        if len(inputs) != batch_size:
            if window.remaining:
                raise RuntimeError('Incomplete forest batch left unspent tokens')
            for row in rows:
                base.append_log(output / 'forests.jsonl', dict(row, updated=False, changed=False,
                    skipped_incomplete_batch=True, updated_at=updated_at))
            if not milestones:
                break
        else:
            complete_batches += 1
            try:
                with heavy_phase(heavy_lock_path):
                    torch.cuda.empty_cache()
                    step = optimize(policy, teacher, inputs, named, optimizer, previous,
                                    turn_micro_batch=turn_micro_batch)
            except Exception as exc:
                for row in rows:
                    base.append_log(output / 'forests.jsonl', dict(row, batch=complete_batches, update_error=repr(exc)))
                raise
            previous = step['weight'] if step['g_R'] and treatment else previous
            gate_pending = treatment and updates < 8
            updates += int(step['updated'])
            if step['updated']:
                updated_at = spent
            if treatment and not gate_pending and not step['changed'] and not step.get('skipped_zero_valid_turns'):
                warn('AdamW made no actual LoRA bit change')
            for row in rows:
                base.append_log(output / 'forests.jsonl', dict(row, **step, batch=complete_batches, updated_at=updated_at))
            if gate_pending:
                if step['updated']:
                    gate_cases['k_zero'] += int(all(row['K'] == 0 for row in rows))
                    gate_cases['equal_reward'] += int(all(row['reward_variance'] == 0 for row in rows))
                    gate_cases['dual_signal'] += int(step['g_R'] > 0)
                error = gate_error(dict(step, tokens=spent, forest=full, batch=complete_batches), updates,
                                   benchmark=bench.name, fork_mode=fork_mode, budget=total_budget)
                hard_error = gate_hard_error(step)
                if hard_error:
                    write_gate(hard_error)
                    raise RuntimeError(hard_error)
                if error:
                    warn(error)
                if error or updates == 8:
                    write_gate()
            if save_every_update and step['updated'] and not (milestones and spent in milestones):
                save(output / 'latest_checkpoint.pt')
            if step['updated'] and initial_eval is not None:
                initial_eval()
                initial_eval = None
        if milestones and spent == milestones[len(completed)]:
            if treatment and updates < 8:
                warn('Reached the first milestone before delivering Update-8')
                write_gate()
            completed.append(spent)
            path = output / f'checkpoint_{spent // 1000}k.pt'
            if path.exists():
                raise FileExistsError(path)
            save(path)
            if save_every_update:
                latest = output / 'latest_checkpoint.pt'
                replacement = latest.with_suffix('.link')
                os.link(path, replacement)
                replacement.replace(latest)
            evaluate_panels(run, policy, bench, output, panels, spent, updated_at, heavy_lock_path)
        if not milestones:
            while marks and spent >= marks[0]:
                evaluate(run, policy, bench, output / 'curve.jsonl', bench.curve, marks.pop(0), updated_at)
    if treatment and updates < 8:
        warn('Budget ended before delivering Update-8')
        write_gate()
    if not milestones:
        base.save_checkpoint(output / 'checkpoint.pt', state(), named, optimizer)
        evaluate(run, policy, bench, output / 'final.jsonl', bench.final, total_budget, updated_at)
    dump(output / 'summary.json', dict(state(), final_count=len(bench.final), retry=False, **(
        dict(completed_milestones=completed, final_counts={split: len(tasks) for split, tasks in panels.items()})
        if milestones else {})))
    return tasks


def run_full_alfworld(root, run, output, contract, seed, *, client_name=None, heavy_lock_path=None, resume_from=None):
    stop(run)
    torch.set_float32_matmul_precision('highest')
    policy = Student('alfworld', contract, seed=seed)
    torch.cuda.synchronize()
    (output / 'model.ready').touch(exist_ok=False)
    teacher = None
    if client_name:
        _, teacher = remote_teacher(output, contract, 'alfworld', teacher_run=run, client_name=client_name)
        (output / 'alfworld').mkdir()
        while not (run / 'teacher.healthy').is_file():
            stop(run)
            time.sleep(.05)
    bench, panels = load_alfworld_full(root, policy.tokenizer, seed)
    named = [(name, p) for name, p in policy.model.named_parameters() if p.requires_grad]
    if not named or any(p.dtype != torch.float32 for _, p in named):
        raise RuntimeError('Expected FP32 LoRA trainable parameters')
    panel_ids = dict(train=[t.task_id for t in bench.train], **{
        split: [t.task_id for t in tasks] for split, tasks in panels.items()})
    if resume_from is not None:
        if read(resume_from / 'panels.json') != panel_ids:
            raise ValueError('Resume panels differ from the exact seed panel')
        copyfile(resume_from / 'panels.json', output / 'panels.json')
    else:
        dump(output / 'panels.json', panel_ids)
    baseline = run / 'baseline'
    def initial_eval():
        with file_lock(baseline / 'baseline.lock'), policy.model.disable_adapter():
            for split, tasks in panels.items():
                if not (baseline / f'{split}_0k.jsonl').exists():
                    evaluate_panels(run, policy, bench, baseline, {split: tasks}, 0, 0, heavy_lock_path)
    (output / 'training.ready').touch(exist_ok=False)
    train(run, policy, bench, output, named, teacher, seed=seed, budget=640_000, privileged=teacher is not None,
          milestones=(160_000, 320_000, 480_000, 640_000), panels=panels, heavy_lock_path=heavy_lock_path,
          turn_micro_batch=4 if heavy_lock_path else 8, save_every_update=True, initial_eval=initial_eval,
          resume_from=resume_from)


def run_student(root, run, name, contract, *, privileged=True, arms=ARMS, initial_from=None,
                teacher_mode='remote', fork_mode='disagreement', notify_teacher_done=True, teacher_run=None):
    if not arms or len(set(arms)) != len(arms) or not set(arms).issubset(ARMS):
        raise ValueError(f'Invalid student arms: {arms}')
    if teacher_mode not in ('remote', 'self_frozen'):
        raise ValueError(f'Invalid teacher mode: {teacher_mode}')
    if fork_mode not in ('disagreement', 'root'):
        raise ValueError(f'Invalid fork mode: {fork_mode}')
    torch.set_float32_matmul_precision('highest')
    client = None
    if teacher_mode == 'remote':
        client, teacher = remote_teacher(run, contract, name, privileged=privileged, teacher_run=teacher_run)
    out = run / name
    out.mkdir(exist_ok=False)
    try:
        policy = Student(name, contract)
        if teacher_mode == 'self_frozen':
            teacher = local_frozen_self_teacher(policy)
        bench = load(name, root, run, policy.tokenizer, SEED)
        named = [(name, p) for name, p in policy.model.named_parameters() if p.requires_grad]
        if not named or any(p.dtype != torch.float32 for _, p in named):
            raise RuntimeError('Expected FP32 LoRA trainable parameters')
        initial = [p.detach().clone() for _, p in named]
        panels = dict(train=[t.task_id for t in bench.train], curve=[t.task_id for t in bench.curve],
                      final=[t.task_id for t in bench.final])
        base.atomic_write(out / 'panels.json', base.json_line(panels))
        if initial_from is None:
            evaluate(run, policy, bench, out / 'initial.jsonl', bench.curve, 0, 0)
        else:
            if read(initial_from / 'panels.json') != panels:
                raise RuntimeError('Task panels differ from initial evaluation source')
            copyfile(initial_from / 'initial.jsonl', out / 'initial.jsonl')
        while client is not None and not ((teacher_run or run) / 'teacher.healthy').exists():
            stop(run)
            time.sleep(.05)
        task_counts = {}
        for arm in arms:
            with torch.no_grad():
                for (_, p), original in zip(named, initial):
                    p.copy_(original)
            torch.manual_seed(SEED)
            output = out / arm
            output.mkdir()
            task_counts[arm] = train(run, policy, bench, output, named,
                                     teacher if arm == ARMS[0] else None, privileged=privileged, fork_mode=fork_mode)
            if arm == ARMS[0] and client is not None and notify_teacher_done:
                client.done()
                client = None
        treatment_tasks, root_tasks = (task_counts.get(arm, []) for arm in ARMS)
        paired = min(len(treatment_tasks), len(root_tasks))
        if treatment_tasks[:paired] != root_tasks[:paired]:
            raise RuntimeError('Training task sequence diverged')
        base.atomic_write(out / 'complete.json', base.json_line(dict(common_task_prefix=paired,
            treatment_tasks=len(treatment_tasks), root_tasks=len(root_tasks), retry=False)))
    finally:
        if client is not None and notify_teacher_done:
            try:
                client.done()
            except OSError:
                pass
