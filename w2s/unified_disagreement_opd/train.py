"""One resident rollout, optimization, and blind evaluation loop for all arms."""
import argparse
from dataclasses import dataclass, field
import gc
import json
import math
from pathlib import Path
import statistics
import time

import torch

from colab import alfworld_disagreement_opd as base
from .benchmarks import load
from .formats import response


SEED, BUDGET, OPD_WEIGHT = 20261207, 160_000, .25
MODELS = Path('/public/huggingface-models/Qwen')
DEFAULT_TEACHER = MODELS / 'Qwen3-14B'
SEARCH_SYSTEM = ('Answer the question using search when helpful. Write one brief reasoning sentence, '
                 'then either <search>query</search> with at most 12 query tokens or '
                 '<answer>short answer</answer>. You can use up to six searches. Stop after the closing tag.')


@dataclass
class Lane:
    game: object
    current: object
    initial: object
    rng: object
    search: bool
    turns: list = field(default_factory=list)
    tokens: int = 0

    max_turns: int = 50

    @property
    def complete(self):
        return self.current.done or (self.tokens >= 512 or len(self.turns) >= 7
                                     if self.search else len(self.turns) >= self.max_turns)

    @property
    def token_limit(self):
        return min(256, 512 - self.tokens) if self.search else 96

    def user_text(self):
        if self.search:
            history = [f'<{kind}>{value}</{kind}>\n{turn.following.observation}'
                       for turn in self.turns for kind, value in [turn.command]]
            return '\n\n'.join([self.initial.observation, *history])
        return json.dumps(dict(starting_observation=self.initial.observation,
                               actions_already_taken=[t.command for t in self.turns],
                               current_observation=self.current.observation,
                               legal_commands=self.current.legal), ensure_ascii=False)


def reset_lane(game, task, seed, lane_seed, search, *, privilege=False, trunk=None, fork=0):
    state, facts = game.reset(task, base.keyed_seed(seed, task.task_id) % 2**32, privilege)
    rng = torch.Generator(device='cuda').manual_seed(lane_seed) if lane_seed is not None else None
    lane = Lane(game, state, state, rng, search)
    if trunk is not None:
        if state != trunk.initial:
            raise RuntimeError(f'Non-deterministic reset for {task.task_id}')
        for turn in trunk.turns[:fork]:
            lane.current = game.step(turn.command)
            if lane.current != turn.following:
                raise RuntimeError(f'Non-deterministic prefix for {task.task_id} at {len(lane.turns)}')
            lane.turns.append(turn)
            lane.tokens += len(turn.raw)
    return lane, facts


def rollout(policy, lanes, budget=None, *, greedy=False):
    while lanes and (budget is None or budget.remaining):
        texts = [lane.user_text() for lane in lanes]
        prompts = [policy.prompt(text) for text in texts]
        generated = policy.decode(prompts, lanes, budget, greedy)
        for lane, prompt, text, (raw, logp, finished) in zip(lanes, prompts, texts, generated):
            if not finished:
                continue
            command, actor, action, thought = response(policy.tokenizer, raw, policy.eos, search=lane.search)
            if lane.search:
                if command[0] == 'search' and (lane.game.calls >= 6 or len(
                        policy.tokenizer.encode(command[1], add_special_tokens=False)) > 12):
                    command, action = ('invalid', ''), []
            else:
                command = next((legal for legal in lane.current.legal if legal.casefold() == command), command)
            lane.current = lane.game.step(command)
            lane.tokens += len(raw)
            lane.turns.append(base.Turn(prompt, text, raw, logp, actor, action, thought, command, lane.current))
        lanes = [lane for lane in lanes if not lane.complete]


class Forest(base.Forest):
    def weighted_turns(self):
        rewards = [leaf.current.reward for leaf in self.leaves]
        mean = statistics.mean(rewards)
        for turn in self.leaves[0].turns[:self.fork]:
            yield turn, 0.0
        for leaf, reward in zip(self.leaves, rewards):
            for turn in leaf.turns[self.fork:]:
                yield turn, reward - mean


def make_forest(policy, teacher, games, task, index, budget, search):
    start = budget.used
    seeds = [base.keyed_seed(SEED, index, i) for i in range(4)]
    trunk, facts = reset_lane(games[0], task, SEED, seeds[0], search, privilege=teacher is not None)
    fork, metrics, seconds = 0, [], 0.0
    if teacher is not None:
        rollout(policy, [trunk], budget)
        if not trunk.complete or not budget.remaining:
            return None
        begin = time.monotonic()
        for i, turn in enumerate(trunk.turns[:6 if search else 8]):
            if turn.action:
                disagreement, entropy, jsd = base.score_turn(policy, teacher, turn, facts)
                if not all(map(math.isfinite, (disagreement, entropy, jsd))):
                    raise RuntimeError('Nonfinite action disagreement')
                metrics.append(dict(turn=i, disagreement=disagreement, entropy=entropy, jsd=jsd))
        fork = base.select_turn(metrics)
        seconds = time.monotonic() - begin
    siblings = [reset_lane(game, task, SEED, seed, search,
                           trunk=trunk if teacher is not None else None, fork=fork)[0]
                for game, seed in zip(games[1:], seeds[1:])]
    if teacher is not None:
        if any(policy.prompt(lane.user_text()) != trunk.turns[fork].prompt for lane in siblings):
            raise RuntimeError(f'Prefix prompt mismatch for {task.task_id} at {fork}')
        rollout(policy, siblings, budget)
    else:
        rollout(policy, [trunk, *siblings], budget)
    leaves = [trunk, *siblings]
    if not all(leaf.complete for leaf in leaves):
        return None
    forest = Forest(task, leaves, fork, facts, metrics, seconds, budget.used - start)
    assert forest.generated_tokens == sum(len(turn.raw) for turn, _ in forest.weighted_turns())
    return forest


@torch.no_grad()
def evaluate(policy, benchmark, tasks, label):
    game, rows = benchmark.game(), []
    try:
        for task in tasks:
            lane, _ = reset_lane(game, task, SEED, None, benchmark.search)
            rollout(policy, [lane], greedy=True)
            rows.append(dict(task_id=task.task_id, task_type=task.kind, reward=lane.current.reward,
                             won=lane.current.won, turns=len(lane.turns), generated_tokens=lane.tokens))
            print(f'{label}: {len(rows)}/{len(tasks)} {task.task_id}, tokens {lane.tokens}', flush=True)
    finally:
        game.close()
    return dict(tasks=len(rows), wins=sum(r['won'] for r in rows),
                mean_normalized_score=statistics.mean(r['reward'] for r in rows),
                completion_rate=statistics.mean(r['won'] for r in rows), results=rows)


def monitoring(metrics):
    from scipy.stats import rankdata

    candidates = [row for forest in metrics['forests'] for row in forest['candidates']]
    ds = [row['disagreement'] for row in candidates]
    hs = [row['entropy'] for row in candidates]
    metrics['disagreement_entropy_spearman_r'] = (statistics.correlation(rankdata(ds), rankdata(hs))
        if len(set(ds)) > 1 and len(set(hs)) > 1 else None)
    metrics['candidate_disagreement'] = ds
    metrics['candidate_entropy'] = hs
    return metrics


def teacher_policy(model, quantization, student):
    config = None
    if quantization == 'nf4':
        from transformers import BitsAndBytesConfig

        config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    teacher = base.Policy(str(model), SEED, student_tokenizer=student.tokenizer,
                          local_files_only=True, quantization_config=config)
    teacher.system = student.system
    teacher.temperature = student.temperature
    teacher.privilege_header = student.privilege_header
    teacher.omit_empty_think = student.omit_empty_think
    return teacher


def run(benchmark_name, arm, root, out, *, teacher_model=DEFAULT_TEACHER, teacher_quantization=None):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('The worker requires exactly one visible CUDA GPU')
    out.mkdir(parents=True, exist_ok=True)
    treatment = arm == base.TREATMENT
    if teacher_quantization is None:
        teacher_quantization = 'nf4' if Path(teacher_model).name == 'Qwen3-32B' else 'none'
    policy = base.Policy(str(MODELS / 'Qwen3-8B'), SEED, local_files_only=True)
    benchmark = load(benchmark_name, root, policy.tokenizer, SEED)
    if benchmark.search:
        policy.system = SEARCH_SYSTEM
        policy.temperature = 1.0
        policy.privilege_header = 'Training-only supporting passages:'
        policy.omit_empty_think = True
    elif benchmark_name == 'scienceworld':
        policy.system = base.SYSTEM.replace('household simulator', 'science laboratory simulator')
        policy.privilege_header = 'Training-only initial world facts:'
    config = dict(benchmark=benchmark.name, arm=arm, seed=SEED, budget_tokens=BUDGET,
                  budget_unit='all generated response token IDs, counting each shared prefix once',
                  opd_weight=OPD_WEIGHT if treatment else 0, temperature=policy.temperature,
                  teacher_model=str(teacher_model) if treatment else None,
                  teacher_quantization=teacher_quantization if treatment else None,
                  train_count=len(benchmark.train), train_ids_sha256=base.digest([t.task_id for t in benchmark.train]),
                  validation_task_ids=[t.task_id for t in benchmark.curve],
                  final_eval_task_ids=[t.task_id for t in benchmark.final])
    base.atomic_write(out / 'config.json', base.json_line(config))
    named = [(name, param) for name, param in policy.model.named_parameters() if param.requires_grad]
    parameters = [param for _, param in named]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, betas=(.9, .999), eps=1e-8, weight_decay=0)
    budget, pending = base.Budget(BUDGET, BUDGET), []
    teacher = None
    games = []
    update, index, partial, unpaired = 0, 0, 0, None
    update_at = 0
    milestones = iter(base.VALIDATION_TOKENS)
    mark = next(milestones)

    def teacher_for_training():
        nonlocal teacher
        if treatment and teacher is None:
            teacher = teacher_policy(teacher_model, teacher_quantization, policy)
        return teacher

    def validate(include_current):
        nonlocal mark, teacher
        while mark is not None and (mark < budget.used or (include_current and mark == budget.used)):
            teacher = None
            gc.collect()
            torch.cuda.empty_cache()
            record = evaluate(policy, benchmark, benchmark.curve, f'Validation {mark}')
            base.append_log(out / 'val_curve.jsonl', dict(train_gen_tokens=mark, update=update,
                observed_train_gen_tokens=budget.used, update_train_gen_tokens=update_at, **record))
            print(f'Validation {mark}: mean score {record["mean_normalized_score"]:.3f}', flush=True)
            mark = next(milestones, None)

    validate(True)
    try:
        for _ in range(4):
            games.append(benchmark.game())
        while budget.remaining:
            before = budget.used
            task = benchmark.train[index % len(benchmark.train)]
            forest = make_forest(policy, teacher_for_training(), games, task, index, budget, benchmark.search)
            index += 1
            if forest is None:
                if budget.remaining:
                    raise RuntimeError('Incomplete forest before token budget exhaustion')
                partial = budget.used - before
            else:
                pending.append(forest)
            validate(False)
            if len(pending) == 2 or (pending and not budget.remaining):
                apply = len(pending) == 2
                metrics = monitoring(base.optimize(policy, teacher_for_training(), pending, parameters,
                                                   optimizer, config['opd_weight'], apply=apply))
                pending.clear()
                update += int(apply)
                if apply:
                    update_at = budget.used
                row = dict(update=update, train_gen_tokens=budget.used, optimizer_step=apply, **metrics)
                base.append_log(out / 'fork_metrics.jsonl', row)
                base.append_log(out / 'blocks.jsonl', {k: v for k, v in row.items() if k != 'forests'})
                if not apply:
                    unpaired = metrics['forests'][0]['task_id']
            validate(True)
            base.peak_vram()
            print(f'{benchmark.name} {arm}: {budget.used}/{BUDGET}, forest {index}, update {update}', flush=True)
    finally:
        for game in games:
            game.close()
    state = dict(train_gen_tokens=budget.used, updates=update, forests_attempted=index,
                 partial_forest_tokens=partial, final_unpaired_task=unpaired)
    base.save_checkpoint(out / 'checkpoint.pt', state, named, optimizer)
    teacher = None
    gc.collect()
    torch.cuda.empty_cache()
    final = evaluate(policy, benchmark, benchmark.final, 'Blind evaluation')
    base.atomic_write(out / 'blind_eval.json', base.json_line(dict(benchmark=benchmark.name, arm=arm, **final)))
    base.atomic_write(out / 'summary.json', base.json_line(dict(benchmark=benchmark.name, arm=arm,
        peak_vram_gb=base.peak_vram(), **state, **{k: v for k, v in final.items() if k != 'results'})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', choices=('alfworld', 'scienceworld', 'musique'))
    parser.add_argument('arm', choices=(base.TREATMENT, base.CONTROL))
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--teacher-model', type=Path, default=DEFAULT_TEACHER)
    parser.add_argument('--teacher-quantization', choices=('none', 'nf4'),
                        help='Defaults to nf4 for Qwen3-32B and none for other models')
    args = parser.parse_args()
    run(args.benchmark, args.arm, args.root, args.out, teacher_model=args.teacher_model,
        teacher_quantization=args.teacher_quantization)


if __name__ == '__main__':
    main()
