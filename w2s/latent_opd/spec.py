"""Frozen experiment inputs and the approved *order* of work, not a launcher."""
from dataclasses import asdict, dataclass
import hashlib
import json
from math import isfinite
from types import MappingProxyType


@dataclass(frozen=True)
class Model:
    repo: str
    family: str
    vocab_size: int
    tied: bool
    eos: int
    pad: int
    think: tuple[int, int] | None
    ordinary: int = 151643

    @property
    def controls(self):
        if self.think is None:
            raise ValueError('BLOCKED_CONTRACT: missing native thinking actions')
        return (*self.think, self.eos)


# R1 aliases PAD to EOS. Padding is a masked position, not a fourth action.
_Q = (151667, 151668)
_R = (151648, 151649)
MODELS = MappingProxyType({
    'qwen17': Model('Qwen/Qwen3-1.7B', 'qwen3', 151936, True, 151645, 151643, _Q),
    'qwen4': Model('Qwen/Qwen3-4B', 'qwen3', 151936, True, 151645, 151643, _Q),
    'r1_7': Model('deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', 'r1', 152064, False, 151643, 151643, _R),
    'r1_15': Model('deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', 'r1', 151936, False, 151643, 151643, _R),
    'justrl': Model('hbx/JustRL-DeepSeek-1.5B', 'r1', 151936, False, 151643, 151643, _R),
    # Stage 3 expectations only. Neither model is approved for action transfer.
    'nemotron': Model('nvidia/OpenMath-Nemotron-1.5B', 'nemotron', 151936, True, 151645, 151643, None),
    'questa': Model('foreverlasting1202/QuestA-Nemotron-1.5B', 'nemotron', 151936, True, 151645, 151643, None),
})


SINGLE_L0_MODES = ('warm_l0_only', 'pure_latent_kl')


def check_pure_weights(lam, alpha):
    if any(type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in (lam, alpha)):
        raise ValueError('pure_latent_kl requires positive finite lambda and alpha')


def student_key(cfg):
    key = cfg.get('student_key', 'qwen4')
    if key not in ('qwen4', 'r1_7'):
        raise ValueError('invalid student_key')
    return key


def calibration_id(rows, student='qwen4'):
    # Original probe and plan archives hash the raw 4B trajectories directly.
    return fingerprint('calibration', rows if student == 'qwen4' else [student, rows])


def fingerprint(domain, payload):
    encoded = json.dumps([domain, payload], sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Protocol:
    thinking: str = 'model_default'
    answer: str = 'boxed'
    recipe: str = 'full_ft_dense_d_jsd16_tail_ot_v1'
    grader: str = 'bounded_real_v1'
    prompt_cap: int = 1024
    response_cap: int = 2048
    eval_cap: int = 31744
    prompts: int = 64
    repeats: int = 4
    lr: float = 1e-6
    top_k: int = 16
    stride: int = 32
    prompt_anchors: int = 8
    calibration_size: int = 256
    layer_samples: int = 3
    gamma: float = 1.0
    depth_bias: float = 0.25
    epsilon: float = 0.05
    eval_seed: int = 20261216
    dynamic_ot_steps: tuple[int, ...] = (0, 50, 100, 150, 200, 300)

    def __post_init__(self):
        if self.thinking not in ('model_default', 'nonthinking', 'thinking'):
            raise ValueError('unknown thinking template')
        if self.answer not in ('dapo_answer', 'boxed'):
            raise ValueError('unknown answer format')
        if self.grader != 'bounded_real_v1':
            raise ValueError('unregistered grader')
        steps = self.dynamic_ot_steps
        if (not isinstance(steps, (tuple, list)) or not steps
                or any(type(t) is not int or t < 0 for t in steps)
                or any(a >= b for a, b in zip(steps, steps[1:]))):
            raise ValueError('expected strictly increasing nonnegative integer audit steps')
        object.__setattr__(self, 'dynamic_ot_steps', tuple(steps))  # JSON arrays are mutable.

    def requires_close(self, model):
        return model.family == 'r1' or self.thinking != 'nonthinking'

    def science_id(self, *, split_id, revisions, implementation):
        """Pin only the participating model/tokenizer revisions, not later stages."""
        if not split_id or not implementation or not revisions or not all(revisions.values()):
            raise ValueError('unfrozen science input')
        return fingerprint('science-v1', dict(protocol=asdict(self), split=split_id,
                           revisions=revisions, implementation=implementation,
                           contracts={k: asdict(MODELS[k]) for k in revisions}))


def arm_id(science_id, *, student, teacher, method, seed, steps, order_id,
           plan_id=None, scale_id=None, parent_weights=None):
    if student not in MODELS or teacher not in MODELS or not all((science_id, method, order_id)):
        raise ValueError('invalid training identity')
    if method == 'L' and not (plan_id and scale_id):
        raise ValueError('L requires a frozen plan and scale')
    return fingerprint('arm-v1', [science_id, student, teacher, method, seed, steps,
                                  order_id, plan_id, scale_id, parent_weights])


def environment_id(*, release, runtime, topology):
    """Only the execution record contains physical placement and library builds."""
    if not all((release, runtime, topology)):
        raise ValueError('incomplete execution environment')
    return fingerprint('environment-v1', [release, runtime, topology])


STAGES = ('1a', '1b', '2', '3')
PAIR_SEEDS = (20261216, 20261217, 20261218)


@dataclass(frozen=True)
class Task:
    key: str
    stage: str
    min_gpus: int
    priority: int
    requires: tuple[str, ...] = ()  # task receipts or independently committed artifacts
    hours: float = 0                # fixed GPUh, or a reserve charged once
    steps4: int = 0                 # cost proportional to t = 4B GPUh / 300 steps


def _pool():
    # The 20 GPUh reserve covers calibration (including both diagnostics) and curves.
    yield Task('cal4', '1a', 1, 115, ('base4', 'cal_questions'))
    yield Task('plan4', '1a', 1, 114, ('cal4', 'pair4', 'w0'), 20 - 32/3)
    yield Task('scale4', '1a', 2, 113, ('plan4', 'bases4'))
    yield Task('S0.4.eval', '1a', 1, 105, ('base4', 'panels'), 21.6)
    for i in range(3):
        stage = '1a' if not i else '1b'
        for method in ('D', 'L'):
            key = f'{method}{i}'
            needs = ('pair4', 'bases4', f'order{i}') + (('scale4',) if method == 'L' else ())
            priority = (112 if method == 'D' else 111) if not i else 101-i
            yield Task(key, stage, 2, priority, needs, steps4=300)
            yield Task(key+'.end', stage, 1, 109 if not i else 98, (key+'@300', 'panels'), 21.6)
            if not i or key == 'L1':
                yield Task(key+'.early', stage, 1, 110 if not i else 97, (key+'@100', 'aime'), 8)
            if not i:
                for step in (160, 200):
                    yield Task(f'{key}.curve{step}', stage, 1, 75, (f'{key}@{step}', 'aime24_25'), 8/3)
    for j, key in enumerate(('mismatch0', 'mismatch1', 'noise', 'zero', 'absolute',
                             'fixed_stride', 'fixed_jsd', 'ot_stride')):
        scale = 'absolute_scale' if key == 'absolute' else 'scale4'
        order = 'order1' if key == 'mismatch1' else 'order0'
        yield Task(key, '1b', 2, 96-j, ('bases4', 'pair4', order, scale), steps4=100)
        yield Task(key+'.early', '1b', 1, 88, (key+'@100', 'aime'), 8)
    yield Task('jsd_audit', '1b', 1, 76, ('cal4', 'bases4', 'pair4'))
    yield Task('absolute_scale', '1b', 2, 93, ('plan4', 'bases4'))
    yield Task('questa_contract', '3', 0, 90, ('questa_tokenizers',))
    for stage, pair, teachers, score in (('2', 'J', ('r1_15', 'justrl'), 85),
                                          ('3', 'Q', ('nemotron', 'questa'), 80)):
        contract = ('questa_contract',) if pair == 'Q' else ()
        for teacher in teachers:
            yield Task(teacher+'.eval', stage, 1, score, (teacher, 'panels')+contract, 13.5)
        refs = tuple(t+'.eval' for t in teachers)
        for size, gpus, train, evaluation in (('17', 1, 36, 13.5), ('7', 4, 116, 32.4)):
            name = pair + size
            if pair == 'J':
                yield Task(f'S0.{size}.eval', stage, 1, 81, (f'base{size}', 'panels', *refs), evaluation)
            p = score - (2 if size == '17' else 3)
            yield Task(name+'.plan', stage, 1, p, (*refs, name+'.inputs'), 5)
            for method in ('D', 'L'):
                key = f'{name}.{method}'
                needs = (*refs, name+'.inputs') + ((name+'.plan',) if method == 'L' else ())
                yield Task(key, stage, gpus, p, needs, train)
                yield Task(key+'.end', stage, 1, p, (key+'@300', 'panels'), evaluation)
    for teacher in ('J', 'Q'):
        key = 'sequential.J'+teacher
        yield Task(key, '3', 1, 70, ('J17.L@300', 'order_next', 'questa_contract',
                                   'Q17.L.end', 'Q17.D.end', key+'.inputs'), 36+5)
        yield Task(key+'.end', '3', 1, 69, (key+'@600', 'panels'), 13.5)


TASKS = tuple(sorted(_pool(), key=lambda x: (STAGES.index(x.stage), -x.priority, x.key)))


def ready_tasks(available_gpus, receipts, *, stage='1a'):
    """A stage approval is external, never inferred from a score or a free GPU."""
    gates = {f'approved:{s}' for s in STAGES[1:STAGES.index(stage)+1]}
    done = set(receipts)
    if not gates <= done:
        return ()
    return tuple(t for t in TASKS if t.stage == stage and t.min_gpus <= available_gpus
                 and t.key not in done and done.issuperset(t.requires))


def stage_hours(t=80):
    if not isfinite(t) or t <= 0:
        raise ValueError('expected positive 4B training GPU hours')
    return {stage: sum(task.hours + task.steps4*t/300 for task in TASKS if task.stage == stage)
            for stage in STAGES}
