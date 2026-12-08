"""GPU workers for the isolated V5.1 relay."""
from collections import Counter
import gc
import hashlib
import os
from pathlib import Path
import time

import torch

from w2s.agentic.data_manifest import digest as file_sha
from w2s.agentic_v4_opd.trainer import save_adapter
from .analysis import holm, paired, reduce_direction, stage0
from .models import load_model, MAX_BATCH
from .protocol import CAP, MANIFEST, ROOT, SEED, STAGE1_DEPTHS, TokenCap, encode, require, write_json
from .resume import events, jsonl, ordered_score_rows, read, rollout_rows
from .rollout import forest_batch, greedy_batch, open_lane, prompts_for
from .training import calibrate, compatibility, numerical_audit, parameters, update

M = 'M_action_OPD'
B = 'B_shallow_GRPO'
B_ROOT = 'B_root_GRPO'
EVAL = dict(valid_unseen=(134, 43), valid_seen=(140, 48))
REFERENCE = ROOT / 'runs/v41_fullresp_lam012_new_20261202_095036/init_eval/init_eval.json'


def append(path, value):
    with path.open('ab') as handle:
        handle.write(encode(value) + b'\n')
        handle.flush()


def checked_batches(rows, *, limit, positions):
    pending = []
    width = 0
    for row in rows:
        length = len(row['prompt_ids']) + len(row['raw_ids']) - 1
        if pending and (len(pending) >= limit or (len(pending) + 1) * max(width, length) > positions):
            yield pending
            pending, width = [], 0
        pending.append(row)
        width = max(width, length)
    if pending:
        yield pending


def check_stop(run):
    if (run / 'STOP').exists():
        raise InterruptedError('V5.1 STOP requested')


def rollout(run, part, roster):
    from contextlib import ExitStack

    torch.manual_seed(SEED)
    model = load_model(8, 'cuda:0', training=True)
    # Independent, real train prompts. No official split is accessed here.
    with ExitStack() as stack:
        candidates = [open_lane(stack, task, roster['train_root'], ('audit', part, j))
                      for j, task in enumerate(roster['diagnostic'][part * 48:part * 48 + 4])]
        pool = prompts_for(model, candidates)
        other = next((p for p in pool[1:] if len(p) != len(pool[0])), None)
        require(other is not None, 'unequal audit prompts')
        audit = numerical_audit(model, [pool[0], other], run / f'batched_parity_part{part}.json')
    deadline = time.monotonic() + 240
    while not (run / f'batched_parity_part{1-part}.json').exists():
        check_stop(run)
        require(time.monotonic() < deadline, 'peer V5.1 CUDA audit timeout')
        time.sleep(.25)
    require(read(run / f'batched_parity_part{1-part}.json')['pass'], 'peer V5.1 CUDA audit failed')
    model.model.disable_adapter_layers()
    write_json(run / f'rollout_progress_part{part}.json',
               dict(pid=os.getpid(), forests=0, tokens=0, env_steps=0, state='collecting', peak_reserved_bytes=audit['peak_reserved_bytes']))
    half = roster['diagnostic'][part * 48:(part + 1) * 48]
    before = time.perf_counter()
    totals = Counter()
    for i in range(0, len(half), 4):
        block = list(enumerate(half[i:i + 4], start=part * 48 + i))
        forests = forest_batch(model, block, roster['train_root'], stop=lambda: check_stop(run))
        for row in forests:
            require(row['complete'], 'incomplete diagnostic tree')
            for batch in checked_batches(events(row), limit=MAX_BATCH, positions=12000):
                check_stop(run)
                for event, logps in zip(batch, model.score(batch)):
                    event['student_logprobs'] = logps
            append(run / f'rollouts_part{part}.jsonl', row)
            totals.update(forests=1, tokens=row['tokens'], env_steps=len(events(row)))
        elapsed = time.perf_counter() - before
        progress = dict(totals, pid=os.getpid(), elapsed_seconds=elapsed, tokens_s=totals['tokens']/elapsed,
                        env_steps_s=totals['env_steps']/elapsed, peak_reserved_bytes=model.check_memory())
        write_json(run / f'rollout_progress_part{part}.json', progress)
    require(totals['forests'] == 48, 'diagnostic partition incomplete')
    write_json(run / f'rollout_done_part{part}.json', progress)


def score(run, part):
    plan_path = run / 'score_plan.json'
    plan = read(plan_path) if plan_path.is_file() else None
    indices = plan['indices'][part] if plan else range(48*part, 48*(part+1))
    model = load_model(32, 'cuda:0')
    started = time.perf_counter()
    seen = 0
    for row in rollout_rows(run, indices):
        scores = []
        for batch in checked_batches(events(row), limit=8, positions=8192):
            check_stop(run)
            for event, logps in zip(batch, model.score(batch)):
                scores.append(dict(prompt_sha=event['prompt_sha'], env_digest=event['env_digest'],
                                   spans=reduce_direction(event['student_logprobs'], logps, event['masks']),
                                   teacher_logprobs=logps))
        append(run / f'scores_part{part}.jsonl', dict(task_id=row['task']['task_id'], scores=scores))
        seen += 1
        progress = dict(pid=os.getpid(), forests=seen, teacher_prefill_tokens=model.prefill_tokens,
                        teacher_decode_tokens=model.teacher_decode_tokens, peak_reserved_bytes=model.check_memory(),
                        elapsed_seconds=time.perf_counter() - started)
        write_json(run / f'score_progress_part{part}.json', progress)
    require(seen == len(indices) > 0 and model.teacher_decode_tokens == 0, 'teacher coverage or decode violation')
    if plan:
        require(model.prefill_tokens == plan['teacher_input_tokens'][part], 'teacher input token ledger')
    write_json(run / f'score_done_part{part}.json', progress)


def calibration(run, roster):
    torch.manual_seed(SEED)
    student = load_model(8, 'cuda:0', training=True)
    teacher = load_model(32, 'cuda:1')
    write_json(run / 'calibration.json', run_calibration(run, roster, student, teacher))


def run_calibration(run, roster, student, teacher, *, resident=False):
    tests = list(enumerate(roster['calibration']))

    def forests():
        collected = 0
        # Score the first resident root without waiting for a full four-root batch.
        start = 1 if resident else 0
        blocks = ([tests[:1]] if resident else []) + [tests[i:i + 4] for i in range(start, len(tests), 4)]
        for block in blocks:
            rows = forest_batch(student, block, roster['train_root'], stop=lambda: check_stop(run))
            for row in rows:
                append(run / 'calibration_rollouts.jsonl', row)
                collected += 1
                write_json(run / 'calibration_progress.json', dict(pid=os.getpid(), roots_collected=collected,
                           roots_total=len(tests), teacher_prefill_tokens=teacher.prefill_tokens))
                yield row

    write_json(run / 'calibration_progress.json', dict(pid=os.getpid(), roots_collected=0,
               roots_total=len(tests), teacher_prefill_tokens=0))
    return calibrate(student, teacher, forests() if resident else list(forests()), lambda: check_stop(run))


def pristine_adapter_digest(student):
    adapter = {name: p.detach() for name, p in student.model.named_parameters() if 'lora_' in name}
    require(any('lora_A' in name for name in adapter) and any('lora_B' in name for name in adapter),
            'pristine LoRA adapter missing weights')
    digest = hashlib.sha256()
    for name, weight in sorted(adapter.items()):
        if 'lora_B' in name:
            require(torch.count_nonzero(weight).item() == 0, 'LoRA B changed during calibration')
        digest.update(encode([name, list(weight.shape), str(weight.dtype)]))
        digest.update(weight.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def train_m(run, roster):
    torch.manual_seed(SEED)
    student = load_model(8, 'cuda:0', training=True)
    teacher = load_model(32, 'cuda:1')
    before = pristine_adapter_digest(student)
    metrics = run_calibration(run, roster, student, teacher, resident=True)
    after = pristine_adapter_digest(student)
    require(after == before, 'LoRA adapter changed during calibration')
    write_json(run / 'calibration.json', dict(metrics, pid=os.getpid(), pristine_lora_B=True,
               adapter_sha256_before=before, adapter_sha256_after=after))
    train_loaded(run, M, roster, student, teacher, metrics['lambda_init'])


def report_stage0(run, roster):
    scored = []
    plan_path = run / 'score_plan.json'
    plan = read(plan_path) if plan_path.is_file() else None
    parts = plan['indices'] if plan else [list(range(48)), list(range(48, 96))]
    diagnostic = roster['diagnostic']
    scores = ordered_score_rows(diagnostic, parts, [jsonl(run / f'scores_part{i}.jsonl') for i in range(2)])
    for task, row, score_row in zip(diagnostic, rollout_rows(run, range(len(diagnostic))), scores, strict=True):
        require(row['task'] == {k: task[k] for k in row['task']}
                and row['task']['task_id'] == score_row['task_id'], 'Stage 0 frozen roster coverage')
        for event, score_event in zip(events(row), score_row['scores'], strict=True):
            require((event['prompt_sha'], event['env_digest']) == (score_event['prompt_sha'], score_event['env_digest']),
                    'Stage 0 aligned score prefix')
            event['scores'] = score_event['spans']
        scored.append(row)
    require(len(scored) == 96, 'Stage 0 frozen roster count')
    report, verdict = stage0(scored, read(run / 'calibration.json'))
    done = {i: dict(rollout=read(run / f'rollout_done_part{i}.json'), score=read(run / f'score_done_part{i}.json'))
            for i in range(2)}
    report.update(per_card=done, parity=[read(run / f'batched_parity_part{i}.json') for i in range(2)],
                  roster_sha=roster['list_sha'], stream_sha=roster['stream_sha'])
    if plan:
        intake = read(run / 'phase1_intake.json')
        report.pop('per_card')
        report.update(phase1_intake=intake, score_plan=plan,
                      rollout_by_source_part=[done[i]['rollout'] for i in range(2)],
                      score_by_worker=[done[i]['score'] for i in range(2)],
                      diagnostic_task_ids=[row['task']['task_id'] for row in scored])
    write_json(run / 'stage0_report.json', report)
    write_json(run / 'stage0_verdict.json', verdict)
    return verdict


def stage1_depth(arm, index):
    require(arm in (M, B, B_ROOT), 'unknown Stage 1 arm')
    return 0 if arm == B_ROOT else STAGE1_DEPTHS[index % 2]


def train(run, arm, roster, *, eval_splits=()):
    torch.manual_seed(SEED)
    student = load_model(8, 'cuda:0', training=True)
    teacher = load_model(32, 'cuda:1') if arm == M else None
    if teacher is not None:
        compatibility(student, teacher)
    coefficient = read(run / 'calibration.json')['lambda_init'] if teacher is not None else 0.0
    train_loaded(run, arm, roster, student, teacher, coefficient)
    if eval_splits:
        verified_adapter(run, arm)
        if teacher is not None:
            del teacher
            gc.collect()
            with torch.cuda.device(1):
                torch.cuda.empty_cache()
        eval_loaded_model(run, arm, student, eval_splits)


def train_loaded(run, arm, roster, student, teacher, coefficient):
    require((arm == M) == (teacher is not None), 'Stage 1 teacher assignment')
    check_stop(run)
    torch.manual_seed(SEED)
    optimizer = torch.optim.AdamW(parameters(student), lr=1e-5, weight_decay=0.0)
    cap = TokenCap(CAP)
    pending = []
    seen = complete = complete_tokens = updates = skips = 0
    started = time.perf_counter()
    write_json(run / f'{arm}_progress.json', dict(arm=arm, pid=os.getpid(), forests=0, train_gen_tokens=0,
               remaining=cap.remaining, lambda_init=coefficient, state='training',
               peak_reserved_bytes=[student.check_memory()] + ([teacher.check_memory()] if teacher else [])))
    for index, task in enumerate(roster['stream']):
        if not cap.remaining:
            break
        task = dict(task, depth=stage1_depth(arm, index))
        forest, = forest_batch(student, [(index, task)], roster['train_root'], budget=cap,
                               stop=lambda: check_stop(run))
        seen += 1
        compact = dict(index=index, task_id=task['task_id'], depth=task['depth'], tokens=forest['tokens'],
                       complete=forest['complete'], terminals=forest['terminals'], cumulative=cap.generated)
        append(run / f'{arm}_token_ledger.jsonl', compact)
        if forest['complete']:
            complete += 1
            complete_tokens += forest['tokens']
            pending.append(forest)
        else:
            require(cap.remaining == 0, 'partial forest before cap')
            write_json(run / f'{arm}_partial_forest.json', forest)
        if len(pending) == 4:
            stats = update(student, optimizer, pending, teacher, coefficient, lambda: check_stop(run))
            pending.clear()
            updates += not stats['skipped_step']
            skips += stats['skipped_step']
            append(run / f'{arm}_updates.jsonl', dict(stats, completed_forests=complete,
                                                     train_gen_tokens=cap.generated, lambda_init=coefficient))
        elapsed = time.perf_counter() - started
        progress = dict(arm=arm, pid=os.getpid(), forests=seen, complete_forests=complete, updates=updates,
                        skipped_steps=skips, pending_complete_forests=len(pending), complete_forest_tokens=complete_tokens,
                        train_gen_tokens=cap.generated, remaining=cap.remaining, lambda_init=coefficient,
                        teacher_decode_tokens=teacher.teacher_decode_tokens if teacher else 0,
                        teacher_prefill_tokens=teacher.prefill_tokens if teacher else 0,
                        tokens_s=cap.generated / elapsed, elapsed_seconds=elapsed,
                        peak_reserved_bytes=[student.check_memory()] + ([teacher.check_memory()] if teacher else []))
        write_json(run / f'{arm}_progress.json', progress)
    require(cap.generated == CAP and seen and progress['teacher_decode_tokens'] == 0, 'training budget/decode invariant')
    arm_root = run / arm
    arm_root.mkdir(exist_ok=False)
    adapter = save_adapter(student.model, arm_root, name='final_adapter')
    files = sorted(adapter.iterdir())
    require(files and all(path.is_file() for path in files), 'adapter missing')
    write_json(run / f'{arm}_done.json', dict(progress, unused_final_update_forest_count=len(pending),
               unused_final_update_forest_tokens=sum(f['tokens'] for f in pending),
               adapter=str(adapter), adapter_sha256={p.name: file_sha(p) for p in files},
               stream_sha=roster['stream_sha']))


def verified_adapter(run, arm):
    record = read(run / f'{arm}_done.json')
    adapter = run / arm / 'final_adapter'
    hashes = record['adapter_sha256']
    require(Path(record['adapter']) == adapter == adapter.resolve(strict=True)
            and {'adapter_config.json', 'adapter_model.safetensors'} <= hashes.keys()
            and {p.name for p in adapter.iterdir()} == hashes.keys()
            and all(p.is_file() and not p.is_symlink() and file_sha(p) == hashes[p.name]
                    for p in adapter.iterdir()), 'adapter integrity')
    return adapter


def eval_split(run, arm, splits):
    adapter = verified_adapter(run, arm)
    eval_loaded_model(run, arm, load_model(8, 'cuda:0', adapter=adapter), splits)


def eval_loaded_model(run, arm, model, splits):
    from w2s.agentic_v4_opd.protocol import PROTOCOL_VERSION

    model.model.eval()
    manifest = read(MANIFEST)
    require(manifest['protocol'] == PROTOCOL_VERSION, 'official manifest protocol')
    for split in splits:
        entry = manifest['partitions'][split]
        path = MANIFEST.parent / f'{split}.jsonl'
        count, _ = EVAL[split]
        require(entry['file'] == path.name and path.resolve() == path and file_sha(path) == entry['tasks_sha256'],
                'official eval task hash')
        rows = list(jsonl(path))
        require(len(rows) == len({r['task_id'] for r in rows}) == count and all(r['partition'] == split for r in rows),
                'official eval roster coverage')
        root = Path(manifest['data_root']) / 'json_2.1.1' / split
        require(root.resolve().is_relative_to(ROOT), 'official eval root')
        results, elapsed = [], 0.
        for i, row in enumerate(rows):
            batch, wall = greedy_batch(model, [row], root, stop=lambda: check_stop(run), audit=(i == 0))
            results.extend(batch)
            elapsed += wall
            for task in batch:
                append(run / f'{arm}_{split}.jsonl', task)
        write_json(run / f'{arm}_{split}.json', dict(tasks=results, count=len(results), wins=sum(r['won'] for r in results),
                   elapsed_seconds=elapsed, pid=os.getpid(), peak_reserved_bytes=model.check_memory(), v41_root_parity=True,
                   manifest_sha=entry['tasks_sha256']))


def summarize(run, *, auxiliary=False):
    reference = read(REFERENCE)
    arms = (M, B, B_ROOT) if auxiliary else (M, B)
    results = {}
    for split, (count, wins) in EVAL.items():
        ref = reference[split]['tasks']
        require(len(ref) == count and sum(r['won'] for r in ref) == wins, 'V4.1 reference mismatch')
        results[split] = dict(init_eval=ref, **{arm: read(run / f'{arm}_{split}.json')['tasks'] for arm in arms})

    def compare(pairs):
        return {f'{a}_vs_{b}': holm({sp: paired(row[a], row[b]) for sp, row in results.items()}) for a, b in pairs}

    checks = compare(((M, 'init_eval'), (B, 'init_eval'), (M, B)))
    ledger = {arm: read(run / f'{arm}_done.json') for arm in arms}
    require(all(r['train_gen_tokens'] == CAP for r in ledger.values())
            and len({r['stream_sha'] for r in ledger.values()}) == 1, 'budget_match_failed')
    summary = dict(comparisons=checks, training=ledger, budget_match=True, seed=SEED,
                   inference_scope='one-seed screening', stage0_gate_override_by_user=True,
                   v41_reference=str(REFERENCE), v41_reference_sha=file_sha(REFERENCE))
    if auxiliary:
        summary.update(primary_comparisons={key: checks[key] for key in (f'{M}_vs_{B}', f'{M}_vs_init_eval')},
                       auxiliary_comparisons=compare(((B_ROOT, 'init_eval'), (B_ROOT, B), (M, B_ROOT))))
    write_json(run / 'stage1_summary.json', summary)
