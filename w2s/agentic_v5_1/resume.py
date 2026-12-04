"""CPU-only verification and scoring layout for the completed V5.1 Phase 1."""
from heapq import merge
import hashlib
import json
import shutil

from w2s.agentic.data_manifest import digest as file_sha
from w2s.agentic_v5_stage0.handoff import idle
from .protocol import ROOT, STAGE0_PROTOCOL_SHA, STAGE1_ROSTER_SHA, TRAIN_SHA, list_sha, next_phase, require, write_json

PHASE1_SOURCE = ROOT / 'runs/v5_1_32b8b_20261204_015203'
PHASE1_SHA256 = {
    'roster.json': STAGE1_ROSTER_SHA,
    'rollouts_part0.jsonl': 'b8dfd1def85a45a658c895e1773f6dc36856b7da19f4fa3677b9bb54ff8698ae',
    'rollouts_part1.jsonl': 'cc5ca5c93e8025df359272843cbe66dc2d442aadce1561ca8613515cf694309a',
    'rollout_done_part0.json': '26841d47e9511a7253e2a8755161608ff579705304d8ac5403d8ac3dc5717b7f',
    'rollout_done_part1.json': '7b882b6676c88d09147b9a3d801f61b33762a76e5de10336ac476c9fd9c98554',
    'batched_parity_part0.json': 'd00813c0c22e610a57895a77e530e48ba88446cb47f58c62e30fd7fd23305db8',
    'batched_parity_part1.json': 'f0932e84c783d215668e66bca37979df4b1c6b99d899fe0070b3553560b9764e',
    'STOP': 'c6b93668464e503d5ecf2bf0ba6cb8844dd5393324a1999f0fcad6cec42c0fe2',
}


def stable_idle_uuids(rows, streaks, probed_at):
    current = {}
    for row in sorted(rows, key=lambda row: row['index']):
        if idle(row):
            uuid = row['uuid']
            count, first = streaks.get(uuid, (0, probed_at))
            current[uuid] = count + 1, first
    streaks.clear()
    streaks.update(current)
    return [uuid for uuid, (count, first) in current.items() if count >= 3 and probed_at - first >= 10]


def initial_phase(*, resume):
    return 'score' if resume else next_phase()


def read(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    with path.open('rb') as handle:
        for line in handle:
            yield json.loads(line)


def events(row):
    return row['prefix'] + [event for leaf in row['suffixes'] for event in leaf]


def balanced_score_parts(weights):
    parts, totals = [[], []], [0, 0]
    for index in sorted(range(len(weights)), key=lambda i: (-weights[i], i)):
        part = 0 if totals[0] <= totals[1] else 1
        parts[part].append(index)
        totals[part] += weights[index]
    return [sorted(part) for part in parts]


def rollout_rows(run, indices):
    selected = set(indices)
    for part in range(2):
        with (run / f'rollouts_part{part}.jsonl').open('rb') as handle:
            for index, line in enumerate(handle, start=48 * part):
                if index in selected:
                    yield json.loads(line)


def ordered_score_rows(diagnostic, parts, scores):
    def indexed(indices, rows):
        for index, row in zip(indices, rows, strict=True):
            require(row['task_id'] == diagnostic[index]['task_id'], 'Stage 0 score/task alignment')
            yield index, row

    require(len(parts) == len(scores) == 2 and all(p == sorted(p) for p in parts)
            and sorted(parts[0] + parts[1]) == list(range(len(diagnostic))), 'Stage 0 score partition coverage')
    for _, row in merge(*(indexed(part, rows) for part, rows in zip(parts, scores)), key=lambda item: item[0]):
        yield row


def intake_phase1(run, source=PHASE1_SOURCE, hashes=PHASE1_SHA256, *, stop=lambda: None):
    require(source.resolve() == source and source != run and hashes.keys() == PHASE1_SHA256.keys(),
            'unexpected Phase 1 source or SHA-256 manifest')
    for name, sha in hashes.items():
        stop()
        original = source / name
        require(original.resolve() == original and original.is_file(), f'invalid Phase 1 input: {name}')
        snapshot = original if name == 'STOP' else run / name
        if name != 'STOP':
            with original.open('rb') as src, snapshot.open('xb') as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            snapshot.chmod(0o444)
        require(file_sha(snapshot) == sha, f'Phase 1 SHA-256 mismatch: {name}')

    roster = read(run / 'roster.json')
    diagnostic, calibration = roster['diagnostic'], roster['calibration']
    screens = {row['task_id'] for row in diagnostic + calibration}
    stream = [row['task_id'] for row in roster['stream']]
    require(len(diagnostic) == 96 and len(calibration) == 12 and len(screens) == 108
            and not screens.intersection(stream) and list_sha(screens) == roster['list_sha']
            and hashlib.sha256(''.join(task + '\n' for task in stream).encode()).hexdigest() == roster['stream_sha']
            and roster['protocol_sha'] == STAGE0_PROTOCOL_SHA and roster['train_sha'] == TRAIN_SHA,
            'roster_integrity: Phase 1 cohorts or frozen hashes')

    weights = []
    for part in range(2):
        parity = read(run / f'batched_parity_part{part}.json')
        require(parity['pass'] is True and parity['teacher_decode_tokens'] == 0, 'Phase 1 numerical parity')
        done = read(run / f'rollout_done_part{part}.json')
        tokens = steps = 0
        for task, row in zip(diagnostic[48*part:48*(part+1)], jsonl(run / f'rollouts_part{part}.jsonl'), strict=True):
            stop()
            require(row['task'] == {key: task[key] for key in ('task_id', 'task_type', 'scene_group', 'template', 'depth')}
                    and row['complete'] is True and len(row['suffixes']) == len(row['terminals']) == 4
                    and all(t['won'] in (0, 1) for t in row['terminals']), 'Phase 1 rollout coverage')
            items = events(row)
            generated = sum(len(e['raw_ids']) for e in items)
            require(items and all(e['prompt_ids'] and len(e['raw_ids']) == len(e['student_logprobs']) > 0 for e in items)
                    and row['tokens'] == generated, 'Phase 1 rollout token integrity')
            tokens += generated
            steps += len(items)
            weights.append(sum(len(e['prompt_ids']) + len(e['raw_ids']) - 1 for e in items))
        require((done['forests'], done['tokens'], done['env_steps']) == (48, tokens, steps), 'Phase 1 completion ledger')

    parts = balanced_score_parts(weights)
    totals = [sum(weights[i] for i in part) for part in parts]
    write_json(run / 'score_plan.json', dict(indices=parts, teacher_input_tokens=totals))
    write_json(run / 'phase1_intake.json', dict(source=str(source), sha256=hashes, diagnostic_tasks=96,
               calibration_tasks=12, score_input_tokens=totals, score_forests=list(map(len, parts)),
               first_phase='score', reused_read_only=True, historical_stop_copied=False))
    return roster
