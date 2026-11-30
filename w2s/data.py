"""Fixed disjoint GSM8K train/test subsets and an offline synthetic smoke fixture."""
import hashlib
import json
from pathlib import Path
import random
import re
from collections import Counter, defaultdict

from datasets import load_dataset

MATH_REVISION = '21a5633873b6a120296cce3e2df9d5550074f4a3'


def read_math_source(directory, source_manifest):
    """Verify pinned local parquet bytes before returning any source examples."""
    import pyarrow.parquet as pq
    directory = Path(directory).resolve()
    manifest = json.loads(Path(source_manifest).read_text(encoding='utf-8'))
    if manifest.get('repo') != 'EleutherAI/hendrycks_math' or manifest.get('revision') != MATH_REVISION:
        raise ValueError('MATH source revision is not pinned to the declared contract')
    files = manifest['files']
    if len(files) != 14 or len({f['file'] for f in files}) != 14:
        raise ValueError('Expected fourteen distinct topic/split parquet assets')
    rows, verified = [], []
    for asset in sorted(files, key=lambda item: item['file']):
        path = (directory / asset['file']).resolve()
        if not path.is_relative_to(directory):
            raise ValueError('Source path escapes dataset directory')
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != asset['sha256']:
            raise ValueError('MATH parquet hash mismatch: ' + asset['file'])
        topic = Path(asset['file']).parts[0]
        split = Path(asset['file']).name.split('-')[0]
        if split not in ('train', 'test'):
            raise ValueError('Unexpected original source split')
        table = pq.read_table(path).to_pylist()
        if len(table) != asset['rows']:
            raise ValueError('MATH parquet row count mismatch')
        verified.append(dict(file=asset['file'], sha256=digest, bytes=len(payload), rows=len(table)))
        for index, row in enumerate(table):
            rows.append(dict(row, source_id=f'{topic}/{split}/{index}', original_split=split, topic=topic,
                             problem_sha256=hashlib.sha256(row['problem'].encode('utf-8')).hexdigest()))
    if len(rows) != 12500 or Counter(r['original_split'] for r in rows) != {'train': 7500, 'test': 5000}:
        raise ValueError('Expected original MATH train=7500, test=5000')
    return rows, verified


def partition_math(rows, *, seed=20261125, sizes=None, original_test_hashes=()):
    """Deterministic level/topic round-robin; reserve original test hashes first."""
    sizes = sizes or dict(g1_debug=32, g1=200, g2=128, g2_reserve=128, dev=256)
    ordered = sorted(rows, key=lambda r: (r['original_split'] != 'test', r['source_id']))
    seen_ids, seen_hashes, filtered, unique = set(), set(), Counter(), []
    reserved_test = set(original_test_hashes)
    for row in ordered:
        if row['original_split'] == 'train' and row['problem_sha256'] in reserved_test:
            filtered['matches_original_test_problem'] += 1
            continue
        if row['source_id'] in seen_ids or row['problem_sha256'] in seen_hashes:
            filtered['duplicate_source_or_exact_problem'] += 1
            continue
        seen_ids.add(row['source_id'])
        seen_hashes.add(row['problem_sha256'])
        unique.append(row)
    partitions = dict(sealed_test=[r for r in unique if r['original_split'] == 'test'])
    groups = defaultdict(list)
    for row in unique:
        if row['original_split'] == 'train':
            groups[(row['level'], row['topic'])].append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    keys = sorted(groups)
    rng.shuffle(keys)
    interleaved = []
    while any(groups.values()):
        for key in keys:
            if groups[key]:
                interleaved.append(groups[key].pop())
    cursor = 0
    if len(interleaved) <= sum(sizes.values()):
        raise ValueError('Eligible MATH train pool is too small for disjoint reservations')
    for name, size in sizes.items():
        if name in ('sealed_test', 'actor_train') or size <= 0:
            raise ValueError('Invalid reservation')
        partitions[name] = interleaved[cursor:cursor + size]
        cursor += size
    partitions['actor_train'] = interleaved[cursor:]
    assert len({r['problem_sha256'] for pool in partitions.values() for r in pool}) == sum(map(len, partitions.values()))
    return partitions, dict(filtered)


def load_math_partition(manifest_path, partition, tokenizer):
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest['revision'] != MATH_REVISION or partition == 'sealed_test':
        raise ValueError('Frozen probes require the pinned non-test partition')
    asset = manifest['partitions'][partition]
    data_path = (path.parent / asset['file']).resolve()
    if not data_path.is_relative_to(path.parent.resolve()):
        raise ValueError('Partition path escapes prepared directory')
    payload = data_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != asset['sha256']:
        raise ValueError('Prepared MATH partition hash mismatch')
    rows = [json.loads(line) for line in payload.decode('utf-8').splitlines()]
    if len(rows) != asset['questions'] or any(r['original_split'] != 'train' for r in rows):
        raise ValueError('Prepared MATH partition count/split mismatch')
    if len({r['source_id'] for r in rows}) != len(rows) or len({r['problem_sha256'] for r in rows}) != len(rows):
        raise ValueError('Prepared MATH partition contains duplicate questions')
    for row in rows:
        row['id'] = row['source_id']
        row['prompt'] = tokenizer.apply_chat_template([
            dict(role='system', content='Solve the problem step by step. End with one final \\boxed{answer}. '
                 'Use a single exact real constant; write fractions as integer ratios.'),
            dict(role='user', content=row['problem'])], tokenize=True, add_generation_prompt=True)
    return rows, manifest


def make_prompt(tokenizer, question):
    return tokenizer.apply_chat_template([
        {'role': 'system', 'content': 'Solve the problem step by step. End with #### followed by only the numeric answer.'},
        {'role': 'user', 'content': question},
    ], tokenize=True, add_generation_prompt=True)


def load_examples(args, tokenizer):
    if args.smoke:
        examples = [{'id': f'synthetic/{i}', 'prompt': [1, 4 + i, 3], 'answer': '#### 1'} for i in range(4)]
        return examples, examples[:2], {'source': 'synthetic random-model plumbing only'}
    files = {}
    if getattr(args, 'data_dir', None):
        files = {split: sorted(Path(args.data_dir).glob(f'{split}*.parquet')) for split in ['train', 'test']}
        if any(not paths for paths in files.values()):
            raise ValueError('Offline data-dir must contain both train and test parquet files')
        data = load_dataset('parquet', data_files={k: [str(p) for p in v] for k, v in files.items()})
    else:
        data = load_dataset('openai/gsm8k', 'main', revision=args.data_revision)

    def subset(split, count):
        order = data[split].shuffle(seed=args.data_seed)
        rows = []
        for i, row in enumerate(order):
            prompt = make_prompt(tokenizer, row['question'])
            if len(prompt) <= args.max_prompt_tokens:
                rows.append({'id': f'{split}/shuffled/{i}', 'prompt': prompt, 'answer': row['answer']})
                if len(rows) == count:
                    break
        if len(rows) != count:
            raise ValueError(f'Only {len(rows)} eligible {split} examples; requested {count}')
        return rows

    offset = getattr(args, 'train_offset', 0)
    if getattr(args, 'development_eval', False):
        pool = subset('train', offset + args.train_size + args.eval_size)
        train, evaluation = pool[offset:offset + args.train_size], pool[offset + args.train_size:]
    else:
        train, evaluation = subset('train', args.train_size + offset)[offset:], subset('test', args.eval_size)
    return train, evaluation, {
        'evaluation_split': 'train_development' if getattr(args, 'development_eval', False) else 'test',
        'dataset': 'openai/gsm8k', 'config': 'main', 'revision': args.data_revision,
        'train_fingerprint': data['train']._fingerprint, 'test_fingerprint': data['test']._fingerprint,
        'local_file_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for paths in files.values() for p in paths},
    }
