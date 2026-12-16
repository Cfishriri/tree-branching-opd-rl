import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import torch

from .common import CACHE, RUN, atomic, log, read, stop
from .tokens import prompt

PANELS = {'dev': (8192, 1), 'math500': (8192, 1), 'aime24': (15360, 2),
          'aime25': (15360, 2), 'human': (4096, 1)}


def sandbox(source):
    with tempfile.TemporaryDirectory() as tmp:
        try:
            result = subprocess.run([sys.executable, '-I', '-S', '-B', str(Path(__file__).with_name('sandbox.py'))],
                                    input=source.encode(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    cwd=tmp, timeout=6, close_fds=True, env={'LANG': 'C.UTF-8'})
        except subprocess.TimeoutExpired:
            return False, 'timeout'
    if result.returncode == 20:
        return True, 'passed'
    if result.returncode == 1:
        raise OSError('Sandbox initialization failed')
    return False, 'failed' if result.returncode == 10 else 'resource_limit'


def grade(text, row):
    final = text.rsplit('</think>', 1)[-1].strip()
    if 'entry' in row:
        blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', final, re.S | re.I)
        code = blocks[-1] if blocks else final
        src = code+'\n'+row['tests']+'\ncheck('+row['entry']+')\n'
        return sandbox(src)
    from math_verify import parse, verify
    if '\\boxed' not in final:
        return False, 'missing_box'
    prediction = parse(final, parsing_timeout=4)
    if not prediction:
        return False, 'unparsed'
    for gold in row['gold']:
        target = parse('\\boxed{'+gold+'}', parsing_timeout=4)
        if target and verify(target, prediction, timeout_seconds=4):
            return True, 'passed'
    return False, 'wrong'


def seeded(tag):
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:4], 'big')


@torch.no_grad()
def generate(model, tok, ids, invalid, cap, seed, evaluation=False, run=RUN):
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
    class CheckStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            if input_ids.shape[1] % 64 == 0:
                stop(run)
            return False
    stop(run)
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    width = max(map(len, ids))
    batch = torch.tensor([[tok.pad_token_id]*(width-len(p))+p for p in ids], device=device)
    lengths = torch.tensor(list(map(len, ids)), device=device)
    mask = torch.arange(width, device=device)[None, :] >= (width-lengths)[:, None]
    cfg = GenerationConfig(max_new_tokens=cap, do_sample=True, top_k=0, use_cache=True,
                           temperature=0.6 if evaluation else 1., top_p=0.95 if evaluation else 1.,
                           eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                           suppress_tokens=invalid)
    # No shared RNG history: identical seed schedule for all arms and resumptions.
    torch.manual_seed(seed)
    try:
        sequences = model.generate(input_ids=batch, attention_mask=mask.long(), generation_config=cfg,
                                   stopping_criteria=StoppingCriteriaList([CheckStop()]))
    finally:
        model.train(was_training)
    result = []
    for row in sequences[:, width:].tolist():
        if tok.eos_token_id in row:
            row = row[:row.index(tok.eos_token_id)+1]
        result.append(row)
    return result


def evaluate(path, model, tok, invalid, curve=False):
    summary = {}
    for name, (cap, repeats) in PANELS.items():
        if curve and name != 'dev':
            continue
        rows = read(CACHE/(name+'.json'))
        if curve:
            rows = rows[:64]
        batch = 8 if cap > 8192 else 16
        records = []
        for rep in range(repeats):
            for i in range(0, len(rows), batch):
                stop()
                tag = f'{name}-{rep}-{i}'
                out = path/(tag+'.json')
                group = rows[i:i+batch]
                if not out.exists():
                    ids = [prompt(tok, r['text'], name == 'human')[0] for r in group]
                    start = time.monotonic()
                    raw = path/(tag+'.raw.json')
                    if not raw.exists():
                        ys = generate(model, tok, ids, invalid, cap, seeded(tag), evaluation=True)
                        duration = time.monotonic()-start
                        atomic(raw, dict(seconds=duration, outputs=ys))
                    blob = read(raw)
                    scored = []
                    for row, y in zip(group, blob['outputs'], strict=True):
                        text = tok.decode(y, skip_special_tokens=False).removesuffix(tok.eos_token)
                        correct, status = grade(text, row)
                        scored.append(dict(id=row['id'], rep=rep, correct=correct, status=status,
                                           tokens=len(y), truncated=y[-1] != tok.eos_token_id, text=text))
                    atomic(out, scored)
                    log(panel=tag, seconds=blob['seconds'], tokens_s=sum(r['tokens'] for r in scored)/blob['seconds'])
                records.extend(read(out))
        scores = {r['id']: 0. for r in rows}
        for r in records:
            scores[r['id']] += float(r['correct'])/repeats
        if len(records) != len(rows)*repeats or len(scores) != len(rows):
            raise ValueError('Incomplete evaluation')
        summary[name] = dict(n=len(rows), pass1=sum(scores.values())/len(rows), scores=scores,
                             mean_length=sum(x['tokens'] for x in records)/len(records),
                             truncated=sum(x['truncated'] for x in records))
        log(panel=name, pass1=summary[name]['pass1'], n=len(rows))
    atomic(path/'scores.json', summary)
    return summary
