"""Freeze the first forty baseline failures per stratum, independent of execution order."""
import time

from .bm25 import BM25
from .data import append, digest, dump, read, score
from .policy import Policy
from .trainer import observe, stop_if


def candidates(public, main, panel_seed):
    remaining = set(public) - set(main)
    return {hop: sorted((q for q in remaining if int(q[0]) == hop), key=lambda q: (digest(panel_seed, 'hard', q), q))
            for hop in (3, 4)}


def panel_worker(run, cfg, slot):
    from pathlib import Path

    root = Path(cfg['index'])
    public = read(root / 'dev_public.json')
    main = read(root / 'main_panel.json')
    panel_seed = cfg['panel_seed']
    panel = candidates(public, main, panel_seed)
    index = BM25.load(root)
    policy = Policy(cfg['model'], adapters=False, seed=panel_seed)
    check = lambda: stop_if(run)
    seconds = time.monotonic()
    for hop, ids in panel.items():
        for ordinal in range(slot, len(ids), 4):
            check()
            if (run / f'hard_{hop}_ready.json').exists():
                break
            qid = ids[ordinal]
            raw = []
            for i in range(4):
                response = observe(policy, index, public, qid, (panel_seed, 'hard_selection', qid, i), False, check)
                raw.append(response)
                append(run / f'hard_progress_{slot}.jsonl', dict(id=qid, hop=hop, ordinal=ordinal, chain=i,
                                                                 tokens=response['tokens'], calls=response['calls'],
                                                                 elapsed_seconds=time.monotonic() - seconds))
            append(run / f'hard_raw_{slot}.jsonl', dict(id=qid, hop=hop, ordinal=ordinal, responses=raw))
    dump(run / f'hard_slot_{slot}.json', dict(seconds=time.monotonic() - seconds, model_stats=policy.stats,
                                             peak_reserved_bytes=policy.memory()))


def load_pending(path, offset):
    import json

    if not path.exists():
        return offset, []
    with path.open('rb') as f:
        f.seek(offset)
        items = []
        while (line := f.readline()).endswith(b'\n'):
            items.append(json.loads(line))
            offset = f.tell()
    return offset, items


def freeze(run, cfg, workers):
    from pathlib import Path

    root = Path(cfg['index'])
    by_hop = candidates(read(root / 'dev_public.json'), read(root / 'main_panel.json'), cfg['panel_seed'])
    sealed = read(root / 'dev_sealed.json')
    offsets, chosen, cursor, records = [0] * 4, {3: [], 4: []}, {3: 0, 4: 0}, {3: {}, 4: {}}
    while True:
        stop_if(run)
        for slot in range(4):
            offsets[slot], batch = load_pending(run / f'hard_raw_{slot}.jsonl', offsets[slot])
            for row in batch:
                hop, qid, ordinal = row['hop'], row['id'], row['ordinal']
                if ordinal % 4 != slot or by_hop[hop][ordinal] != qid or ordinal in records[hop]:
                    raise RuntimeError('hard panel shard ordering violation')
                k = sum(score(r['answer'], sealed[qid])[0] for r in row['responses'])
                records[hop][ordinal] = k
                append(run / 'hard_preselection_scored.jsonl', dict(hop=hop, id=qid, ordinal=ordinal, k_pre=k))
        for hop, ids in by_hop.items():
            while len(chosen[hop]) < 40 and cursor[hop] in records[hop]:
                i = cursor[hop]
                cursor[hop] += 1
                if records[hop][i] == 0:
                    chosen[hop].append(ids[i])
                if len(chosen[hop]) == 40:
                    dump(run / f'hard_{hop}_ready.json', dict(hop=hop, ids=chosen[hop], prefix=cursor[hop]))
        codes = [p.poll() for p in workers]
        if any(code not in (None, 0) for code in codes):
            raise RuntimeError(f'hard panel workers failed: {codes}')
        if all(code == 0 for code in codes):
            if not all(len(x) == 40 for x in chosen.values()):
                if any((run / f'hard_raw_{i}.jsonl').exists() and (run / f'hard_raw_{i}.jsonl').stat().st_size > offsets[i]
                       for i in range(4)):
                    continue
                raise RuntimeError(f'hard_panel_infeasible: {[len(x) for x in chosen.values()]}')
            break
        time.sleep(.3)
    ids = chosen[3] + chosen[4]
    dump(run / 'hard_panel.json', dict(ids=ids, sha256=digest(*ids), stratified={3: 40, 4: 40},
        prefixes=cursor, examined={k: len(v) for k, v in records.items()}, seed=cfg['panel_seed']))
