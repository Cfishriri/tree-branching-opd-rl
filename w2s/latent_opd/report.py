"""Seed-paired, competition-stratified whole-question inference. All scores are fractions."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .eval_runner import publish_file


@dataclass(frozen=True)
class Outcome:
    correct: bool
    truncated: bool
    format_error: bool
    length: int

    def __post_init__(self):
        if (self.length < 0 or any(type(x) is not bool for x in
                                   (self.correct, self.truncated, self.format_error))
                or self.correct and (self.truncated or self.format_error)):
            raise ValueError('inconsistent strict outcome')


def _panel(requests, pairs, repeats, seed):
    groups = defaultdict(list)
    for r in requests:
        groups[r.panel, r.qid].append(r)
    strata = defaultdict(list)
    for i, (panel, _) in enumerate(groups):
        strata[panel].append(i)
    effects = np.empty((len(pairs), len(groups)))
    categories = {key: dict(wins=0, losses=0, ties=0) for key in ('neither', 'one', 'both')}
    metadata = {k: dict(correct=0, format_error=0, length=0, truncated=0) for k in ('D', 'L')}
    for j, (direct, latent) in enumerate(pairs):
        for i, rows in enumerate(groups.values()):
            delta = 0
            for row in rows:
                d, l = direct[row], latent[row]
                diff = int(l.correct)-int(d.correct)
                delta += diff
                counts = categories[('neither', 'one', 'both')[int(d.truncated)+int(l.truncated)]]
                counts[{-1: 'losses', 0: 'ties', 1: 'wins'}[diff]] += 1
                for label, obs in [('D', d), ('L', l)]:
                    for key in metadata[label]:
                        metadata[label][key] += getattr(obs, key)
            effects[j, i] = delta/len(rows)
    q = effects.mean(0)  # paired repetitions, then training seeds, before resampling
    rng = np.random.default_rng(seed)
    bootstrap = np.zeros(repeats)
    for indices in strata.values():
        sample = rng.choice(indices, (repeats, len(indices)), replace=True)
        bootstrap += q[sample].sum(1)/len(q)
    flips = rng.choice([-1, 1], size=(repeats, len(q)))
    extreme = np.count_nonzero(np.abs((flips*q).sum(1)) >= abs(q.sum()))
    deltas = effects.mean(1)
    multiple = len(pairs) > 1
    if multiple:
        leave_one = (deltas.sum()-deltas)/(len(pairs)-1)
    n = len(requests)*len(pairs)
    metrics = {k: dict(score=m['correct']/n, format_error_rate=m['format_error']/n,
                       mean_length=m['length']/n, truncation_rate=m['truncated']/n)
               for k, m in metadata.items()}
    return dict(questions=len(q), requests_per_seed=len(requests), delta=float(q.mean()),
                by_seed=deltas.tolist(), seed_sd=float(deltas.std(ddof=1)) if multiple else None,
                leave_one_range=[float(leave_one.min()), float(leave_one.max())] if multiple else None,
                pair0=float(deltas[0]), pair12=float(deltas[1:].mean()) if multiple else None,
                ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
                question_sign_flip_two_sided=(1+int(extreme))/(repeats+1),
                truncation=categories, metrics=metrics)


def paired_report(ledger, pairs, *, repeats=10000, seed=20261216):
    """Pair 0 alone or all three (D, L) mappings keyed by the exact assets.Request, including seed."""
    expected = set(ledger.generation)
    if (len(pairs) not in (1, 3) or repeats < 1 or len(expected) != 3888 or len(ledger.main) != 2880
            or len(ledger.extension) != 1488 or len(set(ledger.main) & set(ledger.extension)) != 480
            or any(set(side) != expected for pair in pairs for side in pair)):
        raise ValueError('expected one or three complete paired panels with shared AIME26 prefixes')
    return dict(independent_questions=len({(r.panel, r.qid) for r in expected}),
                physical_requests=len(expected), bootstrap_repeats=repeats, statistics_seed=seed,
                main=_panel(ledger.main, pairs, repeats, seed),
                extension=_panel(ledger.extension, pairs, repeats, seed))


def publish_report(directory, result):
    directory = Path(directory)
    lines = ['# Paired evaluation: L minus D', '',
             f"{result['independent_questions']} distinct questions; {result['physical_requests']} generations per model.",
             'Intervals resample whole questions within competitions, not training seeds.', '']
    for key, title in [('main', 'AIME 24–26 @32'), ('extension', 'AIME 26 + HMMT @16')]:
        x = result[key]
        lo, hi = x['ci95']
        lines.extend([f'## {title} ({x["questions"]} questions)', '',
                      f"L − D: {x['delta']:.3%}; two-sided 95% CI [{lo:.3%}, {hi:.3%}]."])
        if x['pair12'] is None:
            lines.extend([f"Stage 1a: Pair 0 only ({x['pair0']:.3%}). No between-seed estimates.", ''])
        else:
            lines.extend([f"Pair 0: {x['pair0']:.3%}; independent pairs 1–2: {x['pair12']:.3%}.",
                          'Seed deltas: '+', '.join(f'{v:.3%}' for v in x['by_seed'])
                          +f"; sample SD: {x['seed_sd']:.3%}.", ''])
    publish_file(directory/'report.json', result)
    publish_file(directory/'report.md', '\n'.join(lines))
