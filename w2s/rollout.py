"""Question-level groups with branch prefixes excluded from the policy loss."""
from dataclasses import dataclass
import random
import time

from .core import candidate_nodes, teachability


@dataclass
class Sample:
    prompt: list
    completion: list
    train_start: int
    old_logps: list
    ended: bool

    @property
    def loss_tokens(self):
        return len(self.completion) - self.train_start


class Collector:
    def __init__(self, backend, weak, args):
        self.backend, self.weak, self.args = backend, weak, args
        self.rng = random.Random(args.seed)

    def collect(self, prompt):
        a, b = self.args, self.backend
        if a.method == 'grpo':
            draws = b.sample(prompt, a.group_size, a.max_new_tokens)
            return [Sample(prompt, x.tokens, 0, x.logps, x.ended) for x in draws], {}
        draws = b.sample(prompt, 1, a.max_new_tokens)
        if not draws:
            return [], {}
        main = draws[0]
        siblings = getattr(a, 'sibling_groups', False)
        samples = [] if siblings else [Sample(prompt, main.tokens, 0, main.logps, main.ended)]
        metadata = {'untrained_main_tokens': len(main.tokens)} if siblings else {}
        length = len(main.tokens) - int(main.ended)
        nodes = candidate_nodes(length, a.node_stride, a.max_candidates, a.min_suffix)
        if not nodes or b.ledger.remaining == 0:
            extra = b.sample(prompt, a.group_size if siblings else a.group_size - 1, a.max_new_tokens)
            samples.extend(Sample(prompt, x.tokens, 0, x.logps, x.ended) for x in extra)
            return samples, dict(metadata, fallback_independent=True, nodes=[])
        if a.method == 'weak':
            weak_lp = b.weak_logps(self.weak, prompt, main.tokens[:max(nodes)])
            scores = teachability(main.logps[:max(nodes)], weak_lp, nodes, a.score_window)
        elif a.method == 'entropy':
            scores = [sum(main.entropies[max(0, n - a.score_window):n]) / min(n, a.score_window) for n in nodes]
        elif a.method == 'learned':
            from .teachability_labels import strong_features
            b.sync()
            started = time.perf_counter()
            predictions = []
            for n in nodes:
                features = dict(prompt_tokens=prompt, prefix_tokens=main.tokens[:n], node=n,
                                remaining_limit=a.max_new_tokens - n,
                                strong_features=strong_features(main, n, a.score_window, a.max_new_tokens,
                                                                b.model.config.vocab_size))
                predictions.append(self.weak.predict(features, len(main.tokens)))
                b.ledger.weak_forward_tokens += len(prompt) + n
            b.sync()
            b.scoring_seconds += time.perf_counter() - started
            scores = [p['score'] for p in predictions]
            metadata['node_predictions'] = predictions
        else:
            scores = [self.rng.random() for _ in nodes]
        chosen = sorted(range(len(nodes)), key=lambda i: scores[i], reverse=True)[:a.top_k]
        for rank, i in enumerate(chosen):
            available = a.group_size if siblings else a.group_size - 1
            count = available // len(chosen) + int(rank < available % len(chosen))
            n = nodes[i]
            for x in b.sample(prompt + main.tokens[:n], count, a.max_new_tokens - n):
                samples.append(Sample(prompt, main.tokens[:n] + x.tokens, n, x.logps, x.ended))
        return samples, dict(metadata, nodes=nodes, scores=scores, selected=[nodes[i] for i in chosen])
