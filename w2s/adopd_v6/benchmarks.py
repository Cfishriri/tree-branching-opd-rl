"""V6 panel pins, fresh ScienceWorld JVMs, and MuSiQue privilege filtering."""
from dataclasses import dataclass
from pathlib import Path

from w2s.unified_disagreement_opd import benchmarks as existing
from w2s.musique_frontier_pi.data import read, score
from w2s.musique_frontier_pi.bm25 import BM25

from .action import alias_patterns, reject_leak, scrub_passage


def load_alfworld_full(root, tokenizer, seed):
    bench = existing.load('alfworld', root, tokenizer, seed)
    data = Path(root) / 'data/alfworld'
    data = next(path for path in (data / 'json_2.1.1', data) if (path / 'train').is_dir())
    seen = [existing.Task(task.task_id, task.kind, 'valid_seen', task)
            for task in existing.base.roster(data, 'valid_seen', 140)]
    return bench, {'valid_unseen': bench.final, 'valid_seen': seen}


@dataclass(frozen=True)
class ScienceState(existing.State):
    raw_score: float = 0.0


class ScienceGame(existing.ScienceGame):
    def public(self, observation, info, done):
        raw = float(info['score'])
        return ScienceState(f'{self.description}\n\n{observation}', tuple(sorted(info['valid'])),
                            max(0.0, raw) / 100, bool(done), raw)


class SearchGame(existing.SearchGame):
    def reset(self, task, seed, privilege):
        state, _ = super().reset(task, seed, False)
        if not privilege:
            return state, ()
        existing.require_train(task)
        patterns = alias_patterns(self.labels['answers'])
        keys = sorted({entry[0] for entry in self.labels['support']})
        facts = tuple(scrub_passage(': '.join(self.index.documents[key]), self.tokenizer, patterns)
                      for key in keys)
        reject_leak('\n'.join(facts), patterns)
        return state, facts

    def result(self, answer):
        return score(answer, self.labels)


def load(name, root, run, tokenizer, seed):
    if name == 'alfworld':
        return existing.load(name, root, tokenizer, seed)
    if name == 'scienceworld':
        manifest = read(run / 'scienceworld_manifest.json')
        groups = {split: [existing.Task(f'{family}:{var}', family, split, var) for family, var in manifest[split]]
                  for split in ('train', 'dev_curve', 'dev_final', 'test_final')}
        panels = [set(task.task_id for task in tasks) for tasks in groups.values()]
        if (tuple(len(groups[split]) for split in ('dev_curve', 'dev_final', 'test_final')) != (10, 40, 60)
                or len(set.union(*panels)) != sum(map(len, groups.values()))):
            raise ValueError('Invalid frozen ScienceWorld panels')
        return existing.Benchmark(name, ScienceGame, groups['train'], groups['dev_curve'],
                                  [*groups['dev_final'], *groups['test_final']])
    if name != 'musique':
        raise ValueError(f'Unknown benchmark {name}')
    directory = root / 'data/musique/bm25_index_v1'
    train, dev = (read(directory / (part + '_public.json')) for part in ('train', 'dev'))
    labels, dev_labels = (read(directory / (part + '_sealed.json')) for part in ('train', 'dev'))
    panel = read(directory / 'main_panel.json')
    if len(train) != 19_938 or len(panel) != 400 or len(set(panel)) != 400 or set(train) & set(panel):
        raise ValueError('Invalid frozen MuSiQue panels')
    train = [existing.Task(key, key[0], 'train', question) for key, question in train.items()]
    final = [existing.Task(key, key[0], 'dev', dev[key]) for key in panel]
    index = BM25.load(directory)
    return existing.Benchmark(name, lambda: SearchGame(index, tokenizer, labels, dev_labels),
                              existing.stratified(train, seed), existing.stratified(final, seed)[:64], final, True)
