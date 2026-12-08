"""Benchmark data, public state, and training-only teacher context."""
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

from colab import alfworld_disagreement_opd as base
from w2s.musique_frontier_pi.data import read, score


@dataclass(frozen=True)
class Task:
    task_id: str
    kind: str
    split: str
    data: object


@dataclass(frozen=True)
class State:
    observation: str
    legal: tuple = ()
    reward: float = 0.0
    done: bool = False

    @property
    def won(self):
        return self.reward == 1.0


def stratified(tasks, seed):
    groups = {}
    for task in tasks:
        groups.setdefault(task.kind, []).append(task)
    buckets = [sorted(groups[kind], key=lambda t: (base.keyed_seed(seed, t.task_id), t.task_id))
               for kind in sorted(groups)]
    return [bucket[i] for i in range(max(map(len, buckets))) for bucket in buckets if i < len(bucket)]


def require_train(task):
    if task.split != 'train':
        raise ValueError(f'Privileged context is training-only: {task.task_id}')


class AlfGame:
    def __init__(self):
        self.game = base.Game()

    def reset(self, task, seed, privilege):
        if privilege:
            require_train(task)
        self.game.load(task.data, seed, privilege)
        state = self.game.env.reset()
        facts = base.initial_locations(state, task.data.object_kind) if privilege else ()
        if privilege:
            self.game.env.request_infos.facts = False
        return self.public(state, False), facts

    @staticmethod
    def public(state, done):
        p = base.public_state(state, done)
        return State(p.observation, p.admissible, float(p.won), p.done)

    def step(self, command):
        state, _, done = self.game.env.step(command)
        return self.public(state, done)

    def close(self):
        self.game.close()


def science_facts(tree, description):
    goal = ' '.join(description.replace('Task Description:', '', 1).split())
    words = set(re.findall(r'[a-z]{3,}', goal.lower())) - {
        'the', 'and', 'your', 'task', 'with', 'then', 'first', 'will', 'that', 'from', 'into', 'for',
        'which', 'this', 'some', 'you', 'one', 'are', 'use', 'using', 'take', 'has', 'have',
    }
    locations = set()

    def visit(node, parents):
        name = node.get('name', '')
        if not name or node.get('isDeleted'):
            return
        tokens = set(re.findall(r'[a-z]{3,}', name.lower()))
        material = (node.get('propMaterial') or {}).get('substanceName', '')
        if len(parents) >= 2 and (tokens & words or material.lower() in words):
            locations.add((name, ' > '.join(parents[1:])))
        for child in node.get('contents', {}).values():
            visit(child, (*parents, name))

    visit(tree, ())
    return (f'Task and subgoal targets: {goal}',
            *(f'Initial location: {name} in {path}.' for name, path in sorted(locations)[:32]))


class ScienceGame:
    def __init__(self):
        from scienceworld import ScienceWorldEnv

        self.env = ScienceWorldEnv()

    def reset(self, task, seed, privilege):
        if privilege:
            require_train(task)
        self.env.load(task.kind, task.data, 'easy')
        observation, info = self.env.reset()
        self.description = info['taskDesc']
        facts = science_facts(self.env.getObjectTree(), self.description) if privilege else ()
        return self.public(observation, info, False), facts

    def public(self, observation, info, done):
        return State(f'{self.description}\n\n{observation}', tuple(sorted(info['valid'])),
                     max(0.0, info['score']) / 100.0, bool(done))

    def step(self, command):
        observation, _, done, info = self.env.step(command)
        return self.public(observation, info, done)

    def close(self):
        if self.env is None:
            return
        env, self.env = self.env, None
        process = env._gateway.java_process
        try:
            env.close()
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class SearchGame:
    def __init__(self, index, tokenizer, train_labels, eval_labels):
        self.index, self.tokenizer = index, tokenizer
        self.train_labels, self.eval_labels = train_labels, eval_labels

    def passage(self, key, aliases=()):
        title, body = self.index.documents[key]
        text = f'{title}: {body}'
        for alias in sorted(set(aliases), key=lambda a: (-len(a), a)):
            if alias.strip():
                text = re.sub(r'(?<!\w)' + re.escape(alias) + r'(?!\w)', '[redacted]', text, flags=re.I)
        tokens = self.tokenizer.encode(text, add_special_tokens=False)[:128]
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def reset(self, task, seed, privilege):
        if privilege:
            require_train(task)
        self.task = task
        self.calls = 0
        self.labels = (self.train_labels if task.split == 'train' else self.eval_labels)[task.task_id]
        facts = ()
        if privilege:
            keys = sorted({key for key, _ in self.labels['support']})
            facts = tuple(self.passage(key, self.labels['answers']) for key in keys)
        return State(task.data), facts

    def step(self, command):
        kind, text = command
        if kind == 'answer':
            return State('', reward=float(score(text, self.labels)[0]), done=True)
        if kind != 'search' or not text:
            return State('Use <search>query</search> or <answer>short answer</answer>.')
        self.calls += 1
        query = self.tokenizer.encode(text, add_special_tokens=False)
        if len(query) > 12:
            return State('Search query exceeded 12 tokens. Use a shorter query.')
        hits = '\n'.join(self.passage(key) for key in self.index.top3(text))
        return State('<information>\n' + hits + '\n</information>')

    def close(self):
        pass


@dataclass(frozen=True)
class Benchmark:
    name: str
    game: object
    train: list
    curve: list
    final: list
    search: bool = False


def science_tasks():
    game = ScienceGame()
    try:
        train, dev = [], []
        for family in sorted(game.env.get_task_names()):
            game.env.load(family, 0, 'easy')
            tr, va = game.env.get_variations_train(), game.env.get_variations_dev()
            if tr and va:
                if set(tr) & set(va):
                    raise ValueError(f'ScienceWorld split overlap in {family}')
                train.extend(Task(f'{family}:{i}', family, 'train', i) for i in tr)
                dev.extend(Task(f'{family}:{i}', family, 'dev', i) for i in va)
        return train, dev
    finally:
        game.close()


def load(name, root, tokenizer, seed):
    if name == 'alfworld':
        data = Path(root) / 'data/alfworld'
        data = next(p for p in (data / 'json_2.1.1', data) if (p / 'train').is_dir())
        train, final = [
            [Task(t.task_id, t.kind, split, t) for t in base.roster(data, split, count)]
            for split, count in (('train', 3553), ('valid_unseen', 134))]
        return Benchmark(name, AlfGame, stratified(train, seed), stratified(final, seed)[:32], final)
    if name == 'scienceworld':
        train, dev = science_tasks()
        final = stratified(dev, seed)[:120]
        if len(final) != 120 or len({t.kind for t in final}) > 30:
            raise ValueError('Cannot construct the frozen ScienceWorld evaluation panels')
        return Benchmark(name, ScienceGame, stratified(train, seed), final[:30], final)
    if name != 'musique':
        raise ValueError(f'Unknown benchmark: {name}')
    from w2s.musique_frontier_pi.bm25 import BM25

    index_dir = Path(root) / 'data/musique/bm25_index_v1'
    train_public, dev_public = [read(index_dir / (s + '_public.json')) for s in ('train', 'dev')]
    panel = read(index_dir / 'main_panel.json')
    if len(train_public) != 19_938 or len(panel) != 400 or len(set(panel)) != 400:
        raise ValueError('Unexpected MuSiQue dataset or panel size')
    train = [Task(q, q[0], 'train', text) for q, text in train_public.items()]
    final = [Task(q, q[0], 'dev', dev_public[q]) for q in panel]
    index = BM25.load(index_dir)
    train_labels, dev_labels = [read(index_dir / (s + '_sealed.json')) for s in ('train', 'dev')]
    return Benchmark(name, lambda: SearchGame(index, tokenizer, train_labels, dev_labels),
                     stratified(train, seed), stratified(final, seed)[:64], final, search=True)
