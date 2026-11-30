import random
from types import SimpleNamespace

import torch

from w2s.backend import Backend
from w2s.collect_labels import collect_question, stratified_nodes
from w2s.core import Ledger
from w2s.train import tiny_model


def test_stratified_sampling_is_without_duplicates_and_records_probability():
    nodes = list(range(32, 289, 32))
    chosen = stratified_nodes(nodes, 4, random.Random(1))
    assert len({n for n, _ in chosen}) == 4
    for i, (n, probability) in enumerate(chosen):
        group = nodes[i * len(nodes) // 4:(i + 1) * len(nodes) // 4]
        assert n in group and probability == 1 / len(group)
    assert stratified_nodes([], 4, random.Random(1)) == []


def test_real_tiny_branches_have_prefix_only_features_and_exact_cost():
    torch.set_num_threads(2)
    torch.manual_seed(4)
    model = tiny_model().requires_grad_(False).eval()
    original = {k: p.clone() for k, p in model.state_dict().items()}
    ledger = Ledger(1000)
    backend = Backend(model, ledger, [], seed=3)
    args = SimpleNamespace(max_new_tokens=16, node_stride=4, min_suffix=4, score_window=4, nodes=2, branches=4)
    item = dict(id='train/one', prompt=[1, 5, 3], answer='not a feature')
    question, records = collect_question(backend, model, item, 'validation', args, random.Random(3),
                                         lambda tokens, answer: float(sum(tokens) % 2 == 0))
    assert len(records) == 2
    assert ledger.rollout_tokens == question['generated_tokens']
    assert ledger.eval_tokens == 0 and ledger.weak_forward_tokens > 0
    for record in records:
        assert set(record['features']) == {'prompt_tokens', 'prefix_tokens', 'node', 'remaining_limit'}
        assert record['features']['prefix_tokens'] == question['main_tokens'][:record['features']['node']]
        assert record['labels']['branch_generated_tokens'] == sum(map(len, record['evidence']['suffix_tokens']))
        group = [question['main_reward']] + record['evidence']['branch_rewards']
        assert record['labels']['mixed_group'] == int(min(group) < max(group))
        assert record['split'] == 'validation'
    for name, parameter in model.state_dict().items():
        assert torch.equal(parameter, original[name])
