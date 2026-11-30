"""One reserved GPU: frozen-policy labels followed by supervised scorer specialization."""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .gpu_queue import atomic_json


def validate_pipeline(output):
    output = Path(output)
    state = json.loads((output / 'status.json').read_text())
    if state['status'] != 'completed':
        raise ValueError('Teachability pipeline did not complete')
    labels = Path(state['labels'])
    manifest = json.loads((labels / 'manifest.json').read_text())
    status = json.loads((labels / 'status.json').read_text())
    questions = [json.loads(s) for s in (labels / 'questions.jsonl').read_text().splitlines()]
    nodes = [json.loads(s) for s in (labels / 'nodes.jsonl').read_text().splitlines()]
    assert status['status'] == 'completed'
    assert len(questions) == len({q['example_id'] for q in questions}) == manifest['args']['questions']
    assert len(nodes) == status['nodes']
    assert sum(q['generated_tokens'] for q in questions) == status['generated_tokens']
    by_id = {q['example_id']: q for q in questions}
    for node in nodes:
        q = by_id[node['example_id']]
        rewards = node['evidence']['branch_rewards']
        assert len(rewards) == 4
        assert node['labels']['mixed_group'] == int(min(rewards) < max(rewards))
        assert node['split'] == q['split']
        assert node['features']['prefix_tokens'] == q['main_tokens'][:node['features']['node']]
        assert node['labels']['branch_generated_tokens'] == sum(map(len, node['evidence']['suffix_tokens']))
    for q in questions:
        selected = [n for n in nodes if n['example_id'] == q['example_id']]
        assert len(selected) == q['nodes_collected']
        assert q['generated_tokens'] == len(q['main_tokens']) + sum(n['labels']['branch_generated_tokens'] for n in selected)
    scorer = Path(state['scorer'])
    fit = json.loads((scorer / 'status.json').read_text())
    assert fit['status'] == 'completed' and fit['updates'] > 0
    assert (scorer / 'best/head.pt').is_file() and (scorer / 'best/adapter_model.safetensors').is_file()
    return dict(label_questions=len(questions), label_nodes=len(nodes), generated_tokens=status['generated_tokens'],
                scorer_updates=fit['updates'], scorer_test=fit['test'])


def run(plan_path, output):
    from . import teachability_labels, node_scorer
    plan = json.loads(Path(plan_path).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    status_path = output / 'status.json'
    try:
        for phase, module in [('labels', teachability_labels), ('scorer', node_scorer)]:
            args = dict(plan[phase])
            for key in ['output', 'data_dir', 'labels']:
                if key in args:
                    args[key] = Path(args[key])
            atomic_json(status_path, dict(status='running', phase=phase))
            module.run(SimpleNamespace(**args))
            gc.collect()
            torch.cuda.empty_cache()
        atomic_json(status_path, dict(status='completed', phase='scorer',
                                     labels=plan['labels']['output'], scorer=plan['scorer']['output']))
        validate_pipeline(output)
    except Exception as error:
        atomic_json(status_path, dict(status='failed', phase=phase, error=str(error)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.plan, args.output)
