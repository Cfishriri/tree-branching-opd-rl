"""Resolve mutable Hub refs once so all arms use the same weights and data."""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--strong-model', required=True)
    p.add_argument('--weak-model', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    api = HfApi()
    info = {
        'strong_model': a.strong_model, 'weak_model': a.weak_model,
        'strong_revision': api.model_info(a.strong_model).sha,
        'weak_revision': api.model_info(a.weak_model).sha,
        'data_revision': api.dataset_info('openai/gsm8k').sha,
    }
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))
