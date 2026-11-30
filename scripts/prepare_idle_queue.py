"""CPU-only asset verification and concrete offline experiment queue generation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from transformers import AutoTokenizer

from w2s.data import load_examples


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def revision(path):
    return subprocess.check_output(['git', '-c', 'safe.directory=' + str(path.resolve()),
                                    '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-name', default='queued_20261125')
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    run = root / 'runs' / a.run_name
    run.mkdir(parents=True, exist_ok=False)
    strong = Path('/public/huggingface-models/Qwen/Qwen2.5-3B-Instruct')
    weak = Path('/public/huggingface-models/Qwen/Qwen2.5-0.5B-Instruct')
    data = Path('/public/huggingface-datasets/openai/gsm8k/main')
    manifest = {'models': {}, 'data_revision': revision(data.parent)}
    for name, model in [('strong', strong), ('weak', weak)]:
        files = sorted({*model.glob('*.json'), *model.glob('*.safetensors'), *model.glob('*.txt')})
        if not list(model.glob('*.safetensors')):
            raise ValueError('Model weights are missing')
        manifest['models'][name] = {'path': str(model), 'revision': revision(model),
                                    'files': {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in files}}
    tokenizer = AutoTokenizer.from_pretrained(str(strong), local_files_only=True)
    weak_tokenizer = AutoTokenizer.from_pretrained(str(weak), local_files_only=True)
    if tokenizer.get_vocab() != weak_tokenizer.get_vocab():
        raise ValueError('Strong and weak tokenizers do not share token IDs')
    args = SimpleNamespace(smoke=False, data_dir=data, data_revision=manifest['data_revision'],
                           data_seed=123, max_prompt_tokens=512, train_size=1024, eval_size=32)
    train, test, data_info = load_examples(args, tokenizer)
    manifest.update(data=data_info, train_examples=len(train), eval_examples=len(test),
                    tokenizers_identical=True)
    (run / 'assets.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    common = [sys.executable, '-m', 'w2s.train', '--strong-model', str(strong), '--weak-model', str(weak),
              '--strong-revision', manifest['models']['strong']['revision'],
              '--weak-revision', manifest['models']['weak']['revision'],
              '--data-dir', str(data), '--data-revision', manifest['data_revision'],
              '--max-new-tokens', '512', '--eval-max-new-tokens', '512', '--seed', '42']
    jobs = []
    for phase, methods, tokens, every, eval_size in [
        ('preflight', ['weak'], 8192, 8192, 8),
        ('pilot', ['grpo', 'random', 'weak'], 65536, 32768, 32),
    ]:
        for method in methods:
            output = run / phase / method
            jobs.append({'name': phase + '_' + method, 'method': method, 'tokens': tokens,
                         'require_update': phase == 'preflight', 'output': str(output),
                         'argv': common + ['--method', method, '--total-tokens', str(tokens),
                                           '--eval-every-tokens', str(every), '--eval-size', str(eval_size),
                                           '--output', str(output)]})
    plan = {'working_dir': str(root), 'assets': str(run / 'assets.json'),
            'env': {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
                    'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '4'},
            'jobs': jobs, 'postprocess': [sys.executable, '-m', 'w2s.plot', '--root', str(run / 'pilot')]}
    (run / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print(json.dumps({'run': str(run), 'jobs': [j['name'] for j in jobs],
                      'train_examples': len(train), 'eval_examples': len(test)}, indent=2))


if __name__ == '__main__':
    main()
