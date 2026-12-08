"""Qwen tokenizer contract and bounded full-vocabulary projection."""
import ctypes
import hashlib
import json
from pathlib import Path

from .ipc import VOCAB

MODELS = Path('/public/huggingface-models/Qwen')
TEACHER = MODELS / 'Qwen3-32B'
STUDENT = MODELS / 'Qwen3-8B'


def process_title(short, full):
    try:
        from setproctitle import setproctitle
    except ImportError:
        pass
    else:
        setproctitle(full)
    if ctypes.CDLL(None, use_errno=True).prctl(15, short[:15].encode(), 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'PR_SET_NAME')


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def token_contract(model):
    from transformers import AutoTokenizer

    config = json.loads((model / 'config.json').read_bytes())
    if config['vocab_size'] != VOCAB:
        raise ValueError(f'Unexpected output width for {model}')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    special = dict(ids=tokenizer.all_special_ids, values=tokenizer.special_tokens_map,
                   eos=tokenizer.eos_token_id, bos=tokenizer.bos_token_id, pad=tokenizer.pad_token_id)
    return tokenizer, digest((tokenizer.get_vocab(), special, tokenizer.chat_template, VOCAB))


def model_fingerprint(model):
    return digest([hashlib.sha256((model / name).read_bytes()).hexdigest()
                   for name in ('config.json', 'model.safetensors.index.json')])


def project(hidden, head, temperature, vocab_chunk=4096):
    import torch
    import torch.nn.functional as F

    if hidden.ndim != 2 or not 0 < len(hidden) <= 8:
        raise ValueError('Projection requires 1 to 8 hidden rows')
    if hidden.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('Teacher projection requires TF32 disabled')
    source = hidden.float()
    output = torch.empty((len(hidden), head.out_features), dtype=torch.float32, device=hidden.device)
    for begin in range(0, head.out_features, vocab_chunk):
        section = slice(begin, begin + vocab_chunk)
        bias = None if head.bias is None else head.bias[section].float()
        output[:, section] = F.linear(source, head.weight[section].float(), bias)
    return (output.div_(temperature)).log_softmax(-1)
