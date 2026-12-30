"""Complete Qwen HF parameter stream -> versioned CPU snapshot -> fused loader slots."""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .checkpoint import atomic, digest, read_json, sync_dir


@dataclass(frozen=True)
class Version:
    arm: str
    seed: int
    step: int
    version: str


@dataclass(frozen=True)
class Slot:
    name: str
    shard: str | int | None
    shape: tuple
    offset: int = 0


def schema(cfg):
    """Independent shape/slot allowlist. Qwen3 query width need not equal hidden_size."""
    tied = cfg.tie_word_embeddings
    if cfg.model_type not in ('qwen2', 'qwen3') or tied != (cfg.model_type == 'qwen3'):
        raise ValueError('unsupported loader contract')
    h, ff, v = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
    d = getattr(cfg, 'head_dim', h//cfg.num_attention_heads)
    q, kv = cfg.num_attention_heads*d, cfg.num_key_value_heads*d
    out = {}

    def single(name, *shape):
        out[name] = Slot(name, None, shape)

    single('model.embed_tokens.weight', v, h)
    if not tied:
        single('lm_head.weight', v, h)
    single('model.norm.weight', h)
    for i in range(cfg.num_hidden_layers):
        block = f'model.layers.{i}.'
        attn, mlp = block+'self_attn.', block+'mlp.'
        single(block+'input_layernorm.weight', h)
        single(block+'post_attention_layernorm.weight', h)
        single(attn+'o_proj.weight', h, q)
        single(mlp+'down_proj.weight', h, ff)
        if tied:
            single(attn+'q_norm.weight', d)
            single(attn+'k_norm.weight', d)
        for part, width, offset in [('q', q, 0), ('k', kv, q), ('v', kv, q+kv)]:
            prefix = attn+part+'_proj.'
            out[prefix+'weight'] = Slot(attn+'qkv_proj.weight', part, (width, h), offset)
            if not tied:
                out[prefix+'bias'] = Slot(attn+'qkv_proj.bias', part, (width,), offset)
        for j, part in enumerate(('gate', 'up')):
            out[mlp+part+'_proj.weight'] = Slot(mlp+'gate_up_proj.weight', j, (ff, h), j*ff)
    return out


def aliases(cfg):
    return {'lm_head.weight': 'model.embed_tokens.weight'} if cfg.tie_word_embeddings else {}


def checked_stream(cfg, source):
    """Canonical stream excludes tied aliases. A consumer must exhaust before activation."""
    expected = schema(cfg)
    seen = set()
    for key, tensor in source:
        if key not in expected:
            raise ValueError(f'unknown or duplicate source: {key}')
        slot = expected.pop(key)
        target = (slot.name, slot.shard)
        if target in seen or tensor.shape != slot.shape or not tensor.is_floating_point():
            raise ValueError(f'duplicate slot or incompatible tensor: {key}')
        seen.add(target)
        yield key, slot, tensor
    if expected:
        raise ValueError(f'missing source: {sorted(expected)}')


def stream_model(model, *, dtype=torch.bfloat16, writer=True):
    """All ranks iterate identical FQNs; full_tensor materializes just one parameter."""
    if (model.lm_head.weight is model.model.embed_tokens.weight) != model.config.tie_word_embeddings:
        raise ValueError('broken head alias')
    source = sorted(model.named_parameters())
    for key, _, p in checked_stream(model.config, source):
        value = p.detach()
        if hasattr(value, 'full_tensor'):
            value = value.full_tensor()
        if writer:
            yield key, value.to(device='cpu', dtype=dtype, copy=True).contiguous()
        del value


def publish(path, model, identity, *, dtype=torch.bfloat16, writer=True):
    """Use a fresh per-version path. Nonwriters participate in gathers but never publish."""
    path = Path(path)
    stage = path.with_name(path.name+'.part')
    if writer:
        if path.exists() or path.name.endswith('.part'):
            raise ValueError('invalid snapshot path')
        stage.mkdir(parents=True, exist_ok=False)
    records = []
    for key, tensor in stream_model(model, dtype=dtype, writer=writer):
        file = stage/f'{len(records)}.pt'
        atomic(file, tensor, tensor=True)
        records.append(dict(key=key, shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=digest(file)))
        del tensor
    if writer:
        atomic(stage/'manifest.json', dict(identity=asdict(identity), aliases=aliases(model.config), tensors=records))
        atomic(stage/'COMMITTED', dict(sha256=digest(stage/'manifest.json')))
        stage.rename(path)
        sync_dir(path.parent)


def read_snapshot(path, cfg, identity):
    path = Path(path)
    if (path.name.endswith('.part') or not (path/'COMMITTED').is_file() or any(path.glob('*.part'))
            or read_json(path/'COMMITTED')['sha256'] != digest(path/'manifest.json')):
        raise ValueError('uncommitted or damaged snapshot')
    manifest = read_json(path/'manifest.json')
    if manifest['identity'] != asdict(identity) or manifest['aliases'] != aliases(cfg):
        raise ValueError('snapshot version or alias mismatch')
    for i, record in enumerate(manifest['tensors']):
        file = path/f'{i}.pt'
        if digest(file) != record['sha256']:
            raise ValueError('snapshot checksum mismatch')
        tensor = torch.load(file, map_location='cpu', weights_only=True)
        if record['shape'] != list(tensor.shape) or record['dtype'] != str(tensor.dtype):
            raise ValueError('snapshot metadata mismatch')
        yield record['key'], tensor


def retire_transient(path, identity):
    """Only a private, fully consumed rollout publication may be removed after the rank barrier."""
    path = Path(path)
    manifest = read_json(path/'manifest.json')
    names = {'COMMITTED', 'manifest.json'} | {f'{i}.pt' for i in range(len(manifest['tensors']))}
    if (path.name != f'policy-{identity.step}' or path.is_symlink() or manifest['identity'] != asdict(identity)
            or read_json(path/'COMMITTED')['sha256'] != digest(path/'manifest.json')
            or {x.name for x in path.iterdir()} != names or any(x.is_symlink() for x in path.iterdir())):
        raise ValueError('unowned transient publication')
    for name in names:
        (path/name).unlink()
    path.rmdir()


def apply_snapshot(llm, path, cfg, identity):
    """Validate every HF source slot, then require exactly the fused vLLM destination set."""
    if llm.llm_engine.has_unfinished_requests():
        raise ValueError('cannot replace an active policy')
    expected = schema(cfg)

    @torch.inference_mode()
    def replace(target):
        consumed = set()

        def tensors():
            for key, slot, tensor in checked_stream(cfg, read_snapshot(path, cfg, identity)):
                consumed.add((slot.name, slot.shard))
                yield key, tensor
        loaded = target.load_weights(tensors())
        if (consumed != {(s.name, s.shard) for s in expected.values()}
                or loaded != {s.name for s in expected.values()}):
            raise ValueError('incomplete fused loader coverage')
        return len(consumed)

    if tuple(llm.apply_model(replace)) != (len(expected),):
        raise ValueError('wrong single-device apply_model result')


@torch.no_grad()
def load_fused(cfg, source):
    """Stage a mock vLLM weight dictionary. Nothing is returned on partial coverage."""
    sizes, weights = {}, {}
    for slot in schema(cfg).values():
        sizes[slot.name] = max(sizes.get(slot.name, 0), slot.offset+slot.shape[0])
    for _, slot, tensor in checked_stream(cfg, source):
        if slot.name not in weights:
            weights[slot.name] = tensor.new_empty(sizes[slot.name], *slot.shape[1:])
        dst = weights[slot.name]
        if dst.dtype != tensor.dtype:
            raise ValueError('mixed dtype in fused weight')
        dst.narrow(0, slot.offset, slot.shape[0]).copy_(tensor)
    return weights


@torch.no_grad()
def refill_hf(model, weights):
    slots = schema(model.config)
    params = dict(model.named_parameters())
    if weights.keys() != {s.name for s in slots.values()} or params.keys() != slots.keys():
        raise ValueError('incomplete destination')
    for key, slot in slots.items():
        params[key].copy_(weights[slot.name].narrow(0, slot.offset, slot.shape[0]))
