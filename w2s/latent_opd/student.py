"""Qwen parameter contracts and a root forward that owns all trainable head access."""
from contextlib import nullcontext
from copy import deepcopy

import torch
from torch import nn


def tiny_qwen(family, *, vocab_size=32, layers=3):
    """Random local HF models; no tokenizer, pretrained weights or network access."""
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    config, model = {'qwen3': (Qwen3Config, Qwen3ForCausalLM),
                     'qwen2': (Qwen2Config, Qwen2ForCausalLM)}[family]
    kwargs = dict(vocab_size=vocab_size, hidden_size=16, intermediate_size=28,
                  num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                  tie_word_embeddings=family == 'qwen3', max_position_embeddings=128,
                  attention_dropout=0., use_cache=False, attn_implementation='eager')
    if family == 'qwen3':
        kwargs['head_dim'] = 6  # exercise q width != hidden size
    return model(config(**kwargs))


def _storage(parameter):
    storage = parameter.untyped_storage()
    # Meta tensors have no pointer; their storage objects still distinguish aliases.
    return storage if parameter.is_meta else storage.data_ptr()


def verify_model_contract(model, expected_tied):
    """Audit the unsharded HF object, counting each physical parameter exactly once."""
    cfg = model.config
    embed, head = model.model.embed_tokens.weight, model.lm_head.weight
    if (cfg.model_type not in ('qwen2', 'qwen3') or (cfg.model_type == 'qwen3') != expected_tied
            or cfg.tie_word_embeddings != expected_tied or (embed is head) != expected_tied
            or (_storage(embed) == _storage(head)) != expected_tied
            or embed.shape != head.shape or embed.shape != (cfg.vocab_size, cfg.hidden_size)):
        raise ValueError('Qwen embedding/head contract mismatch')
    for layer in model.model.layers:
        attn = layer.self_attn
        if (any(hasattr(attn, name) != expected_tied for name in ('q_norm', 'k_norm'))
                or any((proj.bias is None) != expected_tied for proj in
                       (attn.q_proj, attn.k_proj, attn.v_proj))):
            raise ValueError('Q/K norm or QKV bias contract mismatch')
    params = list(model.parameters())
    h, q, k = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    d = getattr(cfg, 'head_dim', h//q)
    extra = 2*d if expected_tied else (q+2*k)*d
    size = ((2-int(expected_tied))*cfg.vocab_size*h+h
            + cfg.num_hidden_layers*(2*h*d*(q+k)+3*h*cfg.intermediate_size+2*h+extra))
    if (len({_storage(p) for p in params}) != len(params) or sum(p.numel() for p in params) != size
            or len(list(model.named_parameters(remove_duplicate=False))) != len(params)+int(expected_tied)):
        raise ValueError('unexpected parameter count or shared storage')
    return size


def clone_frozen_reference(model):
    verify_model_contract(model, model.config.tie_word_embeddings)
    ref = deepcopy(model).eval().requires_grad_(False)
    ref.zero_grad(set_to_none=True)
    verify_model_contract(ref, model.config.tie_word_embeddings)
    if {_storage(p) for p in model.parameters()} & {_storage(p) for p in ref.parameters()}:
        raise ValueError('reference shares parameter storage')
    return ref


class ControlledModel(nn.Module):
    """Preserve HF FQNs. project(hidden, residuals, weight) runs inside the FSDP root."""
    def __init__(self, hf, bf16_autocast: bool = False):
        super().__init__()
        verify_model_contract(hf, hf.config.tie_word_embeddings)
        if hf.config.attention_dropout:
            raise ValueError('scoring/replay requires dropout disabled')
        self.model, self.lm_head, self.config = hf.model, hf.lm_head, hf.config
        self.bf16_autocast = bf16_autocast
        self.train(hf.training)

    def forward(self, ids, mask, layers, project):
        blocks = self.model.layers
        if any(not 0 <= i < len(blocks) for i in layers):
            raise ValueError('invalid residual layer')
        captured = {}

        def hook(i):
            def capture(module, inputs, output):
                if i in captured:
                    raise ValueError('duplicate residual extraction')
                captured[i] = output[0] if isinstance(output, tuple) else output
            return capture

        handles = [blocks[i].register_forward_hook(hook(i)) for i in dict.fromkeys(layers)]
        try:
            with (torch.amp.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False)
                  if self.bf16_autocast and ids.is_cuda else nullcontext()):
                hidden = self.model(input_ids=ids, attention_mask=mask, use_cache=False,
                                    return_dict=True).last_hidden_state
        finally:
            # Non-reentrant checkpoint recomputation must not re-enter extraction.
            for handle in handles:
                handle.remove()
        residuals = torch.stack([captured[i] for i in layers], 1) if layers else None
        # Keep the controlled projection and Gram/logit path in FP32 even when
        # the transformer body was evaluated under BF16 autocast.
        if self.bf16_autocast and ids.is_cuda:
            hidden = hidden.float()
            if residuals is not None:
                residuals = residuals.float()
        return project(hidden, residuals, self.lm_head.weight)
