"""Identical branch enumeration and continuation loss in A, B, P, H."""
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F

from .tasks import histories, payoff


class Encoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad = tokenizer.pad_token_id
        ids = [tokenizer.encode(x, add_special_tokens=False) for x in 'ABCD']
        if any(len(t) != 1 for t in ids) or self.pad is None:
            raise ValueError('Expected one model token per legal letter and a pad ID')
        self.letters = [t[0] for t in ids]
        if len(set(self.letters)) != 4 or set(self.letters).intersection(tokenizer.all_special_ids):
            raise ValueError('Aliased or special action token')

    @lru_cache(maxsize=8192)
    def encode(self, text):
        return tuple(self.tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
                     add_generation_prompt=True, enable_thinking=False, tokenize=True))

    def batch(self, cases):
        # Exact same renderer in preflight, training and evaluation. No truncation.
        texts = [s for c in cases for s in histories(c, self.encode, audit=True)]
        return [self.encode(s) for s in texts]


def adapt(base, seed):
    from peft import LoraConfig, get_peft_model

    base.requires_grad_(False)
    torch.manual_seed(seed)
    model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=16, lora_alpha=32,
                           lora_dropout=0., target_modules=['q_proj', 'v_proj']))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model


def forward(model, encoder, cases):
    base = model.get_base_model()
    weight = base.get_output_embeddings().weight
    if min(encoder.letters) < 0 or max(encoder.letters) >= weight.shape[0]:
        raise ValueError('Command mask outside model vocabulary')
    if any(sorted(c.order) != list(range(4)) for c in cases):
        raise ValueError('Invalid command mask permutation')
    tokens = encoder.batch(cases)
    width = max(map(len, tokens))
    if width > base.config.max_position_embeddings:
        raise ValueError('Position out of range')
    lengths = torch.tensor(list(map(len, tokens)), device=weight.device)
    ids = torch.tensor([list(t) + [encoder.pad] * (width-len(t)) for t in tokens], device=weight.device)
    arange = torch.arange(width, device=weight.device)
    mask = arange[None, :] < lengths[:, None]
    hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    last = hidden[torch.arange(len(tokens), device=weight.device), lengths - 1]
    logits = F.linear(last.float(), weight[encoder.letters].float()).view(len(cases), 5, 4)
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Non-finite command logits')
    # Inverse permutation, then structurally exclude both queries at every terminal node.
    inverse = torch.tensor([[c.order.index(i) for i in range(4)] for c in cases], device=weight.device)
    canonical = logits.gather(2, inverse[:, None, :].expand(-1, 5, -1))
    return canonical[:, 0], canonical[:, 1:, :2].reshape(-1, 2, 2, 2), sum(map(len, tokens))


@torch.no_grad()
def targets(cases, post, arm, fraction):
    joint = post.new_tensor(np.stack([payoff(c) for c in cases]))
    price = post.new_tensor([c.costs for c in cases])
    direct = joint[:, 0].sum(1)
    cap = joint.amax(-1).sum(-1) - price
    now = (joint * post.softmax(-1)).sum((-2, -1)) - price
    alpha = {'A': 0., 'B': 1., 'P': 0., 'H': min(1., max(0., 2.-4.*fraction))}[arm]
    score = torch.cat((direct, torch.lerp(now, cap, alpha)), dim=-1)
    root = (score / .1).softmax(-1)
    if arm == 'P':
        # One unit reward for the omniscient correct send. Every read has positive cost.
        root = torch.cat((direct, torch.zeros_like(price)), dim=-1)
    posterior = joint / joint.sum(-1, keepdim=True)
    return root, posterior, cap, now


def update(model, encoder, optimizer, cases, arm, fraction, micro=4):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total, tokens = np.zeros(3), 0
    for start in range(0, len(cases), micro):
        block = cases[start:start+micro]
        root, post, count = forward(model, encoder, block)
        desired, terminal, cap, now = targets(block, post, arm, fraction)
        l1 = -(desired * root.log_softmax(-1)).sum(-1).mean()
        l2 = -(terminal * post.log_softmax(-1)).sum(-1).mean()
        scale = len(block) / len(cases)
        loss = (l1 + l2) * scale
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite loss')
        loss.backward()
        tokens += count
        total += scale * np.array([l1.item(), l2.item(), (cap-now).mean().item()])
    params = [p for p in model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(root_loss=float(total[0]), execution_loss=float(total[1]), gap=float(total[2]),
                tokens=tokens, grad_norm=norm.item())
