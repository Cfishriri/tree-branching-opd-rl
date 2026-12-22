"""FP32 CPU master weights and native AdamW for a single full-size CUDA actor."""
from collections.abc import MutableMapping
from contextlib import contextmanager
import gc
from types import SimpleNamespace

import torch

from . import policy_export


class _ActorState(MutableMapping):
    """checkpoint.restore writes actor weights before assigning the corresponding moments."""
    def __init__(self, masters, state):
        self.masters, self.inner = masters, state

    def __getitem__(self, p):
        return self.inner[self.masters[p]]

    @torch.no_grad()
    def __setitem__(self, p, value):
        master = self.masters[p]
        master.copy_(p)
        self.inner[master] = {k: v.detach().cpu() for k, v in value.items()}

    def __delitem__(self, p):
        del self.inner[self.masters[p]]

    def __iter__(self):
        return (p for p, master in self.masters.items() if master in self.inner)

    def __len__(self):
        return len(self.inner)


class CPUAdamW:
    def __init__(self, params, *, lr=1e-6):
        params = list(params)
        if (not params or len(set(params)) != len(params) or
                any(p.dtype != torch.float32 or not p.requires_grad for p in params)):
            raise ValueError('expected unique trainable FP32 parameters')
        self.masters = {p: torch.nn.Parameter(p.detach().to('cpu', copy=True)) for p in params}
        self.optim = torch.optim.AdamW(self.masters.values(), lr=lr, betas=(.9, .999), eps=1e-8,
                                       weight_decay=.01, foreach=False)
        self.param_groups = [dict(self.optim.param_groups[0], params=params)]
        self.state = _ActorState(self.masters, self.optim.state)

    def zero_grad(self, set_to_none=True):
        for p in self.masters:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.detach().zero_()
        self.optim.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, reload_to_gpu=True):
        group = self.optim.param_groups[0]
        group.update(self.param_groups[0], params=group['params'])
        for p, master in self.masters.items():
            master.grad = None if p.grad is None else p.grad.detach().cpu()
            p.grad = None
        self.optim.step()
        self.optim.zero_grad(set_to_none=True)
        if reload_to_gpu:
            self.reload()

    @torch.no_grad()
    def reload(self):
        for p, master in self.masters.items():
            p.copy_(master)

    def publish_snapshot(self, path, model, identity, dtype=torch.bfloat16):
        def named():
            for name, p in model.named_parameters():
                yield name, self.masters[p]
        view = SimpleNamespace(config=model.config, model=model.model, lm_head=model.lm_head,
                               named_parameters=named)
        policy_export.publish(path, view, identity, dtype=dtype)


@contextmanager
def _preserve_parameters():
    # Module.to may otherwise replace Parameter objects, invalidating optimizer keys.
    old = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        yield
    finally:
        torch.__future__.set_swap_module_params_on_conversion(old)


def reload_to_device(*modules, device):
    with _preserve_parameters():
        for module in modules:
            module.to(device)


def offload_to_cpu(*modules):
    cuda = any(p.is_cuda for module in modules for p in module.parameters())
    reload_to_device(*modules, device='cpu')
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
