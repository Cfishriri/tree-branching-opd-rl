"""FP32 full-vocabulary OPD, fixed-denominator PPO and streaming LoRA buffers."""
import math
import torch


def full_response_positions(raw_ids, eos_ids):
    return list(range(len(raw_ids) - int(len(raw_ids) > 0 and raw_ids[-1] in eos_ids)))


def finite(*values):
    if any(not torch.isfinite(value).all().item() for value in values):
        raise FloatingPointError("Nonfinite V4 tensor; no fallback or retry")


def gated_target(log_p0, log_q, gate_clip=2.0):
    p0, q = log_p0.detach().float(), log_q.detach().float()
    finite(p0, q)
    delta = (q - p0).detach()
    u = torch.sigmoid(delta) * delta.clamp(-gate_clip, gate_clip)
    target = torch.log_softmax(p0 + u, dim=-1).detach()
    # Exact identity avoids roundoff in a second log normalization, and gives
    # exactly zero loss/gradient at p=q without changing the mathematical target.
    target = torch.where((delta == 0).all(-1, keepdim=True), p0, target)
    finite(target)
    return target


def reverse_kl(log_p_theta, log_t):
    lp, target = log_p_theta.float(), log_t.detach().float()
    finite(lp, target)
    diff = lp - target
    result = (lp.exp() * diff).sum(-1)
    # At identical normalized distributions KL and its logit gradient are exactly
    # zero. Enforce this identity rather than retaining FP32 softmax roundoff.
    result = torch.where((diff.detach() == 0).all(-1), result * 0, result)
    finite(result)
    if (result.detach() < -2e-6).any():
        raise FloatingPointError("Negative KL beyond FP32 tolerance")
    return result


def action_score(log_p0, log_q, action_mask):
    finite(log_p0, log_q)
    if not bool(torch.as_tensor(action_mask).any()):
        return None
    mask = torch.as_tensor(action_mask, dtype=torch.bool, device=log_p0.device)
    values = reverse_kl(log_p0.detach()[mask], gated_target(log_p0[mask], log_q[mask]))
    if (values > 4.00001).any():
        raise FloatingPointError("Old-policy gated KL bound violated")
    return float(values.mean().detach())


def selection_distribution(scores):
    if not scores:
        raise ValueError("Empty trunk")
    if any(s is not None and not math.isfinite(s) for s in scores):
        raise FloatingPointError("Nonfinite selection score")
    present = [s for s in scores if s is not None]
    n = len(scores)
    if not present:
        return [1 / n] * n, True
    best = max(present)
    winners = [i for i, s in enumerate(scores) if s is not None and s == best]
    return [0.2 / n + (0.8 / len(winners) if i in winners else 0) for i in range(n)], False


def relative_advantages(rewards):
    if len(rewards) != 4 or any(r not in (0, 1) for r in rewards):
        raise ValueError("Four binary terminal won rewards required")
    mean = sum(rewards) / 4
    return [r - mean for r in rewards]


def rl_step_loss(log_p_theta, log_p_old, advantage, *, denom=19200, clip_eps=0.2):
    lp, old = log_p_theta.float(), log_p_old.detach().float()
    finite(lp, old)
    ratio = (lp - old).exp()
    finite(ratio)
    result = -torch.minimum(ratio * advantage, ratio.clamp(1-clip_eps, 1+clip_eps) * advantage).sum() / denom
    finite(result)
    return result


class StreamingGradients:
    """One teacher/student sweep per trunk; no parameter step during collection."""
    def __init__(self, model):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.buffers = {kind: [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
            for kind in ("rl", "opd")}
        self.forests = 0
        self.backward_calls = {"rl": 0, "opd": 0}

    def backward(self, loss, kind):
        if kind not in self.buffers:
            raise ValueError("Unknown gradient buffer")
        finite(loss)
        if any(p.grad is not None for p in self.params):
            raise RuntimeError("Unclaimed gradients before streaming backward")
        loss.backward()
        for p, buffer in zip(self.params, self.buffers[kind]):
            if p.grad is not None:
                finite(p.grad)
                buffer.add_(p.grad.detach().float())
                p.grad = None
        self.backward_calls[kind] += 1

    def commit_forest(self):
        self.forests += 1

    def assign_mean(self):
        if not self.forests:
            raise RuntimeError("No complete forests")
        for i, p in enumerate(self.params):
            value = (self.buffers["rl"][i] + self.buffers["opd"][i]) / self.forests
            finite(value)
            p.grad = value.to(p.dtype)

    def step(self, optimizer, grad_clip=1.0, *, before_step=None):
        if not self.forests:
            raise RuntimeError("No complete forests")
        r2, o2, dot = torch.stack([
            torch.stack((r.square().sum(), o.square().sum(), (r * o).sum()))
            for r, o in zip(self.buffers["rl"], self.buffers["opd"])
        ]).sum(0).tolist()
        if not all(map(math.isfinite, (r2, o2, dot))):
            raise FloatingPointError("Nonfinite independent gradient statistics")
        rn, on = math.sqrt(r2) / self.forests, math.sqrt(o2) / self.forests
        receipt = dict(forests=self.forests, backward_calls=dict(self.backward_calls),
            rl_grad_norm=rn, weighted_opd_grad_norm=on,
            opd_to_rl_grad_ratio=on / rn if rn > 0 else None,
            grad_cosine=dot / (math.sqrt(r2) * math.sqrt(o2)) if rn > 0 and on > 0 else None)
        if before_step is not None:
            before_step(receipt)
        self.assign_mean()
        norm = torch.nn.utils.clip_grad_norm_(self.params, grad_clip, error_if_nonfinite=True)
        optimizer.step()
        for p in self.params:
            finite(p)
        optimizer.zero_grad(set_to_none=True)
        receipt["grad_norm"] = float(norm)
        for buffers in self.buffers.values():
            for buffer in buffers:
                buffer.zero_()
        self.forests = 0
        self.backward_calls = {"rl": 0, "opd": 0}
        return receipt
