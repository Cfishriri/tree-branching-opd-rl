"""Full-forest Action-GRPO and Action-OPD, with pre-clip gradient parity."""
import math
import warnings
from statistics import mean

import torch
from torch.utils.checkpoint import checkpoint

from colab.alfworld_disagreement_opd import add_gradients, grad_norm, ppo_rows

from .ipc import ROWS

UPDATE8_TOKENS = 96_000
ALFWORLD_UPDATE8_TOKENS = 144_000
ROOT_OPD_UPDATE8_TOKENS = 160_000
TURN_MICRO_BATCH = 8


def parity(rl, opd, previous):
    if not math.isfinite(rl) or not math.isfinite(opd) or opd <= 0:
        raise RuntimeError('Treatment requires finite nonzero OPD gradient')
    return rl / opd if rl else (previous if previous is not None else 1.0)


def gate_hard_error(row):
    if row.get('forbidden_rows') or row.get('opd_rows', 0) + row.get('gated_opd_rows', 0) != row.get('action_rows'):
        return 'Update-8 action-mask coverage violation'
    if not all(math.isfinite(row.get(key, 0.0)) for key in ('g_R', 'g_D', 'grpo_loss', 'opd_loss')):
        return 'Nonfinite Action-GRPO or Action-OPD loss/gradient'
    if not row.get('skipped_zero_valid_turns') and (
            row.get('g_D', 0.0) <= 0 or not math.isfinite(row.get('weight', 0.0)) or row.get('weight', 0.0) <= 0):
        return 'Update-8 requires a finite nonzero OPD signal and positive weight'
    return None


def gate_error(row, updates, *, benchmark=None, fork_mode='disagreement', budget=160_000):
    hard_error = gate_hard_error(row)
    if hard_error:
        return hard_error
    ceiling = ALFWORLD_UPDATE8_TOKENS if benchmark == 'alfworld' else UPDATE8_TOKENS
    if benchmark in ('alfworld', 'scienceworld') and fork_mode == 'root':
        ceiling = ROOT_OPD_UPDATE8_TOKENS
    if benchmark == 'alfworld' and budget > 160_000:
        ceiling = min(budget, 240_000)
    if row['tokens'] > ceiling or (updates < 8 and row['tokens'] == ceiling):
        return f'Update-8 exceeded the {ceiling:,} generated token window'
    if not row.get('skipped_zero_valid_turns'):
        if not (row['updated'] and row['changed'] and math.isfinite(row['g_D']) and row['g_D'] > 0
                and math.isfinite(row['weight']) and row['weight'] > 0):
            return 'Update-8 requires a finite OPD signal, positive weight and actual LoRA bit change'
        if row['g_R'] and not .9 <= row['ratio'] <= 1.1:
            return 'Update-8 dual gradient parity violation'
    if updates < 8 and row.get('batch', row['forest']) >= 10:
        return 'Update-8 requires 8 delivered updates within 10 complete forest batches'
    return None


def gated_opd(values):
    return len(values) == 3 and values[2] == 0 and values[1] == 0


def optimize(policy, teacher, forests, named, optimizer, previous, *, turn_micro_batch=TURN_MICRO_BATCH, credit=None):
    count, rl_count, gated = 0, 0, 0
    inputs = []
    for turns, rewards in forests:
        action_count = sum(len(turn.rows) for turn, _, _ in turns)
        rl_action_count = sum(len(turn.rows) for turn, _, shared in turns
                              if not shared and not getattr(turn, 'is_teacher_intervention', False))
        count += action_count
        rl_count += rl_action_count
        avg_reward = mean(rewards)
        for turn, leaf, shared in turns:
            if getattr(turn, 'is_teacher_intervention', False):
                advantage = 0.0
            else:
                advantage = 0.0 if shared else rewards[leaf] - avg_reward
            boost, base_scale = 0.0, 1.0
            if credit is not None:
                values = credit[id(turn)]
                advantage, boost = values[:2]
                if len(values) == 3:
                    base_scale = values[2]
                if getattr(turn, 'is_teacher_intervention', False) and advantage != 0:
                    raise AssertionError('Teacher intervention requires rl_mask=0')
                if gated_opd(values):
                    if not getattr(turn, 'is_teacher_intervention', False):
                        raise AssertionError('Only a teacher intervention can be gated')
                    # Keep F's original denominator for every surviving student row.
                    gated += len(turn.rows)
                    continue
            if turn.rows and (teacher is not None or advantage):
                inputs.append((turn, advantage, len(forests) * rl_action_count, len(forests) * action_count,
                               boost / len(forests), base_scale))
    if teacher is not None and count == 0:
        return dict(g_R=0.0, g_D=0.0, weight=0.0, ratio=None, updated=False, changed=False,
                    clipping=None, cosine=None, action_rows=0, opd_rows=0, gated_opd_rows=0, grpo_rows=0,
                    forbidden_rows=0, grpo_loss=0.0, opd_loss=0.0, skipped_zero_valid_turns=True)
    params = [p for _, p in named]
    gr, gd = ([torch.zeros_like(p) for p in params] for _ in range(2))
    loss_r, loss_d, covered = 0.0, 0.0, 0

    def rl_chunk(h, token_ids, old, adv):
        logp = (policy.project(h) / policy.temperature).log_softmax(-1)
        return ppo_rows(logp.gather(1, token_ids[:, None]).flatten(), old, adv).sum()

    def kl_chunk(h, q):
        logp = (policy.project(h) / policy.temperature).log_softmax(-1)
        return (logp.exp() * (logp - q)).sum()

    policy.model.train()
    try:
        for start in range(0, len(inputs), turn_micro_batch):
            batch = inputs[start:start + turn_micro_batch]
            hidden_rows = policy.hidden_batch([item[0] for item in batch])
            loss_rl, loss_opd = [], []
            for (turn, advantage, rl_denominator, opd_denominator, boost, base_scale), hidden in zip(batch, hidden_rows):
                if advantage:
                    assert not getattr(turn, 'is_teacher_intervention', False), \
                        'Teacher intervention tokens cannot enter the RL loss'
                    loss = hidden.new_zeros((), dtype=torch.float32)
                    for off in range(0, len(turn.rows), ROWS):
                        rows = turn.rows[off:off + ROWS]
                        ids = torch.tensor([turn.raw[i] for i in rows], device=hidden.device)
                        old = torch.tensor([turn.old[i] for i in rows], dtype=torch.float32, device=hidden.device)
                        loss = loss + checkpoint(rl_chunk, hidden[off:off + ROWS], ids, old, advantage,
                                                 use_reentrant=False)
                    loss_rl.append(loss / rl_denominator)
                if teacher is not None:
                    loss = hidden.new_zeros((), dtype=torch.float32)
                    delivered = []
                    for rows, q in teacher(turn, policy.temperature):
                        offset = len(delivered)
                        block = hidden[offset:offset + len(rows)]
                        if getattr(turn, 'is_teacher_intervention', False):
                            def forward_kl_chunk(h, target):
                                logp = (policy.project(h) / policy.temperature).log_softmax(-1)
                                return (target.exp() * (target - logp)).sum()
                            loss = loss + checkpoint(forward_kl_chunk, block, q, use_reentrant=False)
                        else:
                            loss = loss + checkpoint(kl_chunk, block, q, use_reentrant=False)
                        delivered.extend(rows)
                    if delivered != list(turn.rows):
                        raise RuntimeError('Teacher rows do not match action mask')
                    covered += len(delivered)
                    loss_opd.append(loss * (base_scale / opd_denominator + boost))
            if loss_rl:
                loss = sum(loss_rl)
                loss_r += float(loss.detach())
                add_gradients(loss, params, gr, retain_graph=bool(loss_opd))
            if loss_opd:
                loss = sum(loss_opd)
                loss_d += float(loss.detach())
                add_gradients(loss, params, gd)
    finally:
        policy.model.eval()
    nr, nd = grad_norm(gr), grad_norm(gd)
    if not all(map(math.isfinite, (nr, nd, loss_r, loss_d))):
        raise RuntimeError('Nonfinite Action-GRPO or Action-OPD loss/gradient')
    weight = 0.0
    if teacher and (nd or credit is None):
        weight = parity(nr, nd, previous)
    warning = 'zero_opd_gradient' if teacher and credit is not None and not nd else None
    changed, clipping, cosine = False, None, None
    if nr and nd:
        cosine = sum(float(torch.sum(r * d)) for r, d in zip(gr, gd)) / (nr * nd)
    if nr or nd:
        with torch.no_grad():
            before = [p.detach().view(torch.int32).clone() for p in params] if teacher else []
            for p, r, d in zip(params, gr, gd):
                p.grad = r.add_(d, alpha=weight)
            total = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            if total:
                clipping = min(1.0, 1.0 / (total + 1e-6))
                optimizer.step()
            elif credit is None:
                raise RuntimeError('Combined gradient cancelled exactly')
            else:
                warning = 'combined_gradient_cancelled'
            optimizer.zero_grad(set_to_none=True)
            changed = not teacher or any(not torch.equal(old, p.view(torch.int32)) for old, p in zip(before, params))
        if teacher and not changed:
            warnings.warn('AdamW made no actual LoRA bit change', RuntimeWarning, stacklevel=2)
    return dict(g_R=nr, g_D=nd, weight=weight, ratio=weight * nd / nr if nr and nd else None,
                updated=clipping is not None, changed=changed, clipping=clipping, cosine=cosine,
                action_rows=count, opd_rows=covered, gated_opd_rows=gated, grpo_rows=rl_count, forbidden_rows=0,
                grpo_loss=loss_r, opd_loss=loss_d, **({'warning': warning} if warning else {}))
