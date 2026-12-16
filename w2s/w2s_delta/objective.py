import math
from itertools import permutations

import torch
import torch.nn.functional as F


def unit(x):
    return F.normalize(x.float(), dim=-1)


def bridge(w, s, rank=256):
    def pca(x):
        x = unit(x)
        centered = x - x.mean(0)
        _, vec = torch.linalg.eigh(centered.T @ centered)
        return vec[:, -rank:], centered @ vec[:, -rank:]
    fw, w = pca(w)
    fs, s = pca(s)
    gram = s.T @ s
    penalty = gram.diag().mean() * 0.001
    gram.diagonal().add_(penalty.clamp_min(1e-12))
    return fw, fs @ torch.linalg.solve(gram, s.T @ w)


def vector(states, maps):
    if not len(states[-1]):
        return states[-1].sum().float()
    w, plus, s, student = (unit(t) for t in states)
    fw, fs = maps
    return ((student-s) @ fs - (plus-w) @ fw).square().sum(-1).mean()


def gram(x, anchors):
    z = unit(x)
    return z[anchors:] @ z.T


def relational(states, anchors, diagnostics=None, target=None):
    if len(states[-1]) == anchors:
        return states[-1].sum().float()*0
    w, plus, s, student = states
    if target is None:
        target = gram(plus, anchors)-gram(w, anchors)
    # Each answer anchor gets equal weight, not each pair.
    delta = ((gram(student, anchors)-gram(s, anchors)) - target).square().tril(anchors-1)
    if diagnostics is not None:
        # Unweighted pair counts and sums of squares, detached from the anchor-weighted loss.
        n = len(delta)
        signal_sq = target.detach().square().tril(anchors-1)
        for j, cols, pairs in ((0, slice(None, anchors), n*anchors),
                               (1, slice(anchors, None), n*(n-1)//2)):
            diagnostics[j, 0] += pairs
            diagnostics[j, 1] += delta.detach()[:, cols].sum()
            diagnostics[j, 2] += signal_sq[:, cols].sum()
    count = torch.arange(anchors, anchors+len(delta), device=delta.device)
    return (delta.sum(-1) / count).mean()


def derangement(lengths):
    if len(lengths) != 32:
        raise ValueError('N requires eight problems with four responses each')
    groups = [sorted(range(i,i+4),key=lengths.__getitem__) for i in range(0,32,4)]
    costs = [[sum(abs(lengths[i]-lengths[j]) for i,j in zip(a,b)) for b in groups] for a in groups]
    candidates = (p for p in permutations(range(8)) if all(i!=j for i,j in enumerate(p)))
    choice = min(candidates,key=lambda p:sum(costs[i][j] for i,j in enumerate(p)))
    src = [None]*32
    for i,j in enumerate(choice):
        for dst,origin in zip(groups[i],groups[j]):
            src[dst] = origin
    return src


def remap(source, real):
    # Shapes are answer rows x (prompt + answer) columns. Never sample the source diagonal.
    m,n = len(source),len(real)
    p,q = source.size(1)-m,real.size(1)-n
    if not m or not n:
        return real.new_zeros(real.shape), real.new_tensor(True,dtype=torch.bool)
    def relative(size,count):
        return torch.linspace(0,size-1,count,device=real.device).round().long()
    i = relative(m,n)
    question = source[i[:,None],relative(p,q)]
    if m > 1 and n > 1:
        # For A->A both row and column are relative ranks, with j strictly before i.
        row = i.clamp_min(1)[:,None]
        answer = source[row,p+torch.minimum(i,row-1)]
    else:
        answer = real.new_zeros((n,n))
    aligned = torch.cat((question,answer),dim=1).tril(q-1)
    # Once mapped, both matrices have the same valid-pair count, so RMS ratio = norm ratio.
    a,b = aligned.norm(),real.tril(q-1).norm()
    zero = (a==0) | (b==0)
    return aligned*torch.where(zero,0.,b/a.clamp_min(torch.finfo(a.dtype).tiny)),zero


def distribution(x, head, ids):
    z = F.linear(x, head).index_select(-1, ids).float()
    return z.log_softmax(-1)


def signal(p, w, plus):
    values, idx = p.detach().topk(min(16, p.size(-1)))
    a, b = (l.gather(-1, idx) for l in (w, plus))
    coef = values.softmax(-1)*(b-a)
    def bucket(v):
        x = v.exp()
        return torch.cat([x, (1-x.sum(-1, keepdim=True)).clamp_min(0)], dim=-1)
    left, right = bucket(a), bucket(b)
    mix = (left+right)/2
    js = (torch.special.entr(mix) - (torch.special.entr(left)+torch.special.entr(right))/2).sum(-1)
    return idx, coef.detach(), js.detach()


def output(states, heads, actions, alpha, selective=False, chunk=64):
    # Each input is a single response. Score first, then apply response-level JSD selection.
    w, plus, s, student = states
    wh, ph, sh = heads
    weak, strong = actions
    n = len(student)
    spans = [slice(i, min(i+chunk, n)) for i in range(0, n, chunk)]
    with torch.no_grad():
        rows = [signal(distribution(student[r], sh, strong), distribution(w[r], wh, weak),
                       distribution(plus[r], ph, weak)) for r in spans]
        idx, coef, js = (torch.cat(v) for v in zip(*rows))
        mask = torch.ones_like(js)
        if selective:
            mask.zero_()[js.topk(math.ceil(n/10)).indices] = 1
        weight = mask/mask.sum()
        reward = (coef.sum(-1)*weight).sum()
    grad = torch.empty_like(student)
    kl_sum = student.new_zeros((), dtype=torch.float32)
    value = kl_sum.clone()
    for r in spans:
        x = student[r].detach().requires_grad_()
        p = distribution(x, sh, strong)
        ref = distribution(s[r], sh, strong)
        kl = (p.exp()*(p-ref)).sum(-1)
        loss = (alpha*kl/n - (p.gather(-1, idx[r])*coef[r]).sum(-1)*weight[r]).sum()
        grad[r], = torch.autograd.grad(loss, x)
        kl_sum += kl.detach().sum()/n
        value += loss.detach()
    proxy = (student.float()*grad.float()).sum()
    return (proxy-proxy.detach()) + value, reward, kl_sum, mask.sum()


def backbone(model):
    return model.get_base_model() if hasattr(model, 'get_base_model') else model


def states(model, prompts, responses, hidden=True, controls=()):
    base = backbone(model)
    seq = [p[0]+y for p, y in zip(prompts, responses)]
    width = max(map(len, seq))
    device = next(base.parameters()).device
    ids = torch.tensor([x+[0]*(width-len(x)) for x in seq], device=device)
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(list(map(len, seq)), device=device)[:, None]
    taps = {}
    layers = base.model.layers
    hooks = []
    if hidden:
        def save(idx):
            def capture(_, args, result):
                taps[idx] = result[0] if isinstance(result, tuple) else result
            return capture
        for j, q in enumerate((0.5, 0.75, 1)):
            hooks.append(layers[math.ceil(q*len(layers))-1].register_forward_hook(save(j)))
    try:
        last = base.model(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
    finally:
        for hook in hooks:
            hook.remove()
    result = []
    for i, ((prompt, anchors), response) in enumerate(zip(prompts, responses)):
        a, b = len(prompt), len(response)
        # The prediction of response[t] sees only response[:t]. Latent samples are observed prefixes.
        body = [a+j for j, token in enumerate(response) if token not in controls]
        positions = anchors + body[31:-1:32] + body[-1:]
        result.append((last[i, a-1:a+b-1], [t[i, body] for t in taps.values()],
                       [t[i, positions] for t in taps.values()], len(anchors)))
    return result


@torch.no_grad()
def mismatch(models, contract, batches):
    # Cache only frozen output states and small triangular targets across the whole update.
    weak, targets = [], []
    for batch in batches:
        _,pw,ys = zip(*batch)
        yw = [contract.translate(y) for y in ys]
        before,after = [states(model,pw,yw,True,contract.info['think_close_eos']['W0']) for model in models[:2]]
        for w,plus in zip(before,after,strict=True):
            p = w[3]
            weak.append((w[0],plus[0]))
            targets.append([(gram(b,p)-gram(a,p)).tril(p-1) for a,b in zip(w[2],plus[2],strict=True)])
    lengths = [len(t[0]) for t in targets]
    src = derangement(lengths)
    zeros, mapped = [], []
    for i,j in enumerate(src):
        layers,flags = zip(*(remap(a,b) for a,b in zip(targets[j],targets[i],strict=True)))
        mapped.append((*weak[i],layers))
        zeros.extend(flags)
    return mapped,dict(source_indices=src,paired_count=len(src),paired_problems=8,
                       mean_length_diff=sum(abs(lengths[i]-lengths[j]) for i,j in enumerate(src))/len(src),
                       zero_signal_frac=torch.stack(zeros).float().mean().item())


def losses(models, contract, samples, actions, alpha, role, maps=None, diagnostics=None, mismatched=None):
    w, plus, student = models
    ps, pw, ys = zip(*samples)
    hidden = role in ('CA', 'CR', 'A', 'B', 'N', 'bridge_calib')
    tags = getattr(contract, 'info', {}).get('think_close_eos', {})
    wc, sc = tags.get('W0', ()), tags.get('S0', ())
    with torch.no_grad():
        if role == 'N':
            ws,after,targets = zip(*mismatched)
        else:
            yw = [contract.translate(y) for y in ys]
            ws = states(w, pw, yw, hidden, wc)
            after = states(plus, pw, yw, hidden, wc)
        with student.disable_adapter():
            ref = states(student, ps, ys, hidden, sc)
    live = states(student, ps, ys, hidden, sc)
    heads = tuple(backbone(m).lm_head.weight.detach() for m in models)
    scores, la, lb = [], [], []
    for i,rows in enumerate(zip(ws, after, ref, live, strict=True)):
        if role == 'N':
            scores.append(output((ws[i],after[i],ref[i][0],live[i][0]),heads,actions,alpha))
            lb.extend(relational((None,None,s,t),live[i][3],diagnostics,target)
                      for s,t,target in zip(ref[i][2],live[i][2],targets[i],strict=True))
        elif role not in ('A','B'):
            scores.append(output([r[0] for r in rows], heads, actions, alpha, role == 'J'))
        if role in ('A', 'CA', 'bridge_calib'):
            la.extend(vector(inputs, p) for inputs, p in zip(zip(*(r[1] for r in rows)), maps))
        if role in ('B', 'CR', 'bridge_calib'):
            lb.extend(relational(inputs, rows[-1][3], diagnostics) for inputs in zip(*(r[2] for r in rows)))
    if role in ('A','B'):
        return None,torch.stack(la).mean() if la else None,torch.stack(lb).mean() if lb else None,None
    d, reward, kl, used = (torch.stack(x).mean() for x in zip(*scores))
    return d, torch.stack(la).mean() if la else None, torch.stack(lb).mean() if lb else None, (reward, kl, used)
