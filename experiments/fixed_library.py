"""Matched supervision on one recurring Markov library vs fresh pairs."""
import argparse
import copy
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from markov_raw_evidence_pilot import Cfg, TransitionSetEncoder, counts, draw_batch, make_tokens
from run_markov_supervision_curves import evaluate, keyed_seed


def paths(matrix, length):
    batch, k, _ = matrix.shape
    idx = torch.arange(batch, device=matrix.device)
    state = torch.randint(k, (batch,), device=matrix.device)
    out = [state]
    for u in torch.rand(length, batch, 1, device=matrix.device):
        cdf = matrix[idx, state].cumsum(-1)
        state = (u > cdf[:, :-1]).sum(1)
        out.append(state)
    return torch.stack(out, 1)


def batch(cfg, library, m, n, balanced):
    k, length = cfg.states, cfg.length
    device = library.device
    idx = torch.randint(m, (n,), device=device)
    other = (idx + torch.randint(1, m, (n,), device=device)) % m
    same = torch.rand(n, device=device) < (.5 if balanced else 1 / m)
    if len(library):
        p, q = library[idx], library[other]
    else:
        base = torch.full((k,), cfg.alpha, device=device)
        p, q = torch.distributions.Dirichlet(base).sample((2, n, k))
    q = torch.where(same[:, None, None], p, q)
    first = paths(p, length + 1)
    x, y = first[:, :-1], first[:, -1]
    z = paths(q, length)
    rows = torch.arange(n, device=device)
    a = counts(x, k)[rows, x[:, -1]] + cfg.alpha
    b = a + counts(z, k)[rows, x[:, -1]]
    return (make_tokens(x, z, k), y, same.float(),
            a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True))


def run(seed, m, fixed, device, arms):
    cfg = Cfg()
    torch.manual_seed(keyed_seed(seed, m, 'test'))
    test = draw_batch(cfg, 32768, device, positive_prob=1/m)
    torch.manual_seed(keyed_seed(seed, m, 'init'))
    net = TransitionSetEncoder(cfg.states, cfg.d_model).to(device)
    prior = math.log(m - 1)
    dist = torch.distributions.Dirichlet(torch.full((cfg.states,), cfg.alpha, device=device))
    library = dist.sample((m, cfg.states)) if fixed else torch.empty(0, device=device)
    result = {}
    for arm in arms:
        model = copy.deepcopy(net)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=True)
        torch.manual_seed(keyed_seed(seed, m, 'pairs'))
        perm_rng = torch.Generator(device=device).manual_seed(keyed_seed(seed, m, 'permutation'))
        result[arm] = {}
        for block in range(32):
            data = batch(cfg, library, m, 32*512, arm in ('balanced', 'relabel'))
            if arm in ('relabel', 'natural_relabel'):
                # Joint relabeling preserves shared transitions, hiding absolute state names.
                tokens = data[0]
                perm = torch.rand(len(tokens), cfg.states, device=device, generator=perm_rng).argsort(1)
                transformed = perm.gather(1, tokens.clamp_max(cfg.states-1))
                tokens.copy_(torch.where(tokens < cfg.states, transformed, tokens))
            for step in range(32):
                tokens, target, label, a, b = (x[step*512:(step+1)*512] for x in data)
                score = model(tokens)
                if arm == 'query':
                    pred = a + (b-a)*torch.sigmoid(score-prior)[:, None]
                    loss = F.nll_loss(pred.clamp_min(1e-8).log(), target)
                else:
                    logit = score - prior if arm in ('natural', 'natural_relabel') else score
                    weight = None
                    if arm == 'weighted':
                        weight = torch.where(label.bool(), m/2, m/(2*(m-1)))
                    loss = F.binary_cross_entropy_with_logits(logit, label, weight=weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            if block + 1 in (1, 4, 16, 32):
                result[arm][(block+1)*16384] = evaluate(model, test, m, 'balanced')
                model.train()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--arms', nargs='+', default=['query','natural','weighted','balanced','relabel','natural_relabel'],
                        choices=['query','natural','weighted','balanced','relabel','natural_relabel'])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.device_count() == 1
    for seed in range(1401, 1409):
        for m in (32, 128):
            for regime in ('fixed', 'fresh'):
                path = args.out / f'{regime}-{m}-{seed}.json'
                if path.exists():
                    continue
                result = run(seed, m, regime == 'fixed', torch.device('cuda:0'), args.arms)
                path.write_text(json.dumps(result, allow_nan=False))
                print(path.name, flush=True)
