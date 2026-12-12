#!/usr/bin/env python3
"""Balanced raw-sequence collision-evidence pilot for finite Markov libraries.

This is an explicitly scoped representation gate: a vanilla Transformer sees
only two state sequences and predicts whether they share a Markov transition
matrix.  Exact Dirichlet evidence and exact experts are used solely for held-out
evaluation.  Deployment prediction applies the finite-library prior shift.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Cfg:
    states: int = 4
    length: int = 16                 # transitions per context
    alpha: float = 0.7
    d_model: int = 96
    layers: int = 3
    heads: int = 4
    steps: int = 3000
    batch: int = 512
    lr: float = 1e-3
    eval_examples: int = 32768
    seed: int = 0


class TransitionSetEncoder(nn.Module):
    """Permutation-invariant transition-token evidence encoder."""
    def __init__(self, states: int, d_model: int) -> None:
        super().__init__()
        self.states = states
        self.embed = nn.Embedding(states * states, d_model)
        self.context = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.compare = nn.Sequential(
            nn.Linear(3 * d_model, 2 * d_model), nn.GELU(),
            nn.Linear(2 * d_model, 1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # Layout: CLS, S1, SEP, S2, SEP, QUERY, qstate.  Infer L from special positions.
        K = self.states
        sep = K + 1
        first_sep = (tokens == sep).float().argmax(dim=1)
        # Batched fixed length: first separator location is shared.
        t = int(first_sep[0].item())
        s1, s2 = tokens[:, 1:t], tokens[:, t + 1: 2 * t]
        ids1 = s1[:, :-1] * K + s1[:, 1:]
        ids2 = s2[:, :-1] * K + s2[:, 1:]
        h1 = self.context(self.embed(ids1).sum(dim=1))
        h2 = self.context(self.embed(ids2).sum(dim=1))
        return self.compare(torch.cat([h1 + h2, (h1 - h2).abs(), h1 * h2], dim=-1)).squeeze(-1)


class RawPairTransformer(nn.Module):
    def __init__(self, states: int, seq_len: int, d_model: int, layers: int, heads: int) -> None:
        super().__init__()
        # states plus CLS, SEP, QUERY
        self.cls, self.sep, self.query = states, states + 1, states + 2
        self.embed = nn.Embedding(states + 3, d_model)
        self.pos = nn.Parameter(torch.empty(1, seq_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=4 * d_model,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.body = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.embed(tokens) + self.pos[:, : tokens.shape[1]]
        h = self.norm(self.body(h))
        return self.head(h[:, 0]).squeeze(-1)


class TransitionPairTransformer(nn.Module):
    """Transformer over adjacent-state transition tokens.

    This control keeps the Transformer depth, width, heads, feed-forward
    expansion, and readout used by ``RawPairTransformer`` while replacing each
    state sequence by its adjacent transitions.
    """

    def __init__(self, states: int, transitions: int, d_model: int, layers: int, heads: int) -> None:
        super().__init__()
        self.states = states
        self.cls = states * states
        self.sep = states * states + 1
        sequence_length = 2 * transitions + 3
        self.embed = nn.Embedding(states * states + 2, d_model)
        self.pos = nn.Parameter(torch.empty(1, sequence_length, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.body = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def transition_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        states = self.states
        first_sep = (tokens == states + 1).float().argmax(dim=1)
        split = int(first_sep[0].item())
        s1 = tokens[:, 1:split]
        s2 = tokens[:, split + 1 : 2 * split]
        ids1 = s1[:, :-1] * states + s1[:, 1:]
        ids2 = s2[:, :-1] * states + s2[:, 1:]
        batch = tokens.shape[0]
        cls = torch.full((batch, 1), self.cls, dtype=torch.long, device=tokens.device)
        sep = torch.full((batch, 1), self.sep, dtype=torch.long, device=tokens.device)
        return torch.cat((cls, ids1, sep, ids2, sep), dim=1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        transition_tokens = self.transition_tokens(tokens)
        h = self.embed(transition_tokens) + self.pos[:, : transition_tokens.shape[1]]
        h = self.norm(self.body(h))
        return self.head(h[:, 0]).squeeze(-1)


def counts(seq: torch.Tensor, K: int) -> torch.Tensor:
    """B,L+1 -> B,K,K transition counts."""
    b, _ = seq.shape
    out = torch.zeros((b, K, K), device=seq.device, dtype=torch.float32)
    row = seq[:, :-1]
    col = seq[:, 1:]
    out.view(b, -1).scatter_add_(1, row * K + col, torch.ones_like(row, dtype=torch.float32))
    return out


def logbeta_rows(a: torch.Tensor) -> torch.Tensor:
    return torch.lgamma(a).sum(-1) - torch.lgamma(a.sum(-1))


def log_kappa(n1: torch.Tensor, n2: torch.Tensor, alpha: float) -> torch.Tensor:
    a = torch.full_like(n1, alpha)
    # Sum rowwise integrated likelihood ratios.
    return (logbeta_rows(a + n1 + n2) + logbeta_rows(a) - logbeta_rows(a + n1) - logbeta_rows(a + n2)).sum(-1)


def sample_chains(batch: int, K: int, alpha: float, same: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    concentration = torch.full((K,), alpha, device=device)
    p1 = torch.distributions.Dirichlet(concentration).sample((batch, K))
    p2_ind = torch.distributions.Dirichlet(concentration).sample((batch, K))
    p2 = torch.where(same[:, None, None], p1, p2_ind)
    return p1, p2


def sample_sequence(p: torch.Tensor, length: int) -> torch.Tensor:
    b, K, _ = p.shape
    seq = torch.empty((b, length + 1), dtype=torch.long, device=p.device)
    seq[:, 0] = torch.randint(K, (b,), device=p.device)
    for t in range(length):
        seq[:, t + 1] = torch.multinomial(p[torch.arange(b, device=p.device), seq[:, t]], 1).squeeze(-1)
    return seq


def make_tokens(s1: torch.Tensor, s2: torch.Tensor, states: int) -> torch.Tensor:
    b = s1.shape[0]
    cls = torch.full((b, 1), states, dtype=torch.long, device=s1.device)
    sep = torch.full((b, 1), states + 1, dtype=torch.long, device=s1.device)
    query = torch.full((b, 1), states + 2, dtype=torch.long, device=s1.device)
    # Query state is the terminal state of S1.
    return torch.cat([cls, s1, sep, s2, sep, query, s1[:, -1:]], dim=1)


def draw_batch(cfg: Cfg, batch: int, device: torch.device, *, positive_prob: float = 0.5) -> dict[str, torch.Tensor]:
    if not (0.0 < positive_prob < 1.0):
        raise ValueError("positive_prob must lie in (0,1)")
    same = torch.rand(batch, device=device) < positive_prob  # natural not used in this pilot
    p1, p2 = sample_chains(batch, cfg.states, cfg.alpha, same, device)
    s1 = sample_sequence(p1, cfg.length)
    s2 = sample_sequence(p2, cfg.length)
    n1, n2 = counts(s1, cfg.states), counts(s2, cfg.states)
    lk = log_kappa(n1, n2, cfg.alpha)
    qstate = s1[:, -1]
    query_target = torch.multinomial(
        p1[torch.arange(batch, device=device), qstate], 1
    ).squeeze(-1)
    # Exact Dirichlet posterior predictive experts at the query state.
    row1 = n1[torch.arange(batch, device=device), qstate]
    row12 = row1 + n2[torch.arange(batch, device=device), qstate]
    mu1 = (row1 + cfg.alpha) / (row1.sum(-1, keepdim=True) + cfg.states * cfg.alpha)
    mu12 = (row12 + cfg.alpha) / (row12.sum(-1, keepdim=True) + cfg.states * cfg.alpha)
    return {
        "same": same.float(),
        "tokens": make_tokens(s1, s2, cfg.states),
        "logk": lk,
        "mu1": mu1,
        "mu12": mu12,
        "query_target": query_target,
    }


@torch.no_grad()
def evaluate(model: nn.Module, cfg: Cfg, device: torch.device, M: int, *, train_positive_prob: float = 0.5) -> dict[str, float]:
    model.eval()
    pieces: dict[str, list[torch.Tensor]] = {k: [] for k in ("score", "logk", "action", "pred_action", "p", "same")}
    remaining = cfg.eval_examples
    while remaining:
        b = min(2048, remaining)
        x = draw_batch(cfg, b, device, positive_prob=0.5)
        # Reweight exact balanced samples to natural mixture by resampling C at 1/M
        # directly through conditional draws: select rows from independently generated same/diff mini-batches.
        # Generate natural relation labels using two conditional batches to preserve task law.
        common = draw_batch(cfg, b, device, positive_prob=0.5)
        # balanced draw does not condition; generate explicit C through replacing half below
        # Easier: source batches and choose rows based on label, retaining only desired relation.
        # Rejection has constant overhead and keeps exact conditional laws.
        want = torch.rand(b, device=device) < (1.0 / M)
        chosen: dict[str, torch.Tensor] = {}
        for relation, flag in ((1.0, True), (0.0, False)):
            need = int((want == flag).sum().item())
            if need == 0:
                continue
            acc: dict[str, list[torch.Tensor]] = {k: [] for k in ("same", "tokens", "logk", "mu1", "mu12")}
            got = 0
            while got < need:
                cand = draw_batch(cfg, max(2 * (need - got), 512), device, positive_prob=0.5)
                idx = torch.where(cand["same"] == relation)[0][: need - got]
                for k in acc: acc[k].append(cand[k][idx])
                got += len(idx)
            for k in acc: chosen.setdefault(k, [])
            for k in acc: chosen[k].append(torch.cat(acc[k], dim=0))
        # concat and shuffle
        z = {k: torch.cat(v, dim=0) for k, v in chosen.items()}
        perm = torch.randperm(b, device=device)
        z = {k: v[perm] for k, v in z.items()}
        score = model(z["tokens"])
        evidence_score = score - math.log(train_positive_prob / (1.0 - train_positive_prob))
        p = torch.sigmoid(evidence_score - math.log(M - 1))
        exact_p = torch.sigmoid(z["logk"] - math.log(M - 1))
        # action as categorical probability correction; energy sums per class
        action = exact_p[:, None] * (z["mu12"] - z["mu1"])
        pred = p[:, None] * (z["mu12"] - z["mu1"])
        pieces["score"].append(evidence_score.cpu())
        pieces["logk"].append(z["logk"].cpu())
        pieces["action"].append(action.cpu())
        pieces["pred_action"].append(pred.cpu())
        pieces["p"].append(exact_p.cpu())
        pieces["same"].append(z["same"].cpu())
        remaining -= b
    t = {k: torch.cat(v).double() for k, v in pieces.items()}
    energy = t["action"].square().sum(-1).mean()
    mse = (t["pred_action"] - t["action"]).square().sum(-1).mean()
    centered_s, centered_l = t["score"] - t["score"].mean(), t["logk"] - t["logk"].mean()
    corr = (centered_s * centered_l).mean() / (centered_s.square().mean() * centered_l.square().mean()).sqrt().clamp_min(1e-12)
    return {
        "M": M, "action_energy": float(energy), "action_mse": float(mse),
        "action_r2": float(1 - mse / energy.clamp_min(1e-14)),
        "score_logk_corr": float(corr), "mean_p": float(t["p"].mean()),
        "same_rate": float(t["same"].mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--length", type=int, default=16, help="transitions per context")
    ap.add_argument("--eval-examples", type=int, default=32768)
    ap.add_argument("--model", choices=("raw", "transition"), default="raw")
    ap.add_argument("--train-positive-prob", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "processed" / "markov_raw_evidence_pilot_v1")
    args = ap.parse_args()
    cfg = Cfg(seed=args.seed, steps=args.steps, length=args.length, eval_examples=args.eval_examples)
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model == "raw":
        model = RawPairTransformer(cfg.states, 2 * (cfg.length + 1) + 5, cfg.d_model, cfg.layers, cfg.heads).to(device)
    else:
        model = TransitionSetEncoder(cfg.states, cfg.d_model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    rows = []
    for step in range(1, cfg.steps + 1):
        model.train()
        x = draw_batch(cfg, cfg.batch, device, positive_prob=args.train_positive_prob)
        logits = model(x["tokens"])
        loss = F.binary_cross_entropy_with_logits(logits, x["same"])
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 250 == 0 or step == 1:
            with torch.no_grad():
                auc_proxy = ((logits[x["same"] > .5].mean() - logits[x["same"] < .5].mean())).item()
            rows.append({"step": step, "loss": float(loss), "mean_logit_gap": auc_proxy})
            print(json.dumps(rows[-1]), flush=True)
    result = {"config": cfg.__dict__, "model": args.model, "train_positive_prob": args.train_positive_prob, "seed": cfg.seed, "train": rows, "evaluation": [evaluate(model, cfg, device, M, train_positive_prob=args.train_positive_prob) for M in (2, 8, 32, 128)]}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.model}_seed_{cfg.seed}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["evaluation"], indent=2), flush=True)


if __name__ == "__main__":
    main()
