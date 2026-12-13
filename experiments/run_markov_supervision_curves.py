"""Train one Markov evidence encoder with labeled or unlabeled pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from markov_raw_evidence_pilot import Cfg, TransitionSetEncoder, draw_batch  # noqa: E402


def keyed_seed(*parts: object) -> int:
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: torch.nn.Module, batch: dict[str, torch.Tensor], m: int, channel: str) -> dict[str, float]:
    model.eval()
    score = model(batch["tokens"])
    if channel == "natural_id":
        train_prior = 1.0 / m
    else:
        train_prior = 0.5
    evidence = score - math.log(train_prior / (1.0 - train_prior))
    posterior = torch.sigmoid(evidence - math.log(m - 1.0))
    exact = torch.sigmoid(batch["logk"] - math.log(m - 1.0))
    delta = batch["mu12"] - batch["mu1"]
    target = exact[:, None] * delta
    prediction = posterior[:, None] * delta
    energy = target.square().sum(-1).mean()
    mse = (prediction - target).square().sum(-1).mean()
    centered_score = evidence - evidence.mean()
    centered_exact = batch["logk"] - batch["logk"].mean()
    corr = (centered_score * centered_exact).mean() / (
        centered_score.square().mean() * centered_exact.square().mean()
    ).sqrt().clamp_min(1e-12)
    return {
        "action_energy": float(energy),
        "action_mse": float(mse),
        "action_r2": float(1.0 - mse / energy.clamp_min(1e-14)),
        "score_logk_corr": float(corr),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-evidence", action="store_true",
                        help="Use the same initial deployment logit and training streams across channels.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.shared_evidence:
        config["shared_evidence"] = True
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    cfg = Cfg(
        states=int(config["states"]),
        length=int(config["context_transitions"]),
        alpha=float(config["dirichlet_alpha"]),
        d_model=int(config["d_model"]),
    )
    checkpoints = set(int(value) for value in config["checkpoints"])
    max_step = max(checkpoints)
    rows = []
    for seed in config["seeds"]:
        for m in config["library_sizes"]:
            seed_all(keyed_seed(config["run_id"], seed, m, "evaluation"))
            evaluation = draw_batch(cfg, int(config["evaluation_examples"]), device, positive_prob=1.0 / m)
            for channel in config["channels"]:
                seed_all(keyed_seed(config["run_id"], seed, m, "initialization"))
                model = TransitionSetEncoder(cfg.states, cfg.d_model).to(device)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"])
                )
                for step in range(max_step + 1):
                    if step in checkpoints:
                        metrics = evaluate(model, evaluation, m, "balanced" if args.shared_evidence else channel)
                        row = {
                            "seed": seed,
                            "M": m,
                            "channel": channel,
                            "step": step,
                            "training_examples": step * int(config["training_batch"]),
                            **metrics,
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                    if step == max_step:
                        break
                    stream = "paired" if args.shared_evidence else channel
                    seed_all(keyed_seed(config["run_id"], seed, m, stream, step + 1, "training"))
                    positive_prob = 0.5 if channel == "balanced" else 1.0 / m
                    batch = draw_batch(cfg, int(config["training_batch"]), device, positive_prob=positive_prob)
                    score = model(batch["tokens"])
                    if channel in ("crossed", "joint"):
                        # A cyclic shift pairs independent paths without reading labels.
                        # Equal class sampling gives logit log(dP_M/dP_0).
                        tokens = batch["tokens"].clone()
                        start = cfg.length + 3
                        second = tokens[:, start:start + cfg.length + 1]
                        if len(tokens) < 2:
                            raise ValueError("Crossing requires at least two pairs.")
                        second.copy_(second.roll(1, dims=0))
                        mixed = model(tokens)
                        def log_ratio(s):
                            return F.softplus(s - math.log(m - 1)) + math.log1p(-1 / m)
                        loss = 0.5 * (F.softplus(-log_ratio(score)).mean()
                                      + F.softplus(log_ratio(mixed)).mean())
                    if channel in ("passive", "joint"):
                        posterior = torch.sigmoid(score - math.log(m - 1.0))
                        predictive = batch["mu1"] + posterior[:, None] * (batch["mu12"] - batch["mu1"])
                        query_loss = F.nll_loss(torch.log(predictive.clamp_min(1e-8)), batch["query_target"])
                        loss = query_loss if channel == "passive" else loss + query_loss
                    elif channel != "crossed":
                        # The evidence head sees the same prior offset at training and deployment
                        # for natural pairs. Balanced training has log prior odds zero.
                        logit = score
                        if args.shared_evidence and channel == "natural_id":
                            logit = score - math.log(m - 1.0)
                        loss = F.binary_cross_entropy_with_logits(logit, batch["same"])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "learning_curves.csv", index=False)
    (args.output / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
