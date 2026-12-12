"""Finite-sample experiment for the conditional evidence-calibration theorem.

The marginal context statistic is fixed at ``log_kappa=0``.  A scalar
calibration parameter enters only through the evidence logit.  The three
channels observe exactly the Bernoulli outcomes in the theorem: a passive
query label, a natural-prior collision label, or a balanced collision label.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "processed" / "aligned_conditional_supervision_v3"
SEED = 20260917
REPLICATES = 20_000
LIBRARIES = np.array([16, 32, 64, 128, 256], dtype=int)
BUDGETS = 2.0 ** np.arange(-3, 11, dtype=float)
THETA_MAGNITUDE = 0.15
THETA_BOUNDS = (-0.5, 0.5)
MU1 = 0.25
DELTA = 0.5
POWERS = {"passive": 2.0, "natural_id": 1.0, "cip": 0.0}


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


def estimate_theta(regime: str, count: np.ndarray, n: int, m: int) -> np.ndarray:
    rate = count / n
    lo, hi = THETA_BOUNDS
    if regime == "passive":
        p = (rate - MU1) / DELTA
        p_lo = float(sigmoid(lo - math.log(m - 1)))
        p_hi = float(sigmoid(hi - math.log(m - 1)))
        p = np.clip(p, p_lo, p_hi)
        theta = logit(p) + math.log(m - 1)
    elif regime == "natural_id":
        p_lo = float(sigmoid(lo - math.log(m - 1)))
        p_hi = float(sigmoid(hi - math.log(m - 1)))
        p = np.clip(rate, p_lo, p_hi)
        theta = logit(p) + math.log(m - 1)
    elif regime == "cip":
        q_lo = float(sigmoid(lo))
        q_hi = float(sigmoid(hi))
        q = np.clip(rate, q_lo, q_hi)
        theta = logit(q)
    else:
        raise ValueError(regime)
    return np.clip(theta, lo, hi)


def run() -> pd.DataFrame:
    if OUT.exists():
        raise FileExistsError(f"output already exists: {OUT}")
    rng = np.random.default_rng(SEED)
    true_theta = rng.choice([-THETA_MAGNITUDE, THETA_MAGNITUDE], size=REPLICATES)
    rows: list[dict[str, float | int | str]] = []
    for regime, power in POWERS.items():
        for m in LIBRARIES:
            p_true = sigmoid(true_theta - math.log(m - 1))
            action_true = DELTA * p_true
            action_zero = DELTA * float(sigmoid(-math.log(m - 1)))
            baseline_sq = (action_zero - action_true) ** 2
            for budget in BUDGETS:
                n = max(1, int(math.ceil(budget * (m**power))))
                if regime == "passive":
                    probability = MU1 + DELTA * p_true
                elif regime == "natural_id":
                    probability = p_true
                else:
                    probability = sigmoid(true_theta)
                count = rng.binomial(n, probability)
                theta_hat = estimate_theta(regime, count, n, int(m))
                p_hat = sigmoid(theta_hat - math.log(m - 1))
                error_sq = (DELTA * p_hat - action_true) ** 2
                recovery = 1.0 - error_sq / baseline_sq
                rows.append(
                    {
                        "regime": regime,
                        "M": int(m),
                        "budget": float(budget),
                        "n": n,
                        "replicates": REPLICATES,
                        "recovery_mean": float(np.mean(recovery)),
                        "recovery_se": float(np.std(recovery, ddof=1) / np.sqrt(REPLICATES)),
                    }
                )
    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True)
    frame.to_csv(OUT / "learning_curves.csv", index=False)
    (OUT / "config.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "replicates": REPLICATES,
                "library_sizes": LIBRARIES.tolist(),
                "budgets": BUDGETS.tolist(),
                "theta_values": [-THETA_MAGNITUDE, THETA_MAGNITUDE],
                "theta_bounds": list(THETA_BOUNDS),
                "log_kappa": 0.0,
                "mu1": MU1,
                "delta": DELTA,
                "powers": POWERS,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return frame


if __name__ == "__main__":
    result = run()
    print(result.groupby("regime")["recovery_mean"].agg(["min", "max"]))
