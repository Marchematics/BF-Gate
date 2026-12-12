"""Separate Gaussian gate mapping error from score information loss."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from icl_ess.label_shift import apply_platt_map, fit_balanced_platt_map  # noqa: E402

SOURCE = ROOT / "results" / "raw" / "p6_gaussian_confirmatory_v1_20260719"
OUTPUT = ROOT / "results" / "processed" / "gaussian_score_calibration_v1"
SEEDS = [101, 202, 303, 404, 505]
LEVELS = {"low": 2, "critical": 10, "high": 112}


def deploy_balanced_probability(q: np.ndarray, m: int) -> np.ndarray:
    q = np.clip(np.asarray(q, dtype=float), 1e-8, 1.0 - 1e-8)
    return expit(logit(q) - np.log(m - 1.0))


def evaluate(posterior: np.ndarray, exact: np.ndarray, weight: np.ndarray) -> tuple[float, float]:
    energy = float(np.mean(weight * exact**2))
    mse = float(np.mean(weight * (posterior - exact) ** 2))
    return mse, 1.0 - mse / energy


def crossfit_score_projection(
    score: np.ndarray,
    exact: np.ndarray,
    weight: np.ndarray,
    seed: int,
) -> np.ndarray:
    order = np.random.default_rng(seed).permutation(len(score))
    halves = np.array_split(order, 2)
    prediction = np.empty_like(exact)
    for train, test in ((halves[0], halves[1]), (halves[1], halves[0])):
        model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        model.fit(score[train], exact[train], sample_weight=np.maximum(weight[train], 1e-12))
        prediction[test] = model.predict(score[test])
    return prediction


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir(parents=True)
    metric_rows = []
    decomposition_rows = []
    calibration_rows = []
    for seed in SEEDS:
        run = SOURCE / f"train_low_seed{seed}"
        with np.load(run / "eval_balanced_gate.npz") as source:
            balanced_score = source["score"].astype(float)
            balanced_label = source["collision"].astype(int)
        slope, intercept = fit_balanced_platt_map(balanced_score, balanced_label)
        isotonic = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        isotonic.fit(balanced_score, balanced_label)
        calibration_rows.append({"seed": seed, "platt_slope": slope, "platt_intercept": intercept})

        for level, m in LEVELS.items():
            with np.load(run / f"eval_natural_{level}.npz") as source:
                arrays = {name: source[name].astype(float) for name in source.files}
            score = arrays["score"]
            exact = arrays["exact_posterior"]
            weight = (arrays["exact_mu12"] - arrays["exact_mu1"]) ** 2
            raw = expit(score - np.log(m - 1.0))
            platt = expit(apply_platt_map(score, slope, intercept) - np.log(m - 1.0))
            monotone = deploy_balanced_probability(isotonic.predict(score), m)
            projection = crossfit_score_projection(
                score, exact, weight, seed=900_000 + 1000 * seed + m
            )
            methods = {
                "raw": raw,
                "platt": platt,
                "balanced_isotonic": monotone,
                "score_projection": projection,
            }
            for method, posterior in methods.items():
                mse, r2 = evaluate(posterior, exact, weight)
                metric_rows.append(
                    {"seed": seed, "level": level, "M": m, "method": method, "action_mse": mse, "action_r2": r2}
                )
            mapping = float(np.mean(weight * (raw - projection) ** 2))
            information = float(np.mean(weight * (projection - exact) ** 2))
            total = float(np.mean(weight * (raw - exact) ** 2))
            decomposition_rows.append(
                {
                    "seed": seed,
                    "level": level,
                    "M": m,
                    "mapping_error": mapping,
                    "information_loss": information,
                    "crossfit_residual": total - mapping - information,
                    "total_raw_error": total,
                }
            )

    metrics = pd.DataFrame(metric_rows)
    decomposition = pd.DataFrame(decomposition_rows)
    metrics.to_csv(OUTPUT / "per_seed_metrics.csv", index=False)
    decomposition.to_csv(OUTPUT / "per_seed_decomposition.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(OUTPUT / "calibration_parameters.csv", index=False)
    summary = (
        metrics.groupby(["method", "M"])
        .agg(action_r2_mean=("action_r2", "mean"), action_r2_sd=("action_r2", "std"), action_mse_mean=("action_mse", "mean"))
        .reset_index()
    )
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    decomp_summary = decomposition.groupby("M").mean(numeric_only=True).reset_index()
    decomp_summary.to_csv(OUTPUT / "decomposition_summary.csv", index=False)
    report = {
        "seeds": SEEDS,
        "balanced_calibration_is_disjoint_from_natural_evaluation": True,
        "score_projection": "two-fold cross-fitted payoff-weighted isotonic projection of exact posterior on learned score",
        "max_abs_decomposition_residual": float(decomposition.crossfit_residual.abs().max()),
    }
    (OUTPUT / "analysis.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(summary.to_string(index=False))
    print(decomp_summary.to_string(index=False))


if __name__ == "__main__":
    main()
