#!/usr/bin/env python3
"""Compare known and estimated collision-prior correction on frozen Gaussian outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icl_ess.io import create_run_manifest, load_yaml, write_json  # noqa: E402
from icl_ess.label_shift import (  # noqa: E402
    apply_platt_map,
    fit_balanced_platt_map,
    mixture_mle_prior,
    posterior_from_evidence,
    soft_bbse_prior,
)


LEVELS = {"low": 2, "critical": 10, "high": 112}


def metrics(
    posterior: np.ndarray,
    single: np.ndarray,
    common: np.ndarray,
    target: np.ndarray,
    collision: np.ndarray,
) -> dict[str, float]:
    prediction = single + posterior * (common - single)
    clipped = np.clip(posterior, 1e-8, 1.0 - 1e-8)
    return {
        "query_mse": float(np.mean(np.square(prediction - target))),
        "gate_brier": float(np.mean(np.square(posterior - collision))),
        "gate_nll": float(
            -np.mean(collision * np.log(clipped) + (1.0 - collision) * np.log(1.0 - clipped))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/p10_external_and_shift_baselines.yaml",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    raw = load_yaml(args.config)
    audit = raw["gaussian_label_shift_audit"]
    source_root = ROOT / audit["source_root"]
    seeds = [int(value) for value in raw["seeds"]]
    batch_sizes = [int(value) for value in audit["estimation_batch_sizes"]]
    repeats = int(audit["repeats"])
    if args.smoke:
        seeds = seeds[:1]
        batch_sizes = [256, 1024]
        repeats = 2
    args.out.mkdir(parents=True)
    create_run_manifest(
        args.out,
        run_id=args.out.name,
        config={
            **raw,
            "resolved_seeds": seeds,
            "resolved_batch_sizes": batch_sizes,
            "resolved_repeats": repeats,
            "smoke": args.smoke,
        },
        project_root=ROOT,
    )
    clip = tuple(float(value) for value in raw["label_shift"]["prior_clip"])
    rows = []
    calibration = []
    for seed in seeds:
        run = source_root / f"train_low_seed{seed}"
        with np.load(run / "eval_balanced_gate.npz") as loaded:
            balanced_score = loaded["score"].astype(float)
            balanced_label = loaded["collision"].astype(int)
        slope, intercept = fit_balanced_platt_map(balanced_score, balanced_label)
        balanced_evidence = apply_platt_map(balanced_score, slope, intercept)
        balanced_posterior = expit(balanced_evidence)
        calibration.append({"seed": seed, "slope": slope, "intercept": intercept})
        for level, m in LEVELS.items():
            with np.load(run / f"eval_natural_{level}.npz") as loaded:
                arrays = {name: loaded[name].astype(float) for name in loaded.files}
            evidence = apply_platt_map(arrays["score"], slope, intercept)
            order_rng = np.random.default_rng(seed + 700_000 + m)
            order = order_rng.permutation(len(evidence))
            midpoint = len(order) // 2
            estimation_index, evaluation_index = order[:midpoint], order[midpoint:]
            evaluation = {
                name: value[evaluation_index]
                for name, value in arrays.items()
                if value.shape == arrays["target"].shape
            }
            evaluation_evidence = evidence[evaluation_index]
            for method, prior, posterior in (
                (
                    "uncorrected",
                    0.5,
                    posterior_from_evidence(evaluation_evidence, 0.5),
                ),
                (
                    "known_prior",
                    1.0 / m,
                    posterior_from_evidence(evaluation_evidence, 1.0 / m),
                ),
            ):
                rows.append(
                    {
                        "seed": seed,
                        "m": m,
                        "method": method,
                        "estimation_batch_size": 0,
                        "repeat": 0,
                        "prior_estimate": prior,
                        "prior_error": prior - 1.0 / m,
                        **metrics(
                            posterior,
                            evaluation["single"],
                            evaluation["common"],
                            evaluation["target"],
                            evaluation["collision"],
                        ),
                    }
                )
            estimation_posterior = expit(evidence[estimation_index])
            for batch_size in batch_sizes:
                if batch_size > len(estimation_index):
                    continue
                for repeat in range(repeats):
                    rng = np.random.default_rng(
                        seed + 900_000 + 10_000 * m + 100 * batch_size + repeat
                    )
                    selected = rng.choice(
                        len(estimation_index), size=batch_size, replace=False
                    )
                    target_posterior = estimation_posterior[selected]
                    estimates = {
                        "soft_bbse": soft_bbse_prior(
                            target_posterior,
                            balanced_posterior,
                            balanced_label,
                            clip=clip,
                        ),
                        "mixture_mle": mixture_mle_prior(
                            target_posterior, clip=clip
                        ),
                    }
                    for method, prior in estimates.items():
                        posterior = posterior_from_evidence(
                            evaluation_evidence, prior
                        )
                        rows.append(
                            {
                                "seed": seed,
                                "m": m,
                                "method": method,
                                "estimation_batch_size": batch_size,
                                "repeat": repeat,
                                "prior_estimate": prior,
                                "prior_error": prior - 1.0 / m,
                                **metrics(
                                    posterior,
                                    evaluation["single"],
                                    evaluation["common"],
                                    evaluation["target"],
                                    evaluation["collision"],
                                ),
                            }
                        )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "label_shift_rows.csv", index=False)
    summary = (
        frame.groupby(["m", "method", "estimation_batch_size"], as_index=False)
        .agg(
            prior_estimate=("prior_estimate", "mean"),
            prior_mae=("prior_error", lambda value: float(np.mean(np.abs(value)))),
            query_mse=("query_mse", "mean"),
            gate_brier=("gate_brier", "mean"),
            gate_nll=("gate_nll", "mean"),
            n=("query_mse", "size"),
        )
    )
    summary.to_csv(args.out / "label_shift_summary.csv", index=False)
    write_json(
        args.out / "calibration.json",
        {"schema": "p10_gaussian_label_shift_calibration_v1", "seeds": calibration},
    )
    result = {
        "schema": "p10_gaussian_label_shift_audit_v1",
        "smoke": args.smoke,
        "rows": len(frame),
        "methods": sorted(frame["method"].unique().tolist()),
        "library_sizes": sorted(frame["m"].unique().tolist()),
        "batch_sizes": batch_sizes,
    }
    write_json(args.out / "completion.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
