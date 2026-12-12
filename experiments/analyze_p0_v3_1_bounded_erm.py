#!/usr/bin/env python3
"""Analyze the frozen P0-v3.1 bounded-ERM crossing gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def isotonic_increasing(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal-weight PAV fit and contiguous block labels."""

    values = np.asarray(values, dtype=np.float64)
    blocks: list[list[float | int]] = []
    for index, value in enumerate(values):
        blocks.append([index, index + 1, 1, float(value)])
        while len(blocks) >= 2:
            left, right = blocks[-2], blocks[-1]
            if float(left[3]) / int(left[2]) <= float(right[3]) / int(right[2]):
                break
            blocks[-2:] = [
                [
                    int(left[0]),
                    int(right[1]),
                    int(left[2]) + int(right[2]),
                    float(left[3]) + float(right[3]),
                ]
            ]
    fitted = np.empty_like(values)
    labels = np.empty(len(values), dtype=np.int64)
    for label, (start, end, count, total) in enumerate(blocks):
        fitted[int(start) : int(end)] = float(total) / int(count)
        labels[int(start) : int(end)] = label
    return fitted, labels


def crossing_from_curve(
    sample_sizes: np.ndarray,
    means: np.ndarray,
    target: float,
) -> tuple[float, np.ndarray, np.ndarray, int, int]:
    fitted, labels = isotonic_increasing(means)
    upper_candidates = np.flatnonzero(fitted >= target)
    if not len(upper_candidates) or upper_candidates[0] == 0:
        return math.nan, fitted, labels, -1, -1
    upper = int(upper_candidates[0])
    lower = upper - 1
    difference = fitted[upper] - fitted[lower]
    if difference <= 0.0:
        return math.nan, fitted, labels, lower, upper
    fraction = (target - fitted[lower]) / difference
    log_n = np.log(sample_sizes[lower]) + fraction * (
        np.log(sample_sizes[upper]) - np.log(sample_sizes[lower])
    )
    return float(np.exp(log_n)), fitted, labels, lower, upper


def fixed_effect_slope(crossings: pd.DataFrame) -> float:
    """Fit log n50 on log M with a rho fixed effect."""

    ordered_rho = sorted(crossings["rho"].unique())
    design = [np.ones(len(crossings)), np.log(crossings["M"].to_numpy())]
    for rho in ordered_rho[1:]:
        design.append((crossings["rho"].to_numpy() == rho).astype(float))
    x = np.column_stack(design)
    y = np.log(crossings["n50"].to_numpy())
    return float(np.linalg.lstsq(x, y, rcond=None)[0][1])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _curve_groups(points: pd.DataFrame) -> list[tuple[tuple, np.ndarray]]:
    groups = []
    for keys, group in points.groupby(["regime", "M", "rho"], sort=True):
        ordered = group.sort_values("n")
        groups.append((keys, ordered.index.to_numpy(dtype=np.int64)))
    return groups


def analyze(
    config: dict, raw: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, np.ndarray]:
    points_path = raw / "points.csv"
    curves_path = raw / "replicate_curves.npz"
    manifest_path = raw / "manifest.json"
    points = pd.read_csv(points_path)
    with np.load(curves_path) as source:
        arrays = {key: source[key] for key in source.files}
    required = {
        "collisions",
        "regression_count",
        "primary_slope",
        "primary_gap",
        "affine_slope",
        "affine_intercept",
        "affine_gap",
        "replicate_theta",
    }
    if not required.issubset(arrays):
        raise KeyError("raw replicate archive violates the frozen schema")
    point_count = len(points)
    replicates = int(config["replicates"])
    for key in required - {"replicate_theta"}:
        if arrays[key].shape != (point_count, replicates):
            raise ValueError(f"invalid shape for {key}: {arrays[key].shape}")
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"nonfinite values in {key}")
    if arrays["replicate_theta"].shape != (replicates,):
        raise ValueError("invalid replicate sign vector")
    if points["point_index"].tolist() != list(range(point_count)):
        raise ValueError("point indices are not contiguous and aligned")
    if points.duplicated(["regime", "M", "rho", "n"]).any():
        raise ValueError("duplicate integerized budget point")

    expected_curves = (
        len(config["regimes"])
        * len(config["task_counts"])
        * len(config["correlations"])
    )
    groups = _curve_groups(points)
    if len(groups) != expected_curves:
        raise ValueError("incomplete curve grid")
    if set(points["regime"]) != set(config["regimes"]):
        raise ValueError("regime grid mismatch")
    for _, indices in groups:
        if len(indices) < config["minimum_unique_budgets_per_curve"]:
            raise ValueError("integerized curve has too few unique budgets")

    summary_rows: list[dict] = []
    for index, point in points.iterrows():
        collision = arrays["collisions"][index]
        regression_count = arrays["regression_count"][index]
        summary_rows.append(
            {
                **point.to_dict(),
                "replicates": replicates,
                "mean_actual_collisions": float(np.mean(collision)),
                "mean_regression_count": float(np.mean(regression_count)),
                "frequency_K0": float(np.mean(collision == 0)),
                "frequency_K1": float(np.mean(collision == 1)),
                "frequency_K2": float(np.mean(collision == 2)),
                "primary_gap_mean": float(np.mean(arrays["primary_gap"][index])),
                "primary_gap_se": float(
                    np.std(arrays["primary_gap"][index], ddof=1) / np.sqrt(replicates)
                ),
                "primary_slope_mean": float(
                    np.mean(arrays["primary_slope"][index])
                ),
                "affine_gap_mean": float(np.mean(arrays["affine_gap"][index])),
                "affine_gap_se": float(
                    np.std(arrays["affine_gap"][index], ddof=1) / np.sqrt(replicates)
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)

    target = float(config["crossing"]["target"])
    crossing_rows: list[dict] = []
    all_guarded = True
    all_stable = True
    for (regime, task_count, rho), indices in groups:
        sample_sizes = points.loc[indices, "n"].to_numpy(dtype=float)
        replicate_gap = arrays["primary_gap"][indices]
        means = np.mean(replicate_gap, axis=1)
        n50, fitted, labels, lower, upper = crossing_from_curve(
            sample_sizes, means, target
        )
        lower_guard = bool(np.min(fitted) <= config["crossing"]["lower_guard"])
        upper_guard = bool(np.max(fitted) >= config["crossing"]["upper_guard"])
        guarded = lower_guard and upper_guard and np.isfinite(n50)
        jump = math.nan
        jump_se = math.nan
        jump_z = math.nan
        stable = False
        if lower >= 0 and upper >= 0:
            lower_block = np.flatnonzero(labels == labels[lower])
            upper_block = np.flatnonzero(labels == labels[upper])
            lower_values = np.mean(replicate_gap[lower_block], axis=0)
            upper_values = np.mean(replicate_gap[upper_block], axis=0)
            paired_difference = upper_values - lower_values
            jump = float(fitted[upper] - fitted[lower])
            jump_se = float(np.std(paired_difference, ddof=1) / np.sqrt(replicates))
            jump_z = jump / jump_se if jump_se > 0.0 else math.inf
            stable = bool(
                jump_z >= config["crossing"]["minimum_adjacent_jump_z"]
            )
        all_guarded &= guarded
        all_stable &= stable
        crossing_rows.append(
            {
                "regime": regime,
                "M": int(task_count),
                "rho": float(rho),
                "n50": n50,
                "guard_lower": lower_guard,
                "guard_upper": upper_guard,
                "guard_pass": guarded,
                "jump": jump,
                "jump_se": jump_se,
                "jump_z": jump_z,
                "stability_pass": stable,
                "minimum_fitted_gap": float(np.min(fitted)),
                "maximum_fitted_gap": float(np.max(fitted)),
            }
        )
    crossings = pd.DataFrame(crossing_rows)

    affine_crossing_rows: list[dict] = []
    for (regime, task_count, rho), indices in groups:
        sample_sizes = points.loc[indices, "n"].to_numpy(dtype=float)
        means = np.mean(arrays["affine_gap"][indices], axis=1)
        n50, fitted, _, _, _ = crossing_from_curve(sample_sizes, means, target)
        affine_crossing_rows.append(
            {
                "regime": regime,
                "M": int(task_count),
                "rho": float(rho),
                "n50": n50,
                "guard_lower": bool(
                    np.min(fitted) <= config["crossing"]["lower_guard"]
                ),
                "guard_upper": bool(
                    np.max(fitted) >= config["crossing"]["upper_guard"]
                ),
                "minimum_fitted_gap": float(np.min(fitted)),
                "maximum_fitted_gap": float(np.max(fitted)),
            }
        )
    affine_crossings = pd.DataFrame(affine_crossing_rows)

    point_slopes: dict[str, float] = {}
    collapse_slopes: dict[str, float] = {}
    powers = {"passive": 2.0, "natural_id": 1.0, "cip": 0.0}
    for regime in config["regimes"]:
        subset = crossings[crossings["regime"] == regime].copy()
        point_slopes[regime] = fixed_effect_slope(subset)
        subset["b50"] = (
            subset["n50"]
            * subset["rho"] ** 2
            / subset["M"] ** powers[regime]
        )
        collapse = subset[["M", "rho", "b50"]].rename(
            columns={"b50": "n50"}
        )
        collapse_slopes[regime] = fixed_effect_slope(collapse)

    gap = arrays["primary_gap"].astype(np.float64, copy=False)
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    draws = int(config["bootstrap"]["draws"])
    slope_draws = np.full((draws, len(config["regimes"])), np.nan)
    regime_index = {regime: index for index, regime in enumerate(config["regimes"])}
    probability = np.full(replicates, 1.0 / replicates)
    chunk_size = 50
    for start in range(0, draws, chunk_size):
        current = min(chunk_size, draws - start)
        weights = rng.multinomial(replicates, probability, size=current) / replicates
        boot_means = weights @ gap.T
        for local in range(current):
            boot_crossings: dict[str, list[dict]] = {
                regime: [] for regime in config["regimes"]
            }
            for (regime, task_count, rho), indices in groups:
                sample_sizes = points.loc[indices, "n"].to_numpy(dtype=float)
                n50, _, _, _, _ = crossing_from_curve(
                    sample_sizes, boot_means[local, indices], target
                )
                if np.isfinite(n50):
                    boot_crossings[regime].append(
                        {"M": task_count, "rho": rho, "n50": n50}
                    )
            for regime, rows in boot_crossings.items():
                if len(rows) == len(config["task_counts"]) * len(
                    config["correlations"]
                ):
                    slope_draws[start + local, regime_index[regime]] = (
                        fixed_effect_slope(pd.DataFrame(rows))
                    )

    valid_by_regime = np.isfinite(slope_draws).mean(axis=0)
    fully_valid = np.isfinite(slope_draws).all(axis=1)
    valid_fraction = float(np.mean(fully_valid))
    bootstrap_summary: dict[str, dict] = {}
    slope_gate_pass = True
    for regime, column in regime_index.items():
        valid_values = slope_draws[np.isfinite(slope_draws[:, column]), column]
        interval = config["slope_gates"][regime]
        estimate = point_slopes[regime]
        passed = interval[0] <= estimate <= interval[1]
        slope_gate_pass &= passed
        bootstrap_summary[regime] = {
            "estimate": estimate,
            "ci_lower": float(np.quantile(valid_values, 0.025)),
            "ci_upper": float(np.quantile(valid_values, 0.975)),
            "valid_fraction": float(valid_by_regime[column]),
            "gate_interval": interval,
            "pass": bool(passed),
            "b50_logM_slope": collapse_slopes[regime],
        }
    valid_draws = slope_draws[fully_valid]
    p_gt_n = float(
        np.mean(
            valid_draws[:, regime_index["passive"]]
            > valid_draws[:, regime_index["natural_id"]]
        )
    )
    n_gt_c = float(
        np.mean(
            valid_draws[:, regime_index["natural_id"]]
            > valid_draws[:, regime_index["cip"]]
        )
    )
    ordering_threshold = config["slope_gates"]["ordering_probability"]
    ordering_pass = p_gt_n > ordering_threshold and n_gt_c > ordering_threshold
    bootstrap_pass = valid_fraction >= config["bootstrap"]["minimum_valid_fraction"]
    overall = all_guarded and all_stable and slope_gate_pass and ordering_pass and bootstrap_pass
    affine_slopes: dict[str, float | None] = {}
    for regime in config["regimes"]:
        subset = affine_crossings[affine_crossings["regime"] == regime]
        affine_slopes[regime] = (
            fixed_effect_slope(subset)
            if np.isfinite(subset["n50"]).all()
            else None
        )
    analysis = {
        "protocol": config["protocol"],
        "input_sha256": {
            "points.csv": _sha256(points_path),
            "replicate_curves.npz": _sha256(curves_path),
            "manifest.json": _sha256(manifest_path),
        },
        "integrity": {
            "points": point_count,
            "curves": len(groups),
            "replicates": replicates,
            "all_finite": True,
            "no_duplicate_integer_budgets": True,
            "minimum_unique_budgets": int(
                min(len(indices) for _, indices in groups)
            ),
        },
        "all_guard_bands_pass": bool(all_guarded),
        "all_crossing_stability_pass": bool(all_stable),
        "bootstrap_valid_fraction": valid_fraction,
        "bootstrap_validity_pass": bool(bootstrap_pass),
        "slope_summary": bootstrap_summary,
        "ordering": {
            "P_passive_gt_natural": p_gt_n,
            "P_natural_gt_cip": n_gt_c,
            "threshold": ordering_threshold,
            "pass": bool(ordering_pass),
        },
        "affine_secondary": {
            "all_crossings_finite": bool(np.isfinite(affine_crossings["n50"]).all()),
            "descriptive_slopes": affine_slopes,
            "is_primary_gate": False,
        },
        "overall_pass": bool(overall),
        "decision": "open_L1" if overall else "keep_L1_closed",
    }
    return summary, crossings, affine_crossings, analysis, slope_draws


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    output.mkdir(parents=True)
    summary, crossings, affine_crossings, analysis, slope_draws = analyze(
        config, Path(args.raw)
    )
    summary.to_csv(output / "point_summary.csv", index=False)
    crossings.to_csv(output / "crossings.csv", index=False)
    affine_crossings.to_csv(output / "affine_crossings.csv", index=False)
    np.save(output / "bootstrap_slopes.npy", slope_draws)
    (output / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")


if __name__ == "__main__":
    main()
