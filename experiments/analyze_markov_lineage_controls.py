#!/usr/bin/env python3
"""Analyze paired Markov representation and prior-shift controls."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sigmoid(value: np.ndarray) -> np.ndarray:
    output = np.empty_like(value, dtype=np.float64)
    positive = value >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exponential = np.exp(value[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return output


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = left - left.mean()
    right = right - right.mean()
    denominator = np.sqrt(np.mean(left * left) * np.mean(right * right))
    return float(np.mean(left * right) / denominator)


def verify_manifest(seed_dir: Path) -> None:
    manifest = json.loads((seed_dir / "manifest.json").read_text())
    for name, record in manifest["files"].items():
        path = seed_dir / name
        if not path.exists() or path.stat().st_size != record["bytes"]:
            raise RuntimeError(f"manifest size mismatch: {path}")
        if file_hash(path) != record["sha256"]:
            raise RuntimeError(f"manifest hash mismatch: {path}")


def condition_metrics(
    score: np.ndarray,
    logk: np.ndarray,
    delta: np.ndarray,
    same: np.ndarray,
    task_count: int,
    *,
    apply_shift: bool,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    exact_p = sigmoid(logk - math.log(task_count - 1))
    posterior = sigmoid(score - math.log(task_count - 1)) if apply_shift else sigmoid(score)
    target = exact_p[:, None] * delta
    prediction = posterior[:, None] * delta
    squared_target = np.sum(target * target, axis=1)
    squared_error = np.sum((prediction - target) ** 2, axis=1)
    energy = float(squared_target.mean())
    mse = float(squared_error.mean())
    metrics = {
        "action_energy": energy,
        "action_mse": mse,
        "action_r2": 1.0 - mse / energy,
        "score_logk_corr": correlation(score, logk),
        "posterior_mse": float(np.mean((posterior - exact_p) ** 2)),
        "collision_action_mse": float(squared_error[same == 1].mean()),
        "distinct_action_mse": float(squared_error[same == 0].mean()),
        "same_rate": float(same.mean()),
    }
    return metrics, squared_error, squared_target


def hierarchical_interval(
    block_rows: pd.DataFrame,
    left: str,
    right: str,
    draws: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    seeds = sorted(block_rows["seed"].unique())
    grouped = {
        seed: block_rows[block_rows["seed"] == seed].sort_values("block")
        for seed in seeds
    }

    def estimate(rows: list[pd.DataFrame]) -> float:
        left_error = sum(float(frame[f"{left}_error_sum"].sum()) for frame in rows)
        right_error = sum(float(frame[f"{right}_error_sum"].sum()) for frame in rows)
        energy = sum(float(frame["energy_sum"].sum()) for frame in rows)
        return (right_error - left_error) / energy

    point = estimate([grouped[seed] for seed in seeds])
    values = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        sampled: list[pd.DataFrame] = []
        for seed in rng.choice(seeds, size=len(seeds), replace=True):
            frame = grouped[int(seed)]
            indices = rng.integers(0, len(frame), size=len(frame))
            sampled.append(frame.iloc[indices])
        values[draw] = estimate(sampled)
    lower, upper = np.quantile(values, [0.025, 0.975])
    return point, float(lower), float(upper)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)

    metric_rows: list[dict] = []
    conditional_rows: list[dict] = []
    block_rows: list[dict] = []
    lineage_rows: list[dict] = []
    block_size = 256

    for seed in config["seeds"]:
        seed_dir = args.raw / f"seed_{seed}"
        verify_manifest(seed_dir)
        run = json.loads((seed_dir / "run_summary.json").read_text())
        if run["training_batch_fingerprints"] != json.loads(
            (seed_dir / "run_summary.json").read_text()
        )["training_batch_fingerprints"]:
            raise RuntimeError("training fingerprint read instability")
        lineage_rows.append(
            {
                "seed": seed,
                "training_batch_fingerprint_count": len(
                    run["training_batch_fingerprints"]
                ),
                "runner_sha256": run["source"]["runner_sha256"],
                "model_source_sha256": run["source"]["model_source_sha256"],
                "config_sha256": run["source"]["config_sha256"],
                "manifest_sha256": file_hash(seed_dir / "manifest.json"),
            }
        )
        for task_count in config["deployment_library_sizes"]:
            path = seed_dir / f"evaluation_M{task_count}.npz"
            data = np.load(path)
            expected = config["evaluation_examples_per_size"]
            if any(len(data[key]) != expected for key in data.files):
                raise RuntimeError(f"evaluation length mismatch: {path}")
            if any(not np.isfinite(data[key]).all() for key in data.files):
                raise RuntimeError(f"nonfinite evaluation array: {path}")
            logk = data["logk"].astype(np.float64)
            delta = data["mu12"].astype(np.float64) - data["mu1"].astype(np.float64)
            same = data["same"].astype(np.int64)
            transition = data["transition_score"].astype(np.float64)
            raw = data["raw_score"].astype(np.float64)
            conditions = {
                "transition_shift": (transition, True),
                "raw_shift": (raw, True),
                "transition_no_shift": (transition, False),
                "exact_statistic": (logk, True),
            }
            per_example: dict[str, np.ndarray] = {}
            energy_vector: np.ndarray | None = None
            for condition, (score, apply_shift) in conditions.items():
                metrics, error, energy = condition_metrics(
                    score,
                    logk,
                    delta,
                    same,
                    task_count,
                    apply_shift=apply_shift,
                )
                if condition == "exact_statistic" and abs(metrics["action_r2"] - 1) > 1e-12:
                    raise RuntimeError("exact-statistic evaluator identity failed")
                if energy_vector is None:
                    energy_vector = energy
                elif not np.array_equal(energy_vector, energy):
                    raise RuntimeError("condition energy mismatch")
                per_example[condition] = error
                metric_rows.append(
                    {"seed": seed, "M": task_count, "condition": condition, **metrics}
                )
                for relation, label in ((0, "distinct"), (1, "collision")):
                    selection = same == relation
                    conditional_rows.append(
                        {
                            "seed": seed,
                            "M": task_count,
                            "condition": condition,
                            "relation": label,
                            "n": int(selection.sum()),
                            "action_mse": float(error[selection].mean()),
                            "action_energy": float(energy[selection].mean()),
                        }
                    )
            if task_count == 2 and not np.array_equal(
                per_example["transition_shift"], per_example["transition_no_shift"]
            ):
                raise RuntimeError("M=2 shift identity failed")
            assert energy_vector is not None
            blocks = expected // block_size
            if blocks * block_size != expected:
                raise RuntimeError("evaluation length is not divisible by block size")
            for block in range(blocks):
                selection = slice(block * block_size, (block + 1) * block_size)
                row = {
                    "seed": seed,
                    "M": task_count,
                    "block": block,
                    "energy_sum": float(energy_vector[selection].sum()),
                }
                for condition, error in per_example.items():
                    row[f"{condition}_error_sum"] = float(error[selection].sum())
                block_rows.append(row)

    metrics = pd.DataFrame(metric_rows)
    conditionals = pd.DataFrame(conditional_rows)
    blocks = pd.DataFrame(block_rows)
    lineage = pd.DataFrame(lineage_rows)
    metrics.to_csv(args.output / "per_seed_metrics.csv", index=False)
    conditionals.to_csv(args.output / "conditional_metrics.csv", index=False)
    blocks.to_csv(args.output / "block_sums.csv", index=False)
    lineage.to_csv(args.output / "lineage.csv", index=False)

    rng = np.random.default_rng(config["bootstrap_seed"])
    paired_rows: list[dict] = []
    comparisons = [
        ("transition_shift", "raw_shift", "transition_minus_raw"),
        (
            "transition_shift",
            "transition_no_shift",
            "prior_shift_gain",
        ),
    ]
    for task_count in config["deployment_library_sizes"]:
        subset = blocks[blocks["M"] == task_count]
        for left, right, name in comparisons:
            point, lower, upper = hierarchical_interval(
                subset, left, right, config["bootstrap_draws"], rng
            )
            paired_rows.append(
                {
                    "M": task_count,
                    "comparison": name,
                    "action_r2_difference": point,
                    "ci_lower": lower,
                    "ci_upper": upper,
                }
            )
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(args.output / "paired_intervals.csv", index=False)

    summary_rows = (
        metrics.groupby(["condition", "M"])
        .agg(
            seeds=("seed", "nunique"),
            action_r2_mean=("action_r2", "mean"),
            action_r2_sd=("action_r2", "std"),
            score_corr_mean=("score_logk_corr", "mean"),
            score_corr_sd=("score_logk_corr", "std"),
            action_energy=("action_energy", "mean"),
        )
        .reset_index()
    )
    summary_rows.to_csv(args.output / "condition_summary.csv", index=False)

    colors = {
        "exact_statistic": "#000000",
        "transition_shift": "#0072B2",
        "raw_shift": "#D55E00",
        "transition_no_shift": "#CC79A7",
    }
    labels = {
        "exact_statistic": "Exact statistic",
        "transition_shift": "Transition + shift",
        "raw_shift": "Raw token + shift",
        "transition_no_shift": "Transition, no shift",
    }
    fig, axis = plt.subplots(figsize=(4.8, 2.8))
    for condition in labels:
        subset = summary_rows[summary_rows["condition"] == condition].sort_values("M")
        axis.plot(
            subset["M"],
            subset["action_r2_mean"],
            marker="o",
            lw=1.3,
            ms=3.0,
            color=colors[condition],
            label=labels[condition],
        )
    axis.axhline(0, color="#777777", lw=0.7)
    axis.set_xscale("log", base=2)
    axis.set_xticks(config["deployment_library_sizes"], map(str, config["deployment_library_sizes"]))
    axis.set_xlabel("deployment library size $M$")
    axis.set_ylabel("natural-prior action $R^2$")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output / "markov_controls.pdf", bbox_inches="tight")
    plt.close(fig)

    integrity = {
        "protocol": config["protocol"],
        "seeds": len(config["seeds"]),
        "library_sizes": config["deployment_library_sizes"],
        "evaluation_examples_per_seed_size": config["evaluation_examples_per_size"],
        "all_seed_manifests_verified": True,
        "paired_training_batch_fingerprints": True,
        "exact_statistic_identity": True,
        "M2_shift_identity": True,
        "bootstrap_draws": config["bootstrap_draws"],
    }
    summary = {
        "integrity": integrity,
        "condition_summary": summary_rows.to_dict(orient="records"),
        "paired_intervals": paired.to_dict(orient="records"),
    }
    (args.output / "analysis.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    output_manifest = {}
    for path in sorted(args.output.iterdir()):
        if path.name == "manifest.json":
            continue
        output_manifest[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": file_hash(path),
        }
    (args.output / "manifest.json").write_text(
        json.dumps(
            {"protocol": config["protocol"], "files": output_manifest},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(summary_rows.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
