#!/usr/bin/env python3
"""Analyze the frozen Gaussian mechanism-matched control pack."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from p6_analysis_utils import (  # noqa: E402
    file_sha256,
    hierarchical_bootstrap,
    interval,
    load_npz,
)


METHODS = [
    "bf",
    "free_linear",
    "free_action",
    "prior_aware_e2e",
    "aux_e2e",
    "exact_mu1",
    "exact_borrowed",
]


def classify_primary(lower: float, upper: float, margin: float) -> str:
    if upper < -margin:
        return "bf_practically_superior"
    if lower > margin:
        return "free_linear_practically_superior"
    if lower >= -margin and upper <= margin:
        return "practically_equivalent"
    return "unresolved"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite analysis: {args.out}")
    args.out.mkdir(parents=True)
    config = yaml.safe_load(args.config.read_text())
    source_config = yaml.safe_load((ROOT / config["source_config"]).read_text())
    seeds = [int(seed) for seed in config["seeds"]]
    levels = list(config["library_sizes"])
    evaluation = source_config["evaluation"]
    libraries = int(evaluation["libraries"])
    examples = int(evaluation["examples_per_library"])
    draws = int(config["analysis"]["bootstrap_draws"])
    random_seed = int(config["analysis"]["bootstrap_seed"])
    cell_rows: list[dict] = []
    fit_rows: list[dict] = []
    bindings: list[dict] = []
    bootstrap_cells: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    numerator_by_level = {level: 0.0 for level in levels}
    denominator_by_level = {level: 0.0 for level in levels}
    for seed in seeds:
        run = args.raw_root / f"mechanism_controls_seed{seed}"
        completion_path = run / "completion.json"
        completion = json.loads(completion_path.read_text())
        if not completion.get("completed") or completion.get("smoke"):
            raise RuntimeError(f"seed {seed} is incomplete or smoke-only")
        if completion["config_sha256"] != file_sha256(args.config):
            raise RuntimeError(f"config binding failed for seed {seed}")
        bindings.append(
            {"path": str(completion_path), "sha256": file_sha256(completion_path)}
        )
        health_path = run / "fit_health.json"
        health = json.loads(health_path.read_text())
        bindings.append({"path": str(health_path), "sha256": file_sha256(health_path)})
        fit_rows.append(
            {
                "seed": seed,
                "linear_train_mse": health["linear"]["train_mse"],
                "linear_validation_mse": health["linear"]["validation_mse"],
                "linear_validation_bf_mse": health["linear"]["validation_bf_mse"],
                "linear_rank": health["linear"]["rank"],
                "action_train_initial_mse": health["action"]["train_initial_mse"],
                "action_train_final_mse": health["action"]["train_final_mse"],
                "action_validation_mse": health["action"]["validation_final_mse"],
                "action_validation_bf_mse": health["action"]["validation_bf_mse"],
                "prior_train_initial_mse": health["prior_aware_e2e"]["train_initial_mse"],
                "prior_train_final_mse": health["prior_aware_e2e"]["train_final_mse"],
                "prior_validation_mse": health["prior_aware_e2e"]["validation_final_mse"],
                "prior_validation_base_mse": health["prior_aware_e2e"]["validation_base_mse"],
            }
        )
        for level, m_raw in config["library_sizes"].items():
            path = run / f"eval_natural_{level}.npz"
            arrays = load_npz(path)
            target = arrays["target"]
            collision = arrays["collision"].astype(bool)
            if len(target) != libraries * examples:
                raise RuntimeError(f"wrong evaluation size at seed {seed}, {level}")
            losses = {
                method: np.square(arrays[method] - target) for method in METHODS
            }
            numerator_by_level[level] += float(
                np.sum(losses["exact_mu1"] - losses["bf"])
            )
            denominator_by_level[level] += float(
                np.sum(losses["exact_mu1"] - losses["exact_borrowed"])
            )
            row: dict[str, float | int | str] = {
                "seed": seed,
                "level": level,
                "m": int(m_raw),
                "n": len(target),
                "collision_frequency": float(collision.mean()),
                "artifact_sha256": file_sha256(path),
            }
            for method in METHODS:
                row[f"{method}_mse"] = float(losses[method].mean())
                row[f"{method}_same_mse"] = float(losses[method][collision].mean())
                row[f"{method}_distinct_mse"] = float(losses[method][~collision].mean())
            for control in ("free_linear", "free_action", "prior_aware_e2e", "aux_e2e"):
                row[f"bf_minus_{control}_mse"] = float(
                    np.mean(losses["bf"] - losses[control])
                )
            cell_rows.append(row)
            bootstrap_cells[seed, level] = {
                "bf_minus_free_linear": losses["bf"] - losses["free_linear"],
                "bf_minus_free_action": losses["bf"] - losses["free_action"],
                "bf_minus_prior_aware_e2e": losses["bf"] - losses["prior_aware_e2e"],
                "bf_minus_aux_e2e": losses["bf"] - losses["aux_e2e"],
                **{f"{method}_loss": losses[method] for method in METHODS},
            }
            bindings.append({"path": str(path), "sha256": file_sha256(path)})
    rows: list[dict] = []
    scopes = [("aggregate", levels)] + [
        (f"m{int(config['library_sizes'][level])}", [level]) for level in levels
    ]
    aggregate_samples: dict[str, np.ndarray] | None = None
    for scope, current_levels in scopes:
        points, samples = hierarchical_bootstrap(
            bootstrap_cells,
            seeds=seeds,
            levels=current_levels,
            libraries=libraries,
            examples_per_library=examples,
            draws=draws,
            random_seed=random_seed + len(rows),
        )
        if scope == "aggregate":
            aggregate_samples = samples
        for metric, point in points.items():
            lower, upper = interval(samples[metric])
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "estimate": point,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "draws": draws,
                }
            )
    if aggregate_samples is None:
        raise AssertionError("aggregate bootstrap was not computed")
    bootstrap = pd.DataFrame(rows)
    primary = bootstrap[
        (bootstrap["scope"] == "aggregate")
        & (bootstrap["metric"] == "bf_minus_free_linear")
    ].iloc[0]
    margin = float(config["analysis"]["practical_equivalence_margin_mse"])
    decision = {
        "primary_comparison": config["analysis"]["primary_comparison"],
        "estimate": float(primary.estimate),
        "ci_lower": float(primary.ci_lower),
        "ci_upper": float(primary.ci_upper),
        "practical_equivalence_margin_mse": margin,
        "classification": classify_primary(
            float(primary.ci_lower), float(primary.ci_upper), margin
        ),
        "interpretation_note": (
            "The fixed free-linear comparison is primary. The strongest "
            "observed secondary control is descriptive and does not replace it."
        ),
    }
    total_denominator = sum(denominator_by_level.values())
    per_size = []
    for level, m_raw in config["library_sizes"].items():
        per_size.append(
            {
                "level": level,
                "m": int(m_raw),
                "bf_gap_closed_pooled": numerator_by_level[level]
                / denominator_by_level[level],
                "available_gap_denominator_share": denominator_by_level[level]
                / total_denominator,
                "absolute_bf_gain_per_episode": numerator_by_level[level]
                / (len(seeds) * libraries * examples),
                "absolute_available_gain_per_episode": denominator_by_level[level]
                / (len(seeds) * libraries * examples),
            }
        )
    pd.DataFrame(cell_rows).to_csv(args.out / "cell_metrics.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(args.out / "fit_health.csv", index=False)
    bootstrap.to_csv(args.out / "bootstrap_summary.csv", index=False)
    pd.DataFrame(per_size).to_csv(args.out / "per_size_gap_accounting.csv", index=False)
    (args.out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    manifest = {
        "schema": "bf_gate_gaussian_mechanism_controls_analysis_v1",
        "config": str(args.config),
        "config_sha256": file_sha256(args.config),
        "raw_root": str(args.raw_root),
        "bindings": bindings,
        "outputs": {
            name: file_sha256(args.out / name)
            for name in (
                "cell_metrics.csv",
                "fit_health.csv",
                "bootstrap_summary.csv",
                "per_size_gap_accounting.csv",
                "decision.json",
            )
        },
    }
    (args.out / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
