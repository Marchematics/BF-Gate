#!/usr/bin/env python3
"""Hierarchical analysis for P10 real-data, MoE, and label-shift baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icl_ess.io import load_yaml, write_json  # noqa: E402


SYSTEMS = {
    "bf_gate": "prediction_known_prior",
    "single": "prediction_single",
    "moe_router": "prediction_moe_router",
    "uncorrected": "prediction_uncorrected",
    "soft_bbse": "prediction_soft_bbse",
    "mixture_mle": "prediction_mixture_mle",
}
CONTRASTS = {
    "bf_minus_single": ("bf_gate", "single"),
    "bf_minus_moe": ("bf_gate", "moe_router"),
    "bf_minus_uncorrected": ("bf_gate", "uncorrected"),
    "soft_bbse_minus_bf": ("soft_bbse", "bf_gate"),
    "mixture_mle_minus_bf": ("mixture_mle", "bf_gate"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantile_interval(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.quantile(values, [0.025, 0.975])]


def bootstrap_real(
    library_rows: pd.DataFrame,
    *,
    seeds: list[int],
    library_sizes: list[int],
    draws: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    lookup = {
        (run_seed, m): library_rows[
            (library_rows.seed == run_seed) & (library_rows.m == m)
        ].sort_values("library_id")
        for run_seed in seeds
        for m in library_sizes
    }
    aggregate = {name: np.empty(draws) for name in CONTRASTS}
    per_size = {
        m: {name: np.empty(draws) for name in CONTRASTS}
        for m in library_sizes
    }
    for draw in range(draws):
        selected_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        size_values = {m: {name: [] for name in CONTRASTS} for m in library_sizes}
        for run_seed in selected_seeds:
            for m in library_sizes:
                cell = lookup[(int(run_seed), m)]
                selected_libraries = rng.integers(len(cell), size=len(cell))
                sampled = cell.iloc[selected_libraries]
                for name in CONTRASTS:
                    size_values[m][name].append(float(sampled[name].mean()))
        for m in library_sizes:
            for name in CONTRASTS:
                per_size[m][name][draw] = float(np.mean(size_values[m][name]))
        for name in CONTRASTS:
            aggregate[name][draw] = float(
                np.mean([per_size[m][name][draw] for m in library_sizes])
            )
    return {
        "aggregate": {
            name: quantile_interval(values) for name, values in aggregate.items()
        },
        "per_size": {
            str(m): {
                name: quantile_interval(values)
                for name, values in per_size[m].items()
            }
            for m in library_sizes
        },
    }


def analyze_gaussian_shift(
    source: Path, *, draws: int, seed: int
) -> tuple[pd.DataFrame, dict]:
    rows = pd.read_csv(source / "label_shift_rows.csv")
    known = rows[rows.method == "known_prior"][
        ["seed", "m", "query_mse", "gate_brier", "gate_nll"]
    ].rename(
        columns={
            "query_mse": "known_query_mse",
            "gate_brier": "known_gate_brier",
            "gate_nll": "known_gate_nll",
        }
    )
    estimated = rows[rows.method.isin(["soft_bbse", "mixture_mle"])].merge(
        known, on=["seed", "m"], validate="many_to_one"
    )
    estimated["query_mse_minus_known"] = (
        estimated.query_mse - estimated.known_query_mse
    )
    estimated["gate_nll_minus_known"] = estimated.gate_nll - estimated.known_gate_nll
    key = (
        estimated.groupby(["m", "method", "estimation_batch_size"], as_index=False)
        .agg(
            prior_mean=("prior_estimate", "mean"),
            prior_mae=("prior_error", lambda value: float(np.mean(np.abs(value)))),
            query_mse_minus_known=("query_mse_minus_known", "mean"),
            gate_nll_minus_known=("gate_nll_minus_known", "mean"),
        )
    )
    rng = np.random.default_rng(seed)
    intervals = {}
    seeds = sorted(estimated.seed.unique())
    for (m, method, batch_size), group in estimated.groupby(
        ["m", "method", "estimation_batch_size"]
    ):
        seed_means = group.groupby("seed")[
            ["query_mse_minus_known", "gate_nll_minus_known", "prior_error"]
        ].mean()
        samples = {name: np.empty(draws) for name in seed_means.columns}
        for draw in range(draws):
            chosen = rng.choice(seeds, size=len(seeds), replace=True)
            values = seed_means.loc[chosen]
            for name in samples:
                if name == "prior_error":
                    samples[name][draw] = float(np.mean(np.abs(values[name])))
                else:
                    samples[name][draw] = float(np.mean(values[name]))
        intervals[f"M{m}_{method}_N{batch_size}"] = {
            name: quantile_interval(values) for name, values in samples.items()
        }
    return key, intervals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/p10_external_and_shift_baselines.yaml",
    )
    parser.add_argument("--real-root", type=Path, required=True)
    parser.add_argument("--gaussian-shift-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    raw = load_yaml(args.config)
    seeds = [int(value) for value in raw["seeds"]]
    library_sizes = [int(value) for value in raw["library_sizes"]]
    library_records = []
    cell_records = []
    health_records = []
    hashes = {}
    for run_seed in seeds:
        run = Path(f"{args.real_root}_seed{run_seed}")
        summary_path = run / "summary.json"
        summary = json.loads(summary_path.read_text())
        health_records.append(
            {
                "seed": run_seed,
                "validation_collision_auc": summary["validation_collision_auc"],
                "validation_oracle_transfer_gain": summary[
                    "validation_oracle_transfer_gain"
                ],
            }
        )
        hashes[str(summary_path)] = sha256(summary_path)
        for m in library_sizes:
            path = run / f"eval_M{m}.npz"
            hashes[str(path)] = sha256(path)
            with np.load(path) as loaded:
                arrays = {name: loaded[name] for name in loaded.files}
            target = arrays["target"]
            squared_error = {
                system: np.square(arrays[column] - target)
                for system, column in SYSTEMS.items()
            }
            for library_id in np.unique(arrays["library_id"]):
                selected = arrays["library_id"] == library_id
                record = {
                    "seed": run_seed,
                    "m": m,
                    "library_id": int(library_id),
                    "n": int(np.sum(selected)),
                    "collision_frequency": float(np.mean(arrays["collision"][selected])),
                }
                for system, values in squared_error.items():
                    record[f"mse_{system}"] = float(np.mean(values[selected]))
                for name, (left, right) in CONTRASTS.items():
                    record[name] = float(
                        np.mean(squared_error[left][selected] - squared_error[right][selected])
                    )
                library_records.append(record)

            cell = {"seed": run_seed, "m": m, "n": len(target)}
            for system, values in squared_error.items():
                cell[f"mse_{system}"] = float(np.mean(values))
            for name, (left, right) in CONTRASTS.items():
                cell[name] = float(np.mean(squared_error[left] - squared_error[right]))
            collision = arrays["collision"].astype(bool)
            for condition, selected in (
                ("same", collision),
                ("distinct", ~collision),
            ):
                cell[f"bf_minus_single_{condition}"] = float(
                    np.mean(
                        squared_error["bf_gate"][selected]
                        - squared_error["single"][selected]
                    )
                )
            for method in ("known_prior", "uncorrected", "soft_bbse", "mixture_mle"):
                posterior = np.clip(arrays[f"posterior_{method}"], 1e-8, 1.0 - 1e-8)
                label = arrays["collision"].astype(float)
                cell[f"gate_brier_{method}"] = float(np.mean(np.square(posterior - label)))
                cell[f"gate_nll_{method}"] = float(
                    -np.mean(label * np.log(posterior) + (1.0 - label) * np.log(1.0 - posterior))
                )
                cell[f"prior_{method}"] = float(np.mean(arrays[f"prior_{method}"]))
            cell_records.append(cell)

    library_frame = pd.DataFrame(library_records)
    cell_frame = pd.DataFrame(cell_records)
    health_frame = pd.DataFrame(health_records)
    draws = int(raw["analysis"]["bootstrap_draws"])
    bootstrap = bootstrap_real(
        library_frame,
        seeds=seeds,
        library_sizes=library_sizes,
        draws=draws,
        seed=int(raw["analysis"]["bootstrap_seed"]),
    )
    aggregate = {
        name: float(cell_frame[name].mean()) for name in CONTRASTS
    }
    primary_interval = bootstrap["aggregate"]["bf_minus_single"]
    auc_minimum = float(raw["analysis"]["external_success"]["minimum_collision_auc"])
    decision = {
        "external_portability": bool(
            primary_interval[1] < 0.0
            and health_frame.validation_collision_auc.min() >= auc_minimum
        ),
        "bf_superior_to_moe": bool(
            bootstrap["aggregate"]["bf_minus_moe"][1] < 0.0
        ),
        "moe_superior_to_bf": bool(
            bootstrap["aggregate"]["bf_minus_moe"][0] > 0.0
        ),
    }
    gaussian_key, gaussian_intervals = analyze_gaussian_shift(
        args.gaussian_shift_root,
        draws=draws,
        seed=int(raw["analysis"]["bootstrap_seed"]) + 1,
    )
    args.out.mkdir(parents=True)
    library_frame.to_csv(args.out / "real_library_metrics.csv", index=False)
    cell_frame.to_csv(args.out / "real_cell_metrics.csv", index=False)
    health_frame.to_csv(args.out / "real_health.csv", index=False)
    gaussian_key.to_csv(args.out / "gaussian_label_shift_key.csv", index=False)
    result = {
        "schema": "p10_external_and_baseline_analysis_v1",
        "aggregate": aggregate,
        "bootstrap_95_interval": bootstrap,
        "decision": decision,
        "real_health": {
            "collision_auc_mean": float(health_frame.validation_collision_auc.mean()),
            "collision_auc_min": float(health_frame.validation_collision_auc.min()),
            "oracle_transfer_gain_mean": float(
                health_frame.validation_oracle_transfer_gain.mean()
            ),
        },
        "gaussian_label_shift_intervals": gaussian_intervals,
        "provenance": {
            "real_hashes": hashes,
            "gaussian_shift_root": str(args.gaussian_shift_root),
            "bootstrap_draws": draws,
        },
    }
    write_json(args.out / "analysis.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
