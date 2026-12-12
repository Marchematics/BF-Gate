"""Analyze the three-way Markov representation control."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_markov_lineage_controls import condition_metrics  # noqa: E402

COLORS = {
    "raw_transformer": "#707070",
    "transition_transformer": "#3775BA",
    "transition_set": "#26836B",
}
LABELS = {
    "raw_transformer": "Raw-state Transformer",
    "transition_transformer": "Transition Transformer",
    "transition_set": "Transition-sum encoder",
}
MARKERS = {"raw_transformer": "o", "transition_transformer": "s", "transition_set": "^"}


def paired_interval(blocks: pd.DataFrame, left: str, right: str, rng: np.random.Generator, draws: int) -> tuple[float, float, float]:
    seeds = sorted(blocks["seed"].unique())
    grouped = {seed: blocks[blocks["seed"] == seed].sort_values("block") for seed in seeds}

    def estimate(frames: list[pd.DataFrame]) -> float:
        left_error = sum(float(frame[f"{left}_error"].sum()) for frame in frames)
        right_error = sum(float(frame[f"{right}_error"].sum()) for frame in frames)
        energy = sum(float(frame["energy"].sum()) for frame in frames)
        return (right_error - left_error) / energy

    point = estimate([grouped[seed] for seed in seeds])
    samples = np.empty(draws)
    for draw in range(draws):
        frames = []
        for seed in rng.choice(seeds, size=len(seeds), replace=True):
            frame = grouped[int(seed)]
            frames.append(frame.iloc[rng.integers(0, len(frame), size=len(frame))])
        samples[draw] = estimate(frames)
    low, high = np.quantile(samples, [0.025, 0.975])
    return point, float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--new-raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    source_root = ROOT / config["source_raw"]

    metric_rows = []
    block_rows = []
    trace_rows = []
    block_size = 256
    for seed in config["seeds"]:
        source = source_root / f"seed_{seed}"
        new = args.new_raw / f"seed_{seed}"
        new_summary = json.loads((new / "summary.json").read_text())
        if not new_summary["paired_training_batches_verified"]:
            raise RuntimeError("unpaired training stream")
        source_summary = json.loads((source / "run_summary.json").read_text())
        for condition, trace in (
            ("raw_transformer", source_summary["training_trace"]["raw"]),
            ("transition_set", source_summary["training_trace"]["transition"]),
            ("transition_transformer", new_summary["training_trace"]),
        ):
            for row in trace:
                trace_rows.append({"seed": seed, "condition": condition, **row})

        for m in config["deployment_library_sizes"]:
            data = np.load(source / f"evaluation_M{m}.npz")
            scores = {
                "raw_transformer": data["raw_score"].astype(np.float64),
                "transition_set": data["transition_score"].astype(np.float64),
                "transition_transformer": np.load(new / f"scores_M{m}.npy").astype(np.float64),
            }
            logk = data["logk"].astype(np.float64)
            delta = data["mu12"].astype(np.float64) - data["mu1"].astype(np.float64)
            same = data["same"].astype(np.int64)
            errors = {}
            energy = None
            for condition, score in scores.items():
                metrics, error, target_energy = condition_metrics(score, logk, delta, same, m, apply_shift=True)
                metric_rows.append({"seed": seed, "M": m, "condition": condition, **metrics})
                errors[condition] = error
                energy = target_energy
            assert energy is not None
            if len(energy) % block_size:
                raise ValueError("evaluation size not divisible by block size")
            for block in range(len(energy) // block_size):
                selection = slice(block * block_size, (block + 1) * block_size)
                row = {"seed": seed, "M": m, "block": block, "energy": float(energy[selection].sum())}
                for condition, error in errors.items():
                    row[f"{condition}_error"] = float(error[selection].sum())
                block_rows.append(row)

    metrics = pd.DataFrame(metric_rows)
    traces = pd.DataFrame(trace_rows)
    blocks = pd.DataFrame(block_rows)
    metrics.to_csv(args.output / "per_seed_metrics.csv", index=False)
    traces.to_csv(args.output / "training_trace.csv", index=False)
    summary = (
        metrics.groupby(["condition", "M"])
        .agg(
            seeds=("seed", "nunique"),
            score_corr_mean=("score_logk_corr", "mean"),
            score_corr_sd=("score_logk_corr", "std"),
            action_r2_mean=("action_r2", "mean"),
            action_r2_sd=("action_r2", "std"),
        )
        .reset_index()
    )
    summary.to_csv(args.output / "condition_summary.csv", index=False)

    rng = np.random.default_rng(2026091701)
    comparisons = [
        ("transition_transformer", "raw_transformer", "transition_transformer_minus_raw"),
        ("transition_set", "transition_transformer", "transition_set_minus_transition_transformer"),
    ]
    paired_rows = []
    for m in config["deployment_library_sizes"]:
        subset = blocks[blocks["M"] == m]
        for left, right, name in comparisons:
            point, low, high = paired_interval(subset, left, right, rng, 5000)
            paired_rows.append({"M": m, "comparison": name, "action_r2_difference": point, "ci_low": low, "ci_high": high})
    pd.DataFrame(paired_rows).to_csv(args.output / "paired_intervals.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.0))
    trace_summary = traces.groupby(["condition", "step"])["loss"].agg(["mean", "std"]).reset_index()
    for condition in LABELS:
        subset = trace_summary[trace_summary["condition"] == condition]
        axes[0].plot(subset["step"], subset["mean"], color=COLORS[condition], marker=MARKERS[condition], ms=2.2, lw=1.1, label=LABELS[condition])
    axes[0].set_xlabel("training step")
    axes[0].set_ylabel("balanced collision BCE")
    handles, labels = axes[0].get_legend_handles_labels()

    for condition in LABELS:
        subset = summary[summary["condition"] == condition].sort_values("M")
        axes[1].errorbar(subset["M"], subset["score_corr_mean"], yerr=subset["score_corr_sd"], color=COLORS[condition], marker=MARKERS[condition], ms=3.0, lw=1.1, capsize=2.0, label=LABELS[condition])
        axes[2].errorbar(subset["M"], subset["action_r2_mean"], yerr=subset["action_r2_sd"], color=COLORS[condition], marker=MARKERS[condition], ms=3.0, lw=1.1, capsize=2.0, label=LABELS[condition])
    for axis in axes[1:]:
        axis.set_xscale("log", base=2)
        axis.set_xticks(config["deployment_library_sizes"], [str(value) for value in config["deployment_library_sizes"]])
        axis.set_xlabel("Library size $M$")
    axes[1].set_ylabel(r"corr$(\widehat s,\log\kappa)$")
    axes[2].set_ylabel("Action $R^2$")
    axes[2].axhline(0, color="#777777", lw=0.6)
    for axis, letter in zip(axes, "abc"):
        axis.text(-0.04, 1.03, f"({letter})", transform=axis.transAxes, fontsize=8.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=2)
        axis.grid(axis="y", color="#E5E5E5", linewidth=0.45, zorder=0)
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.53, 0.995))
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.19, top=0.80, wspace=0.42)
    figure = ROOT / "paper" / "figures" / "markov_representation_learning.pdf"
    fig.savefig(figure, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
