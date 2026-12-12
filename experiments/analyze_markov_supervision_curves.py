"""Summarize the learned Markov supervision curves."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "raw" / "markov_supervision_curves_v1" / "learning_curves.csv"
OUTPUT = ROOT / "results" / "processed" / "markov_supervision_curves_v1"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    frame = pd.read_csv(INPUT)
    expected = {
        (seed, m, channel)
        for seed in (1201, 1202, 1203)
        for m in (4, 8, 16, 32)
        for channel in ("passive", "natural_id", "balanced")
    }
    observed = set(frame[["seed", "M", "channel"]].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError(f"incomplete grid: missing={sorted(expected-observed)} extra={sorted(observed-expected)}")
    summary = (
        frame.groupby(["channel", "M", "training_examples"])["action_r2"]
        .agg(action_r2_mean="mean", action_r2_sd="std", seeds="count")
        .reset_index()
    )
    endpoint = summary.loc[summary.groupby(["channel", "M"])["training_examples"].idxmax()].copy()
    crossing_rows = []
    for (channel, m), curve in summary.groupby(["channel", "M"]):
        eligible = curve[(curve.training_examples > 0) & (curve.action_r2_mean >= 0.5)].sort_values("training_examples")
        crossing_rows.append(
            {
                "channel": channel,
                "M": m,
                "first_observed_examples_at_r2_0_5": None if eligible.empty else int(eligible.iloc[0].training_examples),
            }
        )
    OUTPUT.mkdir(parents=True)
    summary.to_csv(OUTPUT / "curve_summary.csv", index=False)
    endpoint.to_csv(OUTPUT / "endpoint_summary.csv", index=False)
    pd.DataFrame(crossing_rows).to_csv(OUTPUT / "observed_crossings.csv", index=False)
    (OUTPUT / "analysis.json").write_text(
        json.dumps({"complete_grid": True, "seeds": 3, "library_sizes": [4, 8, 16, 32], "channels": ["passive", "natural_id", "balanced"]}, indent=2) + "\n"
    )
    print(endpoint.to_string(index=False))
    print(pd.DataFrame(crossing_rows).to_string(index=False))


if __name__ == "__main__":
    main()
