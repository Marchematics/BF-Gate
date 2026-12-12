"""Analyze the theorem-aligned conditional supervision experiment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_p0_v3_1_bounded_erm import crossing_from_curve  # noqa: E402

RUN = ROOT / "results" / "processed" / "aligned_conditional_supervision_v3"


def analyze() -> dict:
    frame = pd.read_csv(RUN / "learning_curves.csv")
    rows = []
    for (regime, m), curve in frame.groupby(["regime", "M"], sort=True):
        curve = curve.sort_values("n")
        n50, fitted, _, _, _ = crossing_from_curve(
            curve["n"].to_numpy(dtype=float),
            curve["recovery_mean"].to_numpy(dtype=float),
            0.5,
        )
        rows.append(
            {
                "regime": regime,
                "M": int(m),
                "n50": float(n50),
                "minimum_fitted_recovery": float(np.min(fitted)),
                "maximum_fitted_recovery": float(np.max(fitted)),
            }
        )
    crossings = pd.DataFrame(rows)
    slopes = {}
    for regime, subset in crossings.groupby("regime"):
        slope = np.polyfit(np.log(subset["M"]), np.log(subset["n50"]), 1)[0]
        slopes[regime] = float(slope)
    crossings.to_csv(RUN / "crossings.csv", index=False)
    summary = {
        "target_recovery": 0.5,
        "slopes": slopes,
        "all_curves_bracket_target": bool(
            ((crossings["minimum_fitted_recovery"] <= 0.5) & (crossings["maximum_fitted_recovery"] >= 0.5)).all()
        ),
    }
    (RUN / "analysis.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, sort_keys=True))
