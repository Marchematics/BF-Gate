"""Compare pooling weights on the same held-out electricity episodes."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from icl_ess.io import load_yaml
from icl_ess.real_electricity import load_electricity_data, sample_balanced_episodes


def fit_constant(v, prior):
    # Reweight the balanced calibration sample to the target match rate.
    weights = np.where(v.collision, prior, 1 - prior)
    delta = v.common.astype(float) - v.single
    numerator = weights @ (delta * (v.target - v.single))
    return float(np.clip(numerator / (weights @ delta**2), 0, 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True, help="Parent of e101, ..., e505")
    args = parser.parse_args()
    cfg = load_yaml(ROOT / "configs/p10_external_and_shift_baselines.yaml")
    dc, ec = cfg["dataset"], cfg["episode"]
    data = load_electricity_data(
        str(ROOT / dc["cache_path"]), active_fraction_threshold=dc["active_fraction_threshold"],
        split_seed=dc["client_split_seed"], train_client_count=dc["train_clients"],
        validation_client_count=dc["validation_clients"], train_week_stop=dc["train_weeks"][1],
        harmonics=ec["fourier_harmonics"])
    out = {}
    for m in cfg["library_sizes"]:
        rows = []
        for seed in cfg["seeds"]:
            v = sample_balanced_episodes(
                data, clients=data.validation_clients, week_start=dc["validation_weeks"][0],
                week_stop=dc["validation_weeks"][1], examples=ec["validation_examples"],
                context_points=ec["context_points"], ridge_penalty=ec["ridge_penalty"],
                rng=np.random.default_rng(seed + 200_000))
            w = fit_constant(v, 1/m)
            with np.load(args.results / f"e{seed}/eval_M{m}.npz") as arr:
                single = arr["single"].astype(float)
                delta = arr["common"] - single
                target = arr["target"]
                predictions = {"single": single, "prior": single + delta/m,
                               "constant": single + w*delta, "bf": arr["prediction_known_prior"],
                               "router": arr["prediction_moe_router"]}
                errors = {k: (v-target)**2 for k,v in predictions.items()}
                errors["brier"] = (arr["posterior_known_prior"] - arr["collision"])**2
                errors["prior_brier"] = (1/m - arr["collision"])**2
                library = arr["library_id"]
                rows.append({k: np.bincount(library, weights=e)/np.bincount(library)
                             for k,e in errors.items()})
        rng = np.random.default_rng(cfg["analysis"]["bootstrap_seed"])
        n, k, b = len(rows), ec["test_libraries"], cfg["analysis"]["bootstrap_draws"]
        seeds = rng.integers(n, size=(b,n,1))
        libs = rng.integers(k, size=(b,n,k))
        results = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        summary = {key: float(val.mean()) for key,val in results.items()}
        for key in ["single","prior","constant","router","prior_brier"]:
            gain = results[key] - results["brier" if key=="prior_brier" else "bf"]
            draws = gain[seeds,libs].mean(axis=(1,2))
            summary[key+"_gain"] = dict(mean=float(gain.mean()), wins=int((gain>0).sum()),
                ci=np.quantile(draws,[.025,.975]).tolist(),
                quartiles=np.quantile(gain,[.25,.5,.75]).tolist())
        out[m] = summary
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
