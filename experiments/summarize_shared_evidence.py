"""Paired seed comparisons at the last budget and first observed crossings."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("curves", type=Path, nargs="+")
    args = parser.parse_args()
    rows = pd.concat([pd.read_csv(path) for path in args.curves])
    report = {}
    for m, frame in rows.groupby("M"):
        a = frame.pivot(index=["training_examples", "seed"], columns="channel", values="action_r2")
        if a.isna().any().any() or not (a.loc[0].nunique(axis=1) == 1).all():
            raise ValueError("Unpaired curves or different initial predictions")
        last = a.loc[frame.training_examples.max()]
        mean = a.groupby(level=0).mean()
        if not (mean.index.to_series().map(lambda n: len(a.loc[n])) == len(last)).all():
            raise ValueError("Incomplete checkpoints")
        gap = last.balanced - last.natural_id
        crossings = {}
        for threshold in [.50,.75]:
            crossings[str(threshold)] = {
                k: int(v[v>=threshold].index[0]) if (v>=threshold).any() else None
                for k,v in mean.items()}
        report[int(m)] = dict(seeds=list(map(int,last.index)), means=last.mean().to_dict(),
            sd=last.std().to_dict(), paired_gain=gap.mean(), wins=int((gap>0).sum()),
            interval=t.interval(.95,len(gap)-1,loc=gap.mean(),scale=gap.sem()),
            first_observed=crossings, mean_by_budget=mean.to_dict(orient="index"))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
