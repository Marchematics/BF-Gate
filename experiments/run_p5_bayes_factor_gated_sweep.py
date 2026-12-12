#!/usr/bin/env python3
"""Run the frozen six-cell Bayes-factor gated Gaussian pilot sequentially."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/p5_bayes_factor_gated_pilot.yaml",
    )
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.out_root.exists():
        raise FileExistsError(f"refusing to overwrite sweep: {args.out_root}")
    args.out_root.mkdir(parents=True)
    config = yaml.safe_load(args.config.read_text())
    for m_level in config.get("training_levels", config["library_sizes"]):
        for seed in config["seeds"]:
            run_id = f"train_{m_level}_seed{seed}"
            out = args.out_root / run_id
            log = args.out_root / f"{run_id}.log"
            command = [
                sys.executable,
                str(ROOT / "experiments/p5_bayes_factor_gated_train.py"),
                "--config",
                str(args.config),
                "--m-level",
                m_level,
                "--seed",
                str(seed),
                "--device",
                args.device,
                "--out",
                str(out),
            ]
            with log.open("w") as stream:
                subprocess.run(
                    command,
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )


if __name__ == "__main__":
    main()
