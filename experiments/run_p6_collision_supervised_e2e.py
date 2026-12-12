#!/usr/bin/env python3
"""Run all frozen same-supervision end-to-end confirmatory controls."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.out_root.exists():
        raise FileExistsError(f"refusing to overwrite sweep: {args.out_root}")
    args.out_root.mkdir(parents=True)
    config = yaml.safe_load(args.config.read_text())
    family = str(config["family"])
    for seed in config["seeds"]:
        run_id = f"{family}_aux_e2e_seed{seed}"
        command = [
            sys.executable,
            str(ROOT / "experiments/p6_collision_supervised_e2e_train.py"),
            "--config",
            str(args.config),
            "--seed",
            str(seed),
            "--device",
            args.device,
            "--out",
            str(args.out_root / run_id),
        ]
        with (args.out_root / f"{run_id}.log").open("w") as stream:
            subprocess.run(
                command,
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )


if __name__ == "__main__":
    main()
