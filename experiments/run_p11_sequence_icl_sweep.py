"""Driver for the P11 sequence-ICL benchmark grid (O4 study).

Launches every (library size x arm x seed) cell of the sequence-ICL benchmark
in sequence, skipping completed cells so the sweep is resumable.  Run ids are
``m{M}_dmodel{D}_{arm}_seed{S}`` and each cell keeps its own immutable output
directory and log.

Usage::

    python experiments/run_p11_sequence_icl_sweep.py \
        --out-root results/raw/p11_sequence_icl_v1 \
        --ms 2,8,32,112 --seeds 0,1,2 --d-models 128
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARMS = (
    "passive",
    "natural_id",
    "balanced_uncorrected",
    "balanced_corrected",
    "balanced_pooled_same",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--ms", default="2,8,32,112")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--d-models", default="128")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-examples", type=int, default=4_096)
    parser.add_argument("--eval-libraries", type=int, default=16)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--d", type=int, default=8)
    parser.add_argument("--k1", type=int, default=12)
    parser.add_argument("--k2", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--readout", default="gate_only")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out_root.exists() and not args.smoke:
        print(f"resuming into existing sweep root {args.out_root}")
    args.out_root.mkdir(parents=True, exist_ok=True)

    ms = [int(item) for item in args.ms.split(",")]
    seeds = [int(item) for item in args.seeds.split(",")]
    d_models = [int(item) for item in args.d_models.split(",")]
    arms = [item for item in args.arms.split(",") if item]

    cells = [
        (m, d_model, arm, seed)
        for m in ms
        for d_model in d_models
        for arm in arms
        for seed in seeds
    ]
    manifest = {
        "created": time.time(),
        "ms": ms,
        "seeds": seeds,
        "d_models": d_models,
        "arms": arms,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "eval_examples": args.eval_examples,
        "eval_libraries": args.eval_libraries,
        "n_layers": args.n_layers,
        "cells": len(cells),
    }
    (args.out_root / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2))

    failures: list[str] = []
    for index, (m, d_model, arm, seed) in enumerate(cells, start=1):
        run_id = f"m{m}_dmodel{d_model}_{arm}_seed{seed}"
        out = args.out_root / run_id
        metrics_path = out / "metrics.json"
        if metrics_path.exists():
            print(f"[{index}/{len(cells)}] skip {run_id} (complete)", flush=True)
            continue
        if out.exists():
            raise FileExistsError(
                f"{out} exists without metrics.json; refusing to overwrite a partial cell"
            )
        command = [
            sys.executable,
            str(ROOT / "experiments/run_p11_sequence_icl.py"),
            "--out",
            str(out),
            "--arm",
            arm,
            "--m",
            str(m),
            "--seed",
            str(seed),
            "--d-model",
            str(d_model),
            "--n-layers",
            str(args.n_layers),
            "--readout",
            str(args.readout),
            "--d",
            str(args.d),
            "--k1",
            str(args.k1),
            "--k2",
            str(args.k2),
            "--steps",
            str(args.steps),
            "--batch-size",
            str(args.batch_size),
            "--eval-examples",
            str(args.eval_examples),
            "--eval-libraries",
            str(args.eval_libraries),
            "--device",
            args.device,
        ]
        if args.smoke:
            command.append("--smoke")
        started = time.time()
        print(f"[{index}/{len(cells)}] start {run_id}", flush=True)
        with (args.out_root / f"{run_id}.log").open("w") as stream:
            completed = subprocess.run(
                command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False
            )
        elapsed = time.time() - started
        if completed.returncode != 0:
            failures.append(run_id)
            print(f"[{index}/{len(cells)}] FAILED {run_id} after {elapsed:.0f}s", flush=True)
        else:
            print(f"[{index}/{len(cells)}] done {run_id} in {elapsed:.0f}s", flush=True)

    summary = {"cells": len(cells), "failures": failures}
    (args.out_root / "sweep_status.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
