#!/usr/bin/env python3
"""Materialize the UCI electricity text file as a compact float32 cache."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icl_ess.io import load_yaml, write_json  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/p10_external_and_shift_baselines.yaml",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config)["dataset"]
    raw = ROOT / config["raw_path"]
    cache = ROOT / config["cache_path"]
    if cache.exists() and not args.force:
        raise FileExistsError(f"refusing to overwrite {cache}")
    frame = pd.read_csv(raw, sep=";", decimal=",", index_col=0)
    values = frame.to_numpy(dtype=np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        values=values,
        timestamps=frame.index.to_numpy(),
        clients=frame.columns.to_numpy(),
    )
    write_json(
        cache.with_suffix(".manifest.json"),
        {
            "schema": "uci_electricity_float32_cache_v1",
            "raw_path": str(raw),
            "raw_sha256": sha256(raw),
            "cache_path": str(cache),
            "cache_sha256": sha256(cache),
            "shape": list(values.shape),
            "dtype": str(values.dtype),
        },
    )


if __name__ == "__main__":
    main()
