#!/usr/bin/env python3
"""Fit held-out balanced Platt calibration and re-evaluate unseen library sizes."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icl_ess.collision_gated import BayesFactorGatedICL, CollisionGatedConfig  # noqa: E402
from icl_ess.io import create_run_manifest, load_yaml, write_json  # noqa: E402

from p5_sinusoid_gated_train import (  # noqa: E402
    make_multilibrary_batch,
    slice_batch,
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as values:
        return {name: values[name] for name in values.files}


@torch.no_grad()
def raw_gate_scores(
    model: BayesFactorGatedICL,
    batch,
    *,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    scores = []
    for start in range(0, len(batch.target), batch_size):
        chunk = slice_batch(batch, start, min(start + batch_size, len(batch.target)))
        scores.append(
            model.gate(chunk.x1, chunk.y1, chunk.x2, chunk.y2)
            .detach()
            .cpu()
            .double()
            .numpy()
        )
    return np.concatenate(scores)


def build_model(config: dict, device: torch.device) -> BayesFactorGatedICL:
    spec, model_spec = config["sinusoid"], config["model"]
    return BayesFactorGatedICL(
        CollisionGatedConfig(
            d=1,
            k1=int(spec["k1"]),
            k2=int(spec["k2"]),
            d_model=int(model_spec["d_model"]),
            expert_layers=int(model_spec["expert_layers"]),
            gate_layers=int(model_spec["gate_layers"]),
            n_heads=int(model_spec["n_heads"]),
            mlp_ratio=int(model_spec["mlp_ratio"]),
            dropout=float(model_spec["dropout"]),
            expert_kind="transformer",
        ),
        training_collision_probability=float(
            config["training_collision_probability"]
        ),
    ).to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/p5_sinusoid_gated_pilot.yaml",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.out_root.exists():
        raise FileExistsError(f"refusing to overwrite calibration retest: {args.out_root}")
    args.out_root.mkdir(parents=True)
    config = load_yaml(args.config)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    spec, evaluation = config["sinusoid"], config["evaluation"]
    calibration_spec = config.get(
        "calibration",
        {
            "examples": 16384,
            "libraries": 32,
            "library_size": 16,
            "seed_offset": 740_000,
        },
    )
    calibration_examples = int(calibration_spec["examples"])
    calibration_libraries = int(calibration_spec["libraries"])
    calibration_library_size = int(calibration_spec["library_size"])
    if calibration_examples % calibration_libraries:
        raise ValueError("calibration examples must divide evenly across libraries")
    calibration_seed_offset = int(calibration_spec.get("seed_offset", 740_000))
    for seed in config["seeds"]:
        source = args.source_root / f"sinusoid_seed{seed}"
        out = args.out_root / f"sinusoid_seed{seed}"
        out.mkdir()
        create_run_manifest(
            out,
            run_id=out.name,
            config={
                "schema": "sinusoid_balanced_platt_calibration_retest_v1",
                "source_run": str(source),
                "calibration_examples": calibration_examples,
                "calibration_libraries": calibration_libraries,
                "calibration_library_size": calibration_library_size,
                "calibration_seed": calibration_seed_offset
                + 10_000 * int(seed),
                "device": str(device),
            },
            project_root=ROOT,
        )
        model = build_model(config, device)
        checkpoint_path = source / "model_final.pt"
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        calibration = make_multilibrary_batch(
            m=calibration_library_size,
            spec=spec,
            examples_per_library=calibration_examples
            // calibration_libraries,
            libraries=calibration_libraries,
            collision_probability=0.5,
            seed=calibration_seed_offset + 10_000 * int(seed),
            device=device,
        )
        score = raw_gate_scores(
            model,
            calibration,
            batch_size=int(evaluation["batch_size"]),
        )
        label = calibration.collision.detach().cpu().numpy().astype(np.int64)
        calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        calibrator.fit(score.reshape(-1, 1), label)
        scale = float(calibrator.coef_[0, 0])
        bias = float(calibrator.intercept_[0])
        np.savez_compressed(out / "calibration_data.npz", raw_score=score, collision=label)
        write_json(
            out / "calibration.json",
            {
                "scale": scale,
                "bias": bias,
                "n": len(label),
                "collision_frequency": float(np.mean(label)),
            },
        )
        balanced_source = source / "eval_balanced_gate.npz"
        balanced = load_npz(balanced_source)
        balanced["raw_score"] = balanced["score"].copy()
        balanced["score"] = scale * balanced["score"] + bias
        np.savez_compressed(out / "eval_balanced_gate.npz", **balanced)
        bindings = [
            {"path": str(checkpoint_path), "sha256": file_sha256(checkpoint_path)},
            {"path": str(balanced_source), "sha256": file_sha256(balanced_source)},
        ]
        output_bindings = [
            {
                "path": str(out / "calibration_data.npz"),
                "sha256": file_sha256(out / "calibration_data.npz"),
            },
            {
                "path": str(out / "calibration.json"),
                "sha256": file_sha256(out / "calibration.json"),
            },
            {
                "path": str(out / "eval_balanced_gate.npz"),
                "sha256": file_sha256(out / "eval_balanced_gate.npz"),
            },
        ]
        for level, m in config["library_sizes"].items():
            source_path = source / f"eval_natural_{level}.npz"
            arrays = load_npz(source_path)
            raw_score = arrays["score"].copy()
            evidence = scale * raw_score + bias
            posterior = 1.0 / (1.0 + np.exp(-(evidence - math.log(int(m) - 1))))
            final = arrays["single"] + posterior * (
                arrays["common"] - arrays["single"]
            )
            arrays.update(
                {
                    "raw_score": raw_score,
                    "score": evidence,
                    "posterior": posterior,
                    "final": final,
                }
            )
            target_path = out / f"eval_natural_{level}.npz"
            np.savez_compressed(target_path, **arrays)
            bindings.append({"path": str(source_path), "sha256": file_sha256(source_path)})
            output_bindings.append(
                {"path": str(target_path), "sha256": file_sha256(target_path)}
            )
        write_json(
            out / "completion.json",
            {
                "run_id": out.name,
                "completed": True,
                "steps": int(config["training"]["steps"]),
                "calibration_scale": scale,
                "calibration_bias": bias,
                "source_checkpoint_sha256": file_sha256(checkpoint_path),
                "config_sha256": file_sha256(args.config),
                "script_sha256": file_sha256(Path(__file__)),
                "artifact_bindings": bindings,
                "output_bindings": output_bindings,
            },
        )


if __name__ == "__main__":
    main()
