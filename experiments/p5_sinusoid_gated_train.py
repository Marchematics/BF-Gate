#!/usr/bin/env python3
"""Train collision-gated ICL on refreshed nonlinear sinusoid libraries."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icl_ess.collision_gated import (  # noqa: E402
    BayesFactorGatedICL,
    CollisionGatedConfig,
    collision_gated_loss,
)
from icl_ess.io import append_jsonl, create_run_manifest, load_yaml, write_json  # noqa: E402
from icl_ess.sinusoid import RefreshingSinusoidLibraryPairSampler  # noqa: E402
from icl_ess.two_context import TwoContextBatch  # noqa: E402


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    result = torch.Generator(device=device)
    result.manual_seed(seed)
    return result


def slice_batch(batch: TwoContextBatch, start: int, stop: int) -> TwoContextBatch:
    return TwoContextBatch(
        **{
            name: getattr(batch, name)[start:stop]
            for name in (
                "x1",
                "y1",
                "x2",
                "y2",
                "xq",
                "target",
                "w1",
                "w2",
                "j1",
                "j2",
                "tokens",
                "token_types",
            )
        }
    )


def concatenate_batches(batches: list[TwoContextBatch]) -> TwoContextBatch:
    return TwoContextBatch(
        **{
            name: torch.cat([getattr(batch, name) for batch in batches], dim=0)
            for name in (
                "x1",
                "y1",
                "x2",
                "y2",
                "xq",
                "target",
                "w1",
                "w2",
                "j1",
                "j2",
                "tokens",
                "token_types",
            )
        }
    )


def make_sampler(
    *,
    m: int,
    spec: dict,
    generator: torch.Generator,
    device: torch.device,
    collision_probability: float | None,
) -> RefreshingSinusoidLibraryPairSampler:
    return RefreshingSinusoidLibraryPairSampler(
        m=m,
        k1=int(spec["k1"]),
        k2=int(spec["k2"]),
        noise_sd=float(spec["sigma"]),
        generator=generator,
        device=device,
        collision_probability=collision_probability,
        amplitude_range=tuple(float(value) for value in spec["amplitude_range"]),
        frequency_range=tuple(float(value) for value in spec["frequency_range"]),
    )


def make_multilibrary_batch(
    *,
    m: int,
    spec: dict,
    examples_per_library: int,
    libraries: int,
    collision_probability: float | None,
    seed: int,
    device: torch.device,
) -> TwoContextBatch:
    sampler = make_sampler(
        m=m,
        spec=spec,
        generator=make_generator(seed, device),
        device=device,
        collision_probability=collision_probability,
    )
    return concatenate_batches(
        [sampler.sample(examples_per_library) for _ in range(libraries)]
    )


@torch.no_grad()
def predict_arrays(
    model: BayesFactorGatedICL,
    batch: TwoContextBatch,
    *,
    m: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    model.eval()
    values: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(batch.target), batch_size):
        chunk = slice_batch(batch, start, min(start + batch_size, len(batch.target)))
        output = model(
            chunk.x1,
            chunk.y1,
            chunk.x2,
            chunk.y2,
            chunk.xq,
            m,
        )
        current = {
            "target": chunk.target,
            "collision": chunk.collision.float(),
            "single": output.single,
            "common": output.common,
            "score": output.collision_logit,
            "posterior": output.posterior_collision,
            "final": output.final,
        }
        for name, value in current.items():
            values.setdefault(name, []).append(value.detach().cpu().double())
    return {name: torch.cat(chunks).numpy() for name, chunks in values.items()}


def summarize(arrays: dict[str, np.ndarray], *, m: int) -> dict[str, float]:
    target = arrays["target"]
    single_loss = np.square(arrays["single"] - target)
    final_loss = np.square(arrays["final"] - target)
    label = arrays["collision"]
    no_correction = arrays["single"] + 1.0 / (1.0 + np.exp(-arrays["score"])) * (
        arrays["common"] - arrays["single"]
    )
    same = label == 1
    return {
        "n_examples": len(target),
        "collision_frequency": float(np.mean(label)),
        "single_mse": float(np.mean(single_loss)),
        "final_mse": float(np.mean(final_loss)),
        "gain_over_single": float(np.mean(single_loss - final_loss)),
        "relative_single_risk_reduction": float(
            np.mean(single_loss - final_loss) / np.mean(single_loss)
        ),
        "common_same_mse": float(
            np.mean(np.square(arrays["common"][same] - target[same]))
        ),
        "no_prior_correction_mse": float(np.mean(np.square(no_correction - target))),
        "gate_brier": float(np.mean(np.square(arrays["posterior"] - label))),
        "base_rate_brier": float(np.mean(np.square(1.0 / m - label))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/p5_sinusoid_gated_pilot.yaml",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw = load_yaml(args.config)
    if args.seed not in raw["seeds"]:
        raise ValueError("seed is outside the frozen grid")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite run: {args.out}")
    resolved = {**raw, "seed": int(args.seed)}
    if args.smoke:
        resolved["training"] = {
            **raw["training"],
            "steps": 10,
            "modular_only_steps": 5,
            "batch_size": 32,
            "eval_every": 5,
        }
        resolved["evaluation"] = {
            **raw["evaluation"],
            "monitor_examples": 64,
            "examples_per_library": 32,
            "libraries": 2,
            "balanced_gate_examples": 64,
            "batch_size": 32,
        }
        resolved["save_checkpoint"] = False
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    args.out.mkdir(parents=True)
    create_run_manifest(
        args.out,
        run_id=args.out.name,
        config={
            **resolved,
            "device": str(device),
            "smoke": args.smoke,
            "config_path": str(args.config),
        },
        project_root=ROOT,
    )
    seed = int(resolved["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
    spec = resolved["sinusoid"]
    train_level = str(resolved["training_level"])
    train_m = int(resolved["library_sizes"][train_level])
    pi_train = float(resolved["training_collision_probability"])
    train_sampler = make_sampler(
        m=train_m,
        spec=spec,
        generator=make_generator(700_000 + 1000 * seed, device),
        device=device,
        collision_probability=pi_train,
    )
    evaluation = resolved["evaluation"]
    monitor = make_multilibrary_batch(
        m=train_m,
        spec=spec,
        examples_per_library=int(evaluation["monitor_examples"]),
        libraries=1,
        collision_probability=None,
        seed=710_000 + 1000 * seed,
        device=device,
    )
    model_spec = resolved["model"]
    model = BayesFactorGatedICL(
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
        training_collision_probability=pi_train,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer_spec = resolved["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optimizer_spec["lr"]),
        betas=tuple(float(value) for value in optimizer_spec["betas"]),
        weight_decay=float(optimizer_spec["weight_decay"]),
    )
    steps = int(resolved["training"]["steps"])
    max_lr, min_lr = float(optimizer_spec["lr"]), float(optimizer_spec["min_lr"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: min_lr / max_lr
        + (1.0 - min_lr / max_lr)
        * 0.5
        * (1.0 + math.cos(math.pi * min(step, steps) / steps)),
    )
    loss_spec = resolved["loss"]
    modular_only_steps = int(resolved["training"]["modular_only_steps"])
    started = time.time()

    def record(step: int, losses: dict[str, float] | None) -> None:
        arrays = predict_arrays(
            model,
            monitor,
            m=train_m,
            batch_size=int(evaluation["batch_size"]),
        )
        event = {
            "step": step,
            "elapsed_seconds": time.time() - started,
            "train_losses": losses,
            "metrics": summarize(arrays, m=train_m),
        }
        append_jsonl(args.out / "events.jsonl", event)
        print(
            json.dumps(
                {
                    "run_id": args.out.name,
                    "step": step,
                    "final_mse": event["metrics"]["final_mse"],
                    "gain_over_single": event["metrics"]["gain_over_single"],
                }
            ),
            flush=True,
        )

    record(0, None)
    names = ("total", "final", "collision", "single", "common")
    running = {name: 0.0 for name in names}
    eval_every = int(resolved["training"]["eval_every"])
    for step in range(1, steps + 1):
        model.train()
        batch = train_sampler.sample(int(resolved["training"]["batch_size"]))
        optimizer.zero_grad(set_to_none=True)
        output = model(
            batch.x1,
            batch.y1,
            batch.x2,
            batch.y2,
            batch.xq,
            train_m,
        )
        full_loss = collision_gated_loss(
            output,
            batch.target,
            batch.collision,
            lambda_collision=float(loss_spec["lambda_collision"]),
            lambda_single=float(loss_spec["lambda_single"]),
            lambda_common=float(loss_spec["lambda_common"]),
        )
        if step <= modular_only_steps:
            loss = (
                float(loss_spec["lambda_collision"]) * full_loss.collision
                + float(loss_spec["lambda_single"]) * full_loss.single
                + float(loss_spec["lambda_common"]) * full_loss.common
            )
        else:
            loss = full_loss.total
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(optimizer_spec["grad_clip"])
        )
        optimizer.step()
        scheduler.step()
        current = {
            "total": float(loss.detach()),
            "final": float(full_loss.final.detach()),
            "collision": float(full_loss.collision.detach()),
            "single": float(full_loss.single.detach()),
            "common": float(full_loss.common.detach()),
        }
        for name in names:
            running[name] += current[name]
        if step % eval_every == 0 or step == steps:
            record(
                step,
                {name: value / min(step, eval_every) for name, value in running.items()},
            )
            running = {name: 0.0 for name in names}
    for level_index, (level, eval_m) in enumerate(resolved["library_sizes"].items()):
        natural = make_multilibrary_batch(
            m=int(eval_m),
            spec=spec,
            examples_per_library=int(evaluation["examples_per_library"]),
            libraries=int(evaluation["libraries"]),
            collision_probability=None,
            seed=720_000 + 10_000 * seed + 100 * level_index,
            device=device,
        )
        arrays = predict_arrays(
            model,
            natural,
            m=int(eval_m),
            batch_size=int(evaluation["batch_size"]),
        )
        np.savez_compressed(args.out / f"eval_natural_{level}.npz", **arrays)
        write_json(
            args.out / f"eval_natural_{level}_summary.json",
            summarize(arrays, m=int(eval_m)),
        )
    balanced_examples = int(evaluation["balanced_gate_examples"])
    balanced = make_multilibrary_batch(
        m=16,
        spec=spec,
        examples_per_library=balanced_examples // 16,
        libraries=16,
        collision_probability=0.5,
        seed=730_000 + 10_000 * seed,
        device=device,
    )
    np.savez_compressed(
        args.out / "eval_balanced_gate.npz",
        **predict_arrays(
            model,
            balanced,
            m=train_m,
            batch_size=int(evaluation["batch_size"]),
        ),
    )
    if bool(resolved["save_checkpoint"]):
        torch.save(model.state_dict(), args.out / "model_final.pt")
    write_json(
        args.out / "completion.json",
        {
            "run_id": args.out.name,
            "completed": True,
            "steps": steps,
            "batch_size": int(resolved["training"]["batch_size"]),
            "training_examples": steps
            * int(resolved["training"]["batch_size"]),
            "training_library_size": train_m,
            "training_collision_probability": pi_train,
            "parameter_count": parameter_count,
            "modular_only_steps": modular_only_steps,
            "libraries_refreshed_during_training": train_sampler.libraries_drawn,
            "elapsed_seconds": time.time() - started,
            "config_sha256": file_sha256(args.config),
            "script_sha256": file_sha256(Path(__file__)),
            "method_module_sha256": file_sha256(ROOT / "src/icl_ess/collision_gated.py"),
            "family_module_sha256": file_sha256(ROOT / "src/icl_ess/sinusoid.py"),
        },
    )


if __name__ == "__main__":
    main()
