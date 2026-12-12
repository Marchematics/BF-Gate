#!/usr/bin/env python3
"""Train the confirmatory same-supervision end-to-end control."""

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
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icl_ess.collision_gated import (  # noqa: E402
    CollisionGatedConfig,
    CollisionSupervisedE2E,
)
from icl_ess.io import append_jsonl, create_run_manifest, load_yaml, write_json  # noqa: E402
from icl_ess.sinusoid import RefreshingSinusoidLibraryPairSampler  # noqa: E402
from icl_ess.two_context import (  # noqa: E402
    RefreshingFiniteLibraryPairSampler,
    TwoContextBatch,
    hierarchical_gaussian_reference,
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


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
    if not batches:
        raise ValueError("at least one batch is required")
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


def gaussian_sampler(
    config: dict,
    *,
    m: int,
    seed: int,
    device: torch.device,
    collision_probability: float | None,
) -> RefreshingFiniteLibraryPairSampler:
    spec = config["gaussian"]
    return RefreshingFiniteLibraryPairSampler(
        m=m,
        d=int(spec["d"]),
        k1=int(spec["k1"]),
        k2=int(spec["k2"]),
        task_sd=float(spec["tau"]) / math.sqrt(int(spec["d"])),
        noise_sd=float(spec["sigma"]),
        generator=make_generator(seed, device),
        device=device,
        collision_probability=collision_probability,
    )


def sinusoid_sampler(
    config: dict,
    *,
    m: int,
    seed: int,
    device: torch.device,
    collision_probability: float | None,
) -> RefreshingSinusoidLibraryPairSampler:
    spec = config["sinusoid"]
    return RefreshingSinusoidLibraryPairSampler(
        m=m,
        k1=int(spec["k1"]),
        k2=int(spec["k2"]),
        noise_sd=float(spec["sigma"]),
        generator=make_generator(seed, device),
        device=device,
        collision_probability=collision_probability,
        amplitude_range=tuple(float(value) for value in spec["amplitude_range"]),
        frequency_range=tuple(float(value) for value in spec["frequency_range"]),
    )


def make_sampler(
    config: dict,
    *,
    m: int,
    seed: int,
    device: torch.device,
    collision_probability: float | None,
):
    if config["family"] == "gaussian":
        return gaussian_sampler(
            config,
            m=m,
            seed=seed,
            device=device,
            collision_probability=collision_probability,
        )
    if config["family"] == "sinusoid":
        return sinusoid_sampler(
            config,
            m=m,
            seed=seed,
            device=device,
            collision_probability=collision_probability,
        )
    raise ValueError("family must be gaussian or sinusoid")


def make_multilibrary_batch(
    config: dict,
    *,
    m: int,
    examples_per_library: int,
    libraries: int,
    seed: int,
    device: torch.device,
    collision_probability: float | None,
) -> TwoContextBatch:
    sampler = make_sampler(
        config,
        m=m,
        seed=seed,
        device=device,
        collision_probability=collision_probability,
    )
    return concatenate_batches(
        [sampler.sample(examples_per_library) for _ in range(libraries)]
    )


@torch.no_grad()
def predict_arrays(
    model: CollisionSupervisedE2E,
    batch: TwoContextBatch,
    *,
    config: dict,
    m: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    model.eval()
    chunks: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(batch.target), batch_size):
        current = slice_batch(
            batch, start, min(start + batch_size, len(batch.target))
        )
        output = model(
            current.x1,
            current.y1,
            current.x2,
            current.y2,
            current.xq,
        )
        values = {
            "target": current.target,
            "collision": current.collision.float(),
            "model": output.prediction,
            "collision_score": output.collision_logit,
        }
        if config["family"] == "gaussian":
            spec = config["gaussian"]
            task_sd = float(spec["tau"]) / math.sqrt(int(spec["d"]))
            reference = hierarchical_gaussian_reference(
                current,
                m=m,
                prior_variance=task_sd**2,
                noise_sd=float(spec["sigma"]),
            )
            values.update(
                {
                    "exact_mu1": reference.mu1,
                    "exact_mu12": reference.mu12,
                    "exact_log_bayes_factor": reference.log_bayes_factor,
                    "exact_posterior": reference.posterior_collision,
                    "exact_borrowed": reference.borrowed_mean,
                }
            )
        for name, value in values.items():
            chunks.setdefault(name, []).append(value.detach().cpu().double())
    return {
        name: torch.cat(parts).numpy() for name, parts in chunks.items()
    }


def summarize(arrays: dict[str, np.ndarray]) -> dict[str, float]:
    loss = np.square(arrays["model"] - arrays["target"])
    result = {
        "n": len(loss),
        "model_mse": float(np.mean(loss)),
        "collision_frequency": float(np.mean(arrays["collision"])),
    }
    if "exact_mu1" in arrays:
        loss_mu1 = np.square(arrays["exact_mu1"] - arrays["target"])
        loss_borrowed = np.square(arrays["exact_borrowed"] - arrays["target"])
        result.update(
            {
                "exact_mu1_mse": float(np.mean(loss_mu1)),
                "exact_borrowed_mse": float(np.mean(loss_borrowed)),
                "gain_over_mu1": float(np.mean(loss_mu1 - loss)),
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.seed not in config["seeds"]:
        raise ValueError("seed is outside the frozen confirmatory grid")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite run: {args.out}")
    if float(config["training_collision_probability"]) != 0.5:
        raise ValueError("same-supervision control requires balanced pairs")
    resolved = {**config, "seed": int(args.seed)}
    if args.smoke:
        resolved["training"] = {
            **config["training"],
            "steps": 8,
            "gate_only_steps": min(
                4, int(config["training"].get("gate_only_steps", 0))
            ),
            "modular_only_steps": min(
                4, int(config["training"].get("modular_only_steps", 0))
            ),
            "batch_size": 16,
            "eval_every": 4,
        }
        resolved["evaluation"] = {
            **config["evaluation"],
            "monitor_examples": 32,
            "examples_per_library": 16,
            "libraries": 2,
            "balanced_gate_examples": 32,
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
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
    train_level = str(resolved["training_level"])
    train_m = int(resolved["library_sizes"][train_level])
    pi_train = float(resolved["training_collision_probability"])
    if resolved["family"] == "gaussian":
        warmup_seed = 150_000 + 1000 * seed + train_m
        primary_seed = 100_000 + 1000 * seed + train_m
        switch_step = int(resolved["training"].get("gate_only_steps", 0))
    else:
        warmup_seed = primary_seed = 700_000 + 1000 * seed
        switch_step = 0
    primary_sampler = make_sampler(
        resolved,
        m=train_m,
        seed=primary_seed,
        device=device,
        collision_probability=pi_train,
    )
    warmup_sampler = make_sampler(
        resolved,
        m=train_m,
        seed=warmup_seed,
        device=device,
        collision_probability=pi_train,
    )
    family_spec = resolved[resolved["family"]]
    model_spec = resolved["supervised_e2e_model"]
    model = CollisionSupervisedE2E(
        CollisionGatedConfig(
            d=int(family_spec.get("d", 1)),
            k1=int(family_spec["k1"]),
            k2=int(family_spec["k2"]),
            d_model=int(model_spec["d_model"]),
            expert_layers=int(model_spec["layers"]),
            gate_layers=1,
            n_heads=int(model_spec["n_heads"]),
            mlp_ratio=int(model_spec["mlp_ratio"]),
            dropout=float(model_spec["dropout"]),
        )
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
    monitor = make_multilibrary_batch(
        resolved,
        m=train_m,
        examples_per_library=int(resolved["evaluation"]["monitor_examples"]),
        libraries=1,
        seed=990_000 + 1000 * seed,
        device=device,
        collision_probability=None,
    )
    started = time.time()

    def record(step: int, losses: dict[str, float] | None) -> None:
        arrays = predict_arrays(
            model,
            monitor,
            config=resolved,
            m=train_m,
            batch_size=int(resolved["evaluation"]["batch_size"]),
        )
        event = {
            "step": step,
            "elapsed_seconds": time.time() - started,
            "train_losses": losses,
            "monitor": summarize(arrays),
        }
        append_jsonl(args.out / "events.jsonl", event)
        print(
            json.dumps(
                {
                    "run_id": args.out.name,
                    "step": step,
                    "model_mse": event["monitor"]["model_mse"],
                }
            ),
            flush=True,
        )

    record(0, None)
    eval_every = int(resolved["training"]["eval_every"])
    running_prediction = 0.0
    running_collision = 0.0
    running_total = 0.0
    collision_weight = float(resolved["loss"]["lambda_collision"])
    for step in range(1, steps + 1):
        sampler = warmup_sampler if step <= switch_step else primary_sampler
        batch = sampler.sample(int(resolved["training"]["batch_size"]))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(batch.x1, batch.y1, batch.x2, batch.y2, batch.xq)
        prediction_loss = F.mse_loss(output.prediction, batch.target)
        collision_loss = F.binary_cross_entropy_with_logits(
            output.collision_logit,
            batch.collision.to(dtype=batch.target.dtype),
        )
        loss = prediction_loss + collision_weight * collision_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(optimizer_spec["grad_clip"])
        )
        optimizer.step()
        scheduler.step()
        running_prediction += float(prediction_loss.detach())
        running_collision += float(collision_loss.detach())
        running_total += float(loss.detach())
        if step % eval_every == 0 or step == steps:
            divisor = min(step, eval_every)
            record(
                step,
                {
                    "total": running_total / divisor,
                    "prediction": running_prediction / divisor,
                    "collision": running_collision / divisor,
                },
            )
            running_prediction = running_collision = running_total = 0.0
    evaluation = resolved["evaluation"]
    for level_index, (level, eval_m) in enumerate(
        resolved["library_sizes"].items()
    ):
        if resolved["family"] == "gaussian":
            eval_seed = 300_000 + 10_000 * seed + 100 * level_index
        else:
            eval_seed = 720_000 + 10_000 * seed + 100 * level_index
        batch = make_multilibrary_batch(
            resolved,
            m=int(eval_m),
            examples_per_library=int(evaluation["examples_per_library"]),
            libraries=int(evaluation["libraries"]),
            seed=eval_seed,
            device=device,
            collision_probability=None,
        )
        arrays = predict_arrays(
            model,
            batch,
            config=resolved,
            m=int(eval_m),
            batch_size=int(evaluation["batch_size"]),
        )
        np.savez_compressed(
            args.out / f"eval_natural_{level}.npz", **arrays
        )
        write_json(
            args.out / f"eval_natural_{level}_summary.json",
            summarize(arrays),
        )
    balanced_examples = int(evaluation["balanced_gate_examples"])
    balanced = make_multilibrary_batch(
        resolved,
        m=16,
        examples_per_library=balanced_examples // 16,
        libraries=16,
        seed=(
            400_000 + 10_000 * seed + train_m
            if resolved["family"] == "gaussian"
            else 730_000 + 10_000 * seed
        ),
        device=device,
        collision_probability=0.5,
    )
    np.savez_compressed(
        args.out / "eval_balanced_gate.npz",
        **predict_arrays(
            model,
            balanced,
            config=resolved,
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
            "family": resolved["family"],
            "steps": steps,
            "batch_size": int(resolved["training"]["batch_size"]),
            "training_examples": steps
            * int(resolved["training"]["batch_size"]),
            "training_library_size": train_m,
            "training_collision_probability": pi_train,
            "parameter_count": parameter_count,
            "warmup_switch_step": switch_step,
            "elapsed_seconds": time.time() - started,
            "config_sha256": file_sha256(args.config),
            "script_sha256": file_sha256(Path(__file__)),
            "method_module_sha256": file_sha256(
                ROOT / "src/icl_ess/collision_gated.py"
            ),
        },
    )


if __name__ == "__main__":
    main()
