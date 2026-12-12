#!/usr/bin/env python3
"""Train one refreshed, collision-balanced Bayes-factor gated Gaussian ICL run."""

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
    BayesFactorGatedICL,
    CollisionGatedConfig,
    collision_gated_loss,
)
from icl_ess.io import append_jsonl, create_run_manifest, load_yaml, write_json  # noqa: E402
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


def make_multilibrary_batch(
    *,
    m: int,
    d: int,
    k1: int,
    k2: int,
    task_sd: float,
    noise_sd: float,
    examples_per_library: int,
    libraries: int,
    collision_probability: float | None,
    seed: int,
    device: torch.device,
) -> TwoContextBatch:
    sampler = RefreshingFiniteLibraryPairSampler(
        m=m,
        d=d,
        k1=k1,
        k2=k2,
        task_sd=task_sd,
        noise_sd=noise_sd,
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
    prior_variance: float,
    noise_sd: float,
    batch_size: int,
) -> dict[str, np.ndarray]:
    model.eval()
    result: dict[str, list[torch.Tensor]] = {}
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
        reference = hierarchical_gaussian_reference(
            chunk,
            m=m,
            prior_variance=prior_variance,
            noise_sd=noise_sd,
        )
        values = {
            "target": chunk.target,
            "collision": chunk.collision.float(),
            "single": output.single,
            "common": output.common,
            "score": output.collision_logit,
            "evidence": output.log_bayes_factor,
            "posterior": output.posterior_collision,
            "final": output.final,
            "exact_mu1": reference.mu1,
            "exact_mu12": reference.mu12,
            "exact_log_bayes_factor": reference.log_bayes_factor,
            "exact_posterior": reference.posterior_collision,
            "exact_borrowed": reference.borrowed_mean,
        }
        for name, value in values.items():
            result.setdefault(name, []).append(value.detach().cpu().double())
    return {
        name: torch.cat(chunks).numpy() for name, chunks in result.items()
    }


def mse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.square(prediction - target)))


def summarize(arrays: dict[str, np.ndarray], *, m: int) -> dict[str, float]:
    target = arrays["target"]
    exact_gain = mse(arrays["exact_mu1"], target) - mse(
        arrays["exact_borrowed"], target
    )
    learned_gain = mse(arrays["exact_mu1"], target) - mse(arrays["final"], target)
    learned_gate_oracle_experts = arrays["exact_mu1"] + arrays["posterior"] * (
        arrays["exact_mu12"] - arrays["exact_mu1"]
    )
    oracle_gate_learned_experts = arrays["single"] + arrays["exact_posterior"] * (
        arrays["common"] - arrays["single"]
    )
    balanced_gate_final = arrays["single"] + 1.0 / (1.0 + np.exp(-arrays["score"])) * (
        arrays["common"] - arrays["single"]
    )
    return {
        "n_examples": len(target),
        "natural_collision_frequency": float(np.mean(arrays["collision"])),
        "final_mse": mse(arrays["final"], target),
        "learned_single_mse": mse(arrays["single"], target),
        "exact_mu1_mse": mse(arrays["exact_mu1"], target),
        "exact_borrowed_mse": mse(arrays["exact_borrowed"], target),
        "learned_gate_oracle_experts_mse": mse(
            learned_gate_oracle_experts, target
        ),
        "oracle_gate_learned_experts_mse": mse(
            oracle_gate_learned_experts, target
        ),
        "no_prior_correction_mse": mse(balanced_gate_final, target),
        "exact_transfer_gain": exact_gain,
        "learned_transfer_gain_over_exact_mu1": learned_gain,
        "bayes_gap_closed": learned_gain / max(exact_gain, 1e-15),
        "gate_brier": float(
            np.mean(np.square(arrays["posterior"] - arrays["collision"]))
        ),
        "base_rate_brier": float(
            np.mean(np.square(1.0 / m - arrays["collision"]))
        ),
        "score_exact_log_bayes_factor_correlation": float(
            np.corrcoef(arrays["evidence"], arrays["exact_log_bayes_factor"])[0, 1]
        ),
    }


def resolve_config(raw: dict, m_level: str, seed: int, smoke: bool) -> dict:
    if m_level not in raw["library_sizes"] or seed not in raw["seeds"]:
        raise ValueError("requested cell is outside the frozen grid")
    result = {
        **raw,
        "m_level": m_level,
        "m": int(raw["library_sizes"][m_level]),
        "seed": int(seed),
    }
    if smoke:
        result["training"] = {
            **raw["training"],
            "steps": 10,
            "gate_only_steps": min(
                5, int(raw["training"].get("gate_only_steps", 0))
            ),
            "batch_size": 32,
            "eval_every": 10,
        }
        result["evaluation"] = {
            **raw["evaluation"],
            "monitor_examples": 64,
            "examples_per_library": 32,
            "libraries": 2,
            "balanced_gate_examples": 64,
            "batch_size": 32,
        }
        result["save_checkpoint"] = False
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/p5_bayes_factor_gated_pilot.yaml",
    )
    parser.add_argument("--m-level", choices=["low", "critical", "high"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite run: {args.out}")
    raw = load_yaml(args.config)
    resolved = resolve_config(raw, args.m_level, args.seed, args.smoke)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cpu":
        # Small attention kernels become dramatically slower when dispatched
        # across every core of a large shared host.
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

    gaussian = resolved["gaussian"]
    d, k1, k2 = (int(gaussian[name]) for name in ("d", "k1", "k2"))
    tau, noise_sd = float(gaussian["tau"]), float(gaussian["sigma"])
    task_sd = tau / math.sqrt(d)
    prior_variance = task_sd**2
    m = int(resolved["m"])
    pi_train = float(resolved["training_collision_probability"])
    pair_collision_probability = resolved.get(
        "training_pair_collision_probability", pi_train
    )
    train_sampler = RefreshingFiniteLibraryPairSampler(
        m=m,
        d=d,
        k1=k1,
        k2=k2,
        task_sd=task_sd,
        noise_sd=noise_sd,
        generator=make_generator(100_000 + 1000 * seed + m, device),
        device=device,
        collision_probability=pair_collision_probability,
    )
    evaluation = resolved["evaluation"]
    monitor_sampler = RefreshingFiniteLibraryPairSampler(
        m=m,
        d=d,
        k1=k1,
        k2=k2,
        task_sd=task_sd,
        noise_sd=noise_sd,
        generator=make_generator(200_000 + 1000 * seed + m, device),
        device=device,
        collision_probability=None,
    )
    monitor = monitor_sampler.sample(int(evaluation["monitor_examples"]))
    model_spec = resolved["model"]
    model = BayesFactorGatedICL(
        CollisionGatedConfig(
            d=d,
            k1=k1,
            k2=k2,
            d_model=int(model_spec["d_model"]),
            expert_layers=int(model_spec["expert_layers"]),
            gate_layers=int(model_spec["gate_layers"]),
            n_heads=int(model_spec["n_heads"]),
            mlp_ratio=int(model_spec["mlp_ratio"]),
            dropout=float(model_spec["dropout"]),
            expert_kind=str(model_spec.get("expert_kind", "transformer")),
            ridge_initial=float(model_spec.get("ridge_initial", 1.0)),
        ),
        training_collision_probability=pi_train,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer_spec = resolved["optimizer"]
    expert_lr = float(model_spec.get("expert_lr", optimizer_spec["lr"]))
    optimizer = torch.optim.AdamW(
        [
            {"params": model.gate.parameters(), "lr": float(optimizer_spec["lr"])},
            {"params": model.expert.parameters(), "lr": expert_lr},
        ],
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
    started = time.time()

    def record(step: int, running: dict[str, float] | None) -> None:
        arrays = predict_arrays(
            model,
            monitor,
            m=m,
            prior_variance=prior_variance,
            noise_sd=noise_sd,
            batch_size=int(evaluation["batch_size"]),
        )
        event = {
            "step": step,
            "elapsed_seconds": time.time() - started,
            "gate_lr": optimizer.param_groups[0]["lr"],
            "expert_lr": optimizer.param_groups[1]["lr"],
            "train_losses": running,
            "monitor": summarize(arrays, m=m),
        }
        append_jsonl(args.out / "events.jsonl", event)
        print(
            json.dumps(
                {
                    "run_id": args.out.name,
                    "step": step,
                    "final_mse": event["monitor"]["final_mse"],
                    "gap_closed": event["monitor"]["bayes_gap_closed"],
                }
            ),
            flush=True,
        )

    record(0, None)
    eval_every = int(resolved["training"]["eval_every"])
    gate_only_steps = int(resolved["training"].get("gate_only_steps", 0))
    gate_training_m = int(resolved.get("gate_training_library_size", m))
    gate_sampler = RefreshingFiniteLibraryPairSampler(
        m=gate_training_m,
        d=d,
        k1=k1,
        k2=k2,
        task_sd=task_sd,
        noise_sd=noise_sd,
        generator=make_generator(150_000 + 1000 * seed + gate_training_m, device),
        device=device,
        collision_probability=pair_collision_probability,
    )
    running = {name: 0.0 for name in ("total", "final", "collision", "single", "common")}
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if step <= gate_only_steps:
            batch = gate_sampler.sample(int(resolved["training"]["batch_size"]))
            classifier_logit = model.gate(batch.x1, batch.y1, batch.x2, batch.y2)
            collision_loss = F.binary_cross_entropy_with_logits(
                classifier_logit, batch.collision.to(dtype=batch.x1.dtype)
            )
            collision_loss.backward()
            step_losses = {
                "total": float(collision_loss.detach()),
                "final": 0.0,
                "collision": float(collision_loss.detach()),
                "single": 0.0,
                "common": 0.0,
            }
        else:
            batch = train_sampler.sample(int(resolved["training"]["batch_size"]))
            output = model(batch.x1, batch.y1, batch.x2, batch.y2, batch.xq, m)
            loss = collision_gated_loss(
                output,
                batch.target,
                batch.collision,
                lambda_collision=float(loss_spec["lambda_collision"]),
                lambda_single=float(loss_spec["lambda_single"]),
                lambda_common=float(loss_spec["lambda_common"]),
            )
            loss.total.backward()
            step_losses = {
                name: float(getattr(loss, name).detach()) for name in running
            }
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(optimizer_spec["grad_clip"])
        )
        optimizer.step()
        scheduler.step()
        for name in running:
            running[name] += step_losses[name]
        if step % eval_every == 0 or step == steps:
            divisor = min(eval_every, step)
            record(step, {name: value / divisor for name, value in running.items()})
            running = {name: 0.0 for name in running}

    # Every trained model is evaluated under every library size.  Cells whose
    # M differs from training M directly test analytic zero-shot prior shifts.
    for level_index, (level, eval_m) in enumerate(resolved["library_sizes"].items()):
        natural = make_multilibrary_batch(
            m=int(eval_m),
            d=d,
            k1=k1,
            k2=k2,
            task_sd=task_sd,
            noise_sd=noise_sd,
            examples_per_library=int(evaluation["examples_per_library"]),
            libraries=int(evaluation["libraries"]),
            collision_probability=None,
            seed=300_000 + 10_000 * seed + 100 * level_index,
            device=device,
        )
        arrays = predict_arrays(
            model,
            natural,
            m=int(eval_m),
            prior_variance=prior_variance,
            noise_sd=noise_sd,
            batch_size=int(evaluation["batch_size"]),
        )
        np.savez_compressed(args.out / f"eval_natural_{level}.npz", **arrays)
        write_json(
            args.out / f"eval_natural_{level}_summary.json",
            summarize(arrays, m=int(eval_m)),
        )
    balanced_examples = int(evaluation["balanced_gate_examples"])
    balanced = make_multilibrary_batch(
        m=max(16, m),
        d=d,
        k1=k1,
        k2=k2,
        task_sd=task_sd,
        noise_sd=noise_sd,
        examples_per_library=balanced_examples // 16,
        libraries=16,
        collision_probability=0.5,
        seed=400_000 + 10_000 * seed + m,
        device=device,
    )
    balanced_arrays = predict_arrays(
        model,
        balanced,
        m=m,
        prior_variance=prior_variance,
        noise_sd=noise_sd,
        batch_size=int(evaluation["batch_size"]),
    )
    np.savez_compressed(args.out / "eval_balanced_gate.npz", **balanced_arrays)
    if bool(resolved["save_checkpoint"]):
        torch.save(model.state_dict(), args.out / "model_final.pt")
    write_json(
        args.out / "completion.json",
        {
            "run_id": args.out.name,
            "completed": True,
            "steps": steps,
            "elapsed_seconds": time.time() - started,
            "libraries_refreshed_during_training": train_sampler.libraries_drawn,
            "gate_libraries_refreshed_during_training": gate_sampler.libraries_drawn,
            "gate_only_steps": gate_only_steps,
            "gate_training_library_size": gate_training_m,
            "training_collision_probability": pi_train,
            "training_pair_collision_probability": pair_collision_probability,
            "training_library_size": m,
            "training_examples": steps
            * int(resolved["training"]["batch_size"]),
            "parameter_count": parameter_count,
            "config_sha256": file_sha256(args.config),
            "script_sha256": file_sha256(Path(__file__)),
            "method_module_sha256": file_sha256(ROOT / "src/icl_ess/collision_gated.py"),
            "sampling_module_sha256": file_sha256(ROOT / "src/icl_ess/two_context.py"),
        },
    )


if __name__ == "__main__":
    main()
