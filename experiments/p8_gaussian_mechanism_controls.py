#!/usr/bin/env python3
"""Fit frozen-feature Gaussian mechanism-matched prediction controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from icl_ess.collision_gated import (  # noqa: E402
    BayesFactorGatedICL,
    CollisionGatedConfig,
    CollisionSupervisedE2E,
)
from icl_ess.io import create_run_manifest, load_yaml, write_json  # noqa: E402
from icl_ess.mechanism_controls import (  # noqa: E402
    FreeActionGate,
    PriorAwareE2EHead,
    linear_combiner_features,
)
from p6_collision_supervised_e2e_train import (  # noqa: E402
    make_multilibrary_batch,
    slice_batch,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bf_model(config: dict, device: torch.device) -> BayesFactorGatedICL:
    spec, model = config["gaussian"], config["model"]
    return BayesFactorGatedICL(
        CollisionGatedConfig(
            d=int(spec["d"]),
            k1=int(spec["k1"]),
            k2=int(spec["k2"]),
            d_model=int(model["d_model"]),
            expert_layers=int(model["expert_layers"]),
            gate_layers=int(model["gate_layers"]),
            n_heads=int(model["n_heads"]),
            mlp_ratio=int(model["mlp_ratio"]),
            dropout=float(model["dropout"]),
            expert_kind=str(model["expert_kind"]),
            ridge_initial=float(model["ridge_initial"]),
        ),
        training_collision_probability=float(
            config["training_collision_probability"]
        ),
    ).to(device)


def e2e_model(config: dict, device: torch.device) -> CollisionSupervisedE2E:
    spec, model = config["gaussian"], config["supervised_e2e_model"]
    return CollisionSupervisedE2E(
        CollisionGatedConfig(
            d=int(spec["d"]),
            k1=int(spec["k1"]),
            k2=int(spec["k2"]),
            d_model=int(model["d_model"]),
            expert_layers=int(model["layers"]),
            gate_layers=1,
            n_heads=int(model["n_heads"]),
            mlp_ratio=int(model["mlp_ratio"]),
            dropout=float(model["dropout"]),
        )
    ).to(device)


@torch.no_grad()
def extract_features(
    bf: BayesFactorGatedICL,
    e2e: CollisionSupervisedE2E,
    batch,
    *,
    m: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    bf.eval()
    e2e.eval()
    chunks: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(batch.target), batch_size):
        current = slice_batch(
            batch, start, min(start + batch_size, len(batch.target))
        )
        modular = bf(
            current.x1,
            current.y1,
            current.x2,
            current.y2,
            current.xq,
            m,
        )
        readout = e2e.query_representation(
            current.x1, current.y1, current.x2, current.y2, current.xq
        )
        direct_prediction = e2e.prediction_head(readout).squeeze(-1)
        values = {
            "target": current.target,
            "collision": current.collision.float(),
            "single": modular.single,
            "common": modular.common,
            "posterior": modular.posterior_collision,
            "bf": modular.final,
            "e2e_readout": readout,
            "e2e_base": direct_prediction,
        }
        for name, value in values.items():
            chunks.setdefault(name, []).append(value.detach().cpu())
    return {name: torch.cat(parts).numpy() for name, parts in chunks.items()}


def torch_vector(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32, device=device)


def scale_from(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = features.mean(dim=0)
    scale = features.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, scale


def fit_action_gate(
    arrays: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    spec: dict,
    *,
    seed: int,
    device: torch.device,
) -> tuple[FreeActionGate, dict]:
    single = torch_vector(arrays["single"], device)
    common = torch_vector(arrays["common"], device)
    posterior = torch_vector(arrays["posterior"], device)
    target = torch_vector(arrays["target"], device)
    raw_features = FreeActionGate.features(single, common, posterior)
    mean, scale = scale_from(raw_features)
    model = FreeActionGate(mean, scale, width=int(spec["width"])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(spec["lr"]),
        betas=tuple(float(value) for value in spec["betas"]),
        weight_decay=float(spec["weight_decay"]),
    )
    generator = torch.Generator(device=device).manual_seed(910_000 + seed)
    with torch.no_grad():
        initial = float(F.mse_loss(model(single, common, posterior), target))
    model.train()
    for _ in range(int(spec["steps"])):
        indices = torch.randint(
            len(target),
            (int(spec["batch_size"]),),
            generator=generator,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        prediction = model(single[indices], common[indices], posterior[indices])
        loss = F.mse_loss(prediction, target[indices])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(spec["grad_clip"]))
        optimizer.step()
    model.eval()
    vs = torch_vector(validation["single"], device)
    vc = torch_vector(validation["common"], device)
    vp = torch_vector(validation["posterior"], device)
    vy = torch_vector(validation["target"], device)
    with torch.no_grad():
        train_final = float(F.mse_loss(model(single, common, posterior), target))
        validation_final = float(F.mse_loss(model(vs, vc, vp), vy))
        validation_bf = float(F.mse_loss(vs + vp * (vc - vs), vy))
    return model, {
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_initial_mse": initial,
        "train_final_mse": train_final,
        "validation_final_mse": validation_final,
        "validation_bf_mse": validation_bf,
    }


def fit_prior_head(
    arrays: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    spec: dict,
    *,
    seed: int,
    device: torch.device,
) -> tuple[PriorAwareE2EHead, dict]:
    readout = torch_vector(arrays["e2e_readout"], device)
    posterior = torch_vector(arrays["posterior"], device)
    base = torch_vector(arrays["e2e_base"], device)
    target = torch_vector(arrays["target"], device)
    features = torch.cat([readout, posterior.unsqueeze(-1)], dim=-1)
    mean, scale = scale_from(features)
    model = PriorAwareE2EHead(mean, scale, width=int(spec["width"])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(spec["lr"]),
        betas=tuple(float(value) for value in spec["betas"]),
        weight_decay=float(spec["weight_decay"]),
    )
    generator = torch.Generator(device=device).manual_seed(920_000 + seed)
    with torch.no_grad():
        initial = float(F.mse_loss(model(readout, posterior, base), target))
    model.train()
    for _ in range(int(spec["steps"])):
        indices = torch.randint(
            len(target),
            (int(spec["batch_size"]),),
            generator=generator,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        prediction = model(readout[indices], posterior[indices], base[indices])
        loss = F.mse_loss(prediction, target[indices])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(spec["grad_clip"]))
        optimizer.step()
    model.eval()
    vr = torch_vector(validation["e2e_readout"], device)
    vp = torch_vector(validation["posterior"], device)
    vb = torch_vector(validation["e2e_base"], device)
    vy = torch_vector(validation["target"], device)
    with torch.no_grad():
        train_final = float(F.mse_loss(model(readout, posterior, base), target))
        validation_final = float(F.mse_loss(model(vr, vp, vb), vy))
        validation_base = float(F.mse_loss(vb, vy))
    return model, {
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_initial_mse": initial,
        "train_final_mse": train_final,
        "validation_final_mse": validation_final,
        "validation_base_mse": validation_base,
    }


def linear_features_np(arrays: dict[str, np.ndarray]) -> np.ndarray:
    tensors = linear_combiner_features(
        torch.from_numpy(arrays["single"]),
        torch.from_numpy(arrays["common"]),
        torch.from_numpy(arrays["posterior"]),
    )
    return tensors.double().numpy()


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
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite run: {args.out}")
    control_config = load_yaml(args.config)
    if args.seed not in control_config["seeds"]:
        raise ValueError("seed is outside the frozen grid")
    source_config_path = ROOT / control_config["source_config"]
    source_config = load_yaml(source_config_path)
    if source_config["family"] != "gaussian":
        raise ValueError("P8 is a Gaussian-only control")
    if control_config["library_sizes"] != source_config["library_sizes"]:
        raise ValueError("P8 evaluation sizes must equal the source grid")
    resolved = json.loads(json.dumps(control_config))
    if args.smoke:
        resolved["feature_data"].update(
            {"libraries": 2, "examples_per_library": 32, "batch_size": 32}
        )
        resolved["action_gate"].update({"steps": 8, "batch_size": 16})
        resolved["prior_aware_e2e_head"].update(
            {"steps": 8, "batch_size": 16}
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
    bf_root = ROOT / control_config["source_bf_root"] / f"train_low_seed{seed}"
    e2e_root = (
        ROOT
        / control_config["source_e2e_root"]
        / f"gaussian_aux_e2e_seed{seed}"
    )
    bf_checkpoint, e2e_checkpoint = (
        bf_root / "model_final.pt",
        e2e_root / "model_final.pt",
    )
    if not bf_checkpoint.exists() or not e2e_checkpoint.exists():
        raise FileNotFoundError("a frozen source checkpoint is missing")
    bf, e2e = bf_model(source_config, device), e2e_model(source_config, device)
    bf.load_state_dict(torch.load(bf_checkpoint, map_location=device, weights_only=True))
    e2e.load_state_dict(
        torch.load(e2e_checkpoint, map_location=device, weights_only=True)
    )
    for parameter in [*bf.parameters(), *e2e.parameters()]:
        parameter.requires_grad_(False)
    args.out.mkdir(parents=True)
    create_run_manifest(
        args.out,
        run_id=args.out.name,
        config={**resolved, "seed": seed, "device": str(device), "smoke": args.smoke},
        project_root=ROOT,
    )
    started = time.time()
    data = resolved["feature_data"]

    def fresh(offset_name: str) -> dict[str, np.ndarray]:
        batch = make_multilibrary_batch(
            source_config,
            m=int(resolved["training_library_size"]),
            examples_per_library=int(data["examples_per_library"]),
            libraries=int(data["libraries"]),
            seed=int(data[offset_name]) + 1000 * seed,
            device=device,
            collision_probability=float(resolved["training_collision_probability"]),
        )
        return extract_features(
            bf,
            e2e,
            batch,
            m=int(resolved["training_library_size"]),
            batch_size=int(data["batch_size"]),
        )

    train = fresh("train_seed_offset")
    validation = fresh("validation_seed_offset")
    design = linear_features_np(train)
    coefficients, residuals, rank, singular = np.linalg.lstsq(
        design,
        np.asarray(train["target"], dtype=np.float64),
        rcond=resolved["linear_combiner"]["rcond"],
    )
    validation_linear = linear_features_np(validation) @ coefficients
    linear_health = {
        "parameters": 6,
        "rank": int(rank),
        "singular_values": [float(value) for value in singular],
        "coefficients": [float(value) for value in coefficients],
        "train_mse": float(np.mean(np.square(design @ coefficients - train["target"]))),
        "validation_mse": float(
            np.mean(np.square(validation_linear - validation["target"]))
        ),
        "validation_bf_mse": float(
            np.mean(np.square(validation["bf"] - validation["target"]))
        ),
        "solver_residual_sum": (
            float(residuals[0]) if len(residuals) else None
        ),
    }
    action, action_health = fit_action_gate(
        train,
        validation,
        resolved["action_gate"],
        seed=seed,
        device=device,
    )
    prior_head, prior_health = fit_prior_head(
        train,
        validation,
        resolved["prior_aware_e2e_head"],
        seed=seed,
        device=device,
    )
    np.savez_compressed(args.out / "linear_combiner.npz", coefficients=coefficients)
    torch.save(action.state_dict(), args.out / "action_gate.pt")
    torch.save(prior_head.state_dict(), args.out / "prior_aware_e2e_head.pt")
    write_json(
        args.out / "fit_health.json",
        {
            "n_train": len(train["target"]),
            "n_validation": len(validation["target"]),
            "train_collision_frequency": float(train["collision"].mean()),
            "validation_collision_frequency": float(validation["collision"].mean()),
            "linear": linear_health,
            "action": action_health,
            "prior_aware_e2e": prior_health,
        },
    )
    if not args.smoke:
        evaluation = source_config["evaluation"]
        for level_index, (level, m_raw) in enumerate(
            resolved["library_sizes"].items()
        ):
            m = int(m_raw)
            batch = make_multilibrary_batch(
                source_config,
                m=m,
                examples_per_library=int(evaluation["examples_per_library"]),
                libraries=int(evaluation["libraries"]),
                seed=300_000 + 10_000 * seed + 100 * level_index,
                device=device,
                collision_probability=None,
            )
            regenerated = extract_features(
                bf,
                e2e,
                batch,
                m=m,
                batch_size=int(evaluation["batch_size"]),
            )
            with np.load(bf_root / f"eval_natural_{level}.npz") as source_bf:
                source = {name: source_bf[name] for name in source_bf.files}
            with np.load(e2e_root / f"eval_natural_{level}.npz") as source_e2e:
                direct = {name: source_e2e[name] for name in source_e2e.files}
            if not np.array_equal(regenerated["target"], source["target"]):
                raise RuntimeError(f"target stream mismatch at {level}")
            if not np.array_equal(regenerated["collision"], source["collision"]):
                raise RuntimeError(f"collision stream mismatch at {level}")
            checks = {
                "single": source["single"],
                "common": source["common"],
                "posterior": source["posterior"],
                "bf": source["final"],
                "e2e_base": direct["model"],
            }
            max_regeneration_error = {
                name: float(np.max(np.abs(regenerated[name] - expected)))
                for name, expected in checks.items()
            }
            if max(max_regeneration_error.values()) > 2e-6:
                raise RuntimeError(
                    f"checkpoint regeneration mismatch at {level}: "
                    f"{max_regeneration_error}"
                )
            eval_features = {
                "single": source["single"].astype(np.float32),
                "common": source["common"].astype(np.float32),
                "posterior": source["posterior"].astype(np.float32),
            }
            linear_prediction = linear_features_np(eval_features) @ coefficients
            with torch.no_grad():
                single = torch_vector(eval_features["single"], device)
                common = torch_vector(eval_features["common"], device)
                posterior = torch_vector(eval_features["posterior"], device)
                action_prediction = action(single, common, posterior).cpu().numpy()
                prior_prediction = prior_head(
                    torch_vector(regenerated["e2e_readout"], device),
                    posterior,
                    torch_vector(direct["model"], device),
                ).cpu().numpy()
            output = {
                "target": source["target"],
                "collision": source["collision"],
                "bf": source["final"],
                "free_linear": linear_prediction,
                "free_action": action_prediction,
                "prior_aware_e2e": prior_prediction,
                "aux_e2e": direct["model"],
                "single": source["single"],
                "common": source["common"],
                "posterior": source["posterior"],
                "exact_mu1": source["exact_mu1"],
                "exact_borrowed": source["exact_borrowed"],
            }
            np.savez_compressed(args.out / f"eval_natural_{level}.npz", **output)
            write_json(
                args.out / f"eval_natural_{level}_audit.json",
                {
                    "n": len(source["target"]),
                    "m": m,
                    "max_regeneration_error": max_regeneration_error,
                    "source_bf_sha256": sha256(
                        bf_root / f"eval_natural_{level}.npz"
                    ),
                    "source_e2e_sha256": sha256(
                        e2e_root / f"eval_natural_{level}.npz"
                    ),
                },
            )
    write_json(
        args.out / "completion.json",
        {
            "completed": True,
            "smoke": args.smoke,
            "seed": seed,
            "elapsed_seconds": time.time() - started,
            "source_bf_checkpoint": str(bf_checkpoint.relative_to(ROOT)),
            "source_bf_checkpoint_sha256": sha256(bf_checkpoint),
            "source_e2e_checkpoint": str(e2e_checkpoint.relative_to(ROOT)),
            "source_e2e_checkpoint_sha256": sha256(e2e_checkpoint),
            "config_sha256": sha256(args.config),
            "source_config_sha256": sha256(source_config_path),
            "script_sha256": sha256(Path(__file__)),
            "mechanism_module_sha256": sha256(
                ROOT / "src/icl_ess/mechanism_controls.py"
            ),
            "n_train": len(train["target"]),
            "n_validation": len(validation["target"]),
        },
    )


if __name__ == "__main__":
    main()
