#!/usr/bin/env python3
"""Train and evaluate BF-Gate, MoE routing, and label shift on real load data."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icl_ess.io import create_run_manifest, load_yaml, write_json  # noqa: E402
from icl_ess.label_shift import (  # noqa: E402
    apply_platt_map,
    fit_balanced_platt_map,
    mixture_mle_prior,
    posterior_from_evidence,
    soft_bbse_prior,
)
from icl_ess.mechanism_controls import FreeActionGate  # noqa: E402
from icl_ess.real_electricity import (  # noqa: E402
    ElectricityEpisodes,
    load_electricity_data,
    sample_balanced_episodes,
    sample_natural_library_episodes,
)


def train_moe_router(
    train: ElectricityEpisodes,
    validation: ElectricityEpisodes,
    train_posterior: np.ndarray,
    validation_posterior: np.ndarray,
    *,
    config: dict,
    seed: int,
) -> tuple[FreeActionGate, dict[str, float]]:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(seed)
    tensors = {
        "single": torch.from_numpy(train.single).float(),
        "common": torch.from_numpy(train.common).float(),
        "posterior": torch.from_numpy(train_posterior).float(),
        "target": torch.from_numpy(train.target).float(),
    }
    feature = FreeActionGate.features(
        tensors["single"], tensors["common"], tensors["posterior"]
    )
    mean = feature.mean(dim=0)
    scale = feature.std(dim=0).clamp_min(1e-5)
    model = FreeActionGate(mean, scale, width=int(config["width"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    generator = torch.Generator().manual_seed(seed + 91_000)
    batch_size = int(config["batch_size"])
    for _ in range(int(config["steps"])):
        index = torch.randint(
            len(train.target), (batch_size,), generator=generator
        )
        prediction = model(
            tensors["single"][index],
            tensors["common"][index],
            tensors["posterior"][index],
        )
        loss = torch.mean(torch.square(prediction - tensors["target"][index]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        validation_prediction = model(
            torch.from_numpy(validation.single).float(),
            torch.from_numpy(validation.common).float(),
            torch.from_numpy(validation_posterior).float(),
        ).numpy()
        validation_action = model.action(
            torch.from_numpy(validation.single).float(),
            torch.from_numpy(validation.common).float(),
            torch.from_numpy(validation_posterior).float(),
        ).numpy()
    return model, {
        "validation_mse": float(
            np.mean(np.square(validation_prediction - validation.target))
        ),
        "validation_action_mean": float(np.mean(validation_action)),
    }


def evaluate_seed(raw: dict, *, seed: int, out: Path, smoke: bool) -> dict:
    dataset_config = raw["dataset"]
    episode_config = copy.deepcopy(raw["episode"])
    if smoke:
        episode_config.update(
            train_examples=2048,
            validation_examples=1024,
            test_libraries=2,
            examples_per_library=512,
        )
    data = load_electricity_data(
        str(ROOT / dataset_config["cache_path"]),
        active_fraction_threshold=float(dataset_config["active_fraction_threshold"]),
        split_seed=int(dataset_config["client_split_seed"]),
        train_client_count=int(dataset_config["train_clients"]),
        validation_client_count=int(dataset_config["validation_clients"]),
        train_week_stop=int(dataset_config["train_weeks"][1]),
        harmonics=int(episode_config["fourier_harmonics"]),
    )
    rng_train = np.random.default_rng(seed + 100_000)
    rng_validation = np.random.default_rng(seed + 200_000)
    train = sample_balanced_episodes(
        data,
        clients=data.train_clients,
        week_start=int(dataset_config["train_weeks"][0]),
        week_stop=int(dataset_config["train_weeks"][1]),
        examples=int(episode_config["train_examples"]),
        context_points=int(episode_config["context_points"]),
        ridge_penalty=float(episode_config["ridge_penalty"]),
        rng=rng_train,
    )
    validation = sample_balanced_episodes(
        data,
        clients=data.validation_clients,
        week_start=int(dataset_config["validation_weeks"][0]),
        week_stop=int(dataset_config["validation_weeks"][1]),
        examples=int(episode_config["validation_examples"]),
        context_points=int(episode_config["context_points"]),
        ridge_penalty=float(episode_config["ridge_penalty"]),
        rng=rng_validation,
    )

    evidence_config = raw["evidence_model"]
    classifier = HistGradientBoostingClassifier(
        learning_rate=float(evidence_config["learning_rate"]),
        max_iter=int(evidence_config["max_iter"] if not smoke else 30),
        max_leaf_nodes=int(evidence_config["max_leaf_nodes"]),
        min_samples_leaf=int(evidence_config["min_samples_leaf"]),
        l2_regularization=float(evidence_config["l2_regularization"]),
        random_state=seed,
    )
    classifier.fit(train.gate_features, train.collision.astype(int))
    validation_raw_score = classifier.decision_function(validation.gate_features)
    platt_slope, platt_intercept = fit_balanced_platt_map(
        validation_raw_score, validation.collision
    )
    validation_evidence = apply_platt_map(
        validation_raw_score, platt_slope, platt_intercept
    )
    validation_balanced_posterior = expit(validation_evidence)
    validation_auc = float(
        roc_auc_score(validation.collision, validation_evidence)
    )
    oracle_validation = np.where(
        validation.collision, validation.common, validation.single
    )
    oracle_gain = float(
        np.mean(np.square(validation.single - validation.target))
        - np.mean(np.square(oracle_validation - validation.target))
    )
    if not smoke and validation_auc < float(
        raw["analysis"]["external_success"]["minimum_collision_auc"]
    ):
        raise RuntimeError(f"validation collision AUC gate failed: {validation_auc}")
    if not smoke and oracle_gain <= 0.0:
        raise RuntimeError(f"oracle transfer sanity gate failed: {oracle_gain}")

    train_evidence = apply_platt_map(
        classifier.decision_function(train.gate_features),
        platt_slope,
        platt_intercept,
    )
    train_posterior_m2 = posterior_from_evidence(train_evidence, 0.5)
    validation_posterior_m2 = posterior_from_evidence(validation_evidence, 0.5)
    moe_config = copy.deepcopy(raw["moe_router"])
    if smoke:
        moe_config["steps"] = 50
    moe, moe_health = train_moe_router(
        train,
        validation,
        train_posterior_m2,
        validation_posterior_m2,
        config=moe_config,
        seed=seed,
    )

    torch.save(
        {
            "state_dict": moe.state_dict(),
            "platt_slope": platt_slope,
            "platt_intercept": platt_intercept,
        },
        out / "moe_and_calibration.pt",
    )
    prior_clip = tuple(float(value) for value in raw["label_shift"]["prior_clip"])
    cells = []
    for m in [int(value) for value in raw["library_sizes"]]:
        test = sample_natural_library_episodes(
            data,
            clients=data.test_clients,
            m=m,
            libraries=int(episode_config["test_libraries"]),
            examples_per_library=int(episode_config["examples_per_library"]),
            week_start=int(dataset_config["test_weeks"][0]),
            week_stop=int(dataset_config["test_weeks"][1]),
            context_points=int(episode_config["context_points"]),
            ridge_penalty=float(episode_config["ridge_penalty"]),
            rng=np.random.default_rng(seed + 300_000 + m),
        )
        evidence = apply_platt_map(
            classifier.decision_function(test.gate_features),
            platt_slope,
            platt_intercept,
        )
        balanced_posterior = expit(evidence)
        posteriors = {
            "uncorrected": balanced_posterior,
            "known_prior": posterior_from_evidence(evidence, 1.0 / m),
        }
        prior_by_library = {
            "known_prior": np.full(int(episode_config["test_libraries"]), 1.0 / m),
            "uncorrected": np.full(int(episode_config["test_libraries"]), 0.5),
            "soft_bbse": np.empty(int(episode_config["test_libraries"])),
            "mixture_mle": np.empty(int(episode_config["test_libraries"])),
        }
        for method in ("soft_bbse", "mixture_mle"):
            posteriors[method] = np.empty_like(evidence)
        for library_index in range(int(episode_config["test_libraries"])):
            selected = test.library_id == library_index
            soft_prior = soft_bbse_prior(
                balanced_posterior[selected],
                validation_balanced_posterior,
                validation.collision,
                clip=prior_clip,
            )
            mle_prior = mixture_mle_prior(
                balanced_posterior[selected], clip=prior_clip
            )
            prior_by_library["soft_bbse"][library_index] = soft_prior
            prior_by_library["mixture_mle"][library_index] = mle_prior
            posteriors["soft_bbse"][selected] = posterior_from_evidence(
                evidence[selected], soft_prior
            )
            posteriors["mixture_mle"][selected] = posterior_from_evidence(
                evidence[selected], mle_prior
            )

        predictions = {
            method: test.single + posterior * (test.common - test.single)
            for method, posterior in posteriors.items()
        }
        with torch.no_grad():
            moe_prediction = moe(
                torch.from_numpy(test.single).float(),
                torch.from_numpy(test.common).float(),
                torch.from_numpy(posteriors["known_prior"]).float(),
            ).numpy()
            moe_action = moe.action(
                torch.from_numpy(test.single).float(),
                torch.from_numpy(test.common).float(),
                torch.from_numpy(posteriors["known_prior"]).float(),
            ).numpy()
        predictions["moe_router"] = moe_prediction
        predictions["single"] = test.single
        predictions["oracle_collision"] = np.where(
            test.collision, test.common, test.single
        )
        output = {
            "target": test.target,
            "collision": test.collision.astype(np.int8),
            "library_id": test.library_id,
            "single": test.single,
            "common": test.common,
            "evidence": evidence,
            "moe_action": moe_action,
            **{f"posterior_{name}": value for name, value in posteriors.items()},
            **{f"prediction_{name}": value for name, value in predictions.items()},
            **{f"prior_{name}": value for name, value in prior_by_library.items()},
        }
        np.savez_compressed(out / f"eval_M{m}.npz", **output)
        mse = {
            name: float(np.mean(np.square(value - test.target)))
            for name, value in predictions.items()
        }
        cells.append(
            {
                "m": m,
                "collision_frequency": float(np.mean(test.collision)),
                "mse": mse,
                "prior_mean": {
                    name: float(np.mean(value))
                    for name, value in prior_by_library.items()
                },
            }
        )

    summary = {
        "seed": seed,
        "smoke": smoke,
        "eligible_clients": int(
            len(data.train_clients) + len(data.validation_clients) + len(data.test_clients)
        ),
        "client_counts": {
            "train": len(data.train_clients),
            "validation": len(data.validation_clients),
            "test": len(data.test_clients),
        },
        "normalization": {
            "mean": data.normalization_mean,
            "sd": data.normalization_sd,
        },
        "validation_collision_auc": validation_auc,
        "validation_oracle_transfer_gain": oracle_gain,
        "platt": {"slope": platt_slope, "intercept": platt_intercept},
        "moe_health": moe_health,
        "cells": cells,
    }
    write_json(out / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/p10_external_and_shift_baselines.yaml",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    raw = load_yaml(args.config)
    if args.seed not in [int(value) for value in raw["seeds"]]:
        raise ValueError("seed is outside the frozen grid")
    args.out.mkdir(parents=True)
    create_run_manifest(
        args.out,
        run_id=args.out.name,
        config={**raw, "resolved_seed": args.seed, "smoke": args.smoke},
        project_root=ROOT,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    summary = evaluate_seed(raw, seed=args.seed, out=args.out, smoke=args.smoke)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
