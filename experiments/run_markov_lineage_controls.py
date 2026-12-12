#!/usr/bin/env python3
"""Run the paired Markov representation and prior-shift controls."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from markov_raw_evidence_pilot import (  # noqa: E402
    Cfg,
    RawPairTransformer,
    TransitionSetEncoder,
    draw_batch,
)


def keyed_seed(*parts: object) -> int:
    payload = ":".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**31)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def array_hash(*arrays: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        value = array.detach().cpu().contiguous().numpy()
        digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_model(name: str, cfg: Cfg, device: torch.device) -> torch.nn.Module:
    if name == "transition":
        return TransitionSetEncoder(cfg.states, cfg.d_model).to(device)
    if name == "raw":
        sequence_length = 2 * (cfg.length + 1) + 5
        return RawPairTransformer(
            cfg.states, sequence_length, cfg.d_model, cfg.layers, cfg.heads
        ).to(device)
    raise ValueError(name)


def train_model(
    name: str,
    cfg: Cfg,
    config: dict,
    device: torch.device,
) -> tuple[torch.nn.Module, list[dict], dict[str, str]]:
    seed_all(keyed_seed(config["protocol"], cfg.seed, name, "initialization"))
    model = make_model(name, cfg, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    trace: list[dict] = []
    fingerprints: dict[str, str] = {}
    fingerprint_steps = {1, 2, 3, 100, 1000, config["training_steps"]}
    for step in range(1, config["training_steps"] + 1):
        seed_all(keyed_seed(config["protocol"], cfg.seed, step, "training_batch"))
        batch = draw_batch(
            cfg,
            config["training_batch"],
            device,
            positive_prob=config["train_collision_probability"],
        )
        if step in fingerprint_steps:
            fingerprints[str(step)] = array_hash(batch["tokens"], batch["same"])
        model.train()
        logits = model(batch["tokens"])
        loss = F.binary_cross_entropy_with_logits(logits, batch["same"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 250 == 0:
            with torch.no_grad():
                positive = logits[batch["same"] > 0.5]
                negative = logits[batch["same"] < 0.5]
                logit_gap = positive.mean() - negative.mean()
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "mean_logit_gap": float(logit_gap),
                "gradient_norm": float(gradient_norm),
            }
            trace.append(row)
            print(json.dumps({"model": name, **row}), flush=True)
    return model, trace, fingerprints


@torch.no_grad()
def evaluate_pair(
    transition: torch.nn.Module,
    raw: torch.nn.Module,
    cfg: Cfg,
    config: dict,
    device: torch.device,
    task_count: int,
) -> dict[str, np.ndarray]:
    transition.eval()
    raw.eval()
    pieces: dict[str, list[np.ndarray]] = {
        key: []
        for key in (
            "tokens",
            "same",
            "logk",
            "mu1",
            "mu12",
            "transition_score",
            "raw_score",
        )
    }
    remaining = config["evaluation_examples_per_size"]
    chunk_index = 0
    while remaining:
        size = min(config["evaluation_chunk"], remaining)
        seed_all(
            keyed_seed(
                config["protocol"],
                cfg.seed,
                task_count,
                chunk_index,
                "evaluation",
            )
        )
        batch = draw_batch(cfg, size, device, positive_prob=1.0 / task_count)
        transition_score = transition(batch["tokens"])
        raw_score = raw(batch["tokens"])
        pieces["tokens"].append(batch["tokens"].cpu().numpy().astype(np.uint8))
        pieces["same"].append(batch["same"].cpu().numpy().astype(np.uint8))
        for key in ("logk", "mu1", "mu12"):
            pieces[key].append(batch[key].cpu().numpy().astype(np.float32))
        pieces["transition_score"].append(
            transition_score.cpu().numpy().astype(np.float32)
        )
        pieces["raw_score"].append(raw_score.cpu().numpy().astype(np.float32))
        remaining -= size
        chunk_index += 1
    return {key: np.concatenate(value, axis=0) for key, value in pieces.items()}


def state_to_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.seed not in config["seeds"]:
        raise ValueError("seed is outside the frozen set")
    output = args.output / f"seed_{args.seed}"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False

    cfg = Cfg(
        states=config["states"],
        length=config["context_transitions"],
        alpha=config["dirichlet_alpha"],
        d_model=config["d_model"],
        layers=config["layers"],
        heads=config["heads"],
        steps=config["training_steps"],
        batch=config["training_batch"],
        lr=config["learning_rate"],
        eval_examples=config["evaluation_examples_per_size"],
        seed=args.seed,
    )

    models: dict[str, torch.nn.Module] = {}
    traces: dict[str, list[dict]] = {}
    fingerprints: dict[str, dict[str, str]] = {}
    for name in config["models"]:
        model, trace, fingerprint = train_model(name, cfg, config, device)
        models[name] = model
        traces[name] = trace
        fingerprints[name] = fingerprint
        torch.save(
            {
                "model": name,
                "config": config,
                "seed": args.seed,
                "state_dict": state_to_cpu(model),
            },
            output / f"{name}_checkpoint.pt",
        )

    if fingerprints["transition"] != fingerprints["raw"]:
        raise RuntimeError("paired models did not receive identical training episodes")

    for task_count in config["deployment_library_sizes"]:
        arrays = evaluate_pair(
            models["transition"],
            models["raw"],
            cfg,
            config,
            device,
            task_count,
        )
        if len(arrays["same"]) != config["evaluation_examples_per_size"]:
            raise RuntimeError("evaluation length mismatch")
        np.savez_compressed(output / f"evaluation_M{task_count}.npz", **arrays)

    script = Path(__file__).resolve()
    imported = ROOT / "experiments" / "markov_raw_evidence_pilot.py"
    summary = {
        "protocol": config["protocol"],
        "seed": args.seed,
        "config": config,
        "training_trace": traces,
        "training_batch_fingerprints": fingerprints["transition"],
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
        },
        "source": {
            "runner": str(script.relative_to(ROOT)),
            "runner_sha256": file_hash(script),
            "model_source": str(imported.relative_to(ROOT)),
            "model_source_sha256": file_hash(imported),
            "config_sha256": file_hash(args.config),
            "git_commit": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip(),
        },
    }
    (output / "run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    files = {}
    for path in sorted(output.iterdir()):
        if path.name == "manifest.json":
            continue
        files[path.name] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
    manifest = {"protocol": config["protocol"], "seed": args.seed, "files": files}
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"complete": str(output), "files": len(files)}), flush=True)


if __name__ == "__main__":
    main()
