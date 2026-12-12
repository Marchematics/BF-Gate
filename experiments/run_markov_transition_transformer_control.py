"""Train a transition-token Transformer against the existing paired controls."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from markov_raw_evidence_pilot import Cfg, TransitionPairTransformer, draw_batch  # noqa: E402
from run_markov_lineage_controls import array_hash, keyed_seed, seed_all, state_to_cpu  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.seed not in config["seeds"]:
        raise ValueError("seed outside configured set")
    output = args.output / f"seed_{args.seed}"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    device = torch.device(args.device)
    torch.cuda.set_device(device)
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
        seed=args.seed,
    )
    seed_all(keyed_seed(config["control_id"], args.seed, "initialization"))
    model = TransitionPairTransformer(
        cfg.states, cfg.length, cfg.d_model, cfg.layers, cfg.heads
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    source = ROOT / config["source_raw"] / f"seed_{args.seed}"
    source_summary = json.loads((source / "run_summary.json").read_text())
    expected_fingerprints = {
        step: value
        for step, value in source_summary["training_batch_fingerprints"].items()
        if int(step) <= config["training_steps"]
    }
    observed_fingerprints = {}
    fingerprint_steps = {int(step) for step in expected_fingerprints}
    trace = []
    for step in range(1, config["training_steps"] + 1):
        seed_all(keyed_seed(config["protocol"], args.seed, step, "training_batch"))
        batch = draw_batch(
            cfg,
            config["training_batch"],
            device,
            positive_prob=config["train_collision_probability"],
        )
        if step in fingerprint_steps:
            observed_fingerprints[str(step)] = array_hash(batch["tokens"], batch["same"])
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
                gap = positive.mean() - negative.mean()
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "mean_logit_gap": float(gap),
                "gradient_norm": float(gradient_norm),
            }
            trace.append(row)
            print(json.dumps({"seed": args.seed, **row}), flush=True)
    if observed_fingerprints != expected_fingerprints:
        raise RuntimeError("training episodes do not match the existing paired controls")

    torch.save(
        {
            "model": "transition_transformer",
            "config": config,
            "seed": args.seed,
            "state_dict": state_to_cpu(model),
        },
        output / "checkpoint.pt",
    )
    model.eval()
    for task_count in config["deployment_library_sizes"]:
        source_eval = np.load(source / f"evaluation_M{task_count}.npz")
        tokens = source_eval["tokens"]
        pieces = []
        with torch.no_grad():
            for start in range(0, len(tokens), config["evaluation_chunk"]):
                batch_tokens = torch.from_numpy(tokens[start : start + config["evaluation_chunk"]].astype(np.int64)).to(device)
                pieces.append(model(batch_tokens).cpu().numpy().astype(np.float32))
        np.save(output / f"scores_M{task_count}.npy", np.concatenate(pieces))
    summary = {
        "seed": args.seed,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_trace": trace,
        "paired_training_batches_verified": True,
        "paired_evaluation_episodes": True,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"complete": str(output), "parameters": summary["parameters"]}), flush=True)


if __name__ == "__main__":
    main()
