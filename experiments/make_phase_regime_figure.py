"""Build the exact Gaussian regime figure used by the theory-first manuscript.

Each episode uses its realized contexts and responses in the exact Gaussian
marginal likelihood ratio.  Conditional common- and distinct-task streams are
sampled separately and mixed only with their exact finite-library weights.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from make_unified_figure1 import (  # noqa: E402
    _stable_sigmoid,
    exact_episode_quantities,
    mix_relation_conditionals,
    verify_exact_log_bayes_factor,
)


@dataclass(frozen=True)
class Config:
    run_id: str = "phase_regimes_exact_episode_v1"
    seed: int = 20260731
    dimension: int = 8
    noise_sd: float = 0.5
    draws_per_relation: int = 50_000
    batch_size: int = 500
    library_sizes: tuple[int, ...] = (2,4,8,16,32,64,128,256,512,1024,2048,4096)
    context_lengths: tuple[int, ...] = (2,4,6,8,12,16,24,32,48,64,96,128,192,256)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def local_exponent(values: np.ndarray, m: np.ndarray) -> np.ndarray:
    return -np.gradient(np.log(values), np.log(m), axis=-1)


def compute(config: Config) -> dict[str, np.ndarray]:
    verify_exact_log_bayes_factor()
    rng = np.random.default_rng(config.seed)
    m = np.asarray(config.library_sizes, dtype=np.float64)
    lengths = np.asarray(config.context_lengths, dtype=np.int64)
    batches = math.ceil(config.draws_per_relation / config.batch_size)
    shape = (len(lengths), 2, batches, len(m))
    action_batch = np.empty(shape, dtype=np.float64)
    passive_batch = np.empty(shape, dtype=np.float64)
    natural_batch = np.empty(shape, dtype=np.float64)
    cip_batch = np.empty((len(lengths), 2, batches), dtype=np.float64)

    for li, length in enumerate(lengths):
        for relation in (0, 1):
            done = 0
            for bi in range(batches):
                size = min(config.batch_size, config.draws_per_relation - done)
                log_kappa, delta2 = exact_episode_quantities(
                    rng, size, int(length), config.dimension, config.noise_sd,
                    common_task=bool(relation),
                )
                p = _stable_sigmoid(log_kappa[:, None] - np.log(m[None, :] - 1.0))
                action_batch[li, relation, bi] = np.mean(p**2 * delta2[:, None], axis=0)
                passive_batch[li, relation, bi] = np.mean(
                    p**2 * (1.0 - p)**2 * delta2[:, None] / config.noise_sd**2,
                    axis=0,
                )
                natural_batch[li, relation, bi] = np.mean(p * (1.0 - p), axis=0)
                q = _stable_sigmoid(log_kappa)
                cip_batch[li, relation, bi] = np.mean(q * (1.0 - q))
                done += size

    action_cond = action_batch.mean(axis=2)
    action = mix_relation_conditionals(action_cond[:, 0], action_cond[:, 1], m)
    passive_cond = passive_batch.mean(axis=2)
    passive = mix_relation_conditionals(passive_cond[:, 0], passive_cond[:, 1], m)
    natural_cond = natural_batch.mean(axis=2)
    natural = mix_relation_conditionals(natural_cond[:, 0], natural_cond[:, 1], m)
    cip = 0.5 * (cip_batch[:, 0].mean(axis=1) + cip_batch[:, 1].mean(axis=1))
    return {
        "library_sizes": m,
        "context_lengths": lengths,
        "action_energy": action,
        "local_exponent": local_exponent(action, m),
        "passive_fisher": passive,
        "natural_fisher": natural,
        "cip_fisher": cip,
        "batch_action": action_batch,
        "batch_passive": passive_batch,
        "batch_natural": natural_batch,
        "batch_cip": cip_batch,
    }


def draw(results: dict[str, np.ndarray]) -> Path:
    m = results["library_sizes"]
    lengths = results["context_lengths"]
    exponent = results["local_exponent"]
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.25), constrained_layout=True)
    ax0, ax1, ax2 = axes

    image = ax0.pcolormesh(
        np.arange(len(m) + 1) - .5, np.arange(len(lengths) + 1) - .5,
        exponent, cmap="RdYlBu_r", vmin=1.0, vmax=2.0, shading="flat",
    )
    ax0.set_xticks([0, 3, 6, 9, 11], ["2", "16", "128", "1k", "4k"])
    ax0.set_yticks([0, 3, 6, 9, 11, 13], ["2", "8", "24", "64", "128", "256"])
    ax0.set_xlabel("library size $M$")
    ax0.set_ylabel("context length $L$")
    ax0.set_title("exact action-energy exponent", fontsize=8)
    cb = fig.colorbar(image, ax=ax0, fraction=.05, pad=.03)
    cb.set_ticks([1, 1.5, 2])
    cb.ax.tick_params(labelsize=6)

    colors = {8:"#2166ac", 64:"#1b9e77", 128:"#d95f02", 256:"#762a83"}
    for length, color in colors.items():
        li = int(np.where(lengths == length)[0][0])
        ax1.plot(m, exponent[li], marker="o", ms=2.2, lw=1.1, color=color, label=f"$L={length}$")
    ax1.axhline(1.25, color="#777", lw=.7, ls="--")
    ax1.axhline(1.75, color="#777", lw=.7, ls="--")
    ax1.set_xscale("log", base=2)
    ax1.set_ylim(.95, 2.05)
    ax1.set_xlabel("library size $M$")
    ax1.set_ylabel("local exponent")
    ax1.set_title("evidence--rarity regimes", fontsize=8)
    ax1.legend(frameon=False, fontsize=5.6, ncol=2, loc="upper left")

    l8 = int(np.where(lengths == 8)[0][0])
    passive = results["passive_fisher"][l8]
    natural = results["natural_fisher"][l8]
    cip = np.full_like(m, results["cip_fisher"][l8])
    ax2.plot(m, passive, "o-", ms=2.2, lw=1.0, label="passive")
    ax2.plot(m, natural, "s-", ms=2.2, lw=1.0, label="Natural-ID")
    ax2.plot(m, cip, "^-", ms=2.2, lw=1.0, label="CIP")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("library size $M$")
    ax2.set_ylabel("Gaussian Fisher information")
    ax2.set_title("weak-regime supervision law ($L=8$)", fontsize=8)
    ax2.legend(frameon=False, fontsize=5.6, loc="lower left")
    for ax, label in zip(axes, "ABC"):
        ax.text(-.15, 1.06, label, transform=ax.transAxes, fontsize=8, fontweight="bold")
        ax.tick_params(labelsize=6, length=2)
        ax.spines[["top", "right"]].set_visible(False)

    path = ROOT / "paper" / "figures" / "phase_regimes_exact_episode.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=.01)
    plt.close(fig)
    return path


def main() -> None:
    config = Config()
    out = ROOT / "results" / "processed" / config.run_id
    if out.exists():
        raise FileExistsError(f"immutable output exists: {out}")
    results = compute(config)
    figure = draw(results)
    out.mkdir(parents=True)
    np.savez_compressed(out / "phase_regimes.npz", **results)
    script = Path(__file__).resolve()
    manifest = {
        "run_id": config.run_id,
        "config": asdict(config),
        "script": str(script.relative_to(ROOT)),
        "script_sha256": sha256(script),
        "figure": str(figure.relative_to(ROOT)),
        "figure_sha256": sha256(figure),
        "score": "episode-level exact Gaussian log Bayes factor",
        "mixture": "P_M=(1-1/M)P0+(1/M)P1",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    l8 = int(np.where(results["context_lengths"] == 8)[0][0])
    print("L=8 exponent:", np.round(results["local_exponent"][l8], 4))
    print("saved", figure)


if __name__ == "__main__":
    main()
