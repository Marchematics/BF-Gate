"""Build Figure 1 from episode-level exact Gaussian Bayes factors.

The phase panels estimate

    G_{M,L} = E_{P_M}[p_M(S_1,S_2)^2 (mu_12-mu_1)^2]

by sampling separately from the distinct-task and common-task conditional
laws.  Every episode uses its realized responses in the exact Gaussian
marginal likelihood ratio.  In particular, this script never substitutes a
conditional mean of the log Bayes factor for the episode-level score.

The raw conditional batch summaries and all plotting values are saved with a
manifest so that the PDF can be regenerated without rerunning Monte Carlo.
"""

from __future__ import annotations

import argparse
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

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "src"
FIGURES = PROJECT / "paper" / "figures"
PROCESSED = PROJECT / "results" / "processed" / "figure1_exact_episode_v1"
sys.path.insert(0, str(SRC))

from icl_ess.shared_library import (  # noqa: E402
    gaussian_collision_log_bayes_factor,
    linear_gaussian_collision_covariances,
)


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 8,
        "figure.dpi": 200,
    }
)


@dataclass(frozen=True)
class PhaseConfig:
    seed: int = 20260729
    dimension: int = 8
    noise_sd: float = 0.5
    draws_per_relation: int = 50_000
    batch_size: int = 500
    library_sizes: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128, 256, 512)
    context_lengths: tuple[int, ...] = (2, 4, 6, 8, 12, 16, 24, 32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_sigmoid(logit: np.ndarray) -> np.ndarray:
    out = np.empty_like(logit, dtype=np.float64)
    positive = logit >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-logit[positive]))
    exp_x = np.exp(logit[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def mix_relation_conditionals(
    distinct: np.ndarray,
    common: np.ndarray,
    library_sizes: np.ndarray,
) -> np.ndarray:
    """Mix conditional expectations under the exact natural collision prior."""

    p_common = 1.0 / np.asarray(library_sizes, dtype=np.float64)
    return (1.0 - p_common) * distinct + p_common * common


def _posterior_and_log_marginal(
    x: np.ndarray, y: np.ndarray, prior_precision: float, noise_sd: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return posterior mean and exact log marginal for a batch.

    Shapes are ``x=(B,L,d)``, ``y=(B,L)``.  The prior covariance is
    ``I/prior_precision``.  The calculation uses the matrix determinant lemma
    and Woodbury identity in the d-dimensional latent space.
    """

    batch, length, dim = x.shape
    sigma2 = noise_sd**2
    xtx = np.einsum("bld,ble->bde", x, x, optimize=True)
    a = xtx / sigma2 + prior_precision * np.eye(dim)[None, :, :]
    b = np.einsum("bld,bl->bd", x, y, optimize=True) / sigma2
    mean = np.linalg.solve(a, b[..., None])[..., 0]
    sign, logdet_a = np.linalg.slogdet(a)
    if not np.all(sign > 0):
        raise FloatingPointError("posterior precision lost positive definiteness")
    logdet_v = -dim * math.log(prior_precision)
    logdet_c = length * math.log(sigma2) + logdet_v + logdet_a
    quad = (
        np.einsum("bl,bl->b", y, y, optimize=True) / sigma2
        - np.einsum("bd,bd->b", b, mean, optimize=True)
    )
    log_marginal = -0.5 * (
        length * math.log(2.0 * math.pi) + logdet_c + quad
    )
    return mean, log_marginal


def exact_episode_quantities(
    rng: np.random.Generator,
    batch_size: int,
    length: int,
    dimension: int,
    noise_sd: float,
    common_task: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw episodes and return exact ``(log kappa, Delta^2)``."""

    scale = 1.0 / math.sqrt(dimension)
    x1 = rng.standard_normal((batch_size, length, dimension)) * scale
    x2 = rng.standard_normal((batch_size, length, dimension)) * scale
    xq = rng.standard_normal((batch_size, dimension)) * scale
    w1 = rng.standard_normal((batch_size, dimension)) * scale
    if common_task:
        w2 = w1
    else:
        w2 = rng.standard_normal((batch_size, dimension)) * scale
    y1 = np.einsum("bld,bd->bl", x1, w1, optimize=True)
    y2 = np.einsum("bld,bd->bl", x2, w2, optimize=True)
    y1 += noise_sd * rng.standard_normal((batch_size, length))
    y2 += noise_sd * rng.standard_normal((batch_size, length))

    m1, logp1 = _posterior_and_log_marginal(x1, y1, dimension, noise_sd)
    _, logp2 = _posterior_and_log_marginal(x2, y2, dimension, noise_sd)
    x12 = np.concatenate((x1, x2), axis=1)
    y12 = np.concatenate((y1, y2), axis=1)
    m12, logp12 = _posterior_and_log_marginal(x12, y12, dimension, noise_sd)

    log_kappa = logp12 - logp1 - logp2
    delta = np.einsum("bd,bd->b", xq, m12 - m1, optimize=True)
    return log_kappa, delta**2


def verify_exact_log_bayes_factor() -> None:
    """Cross-check the batched marginal-likelihood implementation."""

    rng = np.random.default_rng(918273)
    dimension, length, noise_sd = 3, 4, 0.7
    scale = 1.0 / math.sqrt(dimension)
    for common_task in (False, True):
        # Reproduce the scalar calculation explicitly instead of relying on
        # the main sampler, so this checks the identity at the public API.
        for _ in range(8):
            x1 = rng.standard_normal((length, dimension)) * scale
            x2 = rng.standard_normal((length, dimension)) * scale
            w1 = rng.standard_normal(dimension) * scale
            w2 = w1 if common_task else rng.standard_normal(dimension) * scale
            y1 = x1 @ w1 + noise_sd * rng.standard_normal(length)
            y2 = x2 @ w2 + noise_sd * rng.standard_normal(length)
            _, lp1 = _posterior_and_log_marginal(
                x1[None, ...], y1[None, ...], dimension, noise_sd
            )
            _, lp2 = _posterior_and_log_marginal(
                x2[None, ...], y2[None, ...], dimension, noise_sd
            )
            _, lp12 = _posterior_and_log_marginal(
                np.concatenate((x1, x2))[None, ...],
                np.concatenate((y1, y2))[None, ...],
                dimension,
                noise_sd,
            )
            sigma_diff, sigma_same = linear_gaussian_collision_covariances(
                x1, x2, np.eye(dimension) / dimension, noise_sd
            )
            public_value = gaussian_collision_log_bayes_factor(
                np.concatenate((y1, y2)), sigma_diff, sigma_same
            )
            np.testing.assert_allclose(
                lp12[0] - lp1[0] - lp2[0],
                public_value,
                rtol=2e-11,
                atol=2e-11,
            )


def compute_phase(config: PhaseConfig) -> dict[str, np.ndarray]:
    """Estimate exact episode-level action energy and local exponents."""

    verify_exact_log_bayes_factor()
    rng = np.random.default_rng(config.seed)
    m_values = np.asarray(config.library_sizes, dtype=np.float64)
    l_values = np.asarray(config.context_lengths, dtype=np.int64)
    n_m, n_l = len(m_values), len(l_values)
    batch_count = math.ceil(config.draws_per_relation / config.batch_size)
    batch_energy = np.empty((n_l, 2, batch_count, n_m), dtype=np.float64)
    batch_passive_fisher = np.empty_like(batch_energy)
    batch_natural_fisher = np.empty_like(batch_energy)
    batch_cip_fisher = np.empty((n_l, 2, batch_count), dtype=np.float64)

    for li, length in enumerate(l_values):
        for relation in (0, 1):
            completed = 0
            for bi in range(batch_count):
                size = min(config.batch_size, config.draws_per_relation - completed)
                log_kappa, delta2 = exact_episode_quantities(
                    rng,
                    size,
                    int(length),
                    config.dimension,
                    config.noise_sd,
                    common_task=bool(relation),
                )
                logits = log_kappa[:, None] - np.log(m_values[None, :] - 1.0)
                posterior = _stable_sigmoid(logits)
                batch_energy[li, relation, bi] = np.mean(
                    posterior**2 * delta2[:, None], axis=0
                )
                batch_passive_fisher[li, relation, bi] = np.mean(
                    posterior**2 * (1.0 - posterior) ** 2 * delta2[:, None],
                    axis=0,
                )
                batch_natural_fisher[li, relation, bi] = np.mean(
                    posterior * (1.0 - posterior), axis=0
                )
                balanced_posterior = _stable_sigmoid(log_kappa)
                batch_cip_fisher[li, relation, bi] = np.mean(
                    balanced_posterior * (1.0 - balanced_posterior)
                )
                completed += size

    conditional = batch_energy.mean(axis=2)
    p_common = 1.0 / m_values
    energy = mix_relation_conditionals(
        conditional[:, 0, :], conditional[:, 1, :], m_values
    )
    exponent = -np.gradient(np.log(energy), np.log(m_values), axis=1)

    # Batch-level standard errors preserve the exact mixture weights.
    mixed_batches = (
        (1.0 - p_common)[None, None, :] * batch_energy[:, 0, :, :]
        + p_common[None, None, :] * batch_energy[:, 1, :, :]
    )
    energy_se = mixed_batches.std(axis=1, ddof=1) / math.sqrt(batch_count)
    passive_fisher = (
        (1.0 - p_common)[None, :] * batch_passive_fisher[:, 0].mean(axis=1)
        + p_common[None, :] * batch_passive_fisher[:, 1].mean(axis=1)
    )
    natural_fisher = (
        (1.0 - p_common)[None, :] * batch_natural_fisher[:, 0].mean(axis=1)
        + p_common[None, :] * batch_natural_fisher[:, 1].mean(axis=1)
    )
    cip_fisher = 0.5 * (
        batch_cip_fisher[:, 0].mean(axis=1)
        + batch_cip_fisher[:, 1].mean(axis=1)
    )
    return {
        "library_sizes": m_values,
        "context_lengths": l_values,
        "conditional_energy": conditional,
        "action_energy": energy,
        "action_energy_se": energy_se,
        "local_exponent": exponent,
        "batch_energy": batch_energy,
        "passive_fisher": passive_fisher,
        "natural_fisher": natural_fisher,
        "cip_fisher": cip_fisher,
        "batch_passive_fisher": batch_passive_fisher,
        "batch_natural_fisher": batch_natural_fisher,
        "batch_cip_fisher": batch_cip_fisher,
    }


def _panel_label(ax: plt.Axes, label: str, title: str) -> None:
    ax.text(
        -0.18,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=7.2,
        fontweight="bold",
        va="bottom",
    )
    ax.set_title(title, fontsize=6.8, pad=2, fontweight="bold")


def make_unified_figure1(results: dict[str, np.ndarray]) -> Path:
    m_values = results["library_sizes"]
    l_values = results["context_lengths"]
    energy = results["action_energy"]
    exponent = results["local_exponent"]

    fig = plt.figure(figsize=(7.0, 4.45))
    grid = fig.add_gridspec(
        3,
        3,
        width_ratios=[1.14, 2.12, 1.14],
        left=0.055,
        right=0.985,
        bottom=0.12,
        top=0.91,
        wspace=0.40,
        hspace=0.68,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[2, 0])
    center = fig.add_subplot(grid[:, 1])
    ax_d = fig.add_subplot(grid[0, 2])
    ax_e = fig.add_subplot(grid[1, 2])
    ax_f = fig.add_subplot(grid[2, 2])

    image = center.pcolormesh(
        np.arange(len(m_values) + 1) - 0.5,
        np.arange(len(l_values) + 1) - 0.5,
        np.clip(exponent, 0.8, 2.2),
        cmap="RdYlBu_r",
        shading="flat",
        vmin=0.8,
        vmax=2.2,
    )
    center.set_xticks(range(len(m_values)))
    center.set_xticklabels(m_values.astype(int), rotation=45, fontsize=5)
    center.set_yticks(range(len(l_values)))
    center.set_yticklabels(l_values.astype(int), fontsize=5)
    center.set_xlabel("library size $M$", fontsize=7, labelpad=1)
    center.set_ylabel("context length $L$", fontsize=7, labelpad=1)
    center.set_title(
        r"exact-episode action exponent  $-\partial\log G_M/\partial\log M$",
        fontsize=7.7,
        fontweight="bold",
        pad=3,
    )
    center.axhline(np.where(l_values == 8)[0][0] - 0.5, color="#00bfc4", lw=1.8)
    colorbar = fig.colorbar(image, ax=center, fraction=0.05, pad=0.035)
    colorbar.set_ticks([1, 1.5, 2])
    colorbar.ax.tick_params(labelsize=5, pad=1)

    blue, orange, green = "#2b6cb0", "#dd6b20", "#2f855a"
    purple, gray = "#6b46c1", "#5f6368"
    for axis in (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f):
        axis.tick_params(labelsize=5, length=2, pad=1)
        axis.spines[["top", "right"]].set_visible(False)

    for length, color in ((4, orange), (8, blue), (16, green)):
        li = int(np.where(l_values == length)[0][0])
        ax_a.plot(
            m_values,
            exponent[li],
            marker="o",
            ms=2.2,
            lw=1.1,
            color=color,
            label=f"$L={length}$",
        )
    ax_a.set_xscale("log", base=2)
    ax_a.set_ylim(0.75, 2.25)
    ax_a.set_yticks([1, 1.5, 2])
    ax_a.set_xlabel("$M$", fontsize=6)
    ax_a.set_ylabel("local exponent", fontsize=6)
    ax_a.legend(
        fontsize=4.7,
        frameon=False,
        ncol=3,
        loc="lower left",
        handlelength=1.0,
        columnspacing=0.5,
    )
    _panel_label(ax_a, "A", "diversity slices")

    for m_value, color in ((2, orange), (32, blue), (512, green)):
        mi = int(np.where(m_values == m_value)[0][0])
        ax_b.plot(
            l_values,
            exponent[:, mi],
            marker="o",
            ms=2.2,
            lw=1.1,
            color=color,
            label=f"$M={m_value}$",
        )
    ax_b.set_xscale("log", base=2)
    ax_b.set_ylim(0.75, 2.25)
    ax_b.set_yticks([1, 1.5, 2])
    ax_b.set_xlabel("$L$", fontsize=6)
    ax_b.set_ylabel("local exponent", fontsize=6)
    ax_b.legend(
        fontsize=4.7,
        frameon=False,
        ncol=3,
        loc="lower left",
        handlelength=1.0,
        columnspacing=0.4,
    )
    _panel_label(ax_b, "B", "context slices")

    hierarchy_m = np.array([2, 4, 8, 16, 32, 64, 128], dtype=float)
    ax_c.plot(hierarchy_m, (hierarchy_m / 2) ** 2, color=blue, lw=1.4, label="P: $M^2$")
    ax_c.plot(hierarchy_m, hierarchy_m / 2, color=orange, lw=1.4, label="N: $M$")
    ax_c.plot(hierarchy_m, np.ones_like(hierarchy_m), color=green, lw=1.4, label="CIP: $1$")
    ax_c.set_xscale("log", base=2)
    ax_c.set_yscale("log", base=2)
    ax_c.set_xticks([2, 8, 32, 128])
    ax_c.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_c.set_yticks([1, 16, 256, 4096])
    ax_c.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_c.set_xlabel("$M$", fontsize=6)
    ax_c.set_ylabel("relative samples", fontsize=6)
    ax_c.legend(fontsize=4.5, frameon=False, loc="upper left", handlelength=1.0)
    _panel_label(ax_c, "C", "Fisher-information law")

    # Valid frozen P6 comparison on the same balanced Gaussian evaluation.
    ax_d.bar(
        [0, 1],
        [0.894916, 0.944162],
        color=[purple, gray],
        width=0.62,
    )
    ax_d.set_xticks([0, 1], ["learned\ngate", "exact\nBF"])
    ax_d.set_ylim(0.80, 1.0)
    ax_d.set_ylabel("collision AUC", fontsize=6)
    ax_d.text(
        0.5,
        0.815,
        r"Pearson $=0.842$",
        fontsize=4.8,
        ha="center",
        color="#333333",
    )
    _panel_label(ax_d, "D", "learned versus exact evidence")

    deployment_m = np.array([2, 10, 112], dtype=float)
    gap = np.array([85.4, 56.0, 15.8])
    ax_e.plot(deployment_m, gap, marker="o", ms=3.2, color=purple, lw=1.5)
    ax_e.set_xscale("log")
    ax_e.set_xticks(deployment_m, ["2", "10", "112"])
    ax_e.set_ylim(0, 100)
    ax_e.set_xlabel("deployment $M$", fontsize=6)
    ax_e.set_ylabel("gap closed (%)", fontsize=6)
    _panel_label(ax_e, "E", "prior-corrected transfer")

    gamma = np.array([1.00, 1.46, 1.58])
    ax_f.plot(deployment_m, gamma, marker="o", ms=3.2, color="#8b5a2b", lw=1.5)
    ax_f.set_xscale("log")
    ax_f.set_xticks(deployment_m, ["2", "10", "112"])
    ax_f.set_ylim(0.9, 1.7)
    ax_f.set_xlabel("deployment $M$", fontsize=6)
    ax_f.set_ylabel(r"$\Gamma_M$", fontsize=6)
    _panel_label(ax_f, "F", "deployment mismatch")

    FIGURES.mkdir(parents=True, exist_ok=True)
    output = FIGURES / "unified_figure1.pdf"
    fig.savefig(output, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return output


def save_results(config: PhaseConfig, results: dict[str, np.ndarray], figure: Path) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED / "phase_exact_episode.npz", **results)
    summary_rows = []
    for li, length in enumerate(results["context_lengths"]):
        for mi, library_size in enumerate(results["library_sizes"]):
            summary_rows.append(
                (
                    int(length),
                    int(library_size),
                    results["conditional_energy"][li, 0, mi],
                    results["conditional_energy"][li, 1, mi],
                    results["action_energy"][li, mi],
                    results["action_energy_se"][li, mi],
                    results["local_exponent"][li, mi],
                    results["passive_fisher"][li, mi],
                    results["natural_fisher"][li, mi],
                    results["cip_fisher"][li],
                )
            )
    np.savetxt(
        PROCESSED / "phase_exact_episode.csv",
        np.asarray(summary_rows),
        delimiter=",",
        header=(
            "context_length,library_size,energy_distinct,energy_common,"
            "action_energy,action_energy_se,local_exponent,passive_fisher,"
            "natural_fisher,cip_fisher"
        ),
        comments="",
    )
    script_path = Path(__file__).resolve()
    manifest = {
        "run_id": "figure1_exact_episode_v1",
        "config": asdict(config),
        "score_definition": (
            "episode-level log p(y1,y2|x1,x2,C=1) - "
            "log p(y1|x1) - log p(y2|x2)"
        ),
        "mixture_definition": "P_M=(1-1/M)P0+(1/M)P1",
        "action_definition": "p_M^2*(mu12-mu1)^2",
        "script": str(script_path.relative_to(PROJECT)),
        "script_sha256": _sha256(script_path),
        "figure": str(figure.relative_to(PROJECT)),
        "figure_sha256": _sha256(figure),
    }
    (PROCESSED / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--reuse", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PhaseConfig(
        seed=args.seed,
        draws_per_relation=args.draws,
        batch_size=args.batch_size,
    )
    cached = PROCESSED / "phase_exact_episode.npz"
    if args.reuse:
        if not cached.exists():
            raise FileNotFoundError(f"missing cached phase results: {cached}")
        with np.load(cached) as data:
            results = {key: data[key] for key in data.files}
    else:
        results = compute_phase(config)
    figure = make_unified_figure1(results)
    save_results(config, results, figure)
    l8 = int(np.where(results["context_lengths"] == 8)[0][0])
    print(f"saved {figure}")
    print("L=8 local exponents:", np.round(results["local_exponent"][l8], 4))


if __name__ == "__main__":
    main()
