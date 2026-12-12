"""Compute payoff-weighted collision recognition for the Gaussian phase grid."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from make_phase_regime_figure import Config, exact_episode_quantities  # noqa: E402

PHASE = ROOT / "results" / "processed" / "phase_regimes_exact_episode_v1" / "phase_regimes.npz"
OUT = ROOT / "results" / "processed" / "phase_weighted_recognition_v1"


def compute() -> Path:
    if OUT.exists():
        raise FileExistsError(f"output already exists: {OUT}")
    config = Config()
    phase = np.load(PHASE)
    action = phase["action_energy"]
    m = phase["library_sizes"]
    lengths = phase["context_lengths"]
    rng = np.random.default_rng(config.seed)
    batches = math.ceil(config.draws_per_relation / config.batch_size)
    common_delta2_batches = np.empty((len(lengths), batches), dtype=np.float64)

    for li, length in enumerate(lengths):
        # Advance through the distinct-task stream used before the common-task
        # stream in the phase calculation so that the common draws align.
        completed = 0
        for _ in range(batches):
            size = min(config.batch_size, config.draws_per_relation - completed)
            exact_episode_quantities(
                rng,
                size,
                int(length),
                config.dimension,
                config.noise_sd,
                common_task=False,
            )
            completed += size
        completed = 0
        for bi in range(batches):
            size = min(config.batch_size, config.draws_per_relation - completed)
            _, delta2 = exact_episode_quantities(
                rng,
                size,
                int(length),
                config.dimension,
                config.noise_sd,
                common_task=True,
            )
            common_delta2_batches[li, bi] = np.mean(delta2)
            completed += size

    common_payoff = common_delta2_batches.mean(axis=1)
    weighted_recognition = m[None, :] * action / common_payoff[:, None]
    if np.any(weighted_recognition < 0) or np.any(weighted_recognition > 1.01):
        raise ValueError("weighted recognition fell outside its probability range")
    OUT.mkdir(parents=True)
    path = OUT / "weighted_recognition.npz"
    np.savez_compressed(
        path,
        library_sizes=m,
        context_lengths=lengths,
        common_payoff=common_payoff,
        weighted_recognition=weighted_recognition,
        batch_common_payoff=common_delta2_batches,
    )
    return path


if __name__ == "__main__":
    print(compute())
