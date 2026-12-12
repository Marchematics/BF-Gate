"""Shared confirmatory calibration and hierarchical-bootstrap utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as values:
        return {name: values[name] for name in values.files}


def binary_nll(probability: np.ndarray, label: np.ndarray) -> float:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-12, 1.0 - 1e-12)
    label = np.asarray(label, dtype=float)
    return float(
        -np.mean(
            label * np.log(probability)
            + (1.0 - label) * np.log1p(-probability)
        )
    )


def expected_calibration_error(
    probability: np.ndarray, label: np.ndarray, *, bins: int
) -> float:
    rows = reliability_rows(probability, label, bins=bins)
    return float(
        sum(row["fraction"] * abs(row["mean_probability"] - row["frequency"]) for row in rows)
    )


def reliability_rows(
    probability: np.ndarray, label: np.ndarray, *, bins: int
) -> list[dict[str, float | int]]:
    probability = np.asarray(probability, dtype=float)
    label = np.asarray(label, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.clip(
        np.searchsorted(edges, probability, side="right") - 1, 0, bins - 1
    )
    rows: list[dict[str, float | int]] = []
    for index in range(bins):
        mask = indices == index
        if np.any(mask):
            rows.append(
                {
                    "bin": index,
                    "lower": float(edges[index]),
                    "upper": float(edges[index + 1]),
                    "n": int(mask.sum()),
                    "fraction": float(mask.mean()),
                    "mean_probability": float(probability[mask].mean()),
                    "frequency": float(label[mask].mean()),
                }
            )
    return rows


def calibration_slope_intercept(
    score: np.ndarray, label: np.ndarray
) -> tuple[float, float]:
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    model.fit(np.asarray(score).reshape(-1, 1), np.asarray(label, dtype=int))
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def linear_slope_intercept(
    predictor: np.ndarray, response: np.ndarray
) -> tuple[float, float]:
    design = np.column_stack([np.asarray(predictor, dtype=float), np.ones(len(predictor))])
    slope, intercept = np.linalg.lstsq(
        design, np.asarray(response, dtype=float), rcond=None
    )[0]
    return float(slope), float(intercept)


def sigmoid(score: np.ndarray) -> np.ndarray:
    return expit(np.asarray(score, dtype=float))


def hierarchical_bootstrap(
    cells: dict[tuple[int, str], dict[str, np.ndarray]],
    *,
    seeds: list[int],
    levels: list[str],
    libraries: int,
    examples_per_library: int,
    draws: int,
    random_seed: int,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Resample seeds, libraries, and episodes for paired metric vectors."""

    first = cells[seeds[0], levels[0]]
    names = list(first)
    if not names:
        raise ValueError("at least one bootstrap metric is required")
    expected = libraries * examples_per_library
    point_sums = {name: 0.0 for name in names}
    point_count = 0
    reshaped: dict[tuple[int, str], np.ndarray] = {}
    for seed in seeds:
        for level in levels:
            current = cells[seed, level]
            if list(current) != names:
                raise ValueError("bootstrap metric names are inconsistent")
            matrix = np.column_stack([np.asarray(current[name]) for name in names])
            if matrix.shape != (expected, len(names)):
                raise ValueError("bootstrap cell has the wrong shape")
            reshaped[seed, level] = matrix.reshape(
                libraries, examples_per_library, len(names)
            )
            for index, name in enumerate(names):
                point_sums[name] += float(matrix[:, index].sum())
            point_count += expected
    points = {name: value / point_count for name, value in point_sums.items()}
    samples = {name: np.empty(draws, dtype=float) for name in names}
    rng = np.random.default_rng(random_seed)
    for draw in range(draws):
        selected_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        total = np.zeros(len(names), dtype=float)
        count = 0
        for seed_value in selected_seeds:
            for level in levels:
                matrix = reshaped[int(seed_value), level]
                library_indices = rng.integers(0, libraries, size=libraries)
                episode_indices = rng.integers(
                    0,
                    examples_per_library,
                    size=(libraries, examples_per_library),
                )
                selected = matrix[library_indices]
                sampled = np.take_along_axis(
                    selected,
                    episode_indices[..., None],
                    axis=1,
                )
                total += sampled.sum(axis=(0, 1))
                count += libraries * examples_per_library
        estimate = total / count
        for index, name in enumerate(names):
            samples[name][draw] = estimate[index]
    return points, samples


def interval(values: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))
