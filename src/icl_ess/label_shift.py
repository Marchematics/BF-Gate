"""Binary label-shift calibration and prior-estimation utilities."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


Array = np.ndarray


def fit_balanced_platt_map(score: Array, label: Array) -> tuple[float, float]:
    """Fit an affine balanced-prior logit ``s -> slope*s + intercept``."""

    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=int)
    if score.ndim != 1 or label.shape != score.shape:
        raise ValueError("score and label must be equal-length vectors")
    if set(np.unique(label)) != {0, 1}:
        raise ValueError("both binary classes are required")
    model = LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")
    model.fit(score[:, None], label)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def apply_platt_map(score: Array, slope: float, intercept: float) -> Array:
    """Return a calibrated balanced-prior evidence logit."""

    return slope * np.asarray(score, dtype=float) + intercept


def posterior_from_evidence(evidence: Array, prior: float) -> Array:
    """Apply binary prior-odds correction to balanced evidence."""

    if not 0.0 < prior < 1.0:
        raise ValueError("prior must lie in (0,1)")
    return expit(np.asarray(evidence, dtype=float) + logit(prior))


def soft_bbse_prior(
    target_balanced_posterior: Array,
    validation_balanced_posterior: Array,
    validation_label: Array,
    *,
    clip: tuple[float, float] = (1e-4, 1.0 - 1e-4),
) -> float:
    """Estimate target class prior by soft black-box shift estimation.

    For a scalar black-box statistic ``g(x)``, label shift implies
    ``E_t[g] = pi_t E[g|Y=1] + (1-pi_t) E[g|Y=0]``.  Solving this binary
    moment equation yields the estimator below.
    """

    target = np.asarray(target_balanced_posterior, dtype=float)
    validation = np.asarray(validation_balanced_posterior, dtype=float)
    label = np.asarray(validation_label, dtype=int)
    if target.ndim != 1 or validation.ndim != 1 or label.shape != validation.shape:
        raise ValueError("BBSE inputs must be vectors with matching validation shapes")
    conditional_one = float(np.mean(validation[label == 1]))
    conditional_zero = float(np.mean(validation[label == 0]))
    denominator = conditional_one - conditional_zero
    if abs(denominator) < 1e-8:
        raise ValueError("black-box moment is not label-informative")
    estimate = (float(np.mean(target)) - conditional_zero) / denominator
    return float(np.clip(estimate, *clip))


def mixture_mle_prior(
    target_balanced_posterior: Array,
    *,
    initial: float = 0.5,
    clip: tuple[float, float] = (1e-4, 1.0 - 1e-4),
    tolerance: float = 1e-10,
    max_iter: int = 10_000,
) -> float:
    """Estimate the target prior with the standard label-shift EM update."""

    posterior = np.asarray(target_balanced_posterior, dtype=float)
    if posterior.ndim != 1 or posterior.size == 0:
        raise ValueError("target posterior must be a nonempty vector")
    posterior = np.clip(posterior, 1e-8, 1.0 - 1e-8)
    prior = float(np.clip(initial, *clip))
    for _ in range(max_iter):
        numerator = prior * posterior
        responsibility = numerator / (
            numerator + (1.0 - prior) * (1.0 - posterior)
        )
        updated = float(np.clip(np.mean(responsibility), *clip))
        if abs(updated - prior) <= tolerance:
            return updated
        prior = updated
    return prior
