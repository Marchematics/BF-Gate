"""General finite-task planted-particle identities.

The functions in this module are distribution-free consequences of the
fixed-context model ``P << Q`` with density ratio ``r=dP/dQ``. They keep the
planted finite-task particle law distinct from external iid quadrature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def planted_chi_square_distance(rho: float, m: int) -> float:
    """Return ``chi^2(P_pl || Q^M)`` for a fixed context."""

    if m < 1:
        raise ValueError("m must be positive")
    if rho < 1.0:
        raise ValueError("rho=Q[r^2] must be at least one")
    return (rho - 1.0) / float(m)


def planted_renyi2_distance(rho: float, m: int) -> float:
    """Return ``D_2(P_pl || Q^M)`` from the exact chi-square identity."""

    return float(np.log1p(planted_chi_square_distance(rho, m)))


def planted_total_variation_upper_bound(rho: float, m: int) -> float:
    """Return the Cauchy--Schwarz total-variation transfer bound."""

    return 0.5 * float(np.sqrt(planted_chi_square_distance(rho, m)))


def normalized_weights(weights: np.ndarray) -> np.ndarray:
    """Normalize nonnegative finite-library likelihood-ratio weights."""

    values = np.asarray(weights, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("weights must be a nonempty one-dimensional array")
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0.0 or np.any(values < 0.0):
        raise ValueError("weights must be nonnegative with a finite positive sum")
    return values / total


def empirical_ess(weights: np.ndarray) -> float:
    """Return the usual normalized-weight ESS for a finite library."""

    alpha = normalized_weights(weights)
    return float(1.0 / np.square(alpha).sum())


def posterior_sampling_success(weights: np.ndarray) -> float:
    """Return conditional task-recovery probability of posterior sampling."""

    alpha = normalized_weights(weights)
    return float(np.square(alpha).sum())


@dataclass(frozen=True)
class RatioMoments:
    """Moments that determine the second-order external/planted expansions."""

    a: float
    b: float
    c: float
    d: float

    def __post_init__(self) -> None:
        if self.a < 0.0 or self.b < 0.0:
            raise ValueError("a and b must be nonnegative")

    @property
    def planted_mse_second_order(self) -> float:
        return self.a * self.b + 2.0 * self.c**2 - self.d

    @property
    def external_mse_second_order(self) -> float:
        return 3.0 * self.a * self.b + 6.0 * self.c**2 - 2.0 * self.d

    @property
    def external_minus_planted_second_order(self) -> float:
        return 2.0 * self.a * self.b + 4.0 * self.c**2 - self.d


def ratio_moments(r: np.ndarray, h: np.ndarray, q: np.ndarray) -> RatioMoments:
    """Compute ``a,b,c,d`` from a finite-support proposal distribution."""

    ratio = np.asarray(r, dtype=float)
    observable = np.asarray(h, dtype=float)
    proposal = np.asarray(q, dtype=float)
    if ratio.shape != observable.shape or ratio.shape != proposal.shape:
        raise ValueError("r, h, and q must have equal shapes")
    if np.any(proposal < 0.0) or not np.isclose(proposal.sum(), 1.0):
        raise ValueError("q must be a probability vector")
    if not np.isclose(np.dot(proposal, ratio), 1.0):
        raise ValueError("r must have Q-mean one")
    mu = float(np.dot(proposal, ratio * observable))
    u = ratio * (observable - mu)
    v = ratio - 1.0
    return RatioMoments(
        a=float(np.dot(proposal, u**2)),
        b=float(np.dot(proposal, v**2)),
        c=float(np.dot(proposal, u * v)),
        d=float(np.dot(proposal, u**2 * v)),
    )
