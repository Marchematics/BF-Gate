"""Exact posterior laws for a finite task library reused across contexts.

The objects here integrate over the latent library and task indices.  They do
not assume that contexts are conditionally independent after the library is
integrated out.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache
from math import exp, factorial, lgamma, log

import numpy as np


Partition = tuple[tuple[int, ...], ...]


def log_falling_factorial(m: int, k: int) -> float:
    """Return ``log((m)_k)`` and ``-inf`` when ``k > m``."""

    if m < 0 or k < 0:
        raise ValueError("m and k must be nonnegative")
    if k > m:
        return float("-inf")
    return float(lgamma(m + 1.0) - lgamma(m - k + 1.0))


def set_partitions(n: int) -> Iterator[Partition]:
    """Yield all set partitions of ``range(n)`` in a deterministic order."""

    if n < 0:
        raise ValueError("n must be nonnegative")
    if n == 0:
        yield ()
        return

    def extend(next_item: int, partition: list[list[int]]) -> Iterator[Partition]:
        if next_item == n:
            yield tuple(tuple(block) for block in partition)
            return
        for block in partition:
            block.append(next_item)
            yield from extend(next_item + 1, partition)
            block.pop()
        partition.append([next_item])
        yield from extend(next_item + 1, partition)
        partition.pop()

    yield from extend(1, [[0]])


def falling_factorial(m: int, k: int) -> int:
    """Return ``(m)_k``; it is zero when more labels than tasks are required."""

    if m < 0 or k < 0:
        raise ValueError("m and k must be nonnegative")
    if k > m:
        return 0
    return factorial(m) // factorial(m - k)


def partition_normalizer(m: int, overlaps: dict[tuple[int, ...], float], t: int) -> float:
    """Compute ``E_Q^M prod_t bar r_t`` from exact block overlaps.

    ``overlaps[B]`` must equal ``Q[prod_{t in B} r_t]`` for the sorted,
    zero-indexed block ``B``.  Singleton overlaps are normally one.
    """

    if m < 1 or t < 0:
        raise ValueError("m must be positive and t must be nonnegative")
    total = 0.0
    for partition in set_partitions(t):
        value = float(falling_factorial(m, len(partition)))
        for block in partition:
            value *= float(overlaps[block])
        total += value
    return total / float(m**t)


def posterior_partition_weights(
    m: int, overlaps: dict[tuple[int, ...], float], t: int
) -> dict[Partition, float]:
    """Return the exact posterior mass of every equality partition of ``J``."""

    unnormalized: dict[Partition, float] = {}
    for partition in set_partitions(t):
        value = float(falling_factorial(m, len(partition)))
        for block in partition:
            value *= float(overlaps[block])
        unnormalized[partition] = value
    normalizer = sum(unnormalized.values())
    if not np.isfinite(normalizer) or normalizer <= 0.0:
        raise ValueError("partition weights must have a finite positive sum")
    return {partition: value / normalizer for partition, value in unnormalized.items()}


def collision_expansion(m: int, overlaps: dict[tuple[int, ...], float], t: int) -> tuple[float, float, float]:
    """Decompose posterior collision odds into pair and higher terms.

    Returns ``(pair_odds, higher_odds, collision_probability)`` relative to
    the all-singleton partition.  ``higher_odds`` includes every collision
    partition other than one pair and otherwise singleton blocks.  This exact
    decomposition is the safe starting point for any sparse-collision limit.
    """

    if m < t:
        raise ValueError("m must be at least t so the all-singleton baseline exists")
    baseline = float(falling_factorial(m, t))
    pair_odds = 0.0
    higher_odds = 0.0
    for partition in set_partitions(t):
        if len(partition) == t:
            continue
        value = float(falling_factorial(m, len(partition)))
        for block in partition:
            value *= float(overlaps[block])
        relative = value / baseline
        block_sizes = sorted(len(block) for block in partition)
        if block_sizes == [1] * (t - 2) + [2]:
            pair_odds += relative
        else:
            higher_odds += relative
    collision = (pair_odds + higher_odds) / (1.0 + pair_odds + higher_odds)
    return float(pair_odds), float(higher_odds), float(collision)


def partition_numerator_dp(m: int, overlap_for_block: Callable[[tuple[int, ...]], float], t: int) -> float:
    """Compute ``sum_pi (m)_|pi| prod_B kappa_B`` via exact subset DP."""

    if m < 1 or t < 0:
        raise ValueError("m must be positive and t must be nonnegative")

    @lru_cache(maxsize=None)
    def recurse(remaining: tuple[int, ...], available: int) -> float:
        if not remaining:
            return 1.0
        if available == 0:
            return 0.0
        anchor, tail = remaining[0], remaining[1:]
        total = 0.0
        for mask in range(1 << len(tail)):
            block = (anchor,) + tuple(tail[index] for index in range(len(tail)) if mask & (1 << index))
            residual = tuple(tail[index] for index in range(len(tail)) if not mask & (1 << index))
            total += available * float(overlap_for_block(block)) * recurse(residual, available - 1)
        return total

    return float(recurse(tuple(range(t)), m))


def _logaddexp_terms(terms: Sequence[float]) -> float:
    """Stable log-sum-exp for a nonempty sequence of scalar terms."""

    if not terms:
        return float("-inf")
    return float(np.logaddexp.reduce(np.asarray(terms, dtype=float)))


def partition_log_normalizer_dp(
    m: int,
    log_overlap_for_block: Callable[[tuple[int, ...]], float],
    t: int,
) -> float:
    """Compute the log partition numerator with the exact subset recurrence.

    The returned value is

    ``log sum_pi (m)_|pi| exp(sum_{B in pi} s(B))``,

    where ``s(B)`` is supplied by ``log_overlap_for_block``.  It applies both
    to exact log overlaps and to learned block scores.  Anchoring every new
    block at the smallest remaining context avoids Bell-number enumeration;
    the recurrence costs ``O(3**t)`` time and ``O(m * 2**t)`` states.
    """

    if m < 1 or t < 0:
        raise ValueError("m must be positive and t must be nonnegative")

    @lru_cache(maxsize=None)
    def recurse(remaining: tuple[int, ...], available: int) -> float:
        if not remaining:
            return 0.0
        if available == 0:
            return float("-inf")
        anchor, tail = remaining[0], remaining[1:]
        terms: list[float] = []
        for mask in range(1 << len(tail)):
            block = (anchor,) + tuple(
                tail[index]
                for index in range(len(tail))
                if mask & (1 << index)
            )
            residual = tuple(
                tail[index]
                for index in range(len(tail))
                if not mask & (1 << index)
            )
            continuation = recurse(residual, available - 1)
            score = float(log_overlap_for_block(block))
            terms.append(log(available) + score + continuation)
        return _logaddexp_terms(terms)

    return float(recurse(tuple(range(t)), m))


def partition_block_marginals_dp(
    m: int,
    log_overlap_for_block: Callable[[tuple[int, ...]], float],
    t: int,
    *,
    anchor: int = 0,
) -> dict[tuple[int, ...], float]:
    """Return posterior probabilities for the exact block containing an anchor.

    For every block ``B`` containing ``anchor``, the function returns
    ``P(B_pi(anchor) = B | S)``.  If ``Z_m(A)`` denotes the partition sum on
    contexts ``A`` with ``m`` available task labels, then the unnormalized
    mass is ``m * exp(s(B)) * Z_{m-1}(A \\ B)``.  The probabilities therefore
    sum to one and directly support posterior query routing without storing
    all Bell-number-many partitions.
    """

    if m < 1 or t < 1:
        raise ValueError("m and t must be positive")
    if anchor < 0 or anchor >= t:
        raise ValueError("anchor must index one of the contexts")

    @lru_cache(maxsize=None)
    def recurse(remaining: tuple[int, ...], available: int) -> float:
        if not remaining:
            return 0.0
        if available == 0:
            return float("-inf")
        first, tail = remaining[0], remaining[1:]
        terms: list[float] = []
        for mask in range(1 << len(tail)):
            block = (first,) + tuple(
                tail[index]
                for index in range(len(tail))
                if mask & (1 << index)
            )
            residual = tuple(
                tail[index]
                for index in range(len(tail))
                if not mask & (1 << index)
            )
            terms.append(
                log(available)
                + float(log_overlap_for_block(block))
                + recurse(residual, available - 1)
            )
        return _logaddexp_terms(terms)

    full = tuple(range(t))
    log_normalizer = recurse(full, m)
    others = tuple(index for index in full if index != anchor)
    log_probabilities: dict[tuple[int, ...], float] = {}
    for mask in range(1 << len(others)):
        block = tuple(
            sorted(
                (anchor,)
                + tuple(
                    others[index]
                    for index in range(len(others))
                    if mask & (1 << index)
                )
            )
        )
        block_set = set(block)
        residual = tuple(index for index in full if index not in block_set)
        log_probabilities[block] = (
            log(m)
            + float(log_overlap_for_block(block))
            + recurse(residual, m - 1)
            - log_normalizer
        )

    probabilities = {
        block: float(np.exp(log_probability))
        for block, log_probability in log_probabilities.items()
    }
    total = sum(probabilities.values())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("block marginals must have a finite positive sum")
    # Renormalize only to remove accumulated floating-point error.
    return {block: probability / total for block, probability in probabilities.items()}


def partition_routed_mean_dp(
    m: int,
    log_overlap_for_block: Callable[[tuple[int, ...]], float],
    mean_for_block: Callable[[tuple[int, ...]], float],
    t: int,
    *,
    anchor: int = 0,
) -> float:
    """Average the anchor-task block expert under the partition posterior."""

    marginals = partition_block_marginals_dp(
        m, log_overlap_for_block, t, anchor=anchor
    )
    return float(
        sum(
            probability * float(mean_for_block(block))
            for block, probability in marginals.items()
        )
    )


def partition_log_probability(
    partition: Partition,
    m: int,
    log_overlap_for_block: Callable[[tuple[int, ...]], float],
    t: int,
) -> float:
    """Return the normalized log mass of one canonical set partition."""

    flattened = sorted(index for block in partition for index in block)
    if flattened != list(range(t)) or any(tuple(sorted(block)) != block for block in partition):
        raise ValueError("partition must contain each context exactly once in sorted blocks")
    log_weight = log_falling_factorial(m, len(partition)) + sum(
        float(log_overlap_for_block(block)) for block in partition
    )
    return float(log_weight - partition_log_normalizer_dp(m, log_overlap_for_block, t))


def pairwise_collision_probability(m: int, kappa12: float) -> float:
    """Return ``P(J_1=J_2 | S_1,S_2)`` exactly."""

    if m < 1 or kappa12 < 0.0 or not np.isfinite(kappa12):
        raise ValueError("m must be positive and kappa12 finite nonnegative")
    return float(kappa12 / (m - 1.0 + kappa12))


def pairwise_collision_logit(m: int, kappa12: float) -> float:
    """Return the collision log-odds; only defined for positive overlap."""

    if m < 2 or kappa12 <= 0.0:
        raise ValueError("m must be at least two and kappa12 positive")
    return log(kappa12) - log(m - 1.0)


def sigmoid(value: float) -> float:
    """Numerically stable logistic function."""

    if value >= 0:
        return float(1.0 / (1.0 + exp(-value)))
    exp_value = exp(value)
    return float(exp_value / (1.0 + exp_value))


def pairwise_borrowed_mean(mu1: float, mu12: float, m: int, kappa12: float) -> float:
    """Posterior mean for the task behind context 1 after observing context 2."""

    p_same = pairwise_collision_probability(m, kappa12)
    return float((1.0 - p_same) * mu1 + p_same * mu12)


def gaussian_log_overlap(
    m1: np.ndarray,
    v1: np.ndarray,
    m2: np.ndarray,
    v2: np.ndarray,
    v0: np.ndarray,
) -> float:
    """Compute ``log int p1(w) p2(w) / q(w) dw`` for Gaussian posteriors.

    The covariance matrices must be positive definite and
    ``V1^-1 + V2^-1 - V0^-1`` positive definite.  The latter is exactly the
    integrability condition for this overlap.
    """

    m1, m2 = np.asarray(m1, dtype=float), np.asarray(m2, dtype=float)
    v1, v2, v0 = (np.asarray(value, dtype=float) for value in (v1, v2, v0))
    if m1.ndim != 1 or m2.shape != m1.shape:
        raise ValueError("means must be one-dimensional and have equal shape")
    if v0.shape != v1.shape or v2.shape != v1.shape or v1.shape != (m1.size, m1.size):
        raise ValueError("covariances must match mean dimension")
    inv0, inv1, inv2 = np.linalg.inv(v0), np.linalg.inv(v1), np.linalg.inv(v2)
    a = inv1 + inv2 - inv0
    sign_a, logdet_a = np.linalg.slogdet(a)
    signs = [np.linalg.slogdet(value) for value in (v0, v1, v2)]
    if sign_a <= 0 or any(sign <= 0 for sign, _ in signs):
        raise ValueError("covariances and overlap precision must be positive definite")
    b = inv1 @ m1 + inv2 @ m2
    quadratic = -0.5 * (m1 @ inv1 @ m1 + m2 @ inv2 @ m2) + 0.5 * (b @ np.linalg.solve(a, b))
    return float(0.5 * signs[0][1] - 0.5 * signs[1][1] - 0.5 * signs[2][1] - 0.5 * logdet_a + quadratic)


def gaussian_log_block_overlap(means: Sequence[np.ndarray], covariances: Sequence[np.ndarray], v0: np.ndarray) -> float:
    """Return ``log Q[prod_t r_t]`` for any nonempty Gaussian context block."""

    if len(means) == 0 or len(means) != len(covariances):
        raise ValueError("means and covariances must be nonempty and equally long")
    means = [np.asarray(mean, dtype=float) for mean in means]
    dimension = means[0].size
    if any(mean.ndim != 1 or mean.size != dimension for mean in means):
        raise ValueError("means must be one-dimensional and have equal size")
    v0 = np.asarray(v0, dtype=float)
    covariance_arrays = [np.asarray(covariance, dtype=float) for covariance in covariances]
    if v0.shape != (dimension, dimension) or any(covariance.shape != (dimension, dimension) for covariance in covariance_arrays):
        raise ValueError("covariances must match the mean dimension")
    inverse0 = np.linalg.inv(v0)
    inverses = [np.linalg.inv(covariance) for covariance in covariance_arrays]
    a = sum(inverses) - (len(means) - 1) * inverse0
    sign_a, logdet_a = np.linalg.slogdet(a)
    signs = [np.linalg.slogdet(covariance) for covariance in [v0, *covariance_arrays]]
    if sign_a <= 0 or any(sign <= 0 for sign, _ in signs):
        raise ValueError("covariances and block overlap precision must be positive definite")
    b = sum(inverse @ mean for inverse, mean in zip(inverses, means, strict=True))
    quadratic = -0.5 * sum(mean @ inverse @ mean for inverse, mean in zip(inverses, means, strict=True)) + 0.5 * b @ np.linalg.solve(a, b)
    return float(0.5 * (len(means) - 1) * signs[0][1] - 0.5 * sum(logdet for _, logdet in signs[1:]) - 0.5 * logdet_a + quadratic)


def gaussian_joint_posterior(
    m1: np.ndarray, v1: np.ndarray, m2: np.ndarray, v2: np.ndarray, v0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and covariance of the common-task posterior ``P_12``."""

    inv0, inv1, inv2 = (np.linalg.inv(np.asarray(value, dtype=float)) for value in (v0, v1, v2))
    a = inv1 + inv2 - inv0
    covariance = np.linalg.inv(a)
    mean = covariance @ (inv1 @ np.asarray(m1, dtype=float) + inv2 @ np.asarray(m2, dtype=float))
    return mean, covariance


def gaussian_collision_spectrum(sigma_diff: np.ndarray, sigma_same: np.ndarray) -> np.ndarray:
    """Eigenvalues of ``Sigma_diff^-1/2 Sigma_same Sigma_diff^-1/2``.

    These generalized eigenvalues determine the exact distribution of the
    log Bayes factor for common versus distinct Gaussian latent tasks.
    """

    sigma_diff, sigma_same = (np.asarray(value, dtype=float) for value in (sigma_diff, sigma_same))
    if sigma_diff.shape != sigma_same.shape or sigma_diff.ndim != 2 or sigma_diff.shape[0] != sigma_diff.shape[1]:
        raise ValueError("covariances must be square matrices of the same shape")
    values, vectors = np.linalg.eigh(sigma_diff)
    if np.any(values <= 0.0):
        raise ValueError("sigma_diff must be positive definite")
    inverse_sqrt = (vectors / np.sqrt(values)) @ vectors.T
    whitened = inverse_sqrt @ sigma_same @ inverse_sqrt
    eigenvalues = np.linalg.eigvalsh(0.5 * (whitened + whitened.T))
    if np.any(eigenvalues <= 0.0):
        raise ValueError("sigma_same must be positive definite")
    return eigenvalues


def gaussian_collision_log_bayes_factor(y: np.ndarray, sigma_diff: np.ndarray, sigma_same: np.ndarray) -> float:
    """Return ``log p_same(y) - log p_diff(y)`` for centered Gaussians."""

    y = np.asarray(y, dtype=float)
    sigma_diff, sigma_same = (np.asarray(value, dtype=float) for value in (sigma_diff, sigma_same))
    if y.ndim != 1 or sigma_diff.shape != (y.size, y.size) or sigma_same.shape != sigma_diff.shape:
        raise ValueError("y and covariance dimensions must agree")
    sign_diff, logdet_diff = np.linalg.slogdet(sigma_diff)
    sign_same, logdet_same = np.linalg.slogdet(sigma_same)
    if sign_diff <= 0 or sign_same <= 0:
        raise ValueError("covariances must be positive definite")
    quadratic = y @ (np.linalg.solve(sigma_diff, y) - np.linalg.solve(sigma_same, y))
    return float(0.5 * (logdet_diff - logdet_same + quadratic))


def gaussian_collision_logbf_moments(eigenvalues: Sequence[float], hypothesis: str) -> tuple[float, float]:
    """Return exact mean and variance of the Gaussian collision log Bayes factor.

    ``hypothesis`` is ``"same"`` or ``"different"``.  The representation is
    a weighted sum of independent chi-square-one variables, not an asymptotic
    approximation.
    """

    values = np.asarray(eigenvalues, dtype=float)
    if values.ndim != 1 or len(values) == 0 or np.any(values <= 0.0):
        raise ValueError("eigenvalues must be a nonempty positive vector")
    logdet = float(np.log(values).sum())
    if hypothesis == "same":
        coefficients = values - 1.0
    elif hypothesis == "different":
        coefficients = 1.0 - 1.0 / values
    else:
        raise ValueError("hypothesis must be 'same' or 'different'")
    return float(-0.5 * logdet + 0.5 * coefficients.sum()), float(0.5 * np.square(coefficients).sum())


def linear_gaussian_collision_covariances(x1: np.ndarray, x2: np.ndarray, v0: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Return distinct-task and common-task context covariances.

    This is the marginal Gaussian experiment whose likelihood ratio equals
    the posterior overlap ``kappa_12`` in linear regression.
    """

    x1, x2, v0 = (np.asarray(value, dtype=float) for value in (x1, x2, v0))
    if x1.ndim != 2 or x2.ndim != 2 or v0.shape != (x1.shape[1], x1.shape[1]) or x2.shape[1] != x1.shape[1]:
        raise ValueError("designs and prior covariance dimensions must agree")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    c11 = x1 @ v0 @ x1.T + sigma**2 * np.eye(x1.shape[0])
    c22 = x2 @ v0 @ x2.T + sigma**2 * np.eye(x2.shape[0])
    cross = x1 @ v0 @ x2.T
    sigma_diff = np.block([[c11, np.zeros_like(cross)], [np.zeros_like(cross.T), c22]])
    sigma_same = np.block([[c11, cross], [cross.T, c22]])
    return sigma_diff, sigma_same
