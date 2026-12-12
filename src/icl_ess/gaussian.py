"""Gaussian linear-regression references for finite-library ICL.

The module intentionally exposes both probability spaces in the project
specification.  Functions never silently treat a planted finite-task library
as an iid SNIS proposal conditional on its context.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import torch


Tensor = torch.Tensor


# These names are intentionally distinct from the historical ``sample_design``
# choices below.  The latter are useful stress tests but do *not* all have the
# same Frobenius or row energy.  The controlled P2 B1 intervention uses this
# separate API rather than silently changing the semantics of existing
# experiments.
RowEnergyMatchedDesign = Literal[
    "gaussian_row_spherical",
    "orthogonal_row_spherical",
    "rank_one_row_spherical",
]


# The first controlled B1 implementation constructed the orthogonal arm with
# a float32 polar/SVD path.  On CUDA that leaves the mathematical construction
# vulnerable to accelerator matmul precision settings, which is unacceptable
# for an energy-matched intervention.  Keep that historical API untouched so
# its artifacts remain auditable, and expose a deliberately versioned v2
# construction instead.  The arm labels stay the same because the treatment
# categories are the same; the *construction version* is part of the v2
# protocol and is bound in its run manifest.
ROW_ENERGY_MATCHED_V2_CONSTRUCTION = "float64_qr_haar_cast_float32_v2"
ROW_ENERGY_MATCHED_V2_BASE_DTYPE = torch.float64
ROW_ENERGY_MATCHED_V2_OUTPUT_DTYPE = torch.float32
ROW_ENERGY_MATCHED_V2_ORTHOGONAL_METHOD = "sign_corrected_qr_haar"

# These are deliberately much tighter than the failed v1 preflight's
# float32-polar deviations (roughly 8e-3 per row and 2e-2 per episode).  They
# budget only the final, explicitly declared float64 -> float32 cast.  The
# same constants are frozen into the v2 config and checked by the analyzer.
ROW_ENERGY_MATCHED_V2_FLOAT32_ROW_ENERGY_ATOL = 2.0e-5
ROW_ENERGY_MATCHED_V2_FLOAT32_EPISODE_ENERGY_ATOL = 1.0e-4
ROW_ENERGY_MATCHED_V2_FLOAT32_ORTHOGONAL_EIGENVALUE_ATOL = 1.0e-4
ROW_ENERGY_MATCHED_V2_FLOAT32_RANK_ONE_TAIL_EIGENVALUE_ATOL = 1.0e-5
ROW_ENERGY_MATCHED_V2_FLOAT32_RANK_ONE_LEADING_EIGENVALUE_ATOL = 1.0e-4
ROW_ENERGY_MATCHED_V2_TOP_EIGENVALUE_FRACTION_ATOL = 2.0e-5


@dataclass(frozen=True)
class GaussianLinearConfig:
    """Parameters of the isotropic Gaussian linear task family.

    The prior is ``N(0, tau**2 / d I)`` and each covariate has unit variance.
    ``dtype`` is intentionally kept outside the dataclass so configs remain
    JSON serializable.
    """

    d: int
    k: int
    tau: float = 1.0
    sigma: float = 0.3
    x_scale: float = 1.0

    def asdict(self) -> dict[str, int | float]:
        return asdict(self)

    @property
    def prior_variance(self) -> float:
        return self.tau**2 / self.d


@dataclass
class ContextTrial:
    """A single context, query, and optionally planted-library metadata."""

    X: Tensor  # (k, d)
    y: Tensor  # (k,)
    xq: Tensor  # (d,)
    w_star: Tensor  # (d,)
    W: Tensor  # (M, d)
    source: Literal["external", "planted"]
    planted_index: int | None = None

    @property
    def target(self) -> Tensor:
        return self.xq @ self.w_star


def _device_dtype(
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.device, torch.dtype]:
    return torch.device("cpu" if device is None else device), dtype


def _eye(d: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    return torch.eye(d, device=device, dtype=dtype)


def _logdet_spd(a: Tensor) -> Tensor:
    """Stable log determinant for a symmetric positive-definite matrix."""

    chol = torch.linalg.cholesky(0.5 * (a + a.T))
    return 2.0 * torch.log(torch.diagonal(chol)).sum()


def _solve_spd(a: Tensor, b: Tensor) -> Tensor:
    return torch.cholesky_solve(b.unsqueeze(-1), torch.linalg.cholesky(0.5 * (a + a.T))).squeeze(-1)


def prior_covariance(
    cfg: GaussianLinearConfig,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    device, dtype = _device_dtype(device, dtype)
    return cfg.prior_variance * _eye(cfg.d, device=device, dtype=dtype)


def sample_library(
    m: int,
    cfg: GaussianLinearConfig,
    *,
    generator: torch.Generator | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Sample an iid library from the continuous task prior."""

    device, dtype = _device_dtype(device, dtype)
    return torch.randn((m, cfg.d), generator=generator, device=device, dtype=dtype) * cfg.prior_variance**0.5


def sample_design(
    cfg: GaussianLinearConfig,
    *,
    generator: torch.Generator | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float64,
    design: Literal["gaussian", "orthogonal", "rank_one"] = "gaussian",
) -> Tensor:
    """Sample a design matrix, including controlled-spectrum stress tests."""

    device, dtype = _device_dtype(device, dtype)
    if design == "gaussian":
        return cfg.x_scale * torch.randn((cfg.k, cfg.d), generator=generator, device=device, dtype=dtype)
    if design == "orthogonal":
        # Build a k x d matrix with min(k,d) equal nonzero singular values.
        # A square orthogonal basis avoids a shape bug in the k<d case.
        basis, _ = torch.linalg.qr(torch.randn((cfg.d, cfg.d), generator=generator, device=device, dtype=dtype))
        if cfg.k <= cfg.d:
            return cfg.x_scale * (cfg.k**0.5) * basis[: cfg.k, :]
        left, _ = torch.linalg.qr(torch.randn((cfg.k, cfg.d), generator=generator, device=device, dtype=dtype), mode="reduced")
        return cfg.x_scale * (cfg.k**0.5) * (left @ basis.T)
    if design == "rank_one":
        left = torch.randn(cfg.k, generator=generator, device=device, dtype=dtype)
        right = torch.randn(cfg.d, generator=generator, device=device, dtype=dtype)
        left = left / torch.linalg.vector_norm(left)
        right = right / torch.linalg.vector_norm(right)
        return cfg.x_scale * (cfg.k**0.5) * torch.outer(left, right)
    raise ValueError(f"Unknown design {design!r}")


def sample_row_energy_matched_design_batch(
    cfg: GaussianLinearConfig,
    batch_size: int,
    *,
    k: int | None = None,
    generator: torch.Generator | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float64,
    design: RowEnergyMatchedDesign,
) -> Tensor:
    """Sample square context designs with matched per-row energy and spectra.

    This B1-specific construction requires ``k=d``.  Every row has

    ``||x_j||_2^2 = x_scale^2 * d``

    and every episode has

    ``||X||_F^2 = x_scale^2 * k * d``

    up to floating-point roundoff.  The three arms consume one common-shaped
    iid Gaussian base draw per episode (a square context base plus one
    auxiliary sign row), but must be described as a controlled *spectrum/rank*
    intervention rather than as a proof that singular values alone determine a
    model response.  Their constructions are:

    * ``gaussian_row_spherical`` normalizes every Gaussian-direction row;
    * ``orthogonal_row_spherical`` takes the polar factor of the base matrix;
    * ``rank_one_row_spherical`` uses signs from the auxiliary row, independent
      of an isotropic Gaussian-direction right factor.

    This is deliberately a batch-level helper. It lets a sampler consume the
    same number of design RNG variates in every arm, while task identities,
    label noise, and queries are driven by independent common streams.
    ``sample_design`` remains unchanged for backwards-compatible historical
    stress tests.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    context_k = cfg.k if k is None else int(k)
    if context_k < 1:
        raise ValueError("k must be positive")
    if context_k != cfg.d:
        raise ValueError("row-energy-matched controlled designs require k=d")
    device, dtype = _device_dtype(device, dtype)
    # Every arm advances the design generator by exactly the same one
    # independent Gaussian tensor.  The final auxiliary row is deliberately
    # unused by the row-spherical and polar-factor arms.  In the rank-one arm
    # it supplies the signs independently of the normalized right direction
    # below.  Without that auxiliary row, deriving both ``v`` and (say) the
    # first sign from ``raw[:, 0, :]`` makes the first row/coordinate
    # deterministically biased (``sign(v[0]) * v[0] >= 0``).
    raw = torch.randn((batch_size, context_k + 1, cfg.d), generator=generator, device=device, dtype=dtype)
    base = raw[:, :context_k, :]
    row_norm = cfg.x_scale * cfg.d**0.5
    row_norms = torch.linalg.vector_norm(base, dim=-1)
    if bool((row_norms == 0).any().item()):  # A Gaussian row is nonzero almost surely.
        raise RuntimeError("Gaussian base draw had zero row norm")
    if design == "gaussian_row_spherical":
        return base * (row_norm / row_norms).unsqueeze(-1)

    if design == "orthogonal_row_spherical":
        # For a square full-rank matrix U @ V^T is its polar factor and has
        # unit-norm orthogonal rows; multiplying by sqrt(d) fixes row energy.
        left, _, right_t = torch.linalg.svd(base, full_matrices=False)
        return row_norm * (left @ right_t)

    if design == "rank_one_row_spherical":
        # The signs preserve exactly equal row norms.  They come from the
        # auxiliary Gaussian row, so every sign is independent of the
        # normalized first base row ``v``.  Hence all row marginals remain
        # centrally symmetric/isotropic rather than making a special first
        # token or coordinate deterministic.  The right factor is a
        # normalized Gaussian row and hence isotropic; all rows are collinear.
        signs_raw = raw[:, context_k, :context_k]
        signs = torch.where(signs_raw >= 0.0, torch.ones_like(signs_raw), -torch.ones_like(signs_raw))
        right = base[:, :1, :] / row_norms[:, :1].unsqueeze(-1)
        return row_norm * signs.unsqueeze(-1) * right

    raise ValueError(f"Unknown row-energy-matched design {design!r}")


def sample_row_energy_matched_design_batch_v2(
    cfg: GaussianLinearConfig,
    batch_size: int,
    *,
    k: int | None = None,
    generator: torch.Generator | None = None,
    device: str | torch.device | None = None,
    output_dtype: torch.dtype = ROW_ENERGY_MATCHED_V2_OUTPUT_DTYPE,
    design: RowEnergyMatchedDesign,
) -> Tensor:
    """Sample the versioned B1-v2 row-energy-matched context designs.

    The v2 construction is intentionally not a numerical tweak to
    :func:`sample_row_energy_matched_design_batch`: it is a separately named
    protocol implementation.  Every random base draw and every geometric
    operation is carried out in ``float64`` on the requested backend and only
    the final context tensor is cast to ``float32`` for the transformer.  This
    makes the declared energy tolerance a bound on the final cast, rather than
    a tolerance for low-precision QR/SVD arithmetic.

    For the square orthogonal arm, ``Q`` comes from a QR factorization of an
    iid Gaussian matrix and is multiplied on the right by
    ``diag(sign(diag(R)))``.  This sign correction removes QR's convention
    bias and yields a Haar-distributed orthogonal factor.  It is deliberately
    not the historical polar/SVD ``U @ Vh`` construction.

    All three arms consume the same one ``(B, k+1, d)`` float64 Gaussian base
    tensor from their design stream.  As in v1, the final auxiliary row
    supplies rank-one signs that are independent of the normalized right
    direction.  The function requires the protocol's float32 output dtype;
    callers wanting a mathematical float64 construction should inspect the
    internal geometry before the cast rather than silently create a third
    execution variant.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    context_k = cfg.k if k is None else int(k)
    if context_k < 1:
        raise ValueError("k must be positive")
    if context_k != cfg.d:
        raise ValueError("row-energy-matched controlled designs require k=d")
    if output_dtype != ROW_ENERGY_MATCHED_V2_OUTPUT_DTYPE:
        raise ValueError(
            "B1-v2 row-energy construction must cast explicitly to torch.float32; "
            f"received output_dtype={output_dtype}"
        )
    if design not in {
        "gaussian_row_spherical",
        "orthogonal_row_spherical",
        "rank_one_row_spherical",
    }:
        raise ValueError(f"Unknown row-energy-matched design {design!r}")

    resolved_device = torch.device("cpu" if device is None else device)
    # The draw itself must be float64.  In particular, this must not be
    # replaced by a float32 draw followed by a cast: the base distribution and
    # QR geometry are part of the frozen v2 protocol.
    raw = torch.randn(
        (batch_size, context_k + 1, cfg.d),
        generator=generator,
        device=resolved_device,
        dtype=ROW_ENERGY_MATCHED_V2_BASE_DTYPE,
    )
    base = raw[:, :context_k, :]
    row_norm = float(cfg.x_scale) * float(cfg.d) ** 0.5
    row_norms = torch.linalg.vector_norm(base, dim=-1)
    if bool((row_norms == 0).any().item()):  # A Gaussian row is nonzero a.s.
        raise RuntimeError("Gaussian base draw had zero row norm")

    if design == "gaussian_row_spherical":
        result64 = base * (row_norm / row_norms).unsqueeze(-1)
    elif design == "orthogonal_row_spherical":
        # For a square Gaussian matrix, Q D with D=diag(sign(diag(R))) is a
        # Haar orthogonal matrix.  Correct the *columns* of Q, i.e. the final
        # dimension below; correcting rows would not implement QR's Haar
        # convention fix.
        q, r = torch.linalg.qr(base, mode="reduced")
        diagonal = torch.diagonal(r, dim1=-2, dim2=-1)
        signs = torch.where(diagonal < 0.0, -torch.ones_like(diagonal), torch.ones_like(diagonal))
        result64 = row_norm * q * signs.unsqueeze(-2)
    else:  # rank_one_row_spherical
        signs_raw = raw[:, context_k, :context_k]
        signs = torch.where(signs_raw >= 0.0, torch.ones_like(signs_raw), -torch.ones_like(signs_raw))
        right = base[:, :1, :] / row_norms[:, :1].unsqueeze(-1)
        result64 = row_norm * signs.unsqueeze(-1) * right

    if not bool(torch.isfinite(result64).all().item()):
        raise RuntimeError("B1-v2 float64 context construction produced a non-finite value")
    return result64.to(dtype=ROW_ENERGY_MATCHED_V2_OUTPUT_DTYPE)


def sample_external_trial(
    m: int,
    cfg: GaussianLinearConfig,
    *,
    generator: torch.Generator | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float64,
    design: Literal["gaussian", "orthogonal", "rank_one"] = "gaussian",
) -> ContextTrial:
    """External/OOD trial: library is independent of the active task/context."""

    device, dtype = _device_dtype(device, dtype)
    W = sample_library(m, cfg, generator=generator, device=device, dtype=dtype)
    w_star = sample_library(1, cfg, generator=generator, device=device, dtype=dtype)[0]
    X = sample_design(cfg, generator=generator, device=device, dtype=dtype, design=design)
    noise = cfg.sigma * torch.randn(cfg.k, generator=generator, device=device, dtype=dtype)
    y = X @ w_star + noise
    xq = cfg.x_scale * torch.randn(cfg.d, generator=generator, device=device, dtype=dtype)
    return ContextTrial(X=X, y=y, xq=xq, w_star=w_star, W=W, source="external")


def sample_planted_trial(
    m: int,
    cfg: GaussianLinearConfig,
    *,
    generator: torch.Generator | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float64,
    design: Literal["gaussian", "orthogonal", "rank_one"] = "gaussian",
) -> ContextTrial:
    """Finite-task trial: one library atom generated the context (planted)."""

    device, dtype = _device_dtype(device, dtype)
    W = sample_library(m, cfg, generator=generator, device=device, dtype=dtype)
    j = int(torch.randint(m, (1,), generator=generator, device=device).item())
    w_star = W[j]
    X = sample_design(cfg, generator=generator, device=device, dtype=dtype, design=design)
    noise = cfg.sigma * torch.randn(cfg.k, generator=generator, device=device, dtype=dtype)
    y = X @ w_star + noise
    xq = cfg.x_scale * torch.randn(cfg.d, generator=generator, device=device, dtype=dtype)
    return ContextTrial(X=X, y=y, xq=xq, w_star=w_star, W=W, source="planted", planted_index=j)


def continuous_posterior(X: Tensor, y: Tensor, cfg: GaussianLinearConfig) -> tuple[Tensor, Tensor]:
    """Return posterior mean and covariance under the continuous Gaussian prior."""

    d = X.shape[-1]
    device, dtype = X.device, X.dtype
    precision = (1.0 / cfg.prior_variance) * _eye(d, device=device, dtype=dtype) + (X.T @ X) / cfg.sigma**2
    chol = torch.linalg.cholesky(0.5 * (precision + precision.T))
    v1 = torch.cholesky_inverse(chol)
    mean = (v1 @ X.T @ y) / cfg.sigma**2
    return mean, v1


def continuous_prediction(X: Tensor, y: Tensor, xq: Tensor, cfg: GaussianLinearConfig) -> Tensor:
    mean, _ = continuous_posterior(X, y, cfg)
    return xq @ mean


def finite_log_weights(W: Tensor, X: Tensor, y: Tensor, cfg: GaussianLinearConfig) -> Tensor:
    """Normalized discrete posterior log weights over a library."""

    resid = y.unsqueeze(0) - W @ X.T
    loglik = -0.5 * (resid.square().sum(dim=-1) / cfg.sigma**2)
    return torch.log_softmax(loglik, dim=0)


def finite_bayes_prediction(
    W: Tensor, X: Tensor, y: Tensor, xq: Tensor, cfg: GaussianLinearConfig
) -> tuple[Tensor, Tensor]:
    """Discrete-prior Bayes prediction and posterior atom probabilities."""

    log_alpha = finite_log_weights(W, X, y, cfg)
    alpha = log_alpha.exp()
    h = W @ xq
    return alpha @ h, alpha


def finite_label_sensitivity(
    W: Tensor, X: Tensor, y: Tensor, xq: Tensor, cfg: GaussianLinearConfig
) -> Tensor:
    """Derivative d f_M/dy, evaluated analytically (no autodiff noise)."""

    pred, alpha = finite_bayes_prediction(W, X, y, xq, cfg)
    h = W @ xq
    z = W @ X.T  # M x k
    return (alpha.unsqueeze(-1) * h.unsqueeze(-1) * z).sum(dim=0).sub(pred * (alpha.unsqueeze(-1) * z).sum(dim=0)) / cfg.sigma**2


def ridge_label_sensitivity(X: Tensor, xq: Tensor, cfg: GaussianLinearConfig) -> Tensor:
    """Derivative of continuous posterior prediction with respect to y."""

    # Formula: X V1 xq / sigma^2, equivalently xq^T V1 X^T/sigma^2.
    _, v1 = continuous_posterior(X, torch.zeros(X.shape[0], device=X.device, dtype=X.dtype), cfg)
    return (X @ v1 @ xq) / cfg.sigma**2


def cosine_similarity(a: Tensor, b: Tensor, eps: float = 1e-12) -> Tensor:
    return (a @ b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b) + eps)


def d2_gaussian_matrix(mean: Tensor, v1: Tensor, v0: Tensor) -> Tensor:
    """Compute D_2[N(mean,v1)||N(0,v0)] exactly by Gaussian integration.

    Finite value requires ``2 V1^{-1} - V0^{-1}`` positive definite.  The
    conjugate linear model satisfies it, but we check it through Cholesky.
    """

    inv_v1_mean = _solve_spd(v1, mean)
    inv_v0 = torch.linalg.inv(v0)
    inv_v1 = torch.linalg.inv(v1)
    a = 2.0 * inv_v1 - inv_v0
    b = 2.0 * inv_v1_mean
    a_inv_b = _solve_spd(a, b)
    return (
        0.5 * _logdet_spd(v0)
        - _logdet_spd(v1)
        - 0.5 * _logdet_spd(a)
        - mean @ inv_v1_mean
        + 0.5 * b @ a_inv_b
    )


def squared_weight_tilt_gaussian(mean: Tensor, v1: Tensor, v0: Tensor) -> tuple[Tensor, Tensor]:
    """Return the Gaussian law proportional to ``(dP/dQ)^2 dQ``.

    For ``P=N(mean,v1)`` and ``Q=N(0,v0)``, the squared-weight tilt has
    precision ``A=2 v1^{-1}-v0^{-1}`` and mean
    ``2 A^{-1} v1^{-1} mean``.  The conjugate linear model makes ``A``
    positive definite for every realised context.
    """

    inv_v1 = torch.linalg.inv(v1)
    a = 2.0 * inv_v1 - torch.linalg.inv(v0)
    tilt_covariance = torch.linalg.inv(0.5 * (a + a.T))
    tilt_mean = 2.0 * (tilt_covariance @ inv_v1 @ mean)
    return tilt_mean, tilt_covariance


def linear_query_tilted_moment(
    mean: Tensor,
    v1: Tensor,
    v0: Tensor,
    xq: Tensor,
) -> Tensor:
    """Return ``tilde P[(xq^T w-xq^T mean)^2]`` exactly."""

    tilt_mean, tilt_covariance = squared_weight_tilt_gaussian(mean, v1, v0)
    displacement = xq @ (tilt_mean - mean)
    return xq @ tilt_covariance @ xq + displacement.square()


def d2_gaussian_spectral(X: Tensor, y: Tensor, cfg: GaussianLinearConfig) -> Tensor:
    """Spectral closed form for the Gaussian model, per realized context."""

    mean, _ = continuous_posterior(X, y, cfg)
    eigvals, eigvecs = torch.linalg.eigh(X.T @ X)
    v0 = torch.as_tensor(cfg.prior_variance, dtype=X.dtype, device=X.device)
    a = v0 * eigvals / cfg.sigma**2
    v1_i = v0 / (1.0 + a)
    m_i = eigvecs.T @ mean
    return (torch.log1p(a) - 0.5 * torch.log1p(2.0 * a) + m_i.square() / (v1_i * (1.0 + 2.0 * a))).sum()


def d2_for_context(X: Tensor, y: Tensor, cfg: GaussianLinearConfig) -> Tensor:
    mean, v1 = continuous_posterior(X, y, cfg)
    v0 = prior_covariance(cfg, device=X.device, dtype=X.dtype)
    return d2_gaussian_matrix(mean, v1, v0)


def d2_typical_spectral(X: Tensor, cfg: GaussianLinearConfig) -> Tensor:
    """Expectation over `y` of the per-context spectral formula conditional on X."""

    eigvals = torch.linalg.eigvalsh(X.T @ X)
    a = cfg.prior_variance * eigvals / cfg.sigma**2
    return (torch.log1p(a) - 0.5 * torch.log1p(2.0 * a) + a / (1.0 + 2.0 * a)).sum()


def shannon_information(X: Tensor, cfg: GaussianLinearConfig) -> Tensor:
    """I(w;y|X) for the continuous Gaussian channel, in nats."""

    d = X.shape[-1]
    eye = _eye(d, device=X.device, dtype=X.dtype)
    return 0.5 * _logdet_spd(eye + (cfg.prior_variance / cfg.sigma**2) * (X.T @ X))


def log_gaussian_density(x: Tensor, mean: Tensor, cov: Tensor) -> Tensor:
    """Log density of an SPD multivariate Gaussian at row-vector samples x."""

    delta = x - mean
    sol = torch.linalg.solve_triangular(torch.linalg.cholesky(cov), delta.T, upper=False).T
    d = mean.numel()
    return -0.5 * (d * torch.log(torch.as_tensor(2.0 * torch.pi, dtype=x.dtype, device=x.device)) + _logdet_spd(cov) + sol.square().sum(dim=-1))


def log_posterior_ratio(w: Tensor, X: Tensor, y: Tensor, cfg: GaussianLinearConfig) -> Tensor:
    """log(q(w|S)/p(w)) evaluated without a potentially unstable evidence term."""

    mean, v1 = continuous_posterior(X, y, cfg)
    v0 = prior_covariance(cfg, device=X.device, dtype=X.dtype)
    return log_gaussian_density(w, mean, v1) - log_gaussian_density(w, torch.zeros_like(mean), v0)


def d2_monte_carlo(
    X: Tensor,
    y: Tensor,
    cfg: GaussianLinearConfig,
    n: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Proposal-MC estimate of D2 and a delta-method SE for low-D2 checks.

    This intentionally uses samples from the prior, so it becomes unstable in
    the very regime where importance sampling fails; callers should report
    that rather than suppress it.
    """

    w = sample_library(n, cfg, generator=generator, device=X.device, dtype=X.dtype)
    log_z = 2.0 * log_posterior_ratio(w, X, y, cfg)
    log_mean = torch.logsumexp(log_z, dim=0) - torch.log(torch.as_tensor(float(n), device=X.device, dtype=X.dtype))
    # Estimate SE(log mean Z) by a stable rescaling. This is meaningful only
    # when finite variance is well represented by the samples.
    z_scaled = torch.exp(log_z - log_z.max())
    mean_scaled = z_scaled.mean()
    se_log = z_scaled.std(unbiased=True) / (mean_scaled * n**0.5)
    return log_mean, se_log


def snis_asymptotic_variance_mc(
    X: Tensor,
    y: Tensor,
    xq: Tensor,
    cfg: GaussianLinearConfig,
    n: int,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """MC estimate of `Var_p[r(h-E_q h)]`, the SNIS CLT coefficient."""

    w = sample_library(n, cfg, generator=generator, device=X.device, dtype=X.dtype)
    r = torch.exp(log_posterior_ratio(w, X, y, cfg))
    finf = continuous_prediction(X, y, xq, cfg)
    z = r * (w @ xq - finf)
    return z.var(unbiased=True)


def trial_order_parameters(trial: ContextTrial, cfg: GaussianLinearConfig) -> dict[str, float | int | None]:
    """Compute all exact finite/continuous reference diagnostics for one trial."""

    finite_pred, alpha = finite_bayes_prediction(trial.W, trial.X, trial.y, trial.xq, cfg)
    ridge_pred = continuous_prediction(trial.X, trial.y, trial.xq, cfg)
    t_finite = finite_label_sensitivity(trial.W, trial.X, trial.y, trial.xq, cfg)
    t_ridge = ridge_label_sensitivity(trial.X, trial.xq, cfg)
    d2 = d2_for_context(trial.X, trial.y, cfg)
    d2_typical = d2_typical_spectral(trial.X, cfg)
    info = shannon_information(trial.X, cfg)
    max_idx = int(alpha.argmax().item())
    out: dict[str, float | int | None] = {
        "source": trial.source,
        "m": int(trial.W.shape[0]),
        "d": int(cfg.d),
        "k": int(cfg.k),
        "tau": float(cfg.tau),
        "sigma": float(cfg.sigma),
        "finite_prediction": float(finite_pred.item()),
        "ridge_prediction": float(ridge_pred.item()),
        "target": float(trial.target.item()),
        "finite_sq_error": float((finite_pred - trial.target).square().item()),
        "ridge_sq_error": float((ridge_pred - trial.target).square().item()),
        "finite_to_ridge_sq": float((finite_pred - ridge_pred).square().item()),
        "max_alpha": float(alpha.max().item()),
        "ridge_alignment": float(cosine_similarity(t_finite, t_ridge).item()),
        "d2": float(d2.item()),
        "d2_typical_given_x": float(d2_typical.item()),
        "information": float(info.item()),
        "d2_minus_information": float((d2 - info).item()),
        "rho_context": float(torch.log(torch.as_tensor(float(trial.W.shape[0]), dtype=trial.X.dtype, device=trial.X.device)).div(d2).item()),
        "top1_index": max_idx,
        "planted_index": trial.planted_index,
        "top1_recovery": None if trial.planted_index is None else int(max_idx == trial.planted_index),
    }
    return out
