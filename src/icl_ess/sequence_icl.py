"""Exact finite-library primitives for the P11 sequence-ICL benchmark.

The benchmark keeps the paper's finite-library semantics but presents the
episode through a sequence interface so a decoder-only Transformer can be
trained on it.  Every episode has exact conjugate references:

* ``mu1``  -- single-context posterior-mean prediction for the query;
* ``mu12`` -- pooled (both-context) posterior-mean prediction;
* ``delta`` -- ``mu12 - mu1``, the payoff of borrowing;
* ``log_kappa`` -- exact Bayes factor of common versus distinct task;
* ``p_m`` -- exact finite-library collision posterior
  ``sigmoid(log_kappa - log(M - 1))``;
* ``bayes`` -- exact Bayes action ``mu1 + p_m * delta``.

The library is a discrete set of ``M`` task atoms drawn i.i.d. from
``N(0, tau^2 / d I)``, which is the same task family used by the Gaussian
reference model, so the benchmark adds a sequence interface rather than a new
mechanism.

All log-evidence computations use the log-domain kernel form and are checked
against the textbook marginal-likelihood formula by
``tests/test_p11_sequence_icl.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


Tensor = torch.Tensor


@dataclass(frozen=True)
class SequenceICLConfig:
    """Generative parameters of the sequence-ICL benchmark."""

    d: int = 8
    k1: int = 12
    k2: int = 12
    tau: float = 1.0
    sigma: float = 0.25
    x_scale: float = 1.0

    @property
    def prior_variance(self) -> float:
        return self.tau**2 / self.d

    @property
    def prior_precision(self) -> float:
        return self.d / self.tau**2


def log_evidence(
    x: Tensor,
    y: Tensor,
    cfg: SequenceICLConfig,
) -> tuple[Tensor, Tensor]:
    """Return posterior mean and log marginal likelihood of one context.

    ``x`` is ``(batch, k, d)`` and ``y`` is ``(batch, k)``.  The returned mean
    is ``(batch, d)`` and the log evidence is ``(batch,)``.

    The implementation uses the textbook parameter-space form.  With
    ``M = X'X + sigma^2 Lambda`` and ``lam = sigma^2 / prior_variance``,

    ``mean = M^-1 X'y``,
    ``log Z = -0.5 [ y'(y - X mean) / sigma^2 + log|M| - k log(lam)
    + k log(2 pi sigma^2) ]``.

    Two details are easy to get wrong and are checked explicitly by
    ``tests/test_p11_sequence_icl.py``:

    * the quadratic form is ``y'(y - X mean)``, **not** ``||y - X mean||^2``
      (the two differ by the cross term ``mean'X'X mean``);
    * the ``- k log(lam)`` term is the exact determinant identity
      ``|X'X + sigma^2 Lambda| = lam^k |X X'/sigma^2 + Lambda|``.
    """

    batch, k, d = x.shape
    dtype, device = x.dtype, x.device
    sigma2 = cfg.sigma**2
    lam = sigma2 / cfg.prior_variance
    log_two_pi_sigma2 = torch.log(
        torch.tensor(2.0 * torch.pi * sigma2, dtype=dtype, device=device)
    )
    log_lam = torch.log(torch.tensor(lam, dtype=dtype, device=device))

    precision = x.transpose(-1, -2) @ x + lam * torch.eye(d, dtype=dtype, device=device)
    chol = torch.linalg.cholesky(precision)
    mean = torch.cholesky_solve(
        (x.transpose(-1, -2) @ y.unsqueeze(-1)), chol
    ).squeeze(-1)

    resid = y - torch.einsum("bkd,bd->bk", x, mean)
    log_det = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    evidence = (
        -0.5 * (y * resid).sum(-1) / sigma2
        - 0.5 * (log_det - k * log_lam)
        - 0.5 * k * log_two_pi_sigma2
    )
    return mean, evidence


def marginal_log_likelihood_textbook(
    x: Tensor,
    y: Tensor,
    cfg: SequenceICLConfig,
) -> Tensor:
    """Reference marginal log likelihood via the textbook parameterisation.

    Used only by tests: ``mean = (X'X + lam I)^-1 X'y`` with
    ``lam = sigma^2 / prior_variance``.
    """

    lam = cfg.sigma**2 / cfg.prior_variance
    xtx = x.transpose(-1, -2) @ x
    d = x.shape[-1]
    eye = torch.eye(d, dtype=x.dtype, device=x.device)
    mean = torch.linalg.solve(xtx + lam * eye, (x.transpose(-1, -2) @ y.unsqueeze(-1)))
    mean = mean.squeeze(-1)
    resid = y - torch.einsum("bkd,bd->bk", x, mean)
    k = x.shape[-2]
    log_det = torch.logdet(xtx + lam * eye)
    value = -0.5 * (
        (y * resid).sum(-1) / cfg.sigma**2
        + log_det
        - k * torch.log(torch.tensor(lam, dtype=x.dtype, device=x.device))
        + k * torch.log(torch.tensor(2.0 * torch.pi * cfg.sigma**2, dtype=x.dtype, device=x.device))
    )
    return value


@dataclass
class ExactEpisode:
    """One finite-library episode with exact references."""

    x1: Tensor
    y1: Tensor
    x2: Tensor
    y2: Tensor
    xq: Tensor
    target: Tensor
    same: Tensor
    j1: Tensor
    j2: Tensor
    mu1: Tensor
    mu12: Tensor
    delta: Tensor
    log_kappa: Tensor
    p_m: Tensor
    bayes: Tensor


def sample_library(
    m: int,
    cfg: SequenceICLConfig,
    *,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Sample ``m`` task atoms from the continuous Gaussian task prior."""

    return torch.randn((m, cfg.d), generator=generator, device=device, dtype=dtype) * (
        cfg.prior_variance**0.5
    )


def sample_exact_episode(
    cfg: SequenceICLConfig,
    m: int,
    batch: int,
    *,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    collision_rate: float | None = None,
    library: Tensor | None = None,
    x1: Tensor | None = None,
    x2: Tensor | None = None,
    xq: Tensor | None = None,
    query_noise: bool = True,
) -> ExactEpisode:
    """Sample a batch of exact finite-library episodes.

    ``collision_rate`` controls the *training* collision frequency.  When it is
    ``None`` the natural rate ``1 / m`` is used.  ``collision_rate=0.5`` gives
    the balanced channel.  The sampled relation indicator is exact by
    construction: the second index either equals the first or is drawn
    uniformly from the remaining atoms.

    ``x1``, ``x2`` and ``xq`` may be supplied to condition the exact reference
    on a caller-provided design, which is required whenever a learned model is
    compared against the reference and must observe the same inputs.  Their
    feature dimension must equal ``cfg.d``.
    """

    d = cfg.d
    sigma = cfg.sigma
    device = torch.device(device)

    if library is None:
        library = sample_library(m, cfg, generator=generator, device=device, dtype=dtype)
    if library.shape != (m, d):
        raise ValueError("library has the wrong shape")

    natural = 1.0 / m
    rate = natural if collision_rate is None else float(collision_rate)
    if not 0.0 < rate < 1.0:
        raise ValueError("collision_rate must lie strictly between 0 and 1")

    j1 = torch.randint(m, (batch,), generator=generator, device=device)
    collide = torch.rand(batch, generator=generator, device=device) < rate
    other = torch.randint(m - 1, (batch,), generator=generator, device=device)
    other = torch.where(other >= j1, other + 1, other)
    j2 = torch.where(collide, j1, other)
    same = (j1 == j2).to(dtype)

    w1 = library[j1]
    w2 = library[j2]

    supplied = (x1, x2, xq)
    if any(item is not None for item in supplied) and not all(
        item is not None for item in supplied
    ):
        raise ValueError("x1, x2 and xq must be supplied together")
    if x1 is None:
        x1 = cfg.x_scale * torch.randn(
            (batch, cfg.k1, d), generator=generator, device=device, dtype=dtype
        )
        x2 = cfg.x_scale * torch.randn(
            (batch, cfg.k2, d), generator=generator, device=device, dtype=dtype
        )
        xq = cfg.x_scale * torch.randn(
            (batch, d), generator=generator, device=device, dtype=dtype
        )
    else:
        for name, item in (("x1", x1), ("x2", x2), ("xq", xq)):
            if item.shape[-1] != d:
                raise ValueError(f"{name} has feature dimension {item.shape[-1]}, expected {d}")
    assert x2 is not None and xq is not None

    y1 = torch.einsum("bkd,bd->bk", x1, w1) + sigma * torch.randn(
        (batch, cfg.k1), generator=generator, device=device, dtype=dtype
    )
    y2 = torch.einsum("bkd,bd->bk", x2, w2) + sigma * torch.randn(
        (batch, cfg.k2), generator=generator, device=device, dtype=dtype
    )

    m1, z1 = log_evidence(x1, y1, cfg)
    m2, z2 = log_evidence(x2, y2, cfg)
    m12, z12 = log_evidence(
        torch.cat([x1, x2], dim=1), torch.cat([y1, y2], dim=1), cfg
    )

    mu1 = torch.einsum("bd,bd->b", m1, xq)
    mu2 = torch.einsum("bd,bd->b", m2, xq)
    mu12 = torch.einsum("bd,bd->b", m12, xq)
    delta = mu12 - mu1
    log_kappa = z12 - z1 - z2
    p_m = torch.sigmoid(log_kappa - torch.log(torch.tensor(float(m - 1), device=device, dtype=dtype)))
    # When the two observations are near-independent the pooled posterior can
    # sit between the two single posteriors; the Bayes action uses mu1 as the
    # anchor, which is the paper's convention.
    del mu2

    return ExactEpisode(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        xq=xq,
        target=torch.einsum("bd,bd->b", w1, xq)
        + (sigma * torch.randn((batch,), generator=generator, device=device, dtype=dtype)
           if query_noise
           else 0.0),
        same=same,
        j1=j1,
        j2=j2,
        mu1=mu1,
        mu12=mu12,
        delta=delta,
        log_kappa=log_kappa,
        p_m=p_m,
        bayes=mu1 + p_m * delta,
    )


def episode_noise_floor(cfg: SequenceICLConfig) -> float:
    """Irreducible label noise of a fresh query under squared loss."""

    return cfg.sigma**2


def bayes_action_gain(episode: ExactEpisode) -> Tensor:
    """Per-episode Bayes risk reduction ``(p_m * delta)^2``."""

    return (episode.p_m * episode.delta).square()
