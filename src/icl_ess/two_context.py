"""Two-context finite-library pretraining primitives.

The sampler draws task indices independently from one fixed finite library.
It never rebalances collision labels.  The accompanying Bayes reference
integrates over an unknown iid Gaussian library and is kept conceptually
distinct from a known-library oracle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


Tensor = torch.Tensor


@dataclass(frozen=True)
class TwoContextModelConfig:
    d: int
    k1: int
    k2: int
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    mlp_ratio: int = 2
    dropout: float = 0.0

    def asdict(self) -> dict:
        return asdict(self)

    @property
    def sequence_length(self) -> int:
        return self.k1 + self.k2 + 3


@dataclass
class TwoContextBatch:
    x1: Tensor
    y1: Tensor
    x2: Tensor
    y2: Tensor
    xq: Tensor
    target: Tensor
    w1: Tensor
    w2: Tensor
    j1: Tensor
    j2: Tensor
    tokens: Tensor
    token_types: Tensor

    @property
    def collision(self) -> Tensor:
        return self.j1 == self.j2


@dataclass
class TwoContextBayesReference:
    mu1: Tensor
    mu12: Tensor
    posterior_collision: Tensor
    borrowed_mean: Tensor
    log_bayes_factor: Tensor

    @property
    def borrowing_increment(self) -> Tensor:
        return self.borrowed_mean - self.mu1


class TwoContextICLTransformer(nn.Module):
    """Causal transformer for ``S1 [SEP] S2 [SEP] query-for-task-1``."""

    CONTEXT1 = 0
    SEPARATOR = 1
    CONTEXT2 = 2
    QUERY = 3

    def __init__(self, config: TwoContextModelConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.config = config
        self.content_projection = nn.Linear(config.d + 1, config.d_model)
        self.type_embedding = nn.Embedding(4, config.d_model)
        self.position = nn.Parameter(
            torch.empty(1, config.sequence_length, config.d_model)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_model * config.mlp_ratio,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(
            layer, num_layers=config.n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, 1)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, tokens: Tensor, token_types: Tensor) -> Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != self.config.d + 1:
            raise ValueError("tokens must have shape (batch,length,d+1)")
        if token_types.shape != tokens.shape[:2]:
            raise ValueError("token_types must match the first two token dimensions")
        length = tokens.shape[1]
        if length != self.config.sequence_length:
            raise ValueError("sequence length does not match model config")
        h = (
            self.content_projection(tokens)
            + self.type_embedding(token_types)
            + self.position[:, :length]
        )
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=tokens.device),
            diagonal=1,
        )
        h = self.backbone(h, mask=causal_mask)
        return self.head(self.norm(h[:, -1])).squeeze(-1)


class NaturalFiniteLibraryPairSampler:
    """Sample two task indices iid uniformly from a fixed finite library."""

    def __init__(
        self,
        library: Tensor,
        *,
        k1: int,
        k2: int,
        noise_sd: float,
        generator: torch.Generator,
    ) -> None:
        if library.ndim != 2:
            raise ValueError("library must have shape (M,d)")
        if library.shape[0] < 2 or k1 < 1 or k2 < 1 or noise_sd <= 0.0:
            raise ValueError("invalid library/context/noise configuration")
        self.library = library
        self.k1 = int(k1)
        self.k2 = int(k2)
        self.noise_sd = float(noise_sd)
        self.generator = generator

    @property
    def device(self) -> torch.device:
        return self.library.device

    @property
    def dtype(self) -> torch.dtype:
        return self.library.dtype

    def sample(self, batch_size: int) -> TwoContextBatch:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        m, d = self.library.shape
        j1 = torch.randint(m, (batch_size,), generator=self.generator, device=self.device)
        j2 = torch.randint(m, (batch_size,), generator=self.generator, device=self.device)
        w1, w2 = self.library[j1], self.library[j2]
        x1 = torch.randn(
            (batch_size, self.k1, d),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        x2 = torch.randn(
            (batch_size, self.k2, d),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        y1 = torch.einsum("bkd,bd->bk", x1, w1) + self.noise_sd * torch.randn(
            (batch_size, self.k1),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        y2 = torch.einsum("bkd,bd->bk", x2, w2) + self.noise_sd * torch.randn(
            (batch_size, self.k2),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        xq = torch.randn(
            (batch_size, d),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        target = torch.einsum("bd,bd->b", xq, w1)
        return build_two_context_batch(x1, y1, x2, y2, xq, target, w1, w2, j1, j2)


class RefreshingFiniteLibraryPairSampler:
    """Draw a new iid Gaussian task library on every call.

    ``collision_probability=None`` draws the two indices independently and
    hence uses the natural collision prior ``1 / M``.  A numerical collision
    probability first draws the collision label, then draws ``J2`` uniformly
    from the other ``M-1`` tasks for negative pairs.  In particular, ``0.5``
    implements balanced density-ratio training without changing either class-
    conditional pair distribution.
    """

    def __init__(
        self,
        *,
        m: int,
        d: int,
        k1: int,
        k2: int,
        task_sd: float,
        noise_sd: float,
        generator: torch.Generator,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        collision_probability: float | None = None,
    ) -> None:
        if m < 2 or d < 1 or k1 < 1 or k2 < 1:
            raise ValueError("invalid library or context dimensions")
        if task_sd <= 0.0 or noise_sd <= 0.0:
            raise ValueError("task_sd and noise_sd must be positive")
        if collision_probability is not None and not 0.0 <= collision_probability <= 1.0:
            raise ValueError("collision_probability must lie in [0,1]")
        self.m = int(m)
        self.d = int(d)
        self.k1 = int(k1)
        self.k2 = int(k2)
        self.task_sd = float(task_sd)
        self.noise_sd = float(noise_sd)
        self.generator = generator
        self.device = torch.device(device)
        self.dtype = dtype
        self.collision_probability = collision_probability
        self.libraries_drawn = 0

    def sample(self, batch_size: int) -> TwoContextBatch:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        library = self.task_sd * torch.randn(
            (self.m, self.d),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        self.libraries_drawn += 1
        j1 = torch.randint(
            self.m, (batch_size,), generator=self.generator, device=self.device
        )
        if self.collision_probability is None:
            j2 = torch.randint(
                self.m, (batch_size,), generator=self.generator, device=self.device
            )
        else:
            n_collision = int(round(batch_size * self.collision_probability))
            collision = torch.arange(batch_size, device=self.device) < n_collision
            collision = collision[
                torch.randperm(
                    batch_size, generator=self.generator, device=self.device
                )
            ]
            offset = torch.randint(
                1,
                self.m,
                (batch_size,),
                generator=self.generator,
                device=self.device,
            )
            j2 = torch.where(collision, j1, (j1 + offset) % self.m)
        w1, w2 = library[j1], library[j2]
        x1 = torch.randn(
            (batch_size, self.k1, self.d),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        x2 = torch.randn(
            (batch_size, self.k2, self.d),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        y1 = torch.einsum("bkd,bd->bk", x1, w1) + self.noise_sd * torch.randn(
            (batch_size, self.k1),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        y2 = torch.einsum("bkd,bd->bk", x2, w2) + self.noise_sd * torch.randn(
            (batch_size, self.k2),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        xq = torch.randn(
            (batch_size, self.d),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        target = torch.einsum("bd,bd->b", xq, w1)
        return build_two_context_batch(x1, y1, x2, y2, xq, target, w1, w2, j1, j2)


def build_tokens(x1: Tensor, y1: Tensor, x2: Tensor, y2: Tensor, xq: Tensor) -> tuple[Tensor, Tensor]:
    batch, k1, d = x1.shape
    if y1.shape != (batch, k1) or x2.ndim != 3 or x2.shape[:1] != (batch,) or x2.shape[2] != d:
        raise ValueError("context tensor dimensions disagree")
    k2 = x2.shape[1]
    if y2.shape != (batch, k2) or xq.shape != (batch, d):
        raise ValueError("response/query tensor dimensions disagree")
    dtype, device = x1.dtype, x1.device
    context1 = torch.cat([x1, y1.unsqueeze(-1)], dim=-1)
    context2 = torch.cat([x2, y2.unsqueeze(-1)], dim=-1)
    empty = torch.zeros((batch, 1, d + 1), dtype=dtype, device=device)
    query = torch.cat(
        [xq.unsqueeze(1), torch.zeros((batch, 1, 1), dtype=dtype, device=device)],
        dim=-1,
    )
    tokens = torch.cat([context1, empty, context2, empty, query], dim=1)
    token_types = torch.cat(
        [
            torch.full((batch, k1), TwoContextICLTransformer.CONTEXT1, device=device, dtype=torch.long),
            torch.full((batch, 1), TwoContextICLTransformer.SEPARATOR, device=device, dtype=torch.long),
            torch.full((batch, k2), TwoContextICLTransformer.CONTEXT2, device=device, dtype=torch.long),
            torch.full((batch, 1), TwoContextICLTransformer.SEPARATOR, device=device, dtype=torch.long),
            torch.full((batch, 1), TwoContextICLTransformer.QUERY, device=device, dtype=torch.long),
        ],
        dim=1,
    )
    return tokens, token_types


def build_two_context_batch(
    x1: Tensor,
    y1: Tensor,
    x2: Tensor,
    y2: Tensor,
    xq: Tensor,
    target: Tensor,
    w1: Tensor,
    w2: Tensor,
    j1: Tensor,
    j2: Tensor,
) -> TwoContextBatch:
    tokens, token_types = build_tokens(x1, y1, x2, y2, xq)
    return TwoContextBatch(x1, y1, x2, y2, xq, target, w1, w2, j1, j2, tokens, token_types)


def _posterior_mean(x: Tensor, y: Tensor, prior_variance: float, noise_sd: float) -> Tensor:
    batch, _, d = x.shape
    precision = (
        torch.eye(d, dtype=x.dtype, device=x.device).expand(batch, d, d) / prior_variance
        + torch.einsum("bkd,bke->bde", x, x) / noise_sd**2
    )
    chol = torch.linalg.cholesky(0.5 * (precision + precision.transpose(-1, -2)))
    rhs = torch.einsum("bkd,bk->bd", x, y) / noise_sd**2
    return torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)


def _marginal_log_density(x: Tensor, y: Tensor, prior_variance: float, noise_sd: float) -> Tensor:
    batch, k, _ = x.shape
    covariance = (
        prior_variance * torch.einsum("bkd,bld->bkl", x, x)
        + noise_sd**2 * torch.eye(k, dtype=x.dtype, device=x.device).expand(batch, k, k)
    )
    chol = torch.linalg.cholesky(0.5 * (covariance + covariance.transpose(-1, -2)))
    solved = torch.cholesky_solve(y.unsqueeze(-1), chol).squeeze(-1)
    logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)
    return -0.5 * (k * torch.log(torch.tensor(2.0 * torch.pi, dtype=x.dtype, device=x.device)) + logdet + (y * solved).sum(dim=-1))


def hierarchical_gaussian_reference(
    batch: TwoContextBatch,
    *,
    m: int,
    prior_variance: float,
    noise_sd: float,
) -> TwoContextBayesReference:
    """Exact unknown-library two-context Bayes borrowing reference."""

    if m < 2 or prior_variance <= 0.0 or noise_sd <= 0.0:
        raise ValueError("invalid Bayes-reference parameters")
    x12 = torch.cat([batch.x1, batch.x2], dim=1)
    y12 = torch.cat([batch.y1, batch.y2], dim=1)
    mean1 = _posterior_mean(batch.x1, batch.y1, prior_variance, noise_sd)
    mean12 = _posterior_mean(x12, y12, prior_variance, noise_sd)
    mu1 = torch.einsum("bd,bd->b", batch.xq, mean1)
    mu12 = torch.einsum("bd,bd->b", batch.xq, mean12)
    log_bayes_factor = (
        _marginal_log_density(x12, y12, prior_variance, noise_sd)
        - _marginal_log_density(batch.x1, batch.y1, prior_variance, noise_sd)
        - _marginal_log_density(batch.x2, batch.y2, prior_variance, noise_sd)
    )
    posterior = torch.sigmoid(
        log_bayes_factor - torch.log(torch.tensor(float(m - 1), dtype=batch.x1.dtype, device=batch.x1.device))
    )
    borrowed = mu1 + posterior * (mu12 - mu1)
    return TwoContextBayesReference(mu1, mu12, posterior, borrowed, log_bayes_factor)
