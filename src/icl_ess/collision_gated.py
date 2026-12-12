"""Trainable Bayes-factor gating for two-context in-context regression."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


Tensor = torch.Tensor


@dataclass(frozen=True)
class CollisionGatedConfig:
    d: int
    k1: int
    k2: int
    d_model: int = 64
    expert_layers: int = 2
    gate_layers: int = 2
    n_heads: int = 4
    mlp_ratio: int = 2
    dropout: float = 0.0
    expert_kind: str = "transformer"
    ridge_initial: float = 1.0

    def __post_init__(self) -> None:
        if min(self.d, self.k1, self.k2, self.d_model) < 1:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.expert_kind not in {"transformer", "learned_ridge"}:
            raise ValueError("expert_kind must be transformer or learned_ridge")
        if self.ridge_initial <= 0.0:
            raise ValueError("ridge_initial must be positive")


@dataclass
class CollisionGatedOutput:
    single: Tensor
    common: Tensor
    collision_logit: Tensor
    log_bayes_factor: Tensor
    posterior_collision: Tensor
    final: Tensor


@dataclass
class CollisionGatedLoss:
    total: Tensor
    final: Tensor
    collision: Tensor
    single: Tensor
    common: Tensor


@dataclass
class CollisionSupervisedE2EOutput:
    """Outputs of the same-supervision end-to-end control."""

    prediction: Tensor
    collision_logit: Tensor


def corrected_collision_posterior(
    classifier_logit: Tensor,
    library_size: int | Tensor,
    *,
    training_collision_probability: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Convert a classifier logit into evidence and a finite-library posterior.

    A classifier optimized under class prior ``pi_train`` estimates
    ``log kappa + logit(pi_train)``.  Removing its training odds and adding the
    natural finite-library odds ``1:(M-1)`` yields the deployment posterior.
    """

    if not 0.0 < training_collision_probability < 1.0:
        raise ValueError("training_collision_probability must be in (0,1)")
    train_log_odds = math.log(
        training_collision_probability / (1.0 - training_collision_probability)
    )
    m = torch.as_tensor(
        library_size, dtype=classifier_logit.dtype, device=classifier_logit.device
    )
    if bool(torch.any(m < 2)):
        raise ValueError("library_size must be at least two")
    evidence = classifier_logit - train_log_odds
    posterior = torch.sigmoid(evidence - torch.log(m - 1.0))
    return evidence, posterior


def shift_collision_posterior(
    posterior: Tensor,
    reference_library_size: int | Tensor,
    target_library_size: int | Tensor,
) -> Tensor:
    """Apply the exact finite-library prior-odds shift to a calibrated gate.

    The class-conditional context laws are invariant to library size. A gate
    calibrated at the reference size adapts to a target library by adding
    log((M0 - 1) / (M - 1)) to its log odds.
    """

    if bool(torch.any((posterior <= 0.0) | (posterior >= 1.0))):
        raise ValueError("posterior must lie strictly between zero and one")
    reference = torch.as_tensor(
        reference_library_size, dtype=posterior.dtype, device=posterior.device
    )
    target = torch.as_tensor(
        target_library_size, dtype=posterior.dtype, device=posterior.device
    )
    if bool(torch.any(reference < 2)) or bool(torch.any(target < 2)):
        raise ValueError("library sizes must be at least two")
    shifted_logit = torch.logit(posterior) + torch.log(
        (reference - 1.0) / (target - 1.0)
    )
    return torch.sigmoid(shifted_logit)


def collision_prediction_error_terms(
    estimated_single: Tensor,
    estimated_common: Tensor,
    estimated_posterior: Tensor,
    oracle_single: Tensor,
    oracle_common: Tensor,
    oracle_posterior: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the exact single, common, and gate terms of prediction error."""

    tensors = (
        estimated_single,
        estimated_common,
        estimated_posterior,
        oracle_single,
        oracle_common,
        oracle_posterior,
    )
    if any(tensor.shape != estimated_single.shape for tensor in tensors):
        raise ValueError("all error-decomposition inputs must have equal shape")
    single_error = estimated_single - oracle_single
    common_error = estimated_common - oracle_common
    payoff = oracle_common - oracle_single
    return (
        (1.0 - estimated_posterior) * single_error,
        estimated_posterior * common_error,
        (estimated_posterior - oracle_posterior) * payoff,
    )


def _encoder_layer(config: CollisionGatedConfig) -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(
        d_model=config.d_model,
        nhead=config.n_heads,
        dim_feedforward=config.d_model * config.mlp_ratio,
        dropout=config.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


class SharedContextRegressor(nn.Module):
    """One causal predictor reused for the single and pooled experts."""

    def __init__(self, config: CollisionGatedConfig) -> None:
        super().__init__()
        self.config = config
        max_length = config.k1 + config.k2 + 1
        self.content_projection = nn.Linear(config.d + 1, config.d_model)
        self.type_embedding = nn.Embedding(2, config.d_model)
        self.position = nn.Parameter(torch.empty(1, max_length, config.d_model))
        self.backbone = nn.TransformerEncoder(
            _encoder_layer(config),
            num_layers=config.expert_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, 1)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, x: Tensor, y: Tensor, xq: Tensor) -> Tensor:
        if x.ndim != 3 or y.shape != x.shape[:2] or xq.shape != (x.shape[0], x.shape[2]):
            raise ValueError("expert inputs have inconsistent dimensions")
        batch, context_length, d = x.shape
        if d != self.config.d or context_length > self.config.k1 + self.config.k2:
            raise ValueError("expert inputs exceed configured dimensions")
        context = torch.cat([x, y.unsqueeze(-1)], dim=-1)
        query = torch.cat(
            [xq.unsqueeze(1), torch.zeros(batch, 1, 1, dtype=x.dtype, device=x.device)],
            dim=-1,
        )
        tokens = torch.cat([context, query], dim=1)
        types = torch.cat(
            [
                torch.zeros(batch, context_length, dtype=torch.long, device=x.device),
                torch.ones(batch, 1, dtype=torch.long, device=x.device),
            ],
            dim=1,
        )
        length = tokens.shape[1]
        h = (
            self.content_projection(tokens)
            + self.type_embedding(types)
            + self.position[:, :length]
        )
        mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1
        )
        h = self.backbone(h, mask=mask)
        return self.head(self.norm(h[:, -1])).squeeze(-1)


class LearnedRidgeContextRegressor(nn.Module):
    """Differentiable linear-context expert with a learned ridge penalty.

    This controlled Gaussian expert removes generic function-approximation
    error from the collision-gate audit.  Its sole fitted parameter is positive
    and shared between the single and pooled calls.  It is not used as evidence
    that the method transfers beyond linear-Gaussian tasks.
    """

    def __init__(self, config: CollisionGatedConfig) -> None:
        super().__init__()
        # Invert softplus so the exposed penalty starts at ridge_initial.
        raw_initial = math.log(math.expm1(config.ridge_initial))
        self.raw_ridge = nn.Parameter(torch.tensor(raw_initial, dtype=torch.float32))
        self.d = config.d

    @property
    def ridge_penalty(self) -> Tensor:
        return F.softplus(self.raw_ridge)

    def forward(self, x: Tensor, y: Tensor, xq: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[2] != self.d:
            raise ValueError("ridge context has the wrong feature dimension")
        if y.shape != x.shape[:2] or xq.shape != (x.shape[0], self.d):
            raise ValueError("ridge expert inputs have inconsistent dimensions")
        gram = torch.einsum("bkd,bke->bde", x, x)
        identity = torch.eye(self.d, dtype=x.dtype, device=x.device).expand_as(gram)
        precision = gram + self.ridge_penalty.to(dtype=x.dtype) * identity
        chol = torch.linalg.cholesky(
            0.5 * (precision + precision.transpose(-1, -2))
        )
        rhs = torch.einsum("bkd,bk->bd", x, y)
        weight = torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
        return torch.einsum("bd,bd->b", xq, weight)


class CollisionEvidenceTransformer(nn.Module):
    """Classifier whose balanced-prior logit estimates ``log kappa_12``."""

    CONTEXT1 = 0
    SEPARATOR = 1
    CONTEXT2 = 2
    READOUT = 3

    def __init__(self, config: CollisionGatedConfig) -> None:
        super().__init__()
        self.config = config
        length = config.k1 + config.k2 + 3
        self.content_projection = nn.Linear(config.d + 1, config.d_model)
        self.type_embedding = nn.Embedding(4, config.d_model)
        self.position = nn.Parameter(torch.empty(1, length, config.d_model))
        self.backbone = nn.TransformerEncoder(
            _encoder_layer(config),
            num_layers=config.gate_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, 1)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, x1: Tensor, y1: Tensor, x2: Tensor, y2: Tensor) -> Tensor:
        batch, k1, d = x1.shape
        if (
            (k1, d) != (self.config.k1, self.config.d)
            or x2.shape != (batch, self.config.k2, self.config.d)
            or y1.shape != (batch, self.config.k1)
            or y2.shape != (batch, self.config.k2)
        ):
            raise ValueError("gate inputs do not match configured dimensions")
        c1 = torch.cat([x1, y1.unsqueeze(-1)], dim=-1)
        c2 = torch.cat([x2, y2.unsqueeze(-1)], dim=-1)
        empty = torch.zeros(batch, 1, d + 1, dtype=x1.dtype, device=x1.device)
        tokens = torch.cat([c1, empty, c2, empty, empty], dim=1)
        types = torch.cat(
            [
                torch.full((batch, self.config.k1), self.CONTEXT1, dtype=torch.long, device=x1.device),
                torch.full((batch, 1), self.SEPARATOR, dtype=torch.long, device=x1.device),
                torch.full((batch, self.config.k2), self.CONTEXT2, dtype=torch.long, device=x1.device),
                torch.full((batch, 1), self.SEPARATOR, dtype=torch.long, device=x1.device),
                torch.full((batch, 1), self.READOUT, dtype=torch.long, device=x1.device),
            ],
            dim=1,
        )
        h = self.content_projection(tokens) + self.type_embedding(types) + self.position
        # Bidirectional context processing is appropriate because this network
        # estimates a likelihood ratio, not an autoregressive response.
        h = self.backbone(h)
        return self.head(self.norm(h[:, -1])).squeeze(-1)


class CollisionSupervisedE2E(nn.Module):
    """Compute-matched direct predictor with an auxiliary collision head.

    This control receives the same refreshed balanced pairs, collision labels,
    query targets, and optimizer budget as BF-Gate. It predicts directly from
    the concatenated sequence and never applies a library-size correction or a
    modular mixture at deployment.
    """

    CONTEXT1 = 0
    SEPARATOR = 1
    CONTEXT2 = 2
    QUERY = 3

    def __init__(self, config: CollisionGatedConfig) -> None:
        super().__init__()
        self.config = config
        length = config.k1 + config.k2 + 3
        self.content_projection = nn.Linear(config.d + 1, config.d_model)
        self.type_embedding = nn.Embedding(4, config.d_model)
        self.position = nn.Parameter(torch.empty(1, length, config.d_model))
        self.backbone = nn.TransformerEncoder(
            _encoder_layer(config),
            num_layers=config.expert_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.prediction_head = nn.Linear(config.d_model, 1)
        self.collision_head = nn.Linear(config.d_model, 1)
        nn.init.normal_(self.position, std=0.02)

    def query_representation(
        self,
        x1: Tensor,
        y1: Tensor,
        x2: Tensor,
        y2: Tensor,
        xq: Tensor,
    ) -> Tensor:
        """Return the normalized query state before either output head.

        Exposing this state permits a frozen-backbone, prior-aware head audit
        without changing the checkpoint or retraining its Transformer.
        """
        batch, k1, d = x1.shape
        if (
            (k1, d) != (self.config.k1, self.config.d)
            or x2.shape != (batch, self.config.k2, self.config.d)
            or y1.shape != (batch, self.config.k1)
            or y2.shape != (batch, self.config.k2)
            or xq.shape != (batch, self.config.d)
        ):
            raise ValueError("end-to-end inputs do not match configured dimensions")
        context1 = torch.cat([x1, y1.unsqueeze(-1)], dim=-1)
        context2 = torch.cat([x2, y2.unsqueeze(-1)], dim=-1)
        empty = torch.zeros(
            batch, 1, d + 1, dtype=x1.dtype, device=x1.device
        )
        query = torch.cat(
            [
                xq.unsqueeze(1),
                torch.zeros(batch, 1, 1, dtype=x1.dtype, device=x1.device),
            ],
            dim=-1,
        )
        tokens = torch.cat([context1, empty, context2, empty, query], dim=1)
        types = torch.cat(
            [
                torch.full(
                    (batch, self.config.k1),
                    self.CONTEXT1,
                    dtype=torch.long,
                    device=x1.device,
                ),
                torch.full(
                    (batch, 1),
                    self.SEPARATOR,
                    dtype=torch.long,
                    device=x1.device,
                ),
                torch.full(
                    (batch, self.config.k2),
                    self.CONTEXT2,
                    dtype=torch.long,
                    device=x1.device,
                ),
                torch.full(
                    (batch, 1),
                    self.SEPARATOR,
                    dtype=torch.long,
                    device=x1.device,
                ),
                torch.full(
                    (batch, 1),
                    self.QUERY,
                    dtype=torch.long,
                    device=x1.device,
                ),
            ],
            dim=1,
        )
        hidden = (
            self.content_projection(tokens)
            + self.type_embedding(types)
            + self.position
        )
        length = hidden.shape[1]
        mask = torch.triu(
            torch.ones(
                length, length, dtype=torch.bool, device=hidden.device
            ),
            diagonal=1,
        )
        return self.norm(self.backbone(hidden, mask=mask)[:, -1])

    def forward(
        self,
        x1: Tensor,
        y1: Tensor,
        x2: Tensor,
        y2: Tensor,
        xq: Tensor,
    ) -> CollisionSupervisedE2EOutput:
        readout = self.query_representation(x1, y1, x2, y2, xq)
        return CollisionSupervisedE2EOutput(
            prediction=self.prediction_head(readout).squeeze(-1),
            collision_logit=self.collision_head(readout).squeeze(-1),
        )


class BayesFactorGatedICL(nn.Module):
    """Shared experts mixed by a collision evidence model and analytic prior."""

    def __init__(
        self,
        config: CollisionGatedConfig,
        *,
        training_collision_probability: float = 0.5,
    ) -> None:
        super().__init__()
        self.config = config
        self.training_collision_probability = float(training_collision_probability)
        if config.expert_kind == "transformer":
            self.expert = SharedContextRegressor(config)
        else:
            self.expert = LearnedRidgeContextRegressor(config)
        self.gate = CollisionEvidenceTransformer(config)

    def forward(
        self,
        x1: Tensor,
        y1: Tensor,
        x2: Tensor,
        y2: Tensor,
        xq: Tensor,
        library_size: int | Tensor,
    ) -> CollisionGatedOutput:
        single = self.expert(x1, y1, xq)
        common = self.expert(torch.cat([x1, x2], dim=1), torch.cat([y1, y2], dim=1), xq)
        classifier_logit = self.gate(x1, y1, x2, y2)
        evidence, posterior = corrected_collision_posterior(
            classifier_logit,
            library_size,
            training_collision_probability=self.training_collision_probability,
        )
        final = single + posterior * (common - single)
        return CollisionGatedOutput(single, common, classifier_logit, evidence, posterior, final)


def collision_gated_loss(
    output: CollisionGatedOutput,
    target: Tensor,
    collision: Tensor,
    *,
    lambda_collision: float = 1.0,
    lambda_single: float = 1.0,
    lambda_common: float = 1.0,
) -> CollisionGatedLoss:
    if target.shape != output.final.shape or collision.shape != target.shape:
        raise ValueError("loss inputs must have matching one-dimensional shapes")
    label = collision.to(dtype=target.dtype)
    final_loss = F.mse_loss(output.final, target)
    collision_loss = F.binary_cross_entropy_with_logits(output.collision_logit, label)
    single_loss = F.mse_loss(output.single, target)
    common_per_example = (output.common - target).square()
    common_loss = (common_per_example * label).sum() / label.sum().clamp_min(1.0)
    total = (
        final_loss
        + lambda_collision * collision_loss
        + lambda_single * single_loss
        + lambda_common * common_loss
    )
    return CollisionGatedLoss(total, final_loss, collision_loss, single_loss, common_loss)
