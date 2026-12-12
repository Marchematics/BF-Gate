"""Nested prediction controls for collision-gated transfer."""

from __future__ import annotations

import torch
from torch import nn


Tensor = torch.Tensor


def linear_combiner_features(
    single: Tensor, common: Tensor, posterior: Tensor
) -> Tensor:
    """Features whose linear span contains the fixed Bayesian mixture."""

    if single.shape != common.shape or single.shape != posterior.shape:
        raise ValueError("single, common, and posterior must have equal shapes")
    if single.ndim != 1:
        raise ValueError("combiner inputs must be vectors")
    ones = torch.ones_like(single)
    return torch.stack(
        [
            ones,
            single,
            common,
            posterior,
            posterior * single,
            posterior * common,
        ],
        dim=-1,
    )


def bayesian_linear_coefficients(*, dtype: torch.dtype = torch.float32) -> Tensor:
    """Coefficients implementing single + p * (common - single)."""

    return torch.tensor([0.0, 1.0, 0.0, 0.0, -1.0, 1.0], dtype=dtype)


def decision_optimal_gate(
    oracle_mean: Tensor,
    estimated_single: Tensor,
    estimated_common: Tensor,
    *,
    convex: bool = True,
) -> tuple[Tensor, Tensor]:
    """Return the query-wise risk-minimizing action gate and identifiability.

    When the estimated experts agree, every gate gives the same prediction;
    the returned gate is zero by convention and ``identifiable`` is false.
    """

    if not (
        oracle_mean.shape == estimated_single.shape == estimated_common.shape
    ):
        raise ValueError("all decision-gate inputs must have equal shapes")
    delta = estimated_common - estimated_single
    identifiable = delta != 0
    safe_delta = torch.where(identifiable, delta, torch.ones_like(delta))
    gate = (oracle_mean - estimated_single) / safe_delta
    gate = torch.where(identifiable, gate, torch.zeros_like(gate))
    if convex:
        gate = gate.clamp(0.0, 1.0)
    return gate, identifiable


class Standardizer(nn.Module):
    """Frozen feature standardization stored inside a fitted control."""

    def __init__(self, mean: Tensor, scale: Tensor) -> None:
        super().__init__()
        if mean.ndim != 1 or scale.shape != mean.shape:
            raise ValueError("mean and scale must be equal-length vectors")
        if bool(torch.any(scale <= 0)):
            raise ValueError("scale entries must be positive")
        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("scale", scale.detach().clone())

    def forward(self, value: Tensor) -> Tensor:
        if value.shape[-1] != len(self.mean):
            raise ValueError("feature dimension does not match standardizer")
        return (value - self.mean) / self.scale


class FreeActionGate(nn.Module):
    """A nested residual action gate using the same posterior and experts.

    The output is ``sigmoid(logit(p) + residual)``. A zero residual exactly
    recovers BF-Gate, so training can only explore departures caused by expert
    approximation error. The residual network receives precisely
    ``[p, single, common, |common-single|]``.
    """

    def __init__(self, mean: Tensor, scale: Tensor, *, width: int = 16) -> None:
        super().__init__()
        if width < 1:
            raise ValueError("width must be positive")
        self.standardize = Standardizer(mean, scale)
        self.residual = nn.Sequential(
            nn.Linear(4, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @staticmethod
    def features(single: Tensor, common: Tensor, posterior: Tensor) -> Tensor:
        if not (single.shape == common.shape == posterior.shape):
            raise ValueError("action-gate inputs must have equal shapes")
        return torch.stack(
            [posterior, single, common, torch.abs(common - single)], dim=-1
        )

    def action(self, single: Tensor, common: Tensor, posterior: Tensor) -> Tensor:
        features = self.standardize(self.features(single, common, posterior))
        residual = self.residual(features).squeeze(-1)
        clipped = posterior.clamp(1e-6, 1.0 - 1e-6)
        return torch.sigmoid(torch.logit(clipped) + residual)

    def forward(self, single: Tensor, common: Tensor, posterior: Tensor) -> Tensor:
        action = self.action(single, common, posterior)
        return single + action * (common - single)


class PriorAwareE2EHead(nn.Module):
    """Residual query head on a frozen E2E representation plus corrected p."""

    def __init__(self, mean: Tensor, scale: Tensor, *, width: int = 64) -> None:
        super().__init__()
        if width < 1:
            raise ValueError("width must be positive")
        self.standardize = Standardizer(mean, scale)
        dimension = len(mean)
        self.residual = nn.Sequential(
            nn.Linear(dimension, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(
        self, readout: Tensor, corrected_posterior: Tensor, base_prediction: Tensor
    ) -> Tensor:
        if readout.ndim != 2 or corrected_posterior.shape != readout.shape[:1]:
            raise ValueError("prior-aware head inputs have inconsistent shapes")
        if base_prediction.shape != corrected_posterior.shape:
            raise ValueError("base prediction has the wrong shape")
        features = torch.cat([readout, corrected_posterior.unsqueeze(-1)], dim=-1)
        correction = self.residual(self.standardize(features)).squeeze(-1)
        return base_prediction + correction
