"""Refreshed finite libraries of nonlinear sinusoid regression tasks."""

from __future__ import annotations

import math

import torch

from .two_context import TwoContextBatch, build_two_context_batch


class RefreshingSinusoidLibraryPairSampler:
    """Sample two contexts from a newly drawn sinusoid task library per call."""

    def __init__(
        self,
        *,
        m: int,
        k1: int,
        k2: int,
        noise_sd: float,
        generator: torch.Generator,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        collision_probability: float | None = None,
        amplitude_range: tuple[float, float] = (0.5, 1.5),
        frequency_range: tuple[float, float] = (0.8, 1.2),
    ) -> None:
        if m < 2 or k1 < 1 or k2 < 1 or noise_sd <= 0.0:
            raise ValueError("invalid library, context, or noise configuration")
        if collision_probability is not None and not 0.0 <= collision_probability <= 1.0:
            raise ValueError("collision_probability must lie in [0,1]")
        if not 0.0 < amplitude_range[0] < amplitude_range[1]:
            raise ValueError("invalid amplitude range")
        if not 0.0 < frequency_range[0] < frequency_range[1]:
            raise ValueError("invalid frequency range")
        self.m = int(m)
        self.k1 = int(k1)
        self.k2 = int(k2)
        self.noise_sd = float(noise_sd)
        self.generator = generator
        self.device = torch.device(device)
        self.dtype = dtype
        self.collision_probability = collision_probability
        self.amplitude_range = amplitude_range
        self.frequency_range = frequency_range
        self.libraries_drawn = 0

    def _library(self) -> torch.Tensor:
        unit = torch.rand(
            self.m,
            3,
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        amplitude = self.amplitude_range[0] + (
            self.amplitude_range[1] - self.amplitude_range[0]
        ) * unit[:, 0]
        frequency = self.frequency_range[0] + (
            self.frequency_range[1] - self.frequency_range[0]
        ) * unit[:, 1]
        phase = -math.pi + 2.0 * math.pi * unit[:, 2]
        return torch.stack([amplitude, frequency, phase], dim=1)

    @staticmethod
    def evaluate(parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        amplitude, frequency, phase = parameters.unbind(dim=-1)
        return amplitude.unsqueeze(-1) * torch.sin(
            frequency.unsqueeze(-1) * x + phase.unsqueeze(-1)
        )

    def sample(self, batch_size: int) -> TwoContextBatch:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        library = self._library()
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
            offsets = torch.randint(
                1,
                self.m,
                (batch_size,),
                generator=self.generator,
                device=self.device,
            )
            j2 = torch.where(collision, j1, (j1 + offsets) % self.m)
        task1, task2 = library[j1], library[j2]
        x1_scalar = -math.pi + 2.0 * math.pi * torch.rand(
            batch_size,
            self.k1,
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        x2_scalar = -math.pi + 2.0 * math.pi * torch.rand(
            batch_size,
            self.k2,
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        xq_scalar = -math.pi + 2.0 * math.pi * torch.rand(
            batch_size,
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        y1 = self.evaluate(task1, x1_scalar) + self.noise_sd * torch.randn(
            batch_size,
            self.k1,
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        y2 = self.evaluate(task2, x2_scalar) + self.noise_sd * torch.randn(
            batch_size,
            self.k2,
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        target = self.evaluate(task1, xq_scalar.unsqueeze(-1)).squeeze(-1)
        return build_two_context_batch(
            x1_scalar.unsqueeze(-1),
            y1,
            x2_scalar.unsqueeze(-1),
            y2,
            xq_scalar.unsqueeze(-1),
            target,
            task1,
            task2,
            j1,
            j2,
        )
