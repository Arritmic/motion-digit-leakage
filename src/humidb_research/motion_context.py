"""Auditable derived-motion inputs and optional device-state context.

The old transformer and its checkpoints are unchanged. Derivatives here estimate
the derivative of the CACHED anti-aliased waveform, not an unfiltered raw signal.
Physical time comes from the verified shared-overlap span, never 1/50 by default.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid
from torch import Tensor, nn

from humidb_research.motion_transformer import SensorPatchEncoder, TransformerSpec


def derived_channels(
    values: np.ndarray[Any, Any],
    channels: tuple[str, ...],
    durations_s: np.ndarray[Any, Any],
    *,
    derivatives: bool,
    integrated: bool,
) -> tuple[np.ndarray[Any, Any], tuple[str, ...]]:
    """Add lacc jerk, gyro angular acceleration, then optional lacc integrals.

    Central differences (one-sided second-order at endpoints) operate on the
    already band-limited 128-point waveform using dt=span/(T-1). Integrals use
    trapezoids and zero initial value, and are DEVICE-FRAME features, not a
    world-frame velocity estimate. No additional smoothing or bias correction
    is tuned here. We do not differentiate nacc: changing gravity projection
    would confound the interpretation as translational jerk.
    """
    if values.ndim != 3 or values.shape[1] != len(channels) or values.shape[2] < 3:
        raise ValueError("Invalid signal shape")
    if len(set(channels)) != len(channels) or not np.isfinite(values).all():
        raise ValueError("Duplicate channels or non-finite signals")
    if durations_s.shape != (len(values),) or not np.isfinite(durations_s).all():
        raise ValueError("Invalid physical durations")
    if np.any(durations_s <= 0):
        raise ValueError("Physical durations must be positive")
    dt = durations_s[:, None, None] / (values.shape[2] - 1)
    arrays, names = [values], list(channels)
    for sensor, quantity in (("lacc", "jerk"), ("gyro", "angular_acceleration")):
        if not derivatives and not (integrated and sensor == "lacc"):
            continue
        indices = [channels.index(f"{sensor}__{axis}") for axis in "xyz"]
        primitive = values[:, indices].astype(np.float64)
        if derivatives:
            arrays.append(np.gradient(primitive, axis=-1, edge_order=2) / dt)
            names.extend(f"{sensor}__{quantity}_{axis}" for axis in "xyz")
        if integrated and sensor == "lacc":
            arrays.append(cumulative_trapezoid(primitive, axis=-1, initial=0) * dt)
            names.extend(f"lacc__integral_{axis}" for axis in "xyz")
    result = np.concatenate(arrays, axis=1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Derived inputs overflowed")
    return result, tuple(names)


class ContextPatchEncoder(SensorPatchEncoder):
    """Keep four sensor-token groups; fuse static context after motion encoding.

    Input packs motion channels followed by time-constant context channels for
    compatibility with the existing minibatch trainer. Context NEVER enters
    sensor patches. A bias-free FiLM layer scales/shifts the pooled embedding.
    Train-only centering makes constant portrait context exactly zero; it cannot
    manufacture an orientation benefit through a newly learnable bias.
    """

    context_mean: Tensor
    context_scale: Tensor
    context_film: nn.Linear | None

    def __init__(
        self,
        channels: tuple[str, ...],
        length: int,
        spec: TransformerSpec,
        context_names: tuple[str, ...] = (),
    ) -> None:
        super().__init__(channels, length, spec)
        self.motion_count = len(channels)
        self.context_names = context_names
        self.register_buffer("context_mean", torch.zeros(1, len(context_names)))
        self.register_buffer("context_scale", torch.ones(1, len(context_names)))
        self.context_film = (
            nn.Linear(len(context_names), 2 * spec.width, bias=False) if context_names else None
        )
        if self.context_film is not None:
            nn.init.zeros_(self.context_film.weight)

    def fit_normalization(self, values: Tensor) -> None:
        super().fit_normalization(values[:, : self.motion_count])
        if self.context_names:
            context = values[:, self.motion_count :, 0]
            if not torch.isfinite(context).all():
                raise ValueError("Non-finite context")
            self.context_mean.copy_(context.mean(dim=0, keepdim=True))
            scale = context.std(dim=0, correction=0, keepdim=True)
            self.context_scale.copy_(torch.where(scale > 1e-6, scale, 1.0))

    def encode(self, values: Tensor) -> Tensor:
        encoded = super().encode(values[:, : self.motion_count])
        if self.context_film is not None:
            context = (values[:, self.motion_count :, 0] - self.context_mean) / self.context_scale
            scale, shift = self.context_film(context).chunk(2, dim=-1)
            encoded = encoded * (1 + scale) + shift
        return encoded
