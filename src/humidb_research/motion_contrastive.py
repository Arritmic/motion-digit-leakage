"""Train-only motion views and auditable instance/class contrastive objectives.

SimCLR does not inspect digit labels. SupCon does: it is supervised, even when
used as a pretraining objective. Subject/device IDs define pairs, never tokens.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MotionAugmenter:
    """Small measurement-noise and boundary-jitter approximations, in raw units.

    Edit noise_std (fraction of FIT-only channel std) and shift_steps, not labels
    or validation inputs. A shift is shared by ALL sensors and axes of a stroke,
    clamps at the edge and never wraps the end of a digit back to its beginning.
    Magnitudes are recomputed from perturbed axes, not independently jittered.
    These are regularizers, not a calibrated simulator of a different phone.
    """

    def __init__(
        self, channels: tuple[str, ...], scale: Tensor, *, noise_std: float, shift_steps: int
    ) -> None:
        if not math.isfinite(noise_std) or not 0 <= noise_std <= 0.1:
            raise ValueError("noise_std must be finite and in [0, 0.1]")
        if isinstance(shift_steps, bool) or not isinstance(shift_steps, int) or shift_steps < 0:
            raise ValueError("shift_steps must be a nonnegative integer")
        self.noise_std, self.shift_steps = noise_std, shift_steps
        if (
            scale.shape != (1, len(channels), 1)
            or not torch.isfinite(scale).all()
            or (scale < 0).any()
        ):
            raise ValueError("Augmentation scale must be finite, nonnegative and channel-aligned")
        self.scale = scale.detach().clone()
        self.primitive = [i for i, c in enumerate(channels) if not c.endswith("__magnitude")]
        self.derived: dict[int, list[int]] = {}
        for i, name in enumerate(channels):
            sensor, axis = name.split("__", 1)
            if axis != "magnitude":
                if axis not in {"x", "y", "z", "value"}:
                    raise ValueError(f"Unsupported physical channel: {name}")
                continue
            required = (
                [f"{sensor}__value"]
                if f"{sensor}__value" in channels
                else [f"{sensor}__{a}" for a in ("x", "y", "z")]
            )
            if not set(required) <= set(channels):
                raise ValueError(
                    "Augmentation needs all source axes for each magnitude; "
                    "drop the magnitude too when dropping an axis"
                )
            self.derived[i] = [channels.index(c) for c in required]

    def __call__(self, values: Tensor) -> Tensor:
        if self.shift_steps > values.shape[-1] // 8:
            raise ValueError("shift_steps must not exceed one eighth of the stroke grid")
        result = values.clone()
        if self.shift_steps:
            shifts = torch.randint(
                -self.shift_steps, self.shift_steps + 1, (len(values), 1, 1), device=values.device
            )
            grid = torch.arange(values.shape[-1], device=values.device)[None, None] + shifts
            grid = grid.clamp(0, values.shape[-1] - 1).expand_as(values)
            result = result.gather(2, grid)
        if self.noise_std:
            indices = self.primitive
            noise = torch.randn_like(result[:, indices])
            result[:, indices] += noise * self.scale.to(values.device)[:, indices] * self.noise_std
            for magnitude, axes in self.derived.items():
                result[:, magnitude] = torch.linalg.vector_norm(result[:, axes], dim=1)
        return result


class ProjectionHead(nn.Sequential):
    """Discard for digit inference; use the encoder's unprojected embedding."""

    def __init__(self, width: int, dimension: int) -> None:
        super().__init__(nn.Linear(width, width), nn.GELU(), nn.Linear(width, dimension))


def contrastive_masks(
    count: int,
    *,
    device: torch.device,
    labels: Tensor | None = None,
    domains: Tensor | None = None,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Two views ordered [batch_view_1, batch_view_2].

    With no labels: same recording is positive, all other recordings negative.
    With labels: same digit is positive (optionally only across domains), other
    digits negative. Same-digit pairs excluded by the domain rule are IGNORED,
    not false negatives. The paired view of the anchor is always positive.
    """
    if count < 2:
        raise ValueError("Contrastive batches require at least two recordings")
    instance = torch.arange(count, device=device).repeat(2)
    identity = torch.eye(2 * count, dtype=torch.bool, device=device)
    own_view = (instance[:, None] == instance[None]) & ~identity
    cross = torch.zeros_like(identity)
    if labels is None:
        if domains is not None:
            raise ValueError("Domain-conditioned positives require supervised digit labels")
        positive, denominator = own_view, ~identity
    else:
        if labels.shape != (count,) or (domains is not None and domains.shape != (count,)):
            raise ValueError("Labels/domains must match the recording batch")
        digit = labels.to(device).repeat(2)
        same_digit = digit[:, None] == digit[None]
        cross = same_digit & (instance[:, None] != instance[None])
        if domains is not None:
            domain = domains.to(device).repeat(2)
            cross &= domain[:, None] != domain[None]
        positive = own_view | cross
        denominator = positive | ~same_digit
        if not (~same_digit).any():
            raise ValueError("Supervised contrastive batch needs at least two different digits")
    facts = {
        "anchors": 2 * count,
        "cross_recording_positive_pairs": int(cross.sum()),
        "anchors_with_cross_recording_positive": int(cross.any(dim=1).sum()),
        "positive_pairs": int(positive.sum()),
        "negative_pairs": int((denominator & ~positive).sum()),
    }
    return positive, denominator, facts


def validate_negative_weighting(
    pairs: tuple[str, ...], pair_weight: float, beta: float
) -> tuple[tuple[int, int], ...]:
    """Validate editable, undirected digit pairs, e.g. ('4:9', '1:7')."""
    if not math.isfinite(pair_weight) or not 1 <= pair_weight <= 10:
        raise ValueError("negative_pair_weight must be finite and in [1, 10]")
    if not math.isfinite(beta) or not 0 <= beta <= 10:
        raise ValueError("hard_negative_beta must be finite and in [0, 10]")
    if bool(pairs) != (pair_weight > 1):
        raise ValueError("Set negative_pairs exactly when negative_pair_weight > 1")
    parsed = []
    for pair in pairs:
        if not isinstance(pair, str) or len(pair) != 3 or pair[1] != ":":
            raise ValueError("negative_pairs must use single digits, e.g. '4:9'")
        if pair[0] not in "0123456789" or pair[2] not in "0123456789" or pair[0] == pair[2]:
            raise ValueError("Negative pairs require two different digits in 0..9")
        a, b = sorted((int(pair[0]), int(pair[2])))
        if (a, b) in parsed:
            raise ValueError("Duplicate/reversed negative pair")
        parsed.append((a, b))
    return tuple(parsed)


def negative_log_weights(
    similarity: Tensor,
    negative: Tensor,
    labels: Tensor,
    *,
    pairs: tuple[str, ...] = (),
    pair_weight: float = 1.0,
    beta: float = 0.0,
) -> tuple[Tensor, dict[str, Any]]:
    """Soft train-batch mining, NOT hardest-only selection or a new architecture.

    A listed class pair receives pair_weight times the prior weight of an
    unlisted negative. Online hardness multiplies by exp(beta * cosine).
    Normalize weights to mean ONE over each anchor's negatives, retaining all
    negatives and the original total prior mass. Positives/ignored pairs keep
    weight one. Detach the mining weights: gradients still flow through the
    actual similarities in the contrastive loss, not through the weighting rule.
    Use each option separately for an interpretable ablation; both can be combined
    explicitly later. Do not select pairs using validation/test confusion matrices.
    """
    parsed = validate_negative_weighting(pairs, pair_weight, beta)
    if labels.shape != (len(similarity) // 2,):
        raise ValueError("Labels must match the two-view batch")
    counts = negative.sum(dim=1, keepdim=True)
    if (counts == 0).any():
        raise ValueError("Every anchor needs a different-digit negative")
    with torch.no_grad():
        digit = labels.to(similarity.device).repeat(2)
        selected = torch.zeros_like(negative)
        for a, b in parsed:
            selected |= ((digit[:, None] == a) & (digit[None] == b)) | (
                (digit[:, None] == b) & (digit[None] == a)
            )
        selected &= negative
        raw = beta * similarity.detach().float() + selected.float() * math.log(pair_weight)
        log_mean = raw.masked_fill(~negative, -torch.inf).logsumexp(dim=1, keepdim=True)
        log_mean -= counts.float().log()
        result = (raw - log_mean).masked_fill(~negative, 0)
        facts = {
            "listed_negative_pairs": int(selected.sum()),
            "emphasized_negative_pairs": int(((result > 1e-6) & negative).sum()),
            "negative_weight_sum": float(result.exp().masked_fill(~negative, 0).sum()),
        }
    return result, facts


def contrastive_loss(
    projected: Tensor,
    *,
    temperature: float,
    labels: Tensor | None = None,
    domains: Tensor | None = None,
    negative_pairs: tuple[str, ...] = (),
    negative_pair_weight: float = 1.0,
    hard_negative_beta: float = 0.0,
) -> tuple[Tensor, dict[str, Any]]:
    """Normalized cosine SupCon / NT-Xent, with stable float32 log-sum-exp."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if projected.ndim != 2 or len(projected) % 2:
        raise ValueError("Expected an even two-view embedding matrix")
    positive, denominator, facts = contrastive_masks(
        len(projected) // 2, device=projected.device, labels=labels, domains=domains
    )
    validate_negative_weighting(negative_pairs, negative_pair_weight, hard_negative_beta)
    z = F.normalize(projected.float(), dim=1)
    similarity = z @ z.T
    logits = similarity / temperature
    denominator_logits = logits
    if negative_pairs or hard_negative_beta:
        if labels is None:
            raise ValueError("Negative weighting requires supervised digit labels")
        log_weights, weight_facts = negative_log_weights(
            similarity,
            denominator & ~positive,
            labels,
            pairs=negative_pairs,
            pair_weight=negative_pair_weight,
            beta=hard_negative_beta,
        )
        denominator_logits = logits + log_weights
        facts.update(weight_facts)
    normalizer = denominator_logits.masked_fill(~denominator, -torch.inf).logsumexp(
        dim=1, keepdim=True
    )
    log_probability = logits - normalizer
    loss = -(log_probability.masked_fill(~positive, 0).sum(dim=1) / positive.sum(dim=1)).mean()
    return loss, facts
