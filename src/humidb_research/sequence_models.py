"""Training-only MiniRocket features for the paper's legacy sequence baseline."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from humidb_research.sequences import SequenceBundle, SequenceError


class SequenceModelError(ValueError):
    """Raised when a sequence model cannot be fitted without leaking."""


@dataclass(frozen=True, slots=True)
class MiniRocketSpec:
    """Settings for the MiniRocket transform."""

    num_kernels: int = 9_996
    max_dilations_per_kernel: int = 32
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.num_kernels < 84 or self.num_kernels % 84 != 0:
            raise SequenceModelError("num_kernels must be a positive multiple of 84")
        if self.max_dilations_per_kernel < 1:
            raise SequenceModelError("max_dilations_per_kernel must be at least one")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise SequenceModelError("seed must be a non-negative integer")

    def document(self) -> dict[str, Any]:
        return {
            "transform": "minirocket_multivariate",
            "num_kernels": self.num_kernels,
            "max_dilations_per_kernel": self.max_dilations_per_kernel,
            "seed": self.seed,
        }


def split_vector(
    bundle: SequenceBundle, assignment: Mapping[str, str]
) -> np.ndarray[Any, np.dtype[np.str_]]:
    """Map each sequence to its frozen subject partition.

    Every subject must already be present in the persisted split document; a
    missing subject means the tensor and the split came from different cohorts.
    """

    missing = sorted({subject for subject in bundle.subject_ids if subject not in assignment})
    if missing:
        raise SequenceModelError(
            f"{len(missing)} subjects are absent from the split document: {missing[:5]}"
        )
    if set(assignment.values()) - {"train", "validation", "test"}:
        raise SequenceModelError("Unknown split assignment value")
    return np.asarray([assignment[subject] for subject in bundle.subject_ids], dtype=np.str_)


def minirocket_feature_table(
    bundle: SequenceBundle,
    splits: np.ndarray[Any, np.dtype[np.str_]],
    spec: MiniRocketSpec,
    *,
    sensor_label: str = "seq",
    transformer_output: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit MiniRocket on training subjects and return a full feature table.

    The transform's dilations, biases, and quantiles are estimated from the
    training partition only.  Validation and test rows are transformed with
    those frozen parameters, so no held-out subject influences the
    representation.
    """

    if splits.shape != (bundle.values.shape[0],):
        raise SequenceModelError("splits length does not match the sample axis")
    train_mask = splits == "train"
    if not train_mask.any():
        raise SequenceModelError("The training partition is empty")

    transformer = _minirocket_transformer(spec)
    values = bundle.values.astype(np.float32, copy=False)
    transformer.fit(values[train_mask])
    # Optional persistence changes no features or fit settings. Retrospective
    # reconstructions use it so future inference need not refit the kernels.
    if transformer_output is not None:
        joblib = importlib.import_module("joblib")

        if transformer_output.exists():
            raise SequenceModelError("Refusing to overwrite a fitted MiniRocket transform")
        joblib.dump(transformer, transformer_output)
    transformed = np.asarray(transformer.transform(values), dtype=np.float64)
    if transformed.shape[0] != values.shape[0]:
        raise SequenceModelError("MiniRocket returned an unexpected number of rows")
    if not np.all(np.isfinite(transformed)):
        raise SequenceModelError("MiniRocket produced non-finite features")

    width = len(str(transformed.shape[1] - 1))
    columns = [
        f"feature__{sensor_label}__minirocket__k{index:0{width}d}"
        for index in range(transformed.shape[1])
    ]
    table = pd.DataFrame(transformed, columns=columns)
    table.insert(0, "sample_id", list(bundle.sample_ids))
    table.insert(1, "subject_id", list(bundle.subject_ids))
    table.insert(2, "session_id", list(bundle.session_ids))
    table.insert(3, "label", bundle.labels)
    table["split"] = splits
    # Stroke duration is deliberately kept out of the model matrix. It stays as
    # a named control so the duration baseline remains comparable.
    if bundle.durations_s.size:
        table["control__duration_s"] = bundle.durations_s

    summary = {
        **spec.document(),
        "input_channels": list(bundle.channel_names),
        "input_length": int(values.shape[2]),
        "output_features": int(transformed.shape[1]),
        "fitted_on_samples": int(train_mask.sum()),
        "fitted_on_subjects": len(
            {
                subject
                for subject, is_train in zip(bundle.subject_ids, train_mask, strict=True)
                if is_train
            }
        ),
    }
    return table, summary


def _minirocket_transformer(spec: MiniRocketSpec) -> Any:
    try:
        from sktime.transformations.panel.rocket import MiniRocketMultivariate
    except ModuleNotFoundError as exc:  # pragma: no cover - optional ml extra
        raise SequenceModelError(
            "MiniRocket requires the 'ml' extra: pip install -e '.[ml]'"
        ) from exc
    return MiniRocketMultivariate(
        num_kernels=spec.num_kernels,
        max_dilations_per_kernel=spec.max_dilations_per_kernel,
        random_state=spec.seed,
    )


def bundle_from_split_document(
    bundle: SequenceBundle, document: Mapping[str, Sequence[str]]
) -> np.ndarray[Any, np.dtype[np.str_]]:
    """Build the split vector from a persisted ``subject_split.json`` document."""

    assignment: dict[str, str] = {}
    for partition in ("train", "validation", "test"):
        members = document.get(partition)
        if members is None:
            raise SequenceModelError(f"Split document is missing the {partition} partition")
        for subject in members:
            if subject in assignment:
                raise SequenceError(f"Subject {subject} appears in more than one partition")
            assignment[subject] = partition
    return split_vector(bundle, assignment)
