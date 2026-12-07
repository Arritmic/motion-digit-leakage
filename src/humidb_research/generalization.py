"""Device-model-disjoint protocols and subject-clustered uncertainty.

Two claims in the study plan need machinery that a single subject-disjoint
split cannot provide.

*Unseen device models.* Every HuMIdb participant used their own phone, so a
subject-disjoint split still lets a model exploit hardware it has already seen
from other owners of the same handset.  :func:`device_model_holdout_folds`
removes a whole model string from training and scores it as a held-out group.
This measures model-family shift.  It is **not** evidence of same-user
cross-device transfer, which HuMIdb cannot supply at all.

*Honest intervals.* Recordings from one participant are not independent: the
same hand, phone, and habits produce all of them.  Percentile intervals must
therefore resample participants, not rows.  :func:`subject_cluster_bootstrap`
does that, and :func:`paired_subject_bootstrap` compares two systems on the
participants they share.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DIGITS = tuple(range(10))


class GeneralizationError(ValueError):
    """Raised when a generalization protocol cannot be built without leaking."""


@dataclass(frozen=True, slots=True)
class DeviceHoldoutFold:
    """One leave-device-model-out fold with its cohort facts."""

    device_model: str
    train_subjects: tuple[str, ...]
    test_subjects: tuple[str, ...]
    train_recordings: int
    test_recordings: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_model": self.device_model,
            "train_subjects": len(self.train_subjects),
            "test_subjects": len(self.test_subjects),
            "train_recordings": self.train_recordings,
            "test_recordings": self.test_recordings,
        }


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    """A point estimate with a participant-clustered percentile interval."""

    metric: str
    estimate: float
    lower: float
    upper: float
    confidence: float
    resamples: int
    subjects: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "confidence": self.confidence,
            "resamples": self.resamples,
            "subjects": self.subjects,
        }


def device_model_holdout_folds(
    table: pd.DataFrame,
    *,
    device_column: str = "device__model",
    subject_column: str = "subject_id",
    minimum_subjects: int = 5,
    maximum_folds: int = 10,
) -> tuple[DeviceHoldoutFold, ...]:
    """Build leave-one-device-model-out folds ordered by cohort size.

    Only model strings with at least ``minimum_subjects`` owners are used: a
    one-owner group would measure a single participant, not a device family, and
    could not carry a usable interval.
    """

    for column in (device_column, subject_column):
        if column not in table:
            raise GeneralizationError(f"Feature table is missing {column}")
    if minimum_subjects < 2:
        raise GeneralizationError("minimum_subjects must be at least two")
    if maximum_folds < 1:
        raise GeneralizationError("maximum_folds must be at least one")

    frame = table[[subject_column, device_column]].astype(str)
    conflicting = (
        frame.drop_duplicates().groupby(subject_column)[device_column].nunique().gt(1).sum()
    )
    if conflicting:
        raise GeneralizationError(
            f"{conflicting} subjects report more than one device model; "
            "resolve the metadata before building device-disjoint folds"
        )

    counts = frame.drop_duplicates().groupby(device_column)[subject_column].nunique()
    eligible = counts[counts >= minimum_subjects].sort_values(ascending=False)
    folds: list[DeviceHoldoutFold] = []
    for device_model in list(eligible.index)[:maximum_folds]:
        held_out = frame[device_column] == device_model
        test_subjects = tuple(sorted(frame.loc[held_out, subject_column].unique()))
        train_subjects = tuple(sorted(frame.loc[~held_out, subject_column].unique()))
        if not train_subjects:
            continue
        folds.append(
            DeviceHoldoutFold(
                device_model=device_model,
                train_subjects=train_subjects,
                test_subjects=test_subjects,
                train_recordings=int((~held_out).sum()),
                test_recordings=int(held_out.sum()),
            )
        )
    if not folds:
        raise GeneralizationError(
            f"No device model has at least {minimum_subjects} subjects; "
            "lower minimum_subjects or widen the cohort"
        )
    return tuple(folds)


def subject_cluster_bootstrap(
    predictions: pd.DataFrame,
    *,
    metrics: Sequence[str] = ("accuracy", "macro_f1", "balanced_accuracy"),
    subject_column: str = "subject_id",
    truth_column: str = "true_label",
    predicted_column: str = "predicted_label",
    resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 2026,
) -> tuple[BootstrapInterval, ...]:
    """Resample participants with replacement and return percentile intervals.

    Resampling rows instead of participants would treat ten strokes from one
    person as ten independent observations and report an interval far narrower
    than the data support.
    """

    _validate_predictions(predictions, subject_column, truth_column, predicted_column)
    if resamples < 100:
        raise GeneralizationError("resamples must be at least 100 for a usable percentile")
    if not 0.5 < confidence < 1.0:
        raise GeneralizationError("confidence must lie strictly between 0.5 and 1.0")

    subjects = predictions[subject_column].astype(str).to_numpy()
    truth = predictions[truth_column].to_numpy(dtype=int)
    predicted = predictions[predicted_column].to_numpy(dtype=int)
    unique_subjects = np.unique(subjects)
    if unique_subjects.size < 2:
        raise GeneralizationError("At least two subjects are required to bootstrap")

    # Row indices grouped by subject, so a resample draws whole participants.
    order = np.argsort(subjects, kind="stable")
    sorted_subjects = subjects[order]
    boundaries = np.searchsorted(sorted_subjects, unique_subjects, side="left")
    ends = np.searchsorted(sorted_subjects, unique_subjects, side="right")
    groups = [order[start:end] for start, end in zip(boundaries, ends, strict=True)]

    functions = {name: _metric_function(name) for name in metrics}
    point = {name: function(truth, predicted) for name, function in functions.items()}

    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {name: [] for name in metrics}
    for _ in range(resamples):
        picked = rng.integers(0, len(groups), size=len(groups))
        index = np.concatenate([groups[position] for position in picked])
        sample_truth = truth[index]
        sample_predicted = predicted[index]
        for name, function in functions.items():
            draws[name].append(function(sample_truth, sample_predicted))

    tail = (1.0 - confidence) / 2.0
    return tuple(
        BootstrapInterval(
            metric=name,
            estimate=float(point[name]),
            lower=float(np.quantile(draws[name], tail)),
            upper=float(np.quantile(draws[name], 1.0 - tail)),
            confidence=confidence,
            resamples=resamples,
            subjects=int(unique_subjects.size),
        )
        for name in metrics
    )


def paired_subject_bootstrap(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    metric: str = "macro_f1",
    subject_column: str = "subject_id",
    sample_column: str = "sample_id",
    truth_column: str = "true_label",
    predicted_column: str = "predicted_label",
    resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare two systems on the participants and samples they share.

    The same resampled participants are scored under both systems, so the
    interval describes the *difference* and is not inflated by variation the two
    systems experience together.
    """

    for frame, name in ((left, "left"), (right, "right")):
        _validate_predictions(frame, subject_column, truth_column, predicted_column)
        if sample_column not in frame:
            raise GeneralizationError(f"{name} predictions are missing {sample_column}")

    merged = left.merge(
        right,
        on=[sample_column, subject_column, truth_column],
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    if merged.empty:
        raise GeneralizationError("The two prediction tables share no samples")

    function = _metric_function(metric)
    subjects = merged[subject_column].astype(str).to_numpy()
    truth = merged[truth_column].to_numpy(dtype=int)
    left_predicted = merged[f"{predicted_column}_left"].to_numpy(dtype=int)
    right_predicted = merged[f"{predicted_column}_right"].to_numpy(dtype=int)

    unique_subjects = np.unique(subjects)
    order = np.argsort(subjects, kind="stable")
    sorted_subjects = subjects[order]
    starts = np.searchsorted(sorted_subjects, unique_subjects, side="left")
    ends = np.searchsorted(sorted_subjects, unique_subjects, side="right")
    groups = [order[start:end] for start, end in zip(starts, ends, strict=True)]

    observed = function(truth, left_predicted) - function(truth, right_predicted)
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples, dtype=np.float64)
    for draw in range(resamples):
        picked = rng.integers(0, len(groups), size=len(groups))
        index = np.concatenate([groups[position] for position in picked])
        differences[draw] = function(truth[index], left_predicted[index]) - function(
            truth[index], right_predicted[index]
        )

    tail = (1.0 - confidence) / 2.0
    lower = float(np.quantile(differences, tail))
    upper = float(np.quantile(differences, 1.0 - tail))
    return {
        "metric": metric,
        "difference": float(observed),
        "lower": lower,
        "upper": upper,
        "confidence": confidence,
        "resamples": resamples,
        "paired_samples": len(merged),
        "subjects": int(unique_subjects.size),
        "excludes_zero": bool(lower > 0.0 or upper < 0.0),
    }


def multi_seed_subject_splits(
    subject_ids: Iterable[str],
    *,
    seeds: Sequence[int],
    train: float = 0.70,
    validation: float = 0.15,
    test: float = 0.15,
) -> dict[int, dict[str, str]]:
    """Return one subject-to-partition assignment per seed.

    A single split is one draw from the population of possible cohorts.
    Reporting several makes split luck visible instead of leaving it inside a
    single headline number.
    """

    from humidb_research.splits import make_subject_split

    if not seeds or len(set(seeds)) != len(seeds):
        raise GeneralizationError("seeds must be unique and non-empty")
    subjects = tuple(subject_ids)
    return {
        seed: make_subject_split(
            subjects, train=train, validation=validation, test=test, seed=seed
        ).assignment()
        for seed in seeds
    }


def summarize_across_seeds(
    results: Mapping[int, Mapping[str, float]],
    *,
    metric: str = "macro_f1",
) -> dict[str, Any]:
    """Aggregate one metric across split seeds without hiding the spread."""

    if not results:
        raise GeneralizationError("No seed results were supplied")
    values = []
    for seed, metrics in sorted(results.items()):
        if metric not in metrics:
            raise GeneralizationError(f"Seed {seed} has no {metric} value")
        values.append(float(metrics[metric]))
    array = np.asarray(values, dtype=np.float64)
    return {
        "metric": metric,
        "seeds": sorted(results),
        "values": values,
        "mean": float(array.mean()),
        "standard_deviation": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "range": float(array.max() - array.min()),
    }


def _validate_predictions(
    predictions: pd.DataFrame,
    subject_column: str,
    truth_column: str,
    predicted_column: str,
) -> None:
    missing = {subject_column, truth_column, predicted_column} - set(predictions.columns)
    if missing:
        raise GeneralizationError(f"Predictions are missing columns: {sorted(missing)}")
    if predictions.empty:
        raise GeneralizationError("Predictions table is empty")


def _metric_function(name: str) -> Callable[[np.ndarray[Any, Any], np.ndarray[Any, Any]], float]:
    if name == "accuracy":
        return _accuracy
    if name == "macro_f1":
        return _macro_f1
    if name == "balanced_accuracy":
        return _balanced_accuracy
    raise GeneralizationError(f"Unsupported bootstrap metric: {name}")


def _accuracy(truth: np.ndarray[Any, Any], predicted: np.ndarray[Any, Any]) -> float:
    return float(np.mean(truth == predicted))


def _macro_f1(truth: np.ndarray[Any, Any], predicted: np.ndarray[Any, Any]) -> float:
    scores = []
    for digit in DIGITS:
        true_positive = float(np.sum((truth == digit) & (predicted == digit)))
        predicted_positive = float(np.sum(predicted == digit))
        actual_positive = float(np.sum(truth == digit))
        if actual_positive == 0.0 and predicted_positive == 0.0:
            # The class is absent from this resample; averaging a zero here
            # would penalise a model for a class it was never shown.
            continue
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / actual_positive if actual_positive else 0.0
        denominator = precision + recall
        scores.append(2.0 * precision * recall / denominator if denominator else 0.0)
    return float(np.mean(scores)) if scores else math.nan


def _balanced_accuracy(truth: np.ndarray[Any, Any], predicted: np.ndarray[Any, Any]) -> float:
    recalls = []
    for digit in DIGITS:
        actual = truth == digit
        if not actual.any():
            continue
        recalls.append(float(np.mean(predicted[actual] == digit)))
    return float(np.mean(recalls)) if recalls else math.nan
