"""Aggregate-only experiment result records and auditable artifact writers.

The reporting layer deliberately stores class-level aggregates rather than
sample or subject identifiers.  Per-sample predictions can remain in a
restricted scratch location when error analysis requires them; the artifacts
created here are suitable for routine sharing and paper-figure generation.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Protocol, TextIO, cast

import pandas as pd


class ReportingError(ValueError):
    """Raised when a result is invalid or an artifact would be overwritten."""


class ModelSpecificationLike(Protocol):
    """Read-only portion of a model specification needed by the adapter."""

    @property
    def name(self) -> str: ...

    @property
    def family(self) -> str: ...

    @property
    def feature_group(self) -> str: ...

    @property
    def parameters(self) -> Mapping[str, Any]: ...


class ModelResultLike(Protocol):
    """Structural interface used without importing the optional modeling stack."""

    @property
    def specification(self) -> ModelSpecificationLike: ...

    @property
    def feature_columns(self) -> Sequence[str]: ...

    @property
    def categorical_columns(self) -> Sequence[str]: ...

    @property
    def best_parameters(self) -> Mapping[str, Any]: ...

    @property
    def inner_cv_best_score(self) -> float | None: ...

    @property
    def started_at(self) -> datetime: ...

    @property
    def finished_at(self) -> datetime: ...

    @property
    def fit_seconds(self) -> float: ...

    @property
    def prediction_seconds(self) -> float: ...

    @property
    def metrics(self) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Validated aggregate result for one classification evaluation.

    ``confusion`` follows the conventional ``[true_class][predicted_class]``
    layout. Class labels are strings so that JSON and CSV consumers preserve
    their exact display representation (for HuMIdb digits, use ``"0"`` through
    ``"9"``). All timestamps must be timezone-aware and are normalized to UTC.
    """

    run_id: str
    experiment: str
    model: str
    sensor_set: tuple[str, ...]
    split: str
    seed: int
    started_at: datetime
    finished_at: datetime
    n_samples: int
    metrics: Mapping[str, float]
    class_labels: tuple[str, ...]
    confusion: tuple[tuple[int, ...], ...]
    per_class_metrics: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    config_sha256: str | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text(self.run_id, "run_id")
        _require_text(self.experiment, "experiment")
        _require_text(self.model, "model")
        _require_text(self.split, "split")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ReportingError("seed must be a non-negative integer")
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, int):
            raise ReportingError("n_samples must be an integer")
        if self.n_samples <= 0:
            raise ReportingError("n_samples must be positive")

        sensors = tuple(_require_text(value, "sensor_set item") for value in self.sensor_set)
        if not sensors:
            raise ReportingError("sensor_set cannot be empty")
        if len(set(sensors)) != len(sensors):
            raise ReportingError("sensor_set cannot contain duplicates")
        object.__setattr__(self, "sensor_set", sensors)

        labels = tuple(_require_text(value, "class label") for value in self.class_labels)
        if not labels or len(set(labels)) != len(labels):
            raise ReportingError("class_labels must be non-empty and unique")
        object.__setattr__(self, "class_labels", labels)

        matrix = _validate_confusion(self.confusion, len(labels))
        if sum(sum(row) for row in matrix) != self.n_samples:
            raise ReportingError("confusion counts must sum to n_samples")
        object.__setattr__(self, "confusion", matrix)

        metrics = _validate_metrics(self.metrics)
        object.__setattr__(self, "metrics", metrics)
        per_class = _validate_per_class_metrics(self.per_class_metrics, labels)
        object.__setattr__(self, "per_class_metrics", per_class)

        started = _as_utc(self.started_at, "started_at")
        finished = _as_utc(self.finished_at, "finished_at")
        if finished < started:
            raise ReportingError("finished_at cannot precede started_at")
        object.__setattr__(self, "started_at", started)
        object.__setattr__(self, "finished_at", finished)

        if (
            self.config_sha256 is not None
            and re.fullmatch(r"[0-9a-f]{64}", self.config_sha256) is None
        ):
            raise ReportingError("config_sha256 must be a lowercase SHA-256 hex digest")
        parameters = dict(self.parameters)
        provenance = dict(self.provenance)
        _validate_json_object(parameters, "parameters")
        _validate_json_object(provenance, "provenance")
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "provenance", provenance)

    @property
    def duration_seconds(self) -> float:
        """Wall-clock duration represented by the recorded timestamps."""

        return (self.finished_at - self.started_at).total_seconds()

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""

        return {
            "schema_version": 1,
            "result_type": "aggregate_classification",
            "privacy": {
                "granularity": "aggregate",
                "contains_subject_identifiers": False,
                "contains_sample_predictions": False,
            },
            "run": {
                "id": self.run_id,
                "experiment": self.experiment,
                "model": self.model,
                "sensor_set": list(self.sensor_set),
                "split": self.split,
                "seed": self.seed,
                "started_at_utc": format_utc(self.started_at),
                "finished_at_utc": format_utc(self.finished_at),
                "duration_seconds": self.duration_seconds,
                "config_sha256": self.config_sha256,
            },
            "evaluation": {
                "n_samples": self.n_samples,
                "metrics": dict(sorted(self.metrics.items())),
                "per_class_metrics": {
                    label: dict(sorted(values.items()))
                    for label, values in self.per_class_metrics.items()
                },
                "class_labels": list(self.class_labels),
                "confusion_matrix": [list(row) for row in self.confusion],
                "confusion_layout": "rows=true, columns=predicted",
            },
            "parameters": dict(self.parameters),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> ClassificationResult:
        """Reconstruct a result written by :func:`write_result_bundle`."""

        try:
            if int(document["schema_version"]) != 1:
                raise ReportingError("unsupported result schema_version")
            run = document["run"]
            evaluation = document["evaluation"]
            if not isinstance(run, Mapping) or not isinstance(evaluation, Mapping):
                raise TypeError
            sensor_set = tuple(str(value) for value in _require_sequence(run["sensor_set"]))
            labels = tuple(str(value) for value in _require_sequence(evaluation["class_labels"]))
            raw_confusion = _require_sequence(evaluation["confusion_matrix"])
            confusion = tuple(
                tuple(_parse_confusion_count(value) for value in _require_sequence(row))
                for row in raw_confusion
            )
            raw_metrics = evaluation["metrics"]
            if not isinstance(raw_metrics, Mapping):
                raise TypeError
            metrics = _validate_metrics(raw_metrics)
            raw_per_class = evaluation.get("per_class_metrics", {})
            if not isinstance(raw_per_class, Mapping):
                raise TypeError
            per_class = {
                str(label): _validate_metrics(_string_mapping(values))
                for label, values in raw_per_class.items()
            }
            parameters = document.get("parameters", {})
            provenance = document.get("provenance", {})
            if not isinstance(parameters, Mapping) or not isinstance(provenance, Mapping):
                raise TypeError
            return cls(
                run_id=str(run["id"]),
                experiment=str(run["experiment"]),
                model=str(run["model"]),
                sensor_set=sensor_set,
                split=str(run["split"]),
                seed=int(run["seed"]),
                started_at=_parse_utc(str(run["started_at_utc"])),
                finished_at=_parse_utc(str(run["finished_at_utc"])),
                n_samples=int(evaluation["n_samples"]),
                metrics=metrics,
                class_labels=labels,
                confusion=confusion,
                per_class_metrics=per_class,
                config_sha256=(
                    None if run.get("config_sha256") is None else str(run["config_sha256"])
                ),
                parameters=dict(parameters),
                provenance=dict(provenance),
            )
        except (KeyError, OverflowError, TypeError, ValueError) as exc:
            if isinstance(exc, ReportingError):
                raise
            raise ReportingError("malformed classification result document") from exc


@dataclass(frozen=True, slots=True)
class ResultPaths:
    """Paths produced for a classification result bundle."""

    json: Path
    metrics_csv: Path
    confusion_csv: Path


def write_result_bundle(
    output_dir: str | Path,
    result: ClassificationResult,
) -> ResultPaths:
    """Write immutable JSON, long-form metric CSV, and confusion CSV artifacts."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    base = artifact_stem(
        created_at=result.finished_at,
        experiment=result.experiment,
        model=result.model,
        sensor_set=result.sensor_set,
        split=result.split,
        artifact=_result_variant(result),
    )
    paths = ResultPaths(
        json=destination / f"{base}.json",
        metrics_csv=destination / f"{base}__metrics.csv",
        confusion_csv=destination / f"{base}__confusion.csv",
    )
    _assert_new(paths.json, paths.metrics_csv, paths.confusion_csv)

    _write_json(paths.json, result.to_dict())
    common = _flat_metadata(result)
    with _open_csv_exclusive(paths.metrics_csv) as handle:
        fieldnames = [*common, "scope", "class_label", "metric", "value"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for metric, value in sorted(result.metrics.items()):
            writer.writerow(
                {
                    **common,
                    "scope": "overall",
                    "class_label": None,
                    "metric": metric,
                    "value": value,
                }
            )
        for label, class_metrics in result.per_class_metrics.items():
            for metric, value in sorted(class_metrics.items()):
                writer.writerow(
                    {
                        **common,
                        "scope": "class",
                        "class_label": label,
                        "metric": metric,
                        "value": value,
                    }
                )
        handle.flush()
        os.fsync(handle.fileno())
    with _open_csv_exclusive(paths.confusion_csv) as handle:
        fieldnames = [*common, "true_label", "predicted_label", "count"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row_index, true_label in enumerate(result.class_labels):
            for column_index, predicted_label in enumerate(result.class_labels):
                writer.writerow(
                    {
                        **common,
                        "true_label": true_label,
                        "predicted_label": predicted_label,
                        "count": result.confusion[row_index][column_index],
                    }
                )
        handle.flush()
        os.fsync(handle.fileno())
    return paths


def classification_result_from_model_result(
    model_result: ModelResultLike,
    *,
    run_id: str,
    experiment: str,
    sensor_set: Sequence[str],
    split: str,
    seed: int,
    config_sha256: str | None = None,
) -> ClassificationResult:
    """Adapt a classical ``ModelResult`` without importing ``models.py``.

    Only aggregate evaluation fields are copied. Predictions and subject IDs
    intentionally remain outside the shareable result bundle.
    """

    metrics_root = _string_mapping(model_result.metrics)
    splits = _string_mapping(metrics_root.get("splits"))
    split_metrics = _string_mapping(splits.get(split))
    raw_confusion = _require_sequence(split_metrics.get("confusion_matrix"))
    confusion = tuple(
        tuple(_parse_confusion_count(value) for value in _require_sequence(row))
        for row in raw_confusion
    )
    labels = tuple(str(index) for index in range(len(confusion)))
    if not labels:
        raise ReportingError(f"model result has an empty confusion matrix for split {split!r}")
    raw_per_class = _string_mapping(split_metrics.get("per_class"))
    per_class = {
        label: _validate_metrics(_string_mapping(raw_per_class.get(label))) for label in labels
    }
    excluded = {"samples", "subjects", "per_class", "confusion_matrix"}
    overall_metrics = _validate_metrics(
        {key: value for key, value in split_metrics.items() if key not in excluded}
    )
    n_samples = _positive_integer(split_metrics.get("samples"), "samples")
    n_subjects = _positive_integer(split_metrics.get("subjects"), "subjects")
    specification = model_result.specification
    return ClassificationResult(
        run_id=run_id,
        experiment=experiment,
        model=specification.name,
        sensor_set=tuple(sensor_set),
        split=split,
        seed=seed,
        started_at=model_result.started_at,
        finished_at=model_result.finished_at,
        n_samples=n_samples,
        metrics=overall_metrics,
        class_labels=labels,
        confusion=confusion,
        per_class_metrics=per_class,
        config_sha256=config_sha256,
        parameters={
            "model_family": specification.family,
            "feature_group": specification.feature_group,
            "requested_parameters": dict(specification.parameters),
            "best_parameters": dict(model_result.best_parameters),
            "inner_cv_best_score": model_result.inner_cv_best_score,
            "feature_columns": list(model_result.feature_columns),
            "categorical_columns": list(model_result.categorical_columns),
        },
        provenance={
            "adapter": "classification_result_from_model_result",
            "fit_seconds": model_result.fit_seconds,
            "prediction_seconds": model_result.prediction_seconds,
            "evaluation_subject_count": n_subjects,
        },
    )


def read_result(path: str | Path) -> ClassificationResult:
    """Read and validate an aggregate result JSON document."""

    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportingError(f"Cannot read result JSON: {source}") from exc
    if not isinstance(document, Mapping):
        raise ReportingError("result JSON root must be an object")
    return ClassificationResult.from_dict(document)


def metric_comparison_table(
    results: Iterable[ClassificationResult],
    *,
    sort_by: str | None = None,
    ascending: bool = False,
) -> pd.DataFrame:
    """Build a wide, analysis-ready table with one row per evaluated run."""

    records = tuple(results)
    if not records:
        raise ReportingError("at least one result is required")
    metadata_columns = [
        "finished_at_utc",
        "run_id",
        "experiment",
        "model",
        "sensor_set",
        "split",
        "seed",
        "n_samples",
        "duration_seconds",
        "config_sha256",
    ]
    metric_names = sorted({name for result in records for name in result.metrics})
    collisions = set(metadata_columns).intersection(metric_names)
    if collisions:
        raise ReportingError(f"metric names collide with metadata columns: {sorted(collisions)}")

    rows: list[dict[str, Any]] = []
    for result in records:
        row: dict[str, Any] = {
            "finished_at_utc": format_utc(result.finished_at),
            "run_id": result.run_id,
            "experiment": result.experiment,
            "model": result.model,
            "sensor_set": "+".join(result.sensor_set),
            "split": result.split,
            "seed": result.seed,
            "n_samples": result.n_samples,
            "duration_seconds": result.duration_seconds,
            "config_sha256": result.config_sha256,
        }
        row.update(result.metrics)
        rows.append(row)
    table = pd.DataFrame(rows, columns=[*metadata_columns, *metric_names])
    if sort_by is not None:
        if sort_by not in table.columns:
            raise ReportingError(f"unknown comparison sort column: {sort_by}")
        table = table.sort_values(sort_by, ascending=ascending, kind="stable").reset_index(
            drop=True
        )
    return table


def write_metric_comparison(
    output_dir: str | Path,
    results: Iterable[ClassificationResult],
    *,
    study_name: str,
    created_at: datetime | None = None,
    sort_by: str | None = None,
    ascending: bool = False,
) -> Path:
    """Persist a timestamped wide comparison table without overwriting prior runs."""

    table = metric_comparison_table(results, sort_by=sort_by, ascending=ascending)
    timestamp = _as_utc(created_at or datetime.now(UTC), "created_at")
    stem = artifact_stem(
        created_at=timestamp,
        experiment=study_name,
        model="all-models",
        sensor_set=("all-sensor-sets",),
        split="comparison",
        artifact="metric-table",
    )
    destination = Path(output_dir) / f"{stem}.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    _assert_new(destination)
    try:
        with destination.open("x", encoding="utf-8", newline="") as handle:
            table.to_csv(handle, index=False, lineterminator="\n")
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ReportingError(f"Refusing to overwrite existing artifact: {destination}") from exc
    return destination


def artifact_stem(
    *,
    created_at: datetime,
    experiment: str,
    model: str,
    sensor_set: Sequence[str],
    split: str,
    artifact: str,
) -> str:
    """Build a sortable filename stem containing only aggregate configuration fields."""

    utc_timestamp = _as_utc(created_at, "created_at")
    timestamp = utc_timestamp.strftime("%Y%m%dT%H%M%S")
    if utc_timestamp.microsecond:
        timestamp += f"{utc_timestamp.microsecond:06d}"
    timestamp += "Z"
    sensors = "-".join(_slug(value, maximum=24) for value in sensor_set)
    if not sensors:
        raise ReportingError("sensor_set cannot be empty")
    return "__".join(
        (
            timestamp,
            _slug(experiment),
            _slug(model),
            _slug(sensors, maximum=96),
            _slug(split),
            _slug(artifact),
        )
    )


def format_utc(value: datetime) -> str:
    """Format a timezone-aware timestamp as ISO 8601 UTC."""

    return _as_utc(value, "timestamp").isoformat().replace("+00:00", "Z")


def _validate_confusion(
    value: Sequence[Sequence[object]], expected_size: int
) -> tuple[tuple[int, ...], ...]:
    rows: list[tuple[int, ...]] = []
    if len(value) != expected_size:
        raise ReportingError("confusion must have one row per class label")
    for raw_row in value:
        if len(raw_row) != expected_size:
            raise ReportingError("confusion must be square")
        row: list[int] = []
        for count in raw_row:
            if isinstance(count, bool) or not isinstance(count, Integral) or int(count) < 0:
                raise ReportingError("confusion counts must be non-negative integers")
            row.append(int(count))
        rows.append(tuple(row))
    return tuple(rows)


def _flat_metadata(result: ClassificationResult) -> dict[str, str | int | float | None]:
    return {
        "finished_at_utc": format_utc(result.finished_at),
        "run_id": result.run_id,
        "experiment": result.experiment,
        "model": result.model,
        "sensor_set": "+".join(result.sensor_set),
        "split": result.split,
        "seed": result.seed,
        "n_samples": result.n_samples,
        "duration_seconds": result.duration_seconds,
        "config_sha256": result.config_sha256,
    }


def _result_variant(result: ClassificationResult) -> str:
    variant = f"result-seed-{result.seed}"
    if result.config_sha256 is not None:
        variant += f"-cfg-{result.config_sha256[:10]}"
    return variant


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(
                document,
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ReportingError(f"Refusing to overwrite existing artifact: {path}") from exc


def _open_csv_exclusive(path: Path) -> TextIO:
    try:
        return path.open("x", encoding="utf-8", newline="")
    except FileExistsError as exc:
        raise ReportingError(f"Refusing to overwrite existing artifact: {path}") from exc


def _assert_new(*paths: Path) -> None:
    existing = [path for path in paths if path.exists()]
    if existing:
        raise ReportingError(f"Refusing to overwrite existing artifact: {existing[0]}")


def _as_utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ReportingError(f"{name} must be a timezone-aware datetime")
    return value.astimezone(UTC)


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ReportingError(f"invalid UTC timestamp: {value!r}") from exc
    return _as_utc(parsed, "timestamp")


def _require_text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReportingError(f"{name} must be a non-empty string")
    return value.strip()


def _slug(value: str, maximum: int = 48) -> str:
    text = _require_text(value, "filename field")
    slug = re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")
    if not slug:
        raise ReportingError(f"filename field has no safe characters: {value!r}")
    return slug[:maximum].rstrip("-")


def _validate_json_object(value: Mapping[str, Any], name: str) -> None:
    if any(not isinstance(key, str) or not key for key in value):
        raise ReportingError(f"{name} keys must be non-empty strings")
    try:
        json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ReportingError(f"{name} must be JSON-serializable and finite") from exc
    _reject_identifier_fields(value, name)


def _require_sequence(value: object) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError
    return value


def _parse_confusion_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError
    return int(value)


def _validate_metrics(value: Mapping[str, object]) -> dict[str, float]:
    if not value:
        raise ReportingError("at least one metric is required")
    metrics: dict[str, float] = {}
    for raw_name, raw_value in value.items():
        name = _require_text(raw_name, "metric name")
        if isinstance(raw_value, bool) or not isinstance(raw_value, Real):
            raise ReportingError(f"metric {name!r} must be numeric")
        numeric = float(raw_value)
        if not math.isfinite(numeric):
            raise ReportingError(f"metric {name!r} must be finite")
        metrics[name] = numeric
    return metrics


def _validate_per_class_metrics(
    value: Mapping[str, Mapping[str, float]], labels: Sequence[str]
) -> dict[str, dict[str, float]]:
    if not value:
        return {}
    if set(value) != set(labels):
        raise ReportingError("per_class_metrics keys must exactly match class_labels")
    return {label: _validate_metrics(value[label]) for label in labels}


def _string_mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ReportingError("expected an object with string keys")
    return cast(Mapping[str, object], value)


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ReportingError(f"{name} must be a positive integer")
    return int(value)


def _reject_identifier_fields(value: Any, location: str) -> None:
    """Prevent accidental publication of participant-level identifiers."""

    if isinstance(value, Mapping):
        for key, nested in value.items():
            normalized = re.sub(r"[^a-z0-9]+", "_", str(key).casefold()).strip("_")
            if re.fullmatch(r"(?:subject|participant|user)_?ids?", normalized):
                raise ReportingError(
                    f"{location} cannot contain participant identifier field {key!r}"
                )
            _reject_identifier_fields(nested, f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _reject_identifier_fields(nested, f"{location}[{index}]")
