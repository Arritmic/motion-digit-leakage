"""Leakage-auditable handcrafted features for HuMIdb digit recordings.

The functions in this module deliberately keep nuisance controls separate from
motion features.  A caller can therefore quantify how well duration, recording
order, orientation, or device metadata predict the digit without accidentally
feeding those variables to the primary motion-only model.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from humidb_research.signals import LoadedSignal

FEATURE_EXTRACTOR_VERSION = "handcrafted-v1"
IDENTIFIER_COLUMNS = ("sample_id", "subject_id", "session_id", "label")

Representation = Literal["axes", "magnitude", "axes_and_magnitude"]

# "none" reproduces every result recorded before the rate study and stays the
# default. "antialias" low-passes before decimating, which is required for a
# sampling-rate ablation: plain interpolation onto a coarse grid folds
# high-frequency stroke energy back into the passband, so the measured loss
# would be part mitigation and part artefact.
ResampleFilter = Literal["none", "antialias"]


class FeatureError(ValueError):
    """Raised when samples or a persisted feature cache are invalid."""


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Settings that fully determine handcrafted signal features."""

    sensors: tuple[str, ...]
    representation: Representation = "axes_and_magnitude"
    resample_hz: float = 50.0
    resample_filter: ResampleFilter = "none"
    frequency_bands_hz: tuple[tuple[float, float], ...] = (
        (0.0, 1.0),
        (1.0, 3.0),
        (3.0, 8.0),
        (8.0, 20.0),
    )
    minimum_rows: int = 4

    def __post_init__(self) -> None:
        if not self.sensors or len(set(self.sensors)) != len(self.sensors):
            raise FeatureError("FeatureSpec.sensors must be unique and non-empty")
        if self.representation not in {"axes", "magnitude", "axes_and_magnitude"}:
            raise FeatureError(f"Unknown representation: {self.representation}")
        if not math.isfinite(self.resample_hz) or self.resample_hz <= 0:
            raise FeatureError("resample_hz must be finite and greater than zero")
        if self.resample_filter not in {"none", "antialias"}:
            raise FeatureError(f"Unknown resample_filter: {self.resample_filter}")
        if self.minimum_rows < 2:
            raise FeatureError("minimum_rows must be at least two")
        for lower, upper in self.frequency_bands_hz:
            if not (math.isfinite(lower) and math.isfinite(upper) and 0 <= lower < upper):
                raise FeatureError(f"Invalid frequency band: {(lower, upper)}")


@dataclass(frozen=True, slots=True)
class FeatureSelectionSpec:
    """Auditable glob filters applied to already extracted feature columns.

    Patterns use :mod:`fnmatch` syntax and match complete column names. Include
    patterns form a union; when none are supplied every available column is a
    candidate. Excludes are applied last. By default every pattern must match
    at least one available column so a typo cannot silently change an
    experiment.
    """

    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    require_pattern_match: bool = True

    def __post_init__(self) -> None:
        for name, patterns in (("include", self.include), ("exclude", self.exclude)):
            if len(set(patterns)) != len(patterns):
                raise FeatureError(f"Feature-selection {name} patterns must be unique")
            if any(not isinstance(pattern, str) or not pattern.strip() for pattern in patterns):
                raise FeatureError(f"Feature-selection {name} patterns must be non-empty strings")

    def document(self) -> dict[str, Any]:
        """Return a JSON-ready representation for experiment provenance."""

        return {
            "include": list(self.include),
            "exclude": list(self.exclude),
            "require_pattern_match": self.require_pattern_match,
        }


MetadataValue = str | int | float | bool | None


@dataclass(frozen=True, slots=True)
class DigitFeatureSample:
    """One labeled digit instance with already parsed motion signals."""

    sample_id: str
    subject_id: str
    session_id: str
    digit: int
    signals: Mapping[str, LoadedSignal | pd.DataFrame]
    device_metadata: Mapping[str, MetadataValue] = field(default_factory=dict)
    task_start_ms: int | None = None


@dataclass(frozen=True, slots=True)
class FeatureCacheSpec:
    """Content-addressing inputs for a feature table."""

    source_fingerprint: str
    feature_spec: FeatureSpec
    extractor_version: str = FEATURE_EXTRACTOR_VERSION
    crop_policy: str = "caller_supplied_signal_window"

    def document(self) -> dict[str, Any]:
        return {
            "source_fingerprint": self.source_fingerprint,
            "feature_spec": {
                "sensors": list(self.feature_spec.sensors),
                "representation": self.feature_spec.representation,
                "resample_hz": self.feature_spec.resample_hz,
                "frequency_bands_hz": [list(band) for band in self.feature_spec.frequency_bands_hz],
                "minimum_rows": self.feature_spec.minimum_rows,
            },
            "extractor_version": self.extractor_version,
            "crop_policy": self.crop_policy,
        }

    @property
    def key(self) -> str:
        payload = _canonical_json(self.document()).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class FeatureCacheResult:
    table: pd.DataFrame
    directory: Path
    key: str
    hit: bool
    table_sha256: str


def build_digit_feature_table(
    samples: Iterable[DigitFeatureSample],
    spec: FeatureSpec,
) -> pd.DataFrame:
    """Extract one row per digit and add explicitly prefixed nuisance controls.

    Signal files must have duplicate timestamps resolved by :func:`load_sensor`
    before this function is called. Every requested sensor is required; this
    creates a strict, directly comparable fusion cohort rather than silently
    imputing entire missing modalities.
    """

    rows: list[dict[str, MetadataValue | float]] = []
    seen: set[str] = set()
    for sample in samples:
        _validate_sample(sample, spec, seen)
        row: dict[str, MetadataValue | float] = {
            "sample_id": sample.sample_id,
            "subject_id": sample.subject_id,
            "session_id": sample.session_id,
            "label": sample.digit,
        }
        starts: list[int] = []
        durations: list[float] = []
        row_counts: list[int] = []
        for sensor in spec.sensors:
            loaded = sample.signals[sensor]
            sensor_key = _sensor_key(sensor)
            extracted, controls = extract_signal_features(loaded, sensor_key, spec)
            row.update(extracted)
            row.update(controls)
            starts.append(int(controls[f"control__start_ms__{sensor_key}"]))
            durations.append(float(controls[f"control__duration_s__{sensor_key}"]))
            row_counts.append(int(controls[f"control__row_count__{sensor_key}"]))

        # Sensor-aggregated controls make the intended control models independent
        # of a particular ablation's sensor naming.
        row["control__start_ms"] = float(
            sample.task_start_ms if sample.task_start_ms is not None else np.median(starts)
        )
        row["control__duration_s"] = float(np.median(durations))
        row["control__row_count"] = float(sum(row_counts))
        for key, value in sorted(sample.device_metadata.items()):
            row[f"device__{_safe_column_token(key)}"] = value
        rows.append(row)

    if not rows:
        raise FeatureError("Cannot build a feature table from zero samples")
    table = pd.DataFrame.from_records(rows)
    table = _add_chronology_controls(table)
    _validate_feature_table(table)
    return table.sort_values(["subject_id", "session_id", "label", "sample_id"]).reset_index(
        drop=True
    )


def extract_signal_features(
    loaded: LoadedSignal | pd.DataFrame,
    sensor_key: str,
    spec: FeatureSpec,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return primary motion features and separately named nuisance controls.

    A raw :class:`LoadedSignal` uses ``timestamp_ms``. A touch-oracle crop from
    :func:`humidb_research.digits.crop_signal_to_window` uses ``time_ms`` and is
    accepted directly, ensuring epoch timestamps never enter primary features.
    Pass ``DigitFeatureSample.task_start_ms`` separately when a chronology
    control is desired for such a cropped sample.
    """

    frame = loaded.frame if isinstance(loaded, LoadedSignal) else loaded
    source = loaded.path if isinstance(loaded, LoadedSignal) else Path("<in-memory-window>")
    if len(frame) < spec.minimum_rows:
        raise FeatureError(
            f"{source} has {len(frame)} rows; at least {spec.minimum_rows} are required"
        )
    time_column = "timestamp_ms" if "timestamp_ms" in frame else "time_ms"
    if time_column not in frame:
        raise FeatureError(f"Signal frame must contain timestamp_ms or time_ms: {source}")
    timestamps = frame[time_column].to_numpy(dtype=np.int64, copy=False)
    if np.any(np.diff(timestamps) <= 0):
        raise FeatureError(f"Timestamps must be strictly increasing after deduplication: {source}")
    duration_s = float((timestamps[-1] - timestamps[0]) / 1000.0)
    if duration_s <= 0:
        raise FeatureError(f"Recording duration must be positive: {source}")

    raw_rows = loaded.raw_rows if isinstance(loaded, LoadedSignal) else len(frame)
    duplicates_removed = loaded.duplicate_rows_removed if isinstance(loaded, LoadedSignal) else 0

    controls: dict[str, float] = {
        f"control__start_ms__{sensor_key}": float(timestamps[0]),
        f"control__duration_s__{sensor_key}": duration_s,
        f"control__row_count__{sensor_key}": float(len(frame)),
        f"control__effective_hz__{sensor_key}": float((len(frame) - 1) / duration_s),
        f"control__duplicate_fraction__{sensor_key}": (
            float(duplicates_removed / raw_rows) if raw_rows else 0.0
        ),
    }
    orientation = frame["orientation"].to_numpy(dtype=float, copy=False)
    controls.update(
        {
            f"control__orientation_first__{sensor_key}": float(orientation[0]),
            f"control__orientation_last__{sensor_key}": float(orientation[-1]),
            f"control__orientation_nunique__{sensor_key}": float(np.unique(orientation).size),
            f"control__orientation_change_rate__{sensor_key}": float(
                np.mean(orientation[1:] != orientation[:-1])
            ),
        }
    )

    channels = _representation_channels(frame, spec.representation)
    features: dict[str, float] = {}
    for channel_name, values in channels.items():
        grid, resampled = _resample(
            timestamps, values, spec.resample_hz, spec.resample_filter
        )
        prefix = f"feature__{sensor_key}__{channel_name}"
        features.update(_time_features(resampled, prefix))
        features.update(
            _frequency_features(
                resampled,
                spec.resample_hz,
                spec.frequency_bands_hz,
                prefix,
            )
        )
        if len(grid) > 1:
            derivative = np.diff(resampled) * spec.resample_hz
            features[f"{prefix}__derivative_rms"] = _rms(derivative)
            features[f"{prefix}__derivative_mean_abs"] = float(np.mean(np.abs(derivative)))
        else:  # pragma: no cover - minimum duration normally prevents this
            features[f"{prefix}__derivative_rms"] = 0.0
            features[f"{prefix}__derivative_mean_abs"] = 0.0
    if not all(math.isfinite(value) for value in features.values()):
        raise FeatureError(f"Non-finite feature extracted from {source}")
    return features, controls


def feature_columns(
    table: pd.DataFrame,
    group: str,
    *,
    sensors: Sequence[str] = (),
    selection: FeatureSelectionSpec | None = None,
) -> tuple[str, ...]:
    """Select a named, reviewable feature family from a table.

    ``handcrafted`` never includes duration, chronology, orientation, recording
    density, identifiers, or device metadata. Controls must be requested by
    name, making leakage probes visible in the resolved run configuration.
    """

    prefixes: dict[str, tuple[str, ...]] = {
        "handcrafted": ("feature__",),
        "duration": ("control__duration_s", "control__row_count", "control__effective_hz"),
        "chronology": ("control__chronology_", "control__start_offset_s"),
        "orientation": ("control__orientation_",),
        "device_metadata": ("device__",),
        "all_controls": ("control__", "device__"),
    }
    if group not in prefixes:
        raise FeatureError(f"Unknown feature group: {group}")
    selected = [
        str(column)
        for column in table.columns
        if any(str(column).startswith(prefix) for prefix in prefixes[group])
    ]
    if group == "handcrafted" and sensors:
        sensor_prefixes = tuple(f"feature__{_sensor_key(sensor)}__" for sensor in sensors)
        selected = [column for column in selected if column.startswith(sensor_prefixes)]
    if not selected:
        raise FeatureError(f"No columns found for feature group {group!r}")
    available = tuple(sorted(selected))
    return select_feature_columns(available, selection) if selection is not None else available


def select_feature_columns(
    columns: Sequence[str],
    selection: FeatureSelectionSpec,
) -> tuple[str, ...]:
    """Apply a validated include/exclude specification to feature names."""

    available = tuple(sorted(dict.fromkeys(str(column) for column in columns)))
    if not available:
        raise FeatureError("Cannot select from zero available feature columns")

    def matches(pattern: str) -> tuple[str, ...]:
        return tuple(column for column in available if fnmatchcase(column, pattern))

    match_counts = {
        pattern: len(matches(pattern)) for pattern in (*selection.include, *selection.exclude)
    }
    if selection.require_pattern_match:
        unmatched = sorted(pattern for pattern, count in match_counts.items() if count == 0)
        if unmatched:
            raise FeatureError(f"Feature-selection patterns matched no columns: {unmatched}")

    if selection.include:
        included = {column for pattern in selection.include for column in matches(pattern)}
    else:
        included = set(available)
    excluded = {column for pattern in selection.exclude for column in matches(pattern)}
    selected = tuple(
        column for column in available if column in included and column not in excluded
    )
    if not selected:
        raise FeatureError(
            "Feature selection removed every available column; adjust include/exclude patterns"
        )
    return selected


def feature_catalog(table: pd.DataFrame) -> pd.DataFrame:
    """Describe model and control columns without exposing sample values."""

    rows: list[dict[str, str]] = []
    for value in sorted(str(column) for column in table.columns):
        if value.startswith("feature__"):
            parts = value.split("__", maxsplit=3)
            if len(parts) != 4:
                raise FeatureError(f"Malformed handcrafted feature column: {value}")
            family, sensor, channel, statistic = parts
        elif value.startswith("control__"):
            family, sensor, channel, statistic = "control", "", "", value.removeprefix("control__")
        elif value.startswith("device__"):
            family, sensor, channel, statistic = "device", "", "", value.removeprefix("device__")
        else:
            continue
        rows.append(
            {
                "column": value,
                "family": family,
                "sensor": sensor,
                "channel": channel,
                "statistic": statistic,
            }
        )
    return pd.DataFrame.from_records(
        rows,
        columns=["column", "family", "sensor", "channel", "statistic"],
    )


def fingerprint_source_files(paths: Iterable[str | Path], *, root: str | Path | None = None) -> str:
    """Hash path, size, and nanosecond mtime for fast cache invalidation.

    This is an inventory fingerprint, not a cryptographic hash of licensed raw
    content. The distinction is recorded in feature-cache metadata.
    """

    base = Path(root).resolve() if root is not None else None
    records: list[tuple[str, int, int]] = []
    for value in paths:
        path = Path(value).resolve()
        if not path.is_file():
            raise FeatureError(f"Source feature file does not exist: {path}")
        try:
            name = str(path.relative_to(base)) if base is not None else str(path)
        except ValueError as exc:
            raise FeatureError(f"Source path is outside fingerprint root: {path}") from exc
        stat = path.stat()
        records.append((name, stat.st_size, stat.st_mtime_ns))
    if not records:
        raise FeatureError("At least one source file is required for a fingerprint")
    return hashlib.sha256(_canonical_json(sorted(records)).encode("utf-8")).hexdigest()


def get_or_create_feature_cache(
    cache_root: str | Path,
    cache_spec: FeatureCacheSpec,
    builder: Callable[[], pd.DataFrame],
) -> FeatureCacheResult:
    """Load a verified content-addressed CSV cache or build it exactly once."""

    root = Path(cache_root)
    destination = root / cache_spec.key
    if destination.is_dir():
        return _load_feature_cache(destination, cache_spec)

    table = builder()
    _validate_feature_table(table)
    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{cache_spec.key[:12]}-", dir=root))
    try:
        table_path = temporary / "features.csv"
        _write_dataframe(table_path, table)
        table_sha256 = _sha256_file(table_path)
        metadata = {
            "schema_version": 1,
            "cache_key": cache_spec.key,
            "created_at_utc": _utc_now(),
            "row_count": len(table),
            "column_count": len(table.columns),
            "columns": list(table.columns),
            "table_sha256": table_sha256,
            "specification": cache_spec.document(),
            "source_fingerprint_note": (
                "Inventory hash of relative path, byte size, and nanosecond mtime; not raw bytes."
            ),
        }
        _write_json(temporary / "metadata.json", metadata)
        try:
            os.rename(temporary, destination)
        except FileExistsError:
            # A concurrent worker won. Its content-addressed cache must still
            # pass all validation before use.
            _remove_empty_or_owned_cache_temp(temporary)
            return _load_feature_cache(destination, cache_spec)
    except Exception:
        _remove_empty_or_owned_cache_temp(temporary)
        raise
    return FeatureCacheResult(table, destination, cache_spec.key, False, table_sha256)


def _load_feature_cache(directory: Path, expected: FeatureCacheSpec) -> FeatureCacheResult:
    metadata_path = directory / "metadata.json"
    table_path = directory / "features.csv"
    try:
        metadata = cast(dict[str, Any], json.loads(metadata_path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise FeatureError(f"Unreadable feature cache metadata: {metadata_path}") from exc
    if metadata.get("cache_key") != expected.key:
        raise FeatureError(f"Feature cache key mismatch in {metadata_path}")
    if metadata.get("specification") != expected.document():
        raise FeatureError(f"Feature cache specification mismatch in {metadata_path}")
    expected_sha = str(metadata.get("table_sha256", ""))
    actual_sha = _sha256_file(table_path)
    if not expected_sha or actual_sha != expected_sha:
        raise FeatureError(f"Feature table checksum mismatch: {table_path}")
    table = pd.read_csv(
        table_path,
        dtype={"sample_id": "string", "subject_id": "string", "session_id": "string"},
    )
    _validate_feature_table(table)
    if len(table) != int(metadata.get("row_count", -1)):
        raise FeatureError(f"Feature cache row count mismatch: {table_path}")
    return FeatureCacheResult(table, directory, expected.key, True, actual_sha)


def _validate_sample(sample: DigitFeatureSample, spec: FeatureSpec, seen: set[str]) -> None:
    if not sample.sample_id or sample.sample_id in seen:
        raise FeatureError(f"Sample IDs must be non-empty and unique: {sample.sample_id!r}")
    seen.add(sample.sample_id)
    if not sample.subject_id or not sample.session_id:
        raise FeatureError("subject_id and session_id must be non-empty")
    if (
        isinstance(sample.digit, bool)
        or not isinstance(sample.digit, int)
        or not 0 <= sample.digit <= 9
    ):
        raise FeatureError(f"Digit label must be an integer from 0 to 9: {sample.digit!r}")
    if sample.task_start_ms is not None and (
        isinstance(sample.task_start_ms, bool) or not isinstance(sample.task_start_ms, int)
    ):
        raise FeatureError("task_start_ms must be an integer when provided")
    missing = set(spec.sensors) - set(sample.signals)
    if missing:
        raise FeatureError(f"Sample {sample.sample_id} is missing sensors: {sorted(missing)}")


def _representation_channels(
    frame: pd.DataFrame, representation: Representation
) -> dict[str, np.ndarray[Any, np.dtype[np.float64]]]:
    signal_columns = [column for column in ("x", "y", "z", "value") if column in frame]
    if not signal_columns:
        raise FeatureError("Signal frame has no known numeric channel")
    result: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {}
    if representation in {"axes", "axes_and_magnitude"}:
        result.update(
            {
                column: frame[column].to_numpy(dtype=np.float64, copy=False)
                for column in signal_columns
            }
        )
    if representation in {"magnitude", "axes_and_magnitude"}:
        matrix = frame[signal_columns].to_numpy(dtype=np.float64, copy=False)
        result["magnitude"] = np.linalg.norm(matrix, axis=1)
    return result


def _resample(
    timestamps_ms: np.ndarray[Any, np.dtype[np.int64]],
    values: np.ndarray[Any, np.dtype[np.float64]],
    target_hz: float,
    resample_filter: ResampleFilter = "none",
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]]:
    seconds = (timestamps_ms - timestamps_ms[0]).astype(np.float64) / 1000.0
    duration = float(seconds[-1])
    if resample_filter == "antialias":
        from humidb_research.sequences import decimate_to_rate

        source_hz = float((seconds.size - 1) / duration) if duration > 0 else target_hz
        return decimate_to_rate(seconds, values, source_hz, target_hz)
    count = max(2, math.floor(duration * target_hz) + 1)
    grid = np.linspace(0.0, duration, count, dtype=np.float64)
    return grid, np.interp(grid, seconds, values).astype(np.float64, copy=False)


def _time_features(values: np.ndarray[Any, np.dtype[np.float64]], prefix: str) -> dict[str, float]:
    mean = float(np.mean(values))
    centered = values - mean
    std = float(np.std(values))
    quantiles = np.quantile(values, [0.05, 0.25, 0.50, 0.75, 0.95])
    median = float(quantiles[2])
    mad = float(np.median(np.abs(values - median)))
    rms = _rms(values)
    skew = float(np.mean(centered**3) / std**3) if std > 1e-12 else 0.0
    kurtosis = float(np.mean(centered**4) / std**4 - 3.0) if std > 1e-12 else 0.0
    zero_crossing = float(np.mean(np.signbit(centered[1:]) != np.signbit(centered[:-1])))
    lag1 = (
        float(np.corrcoef(values[:-1], values[1:])[0, 1])
        if len(values) > 2 and np.std(values[:-1]) > 1e-12 and np.std(values[1:]) > 1e-12
        else 0.0
    )
    return {
        f"{prefix}__mean": mean,
        f"{prefix}__std": std,
        f"{prefix}__minimum": float(np.min(values)),
        f"{prefix}__maximum": float(np.max(values)),
        f"{prefix}__range": float(np.ptp(values)),
        f"{prefix}__p05": float(quantiles[0]),
        f"{prefix}__p25": float(quantiles[1]),
        f"{prefix}__median": median,
        f"{prefix}__p75": float(quantiles[3]),
        f"{prefix}__p95": float(quantiles[4]),
        f"{prefix}__iqr": float(quantiles[3] - quantiles[1]),
        f"{prefix}__mad": mad,
        f"{prefix}__mean_abs": float(np.mean(np.abs(values))),
        f"{prefix}__rms": rms,
        f"{prefix}__crest_factor": float(np.max(np.abs(values)) / rms) if rms > 1e-12 else 0.0,
        f"{prefix}__skewness": skew,
        f"{prefix}__excess_kurtosis": kurtosis,
        f"{prefix}__zero_crossing_rate": zero_crossing,
        f"{prefix}__autocorrelation_lag1": lag1,
    }


def _frequency_features(
    values: np.ndarray[Any, np.dtype[np.float64]],
    sampling_hz: float,
    bands: Sequence[tuple[float, float]],
    prefix: str,
) -> dict[str, float]:
    centered = values - np.mean(values)
    spectrum = np.fft.rfft(centered)
    power = np.abs(spectrum) ** 2
    frequencies = np.fft.rfftfreq(len(values), d=1.0 / sampling_hz)
    if len(power):
        power[0] = 0.0
    total = float(np.sum(power))
    if total <= np.finfo(np.float64).eps:
        centroid = entropy = bandwidth = dominant = 0.0
        normalized = np.zeros_like(power)
    else:
        normalized = power / total
        centroid = float(np.sum(frequencies * normalized))
        nonzero = normalized[normalized > 0]
        entropy = float(-np.sum(nonzero * np.log2(nonzero)) / math.log2(max(2, len(power))))
        bandwidth = float(np.sqrt(np.sum(((frequencies - centroid) ** 2) * normalized)))
        dominant = float(frequencies[int(np.argmax(power))])
    result = {
        f"{prefix}__spectral_centroid_hz": centroid,
        f"{prefix}__spectral_entropy": entropy,
        f"{prefix}__spectral_bandwidth_hz": bandwidth,
        f"{prefix}__dominant_frequency_hz": dominant,
    }
    nyquist = sampling_hz / 2.0
    for lower, upper in bands:
        mask = (frequencies >= lower) & (frequencies < min(upper, nyquist + 1e-12))
        label = f"{lower:g}_{upper:g}".replace(".", "p")
        result[f"{prefix}__relative_power_{label}hz"] = float(np.sum(normalized[mask]))
    return result


def _add_chronology_controls(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    grouped = result.groupby(["subject_id", "session_id"], sort=False)["control__start_ms"]
    session_min = grouped.transform("min")
    result["control__start_offset_s"] = (result["control__start_ms"] - session_min) / 1000.0
    rank = grouped.rank(method="average") - 1.0
    count = grouped.transform("count")
    denominator = (count - 1).clip(lower=1)
    result["control__chronology_rank"] = rank / denominator
    result["control__chronology_index"] = rank
    return result


def _validate_feature_table(table: pd.DataFrame) -> None:
    missing = set(IDENTIFIER_COLUMNS) - set(table.columns)
    if missing:
        raise FeatureError(f"Feature table is missing columns: {sorted(missing)}")
    if table.empty:
        raise FeatureError("Feature table is empty")
    if table["sample_id"].isna().any() or table["sample_id"].duplicated().any():
        raise FeatureError("sample_id must be complete and unique")
    labels = pd.to_numeric(table["label"], errors="coerce")
    if labels.isna().any() or not labels.between(0, 9).all() or ((labels % 1) != 0).any():
        raise FeatureError("label must contain integer digits from 0 to 9")
    numeric_columns = [
        column
        for column in table.select_dtypes(include=[np.number]).columns
        if str(column).startswith(("feature__", "control__"))
    ]
    numeric = table.loc[:, numeric_columns]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise FeatureError("Feature table contains non-finite numeric values")


def _write_dataframe(path: Path, table: pd.DataFrame) -> None:
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _remove_empty_or_owned_cache_temp(path: Path) -> None:
    # The directory is created by this process and contains only the two known
    # cache files. Avoid a broad recursive deletion primitive.
    for name in ("features.csv", "metadata.json"):
        child = path / name
        if child.is_file():
            child.unlink()
    if path.is_dir():
        path.rmdir()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise FeatureError(f"Cannot hash feature table: {path}") from exc
    return digest.hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sensor_key(sensor: str) -> str:
    return _safe_column_token(sensor.removeprefix("sensor_").removesuffix(".csv"))


def _safe_column_token(value: str) -> str:
    token = "".join(character if character.isalnum() else "_" for character in value.casefold())
    token = "_".join(part for part in token.split("_") if part)
    if not token:
        raise FeatureError(f"Value cannot form a feature column token: {value!r}")
    return token


def _rms(values: np.ndarray[Any, np.dtype[np.float64]]) -> float:
    return float(np.sqrt(np.mean(values**2)))


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
