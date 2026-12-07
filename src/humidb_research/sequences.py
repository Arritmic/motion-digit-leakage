"""Raw resampled stroke sequences for MiniRocket and the transformer.

The handcrafted table in :mod:`humidb_research.features` collapses each stroke
to scalars. MiniRocket and the sensor-patch transformer instead need the
ordered sample values, so this module persists the same
cropped, motion-only windows as a dense ``(sample, channel, time)`` array.

Two length policies are offered because they answer different questions:

``duration_normalized``
    Warp every stroke onto a fixed grid. Explicit duration is omitted, but
    interpolation and motion shape can still carry duration-related cues.

``resample_pad``
    Resample at a real sampling rate and pad or truncate to a fixed length.
    Physical timing is preserved, which a duration-aware attacker would exploit,
    but the duration control must then be reported beside the result.

Legacy duration-normalized artifacts use interpolation only. The opt-in v3
antialias branch uniformizes the source clock, filters before downsampling, and
records realized rates/filter decisions. It does not repair acquisition aliasing
or make an irregular/low-rate recording equivalent to a high-rate measurement.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from humidb_research.features import (
    DigitFeatureSample,
    FeatureError,
    Representation,
    _representation_channels,
    _sensor_key,
)
from humidb_research.signals import SENSOR_SCHEMAS, LoadedSignal

SEQUENCE_BUILDER_VERSION = "sequence-v1"

LengthPolicy = Literal["duration_normalized", "resample_pad"]
SequenceNormalization = Literal["none", "per_sample_zscore", "per_channel_zscore"]


class SequenceError(ValueError):
    """Raised when a sequence specification or persisted bundle is invalid."""


@dataclass(frozen=True, slots=True)
class SequenceSpec:
    """Settings that fully determine a persisted sequence tensor."""

    sensors: tuple[str, ...]
    representation: Representation = "axes_and_magnitude"
    length: int = 128
    length_policy: LengthPolicy = "duration_normalized"
    resample_hz: float = 50.0
    normalization: SequenceNormalization = "per_sample_zscore"
    minimum_rows: int = 4
    # Legacy is retained for exact reproduction. New multisensor experiments
    # should explicitly use shared_overlap, keeping a common physical timeline.
    alignment: Literal["per_sensor_legacy", "shared_overlap"] = "per_sensor_legacy"
    resample_filter: Literal["none", "antialias"] = "none"

    def __post_init__(self) -> None:
        if not self.sensors or len(set(self.sensors)) != len(self.sensors):
            raise SequenceError("SequenceSpec.sensors must be unique and non-empty")
        if self.representation not in {"axes", "magnitude", "axes_and_magnitude"}:
            raise SequenceError(f"Unknown representation: {self.representation}")
        if self.length_policy not in {"duration_normalized", "resample_pad"}:
            raise SequenceError(f"Unknown length_policy: {self.length_policy}")
        if self.normalization not in {"none", "per_sample_zscore", "per_channel_zscore"}:
            raise SequenceError(f"Unknown normalization: {self.normalization}")
        if self.length < 4:
            raise SequenceError("length must be at least four samples")
        if not math.isfinite(self.resample_hz) or self.resample_hz <= 0:
            raise SequenceError("resample_hz must be finite and greater than zero")
        if self.minimum_rows < 2:
            raise SequenceError("minimum_rows must be at least two")
        if self.alignment not in {"per_sensor_legacy", "shared_overlap"}:
            raise SequenceError(f"Unknown alignment: {self.alignment}")
        if self.alignment == "shared_overlap" and self.length_policy != "duration_normalized":
            raise SequenceError("shared_overlap currently requires duration_normalized")
        if self.resample_filter not in {"none", "antialias"}:
            raise SequenceError("Unknown sequence resample_filter")
        if self.resample_filter == "antialias" and self.length_policy != "duration_normalized":
            raise SequenceError("v3 antialias requires duration_normalized")

    def document(self) -> dict[str, Any]:
        document = {
            "sensors": list(self.sensors),
            "representation": self.representation,
            "length": self.length,
            "length_policy": self.length_policy,
            "resample_hz": self.resample_hz,
            "normalization": self.normalization,
            "minimum_rows": self.minimum_rows,
            "builder_version": SEQUENCE_BUILDER_VERSION,
        }
        # Preserve legacy keys byte-for-byte; v2 is an explicit extraction.
        if self.alignment != "per_sensor_legacy":
            document.update(alignment=self.alignment, builder_version="sequence-v2-aligned")
        if self.resample_filter == "antialias":
            document.update(
                resample_filter=self.resample_filter,
                builder_version="sequence-v3-antialias",
            )
        return document

    @property
    def key(self) -> str:
        payload = json.dumps(self.document(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SequenceBundle:
    """A dense sequence tensor plus the identifiers needed for grouped splits."""

    values: np.ndarray[Any, np.dtype[np.float32]]
    sample_ids: tuple[str, ...]
    subject_ids: tuple[str, ...]
    session_ids: tuple[str, ...]
    labels: np.ndarray[Any, np.dtype[np.int64]]
    channel_names: tuple[str, ...]
    spec: SequenceSpec
    durations_s: np.ndarray[Any, np.dtype[np.float64]] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    resampling_audit: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.values.ndim != 3 or not np.isfinite(self.values).all():
            raise SequenceError("values must be a finite three-dimensional tensor")
        count, channels, length = self.values.shape
        if channels != len(self.channel_names):
            raise SequenceError("Channel axis does not match channel_names")
        if length != self.spec.length:
            raise SequenceError("Time axis does not match the configured length")
        for name, ids in (
            ("sample_ids", self.sample_ids),
            ("subject_ids", self.subject_ids),
            ("session_ids", self.session_ids),
        ):
            if len(ids) != count:
                raise SequenceError(f"{name} length does not match the sample axis")
        if self.labels.shape != (count,):
            raise SequenceError("labels length does not match the sample axis")
        if len(set(self.sample_ids)) != count:
            raise SequenceError("sample_ids contains duplicates")
        if not np.isin(self.labels, np.arange(10)).all():
            raise SequenceError("labels must be digits 0-9")
        if self.durations_s.size and (
            self.durations_s.shape != (count,)
            or not np.isfinite(self.durations_s).all()
            or np.any(self.durations_s <= 0)
        ):
            raise SequenceError("durations_s must be positive, finite, and sample-aligned")

    def frame(self) -> pd.DataFrame:
        """Return the identifier table aligned with the sample axis."""

        return pd.DataFrame(
            {
                "sample_id": list(self.sample_ids),
                "subject_id": list(self.subject_ids),
                "session_id": list(self.session_ids),
                "label": self.labels,
                "stroke_duration_s": (
                    self.durations_s
                    if self.durations_s.size
                    else np.full(len(self.sample_ids), np.nan)
                ),
            }
        )

    def select(self, mask: np.ndarray[Any, np.dtype[np.bool_]]) -> SequenceBundle:
        """Return the subset selected by a boolean mask over the sample axis."""

        if mask.shape != (self.values.shape[0],):
            raise SequenceError("Mask shape does not match the sample axis")
        index = np.flatnonzero(mask)
        selected_ids = {self.sample_ids[i] for i in index}
        return SequenceBundle(
            values=self.values[index],
            sample_ids=tuple(self.sample_ids[i] for i in index),
            subject_ids=tuple(self.subject_ids[i] for i in index),
            session_ids=tuple(self.session_ids[i] for i in index),
            labels=self.labels[index],
            channel_names=self.channel_names,
            spec=self.spec,
            durations_s=(self.durations_s[index] if self.durations_s.size else self.durations_s),
            resampling_audit=tuple(
                row for row in self.resampling_audit if row["sample_id"] in selected_ids
            ),
        )


def build_sequence_bundle(
    samples: Iterable[DigitFeatureSample],
    spec: SequenceSpec,
) -> SequenceBundle:
    """Build a ``(sample, channel, time)`` tensor from cropped stroke windows.

    Samples arrive already cropped to the touch-oracle window, so no touch value
    enters the tensor.  Every configured sensor is required, matching the
    handcrafted table's strict-cohort rule.
    """

    rows: list[np.ndarray[Any, np.dtype[np.float32]]] = []
    sample_ids: list[str] = []
    subject_ids: list[str] = []
    session_ids: list[str] = []
    labels: list[int] = []
    durations: list[float] = []
    channel_names: tuple[str, ...] | None = None
    audit: list[dict[str, Any]] = []

    for sample in samples:
        channels: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {}
        duration_s = math.nan
        shared_grid = None
        if spec.alignment == "shared_overlap":
            bounds = []
            for sensor in spec.sensors:
                if sensor not in sample.signals:
                    raise SequenceError(f"{sample.sample_id} is missing required sensor {sensor}")
                frame = _frame_of(sample.signals[sensor])
                _timeline(frame, sample.sample_id)
                column = "timestamp_ms" if "timestamp_ms" in frame else "time_ms"
                bounds.append((float(frame[column].iloc[0]), float(frame[column].iloc[-1])))
            start, end = max(b[0] for b in bounds), min(b[1] for b in bounds)
            if end <= start:
                raise SequenceError(f"{sample.sample_id} sensor timelines have no common overlap")
            shared_grid = np.linspace(start, end, spec.length)
        for sensor in spec.sensors:
            if sensor not in sample.signals:
                raise SequenceError(f"{sample.sample_id} is missing required sensor {sensor}")
            frame = _frame_of(sample.signals[sensor])
            seconds = _timeline(frame, sample.sample_id)
            if len(frame) < spec.minimum_rows:
                raise SequenceError(
                    f"{sample.sample_id} has {len(frame)} rows for {sensor}; "
                    f"at least {spec.minimum_rows} are required"
                )
            duration_s = float(seconds[-1])
            sensor_key = _sensor_key(sensor)
            if spec.resample_filter == "antialias":
                # Filter primitive channels BEFORE taking norms. This preserves
                # magnitude == norm(axes) and enables consistent noise augmentation.
                primitives = _representation_channels(frame, "axes")
                column = "timestamp_ms" if "timestamp_ms" in frame else "time_ms"
                target = (
                    np.linspace(
                        (shared_grid[0] - float(frame[column].iloc[0])) / 1000.0,
                        (shared_grid[-1] - float(frame[column].iloc[0])) / 1000.0,
                        spec.length,
                    )
                    if shared_grid is not None
                    else np.linspace(0, seconds[-1], spec.length)
                )
                matrix, facts = antialiased_duration_grid(
                    seconds, np.stack(list(primitives.values())), target
                )
                audit.append({"sample_id": sample.sample_id, "sensor": sensor_key, **facts})
                if spec.representation != "magnitude":
                    for axis, values in zip(primitives, matrix, strict=True):
                        channels[f"{sensor_key}__{axis}"] = values
                if spec.representation != "axes":
                    channels[f"{sensor_key}__magnitude"] = np.linalg.norm(matrix, axis=0)
                duration_s = float(target[-1] - target[0])
                continue
            for channel_name, values in _representation_channels(
                frame, spec.representation
            ).items():
                if shared_grid is None:
                    grid_values = _to_fixed_length(seconds, values, spec)
                else:
                    column = "timestamp_ms" if "timestamp_ms" in frame else "time_ms"
                    grid_values = np.interp(shared_grid, frame[column], values)
                    duration_s = float((shared_grid[-1] - shared_grid[0]) / 1000.0)
                channels[f"{sensor_key}__{channel_name}"] = grid_values

        ordered = tuple(sorted(channels))
        if channel_names is None:
            channel_names = ordered
        elif ordered != channel_names:
            raise SequenceError(
                f"{sample.sample_id} produced channels {ordered}; expected {channel_names}"
            )

        matrix = np.stack([channels[name] for name in ordered], axis=0)
        matrix = _normalize(matrix, spec.normalization)
        if not np.all(np.isfinite(matrix)):
            raise SequenceError(f"Non-finite sequence value for {sample.sample_id}")
        rows.append(matrix.astype(np.float32, copy=False))
        sample_ids.append(sample.sample_id)
        subject_ids.append(sample.subject_id)
        session_ids.append(sample.session_id)
        labels.append(int(sample.digit))
        durations.append(duration_s)

    if channel_names is None:
        raise SequenceError("No samples were supplied")

    return SequenceBundle(
        values=np.stack(rows, axis=0),
        sample_ids=tuple(sample_ids),
        subject_ids=tuple(subject_ids),
        session_ids=tuple(session_ids),
        labels=np.asarray(labels, dtype=np.int64),
        channel_names=channel_names,
        spec=spec,
        durations_s=np.asarray(durations, dtype=np.float64),
        resampling_audit=tuple(audit),
    )


def write_sequence_bundle(directory: Path, bundle: SequenceBundle) -> dict[str, Any]:
    """Persist the tensor, identifiers, and a checksum manifest.

    Refuses to overwrite, matching the immutability rule used by every other
    artifact in this study.
    """

    directory.mkdir(parents=True, exist_ok=True)
    array_path = directory / "sequences.npz"
    index_path = directory / "sequence_index.csv"
    manifest_path = directory / "sequence_manifest.json"
    audit_path = directory / "resampling_audit.csv"
    for path in (array_path, index_path, manifest_path, audit_path):
        if path.exists():
            raise SequenceError(f"Refusing to overwrite existing artifact: {path}")

    np.savez_compressed(
        array_path,
        values=bundle.values,
        labels=bundle.labels,
        durations_s=bundle.durations_s,
    )
    bundle.frame().to_csv(index_path, index=False)
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "spec": bundle.spec.document(),
        "spec_key": bundle.spec.key,
        "channel_names": list(bundle.channel_names),
        "sample_count": int(bundle.values.shape[0]),
        "channel_count": int(bundle.values.shape[1]),
        "length": int(bundle.values.shape[2]),
        "subject_count": len(set(bundle.subject_ids)),
        "session_count": len(set(zip(bundle.subject_ids, bundle.session_ids, strict=True))),
        "sequences_sha256": _sha256_file(array_path),
        "sequence_index_sha256": _sha256_file(index_path),
    }
    if bundle.resampling_audit:
        pd.DataFrame(bundle.resampling_audit).to_csv(audit_path, index=False)
        manifest["resampling_audit_sha256"] = _sha256_file(audit_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def load_sequence_bundle(path: Path) -> SequenceBundle:
    """Load a bundle from a directory holding ``sequences.npz``."""

    directory = path if path.is_dir() else path.parent
    array_path = directory / "sequences.npz"
    index_path = directory / "sequence_index.csv"
    manifest_path = directory / "sequence_manifest.json"
    for required in (array_path, index_path, manifest_path):
        if not required.exists():
            raise SequenceError(f"Sequence artifact is incomplete: missing {required}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise SequenceError("Unsupported sequence manifest schema_version")
    if _sha256_file(index_path) != manifest.get("sequence_index_sha256"):
        raise SequenceError("sequence_index.csv checksum mismatch")
    observed = _sha256_file(array_path)
    if observed != manifest["sequences_sha256"]:
        raise SequenceError(
            f"sequences.npz checksum mismatch: expected {manifest['sequences_sha256']}, "
            f"observed {observed}"
        )

    with np.load(array_path) as payload:
        values = payload["values"].astype(np.float32, copy=False)
        labels = payload["labels"].astype(np.int64, copy=False)
        durations = payload["durations_s"].astype(np.float64, copy=False)
    index = pd.read_csv(index_path, dtype={"sample_id": str, "subject_id": str, "session_id": str})
    if not np.array_equal(index["label"].to_numpy(), labels):
        raise SequenceError("Index labels disagree with tensor labels")
    expected_shape = (manifest["sample_count"], manifest["channel_count"], manifest["length"])
    if values.shape != expected_shape:
        raise SequenceError("Tensor shape disagrees with manifest")

    spec_document = dict(manifest["spec"])
    version = spec_document.pop("builder_version", None)
    if version not in {SEQUENCE_BUILDER_VERSION, "sequence-v2-aligned", "sequence-v3-antialias"}:
        raise SequenceError(f"Unsupported sequence builder_version: {version}")
    spec = SequenceSpec(
        sensors=tuple(spec_document.pop("sensors")),
        **cast(Any, spec_document),
    )
    if spec.key != manifest.get("spec_key"):
        raise SequenceError("Sequence spec checksum mismatch")
    audit: tuple[dict[str, Any], ...] = ()
    if spec.resample_filter == "antialias":
        audit_path = directory / "resampling_audit.csv"
        if not audit_path.is_file() or _sha256_file(audit_path) != manifest.get(
            "resampling_audit_sha256"
        ):
            raise SequenceError("Resampling audit missing or checksum mismatch")
        audit_frame = pd.read_csv(audit_path, dtype={"sample_id": str})
        expected_pairs = {
            (sample, _sensor_key(sensor)) for sample in index.sample_id for sensor in spec.sensors
        }
        observed_pairs = set(zip(audit_frame.sample_id, audit_frame.sensor, strict=True))
        if observed_pairs != expected_pairs or len(audit_frame) != len(expected_pairs):
            raise SequenceError("Resampling audit does not match sample/sensor cohort")
        audit = tuple(cast(list[dict[str, Any]], audit_frame.to_dict("records")))
    return SequenceBundle(
        values=values,
        sample_ids=tuple(index["sample_id"].astype(str)),
        subject_ids=tuple(index["subject_id"].astype(str)),
        session_ids=tuple(index["session_id"].astype(str)),
        labels=labels,
        channel_names=tuple(manifest["channel_names"]),
        spec=spec,
        durations_s=durations,
        resampling_audit=audit,
    )


def antialiased_duration_grid(
    seconds: np.ndarray[Any, np.dtype[np.float64]],
    matrix: np.ndarray[Any, np.dtype[np.float64]],
    target: np.ndarray[Any, np.dtype[np.float64]],
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], dict[str, Any]]:
    """Uniformize -> six-pole zero-phase low-pass -> common target grid.

    Cutoff = 0.4 * REALIZED target rate, not the unrelated handcrafted Hz option.
    The native grid uses median timestamp spacing (ceil to cover the endpoints).
    All short windows are filtered with explicit reduced padding; no silent
    SciPy fallback. Endpoint transients/gaps remain limitations, recorded below.
    """
    from scipy.signal import butter, sosfiltfilt

    gaps = np.diff(seconds)
    if (
        seconds.ndim != 1
        or len(seconds) < 4
        or not np.isfinite(seconds).all()
        or not np.all(gaps > 0)
        or matrix.ndim != 2
        or matrix.shape[1] != len(seconds)
        or not np.isfinite(matrix).all()
    ):
        raise SequenceError("Invalid antialias source clock or values")
    if (
        target.ndim != 1
        or len(target) < 4
        or not np.isfinite(target).all()
        or not np.all(np.diff(target) > 0)
        or target[0] < seconds[0] - 1e-9
        or target[-1] > seconds[-1] + 1e-9
        or not np.allclose(np.diff(target), np.diff(target)[0])
    ):
        raise SequenceError("Antialias target must be uniform and inside the source window")
    duration = float(seconds[-1] - seconds[0])
    count = max(4, math.ceil(duration / float(np.median(gaps))) + 1)
    if count > 1_000_000:
        raise SequenceError("Implausibly large native grid; inspect timestamp gaps")
    native = np.linspace(seconds[0], seconds[-1], count)
    uniform = np.stack([np.interp(native, seconds, row) for row in matrix])
    source_hz = (count - 1) / duration
    target_hz = (len(target) - 1) / float(target[-1] - target[0])
    filtered = target_hz < source_hz * (1 - 1e-9)
    padlen = min(21, count - 2) if filtered else 0
    cutoff = 0.4 * target_hz if filtered else None
    if filtered:
        sos = butter(6, cutoff, fs=source_hz, btype="low", output="sos")
        uniform = sosfiltfilt(sos, uniform, axis=-1, padlen=padlen)
    result = np.stack([np.interp(target, native, row) for row in uniform])
    return result, {
        "source_rows": len(seconds),
        "uniform_rows": count,
        "source_median_hz": float(1 / np.median(gaps)),
        "source_effective_hz": (len(seconds) - 1) / duration,
        "uniform_realized_hz": source_hz,
        "target_realized_hz": target_hz,
        "timestamp_gap_cv": float(gaps.std() / gaps.mean()),
        "maximum_gap_s": float(gaps.max()),
        "filter_applied": filtered,
        "filter_status": "lowpass_applied" if filtered else "no_downsampling",
        "cutoff_hz": cutoff,
        "filter_order": 6 if filtered else 0,
        "padlen": padlen,
        "short_padding": filtered and padlen < 21,
        "upsampling": target_hz > source_hz * (1 + 1e-9),
        "magnitude_policy": "norm_of_resampled_axes",
    }


def decimate_to_rate(
    seconds: np.ndarray[Any, np.dtype[np.float64]],
    values: np.ndarray[Any, np.dtype[np.float64]],
    source_hz: float,
    target_hz: float,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]]:
    """Low-pass then resample, so a rate ablation measures loss and not aliasing.

    ``scipy`` supplies the zero-phase filter when available.  Without it the
    function still resamples, but the caller is told through
    :func:`antialiasing_available` so a publication never silently reports an
    aliased rate curve as a mitigation result.
    """

    if target_hz >= source_hz:
        return _uniform_grid(seconds, values, target_hz)
    filtered = values
    if antialiasing_available():
        from scipy.signal import butter, filtfilt

        nyquist = 0.5 * source_hz
        cutoff = 0.4 * target_hz / nyquist
        if 0.0 < cutoff < 1.0 and values.size > 12:
            numerator, denominator = butter(4, cutoff, btype="low")
            filtered = np.asarray(
                filtfilt(numerator, denominator, values, method="gust"), dtype=np.float64
            )
    return _uniform_grid(seconds, filtered, target_hz)


def antialiasing_available() -> bool:
    """Report whether SciPy is importable for zero-phase anti-alias filtering."""

    try:
        import scipy.signal  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


def _to_fixed_length(
    seconds: np.ndarray[Any, np.dtype[np.float64]],
    values: np.ndarray[Any, np.dtype[np.float64]],
    spec: SequenceSpec,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    if spec.length_policy == "duration_normalized":
        grid = np.linspace(0.0, float(seconds[-1]), spec.length, dtype=np.float64)
        warped = np.interp(grid, seconds, values)
        return np.asarray(warped, dtype=np.float64)

    source_hz = _effective_hz(seconds)
    _, resampled = decimate_to_rate(seconds, values, source_hz, spec.resample_hz)
    if resampled.size >= spec.length:
        return resampled[: spec.length].astype(np.float64, copy=False)
    padded = np.zeros(spec.length, dtype=np.float64)
    padded[: resampled.size] = resampled
    # Hold the final value rather than padding with zeros: an abrupt step to
    # zero is a large artificial transient that a convolutional kernel would
    # happily learn as a duration cue.
    padded[resampled.size :] = resampled[-1] if resampled.size else 0.0
    return padded


def _uniform_grid(
    seconds: np.ndarray[Any, np.dtype[np.float64]],
    values: np.ndarray[Any, np.dtype[np.float64]],
    target_hz: float,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]]:
    duration = float(seconds[-1])
    count = max(2, math.floor(duration * target_hz) + 1)
    grid = np.linspace(0.0, duration, count, dtype=np.float64)
    return grid, np.asarray(np.interp(grid, seconds, values), dtype=np.float64)


def _effective_hz(seconds: np.ndarray[Any, np.dtype[np.float64]]) -> float:
    duration = float(seconds[-1])
    if duration <= 0.0:
        raise SequenceError("Stroke duration must be positive")
    return float((seconds.size - 1) / duration)


def _normalize(
    matrix: np.ndarray[Any, np.dtype[np.float64]],
    normalization: SequenceNormalization,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    if normalization == "none":
        return matrix
    if normalization == "per_channel_zscore":
        mean = matrix.mean(axis=1, keepdims=True)
        scale = matrix.std(axis=1, keepdims=True)
    else:
        mean = matrix.mean(axis=(0, 1), keepdims=True)
        scale = matrix.std(axis=(0, 1), keepdims=True)
    # A constant channel carries no shape information; leaving it at zero is
    # safer than dividing by an arbitrarily small number.
    scale = np.where(scale > 1e-12, scale, 1.0)
    return np.asarray((matrix - mean) / scale, dtype=np.float64)


def _frame_of(signal: LoadedSignal | pd.DataFrame) -> pd.DataFrame:
    return signal.frame if isinstance(signal, LoadedSignal) else signal


def _timeline(frame: pd.DataFrame, sample_id: str) -> np.ndarray[Any, np.dtype[np.float64]]:
    if len(frame) < 2:
        raise SequenceError(f"{sample_id} signal requires at least two timestamped rows")
    time_column = "timestamp_ms" if "timestamp_ms" in frame else "time_ms"
    if time_column not in frame:
        raise SequenceError(f"{sample_id} signal frame has no timestamp column")
    timestamps = frame[time_column].to_numpy(dtype=np.int64, copy=False)
    if np.any(np.diff(timestamps) <= 0):
        raise SequenceError(f"{sample_id} timestamps must be strictly increasing")
    seconds = np.asarray((timestamps - timestamps[0]) / 1000.0, dtype=np.float64)
    if float(seconds[-1]) <= 0.0:
        raise SequenceError(f"{sample_id} has non-positive duration")
    return seconds


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sequence_channel_names(
    sensors: Sequence[str], representation: Representation
) -> tuple[str, ...]:
    """Return the channel names a spec will produce, for configuration review."""

    names: list[str] = []
    for sensor in sensors:
        key = _sensor_key(sensor)
        if sensor not in SENSOR_SCHEMAS:
            raise SequenceError(f"Unknown sensor schema: {sensor}")
        probe = pd.DataFrame({column: [0.0, 1.0] for column in SENSOR_SCHEMAS[sensor]})
        try:
            channels = _representation_channels(probe, representation)
        except FeatureError as exc:  # pragma: no cover - defensive
            raise SequenceError(str(exc)) from exc
        names.extend(f"{key}__{channel}" for channel in channels)
    return tuple(sorted(names))


def summarize_bundle(bundle: SequenceBundle) -> Mapping[str, Any]:
    """Return a compact, JSON-ready description for run reports."""

    return {
        "sample_count": int(bundle.values.shape[0]),
        "channel_count": int(bundle.values.shape[1]),
        "length": int(bundle.values.shape[2]),
        "channel_names": list(bundle.channel_names),
        "subject_count": len(set(bundle.subject_ids)),
        "label_counts": {
            str(label): int(count)
            for label, count in zip(*np.unique(bundle.labels, return_counts=True), strict=True)
        },
        "spec": bundle.spec.document(),
        "antialiasing_available": antialiasing_available(),
    }
