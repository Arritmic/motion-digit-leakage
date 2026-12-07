"""Leakage-safe bridge from HuMIdb digit recordings to baseline features.

Touch and swipe streams are privileged supervision: they define and validate
the oracle crop, but their coordinates, pressure, actions, and trajectories are
never copied into the model table.  Motion extractors receive only timestamps
relative to the first digit DOWN event.  Absolute timing and collection order
remain available solely through the explicitly named ``control__`` columns
created by :mod:`humidb_research.features`.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from humidb_research.digits import (
    DIGITS,
    DigitDataError,
    DigitRecording,
    crop_signal_to_window,
    derive_oracle_window,
    index_digit_recordings,
    load_touch,
)
from humidb_research.features import (
    IDENTIFIER_COLUMNS,
    DigitFeatureSample,
    FeatureSpec,
    build_digit_feature_table,
)
from humidb_research.metadata import MetadataFormatError, load_subject_metadata
from humidb_research.sequences import SequenceBundle, SequenceSpec, build_sequence_bundle
from humidb_research.signals import DuplicatePolicy, SignalFormatError, load_sensor

type ProgressEventName = Literal[
    "pipeline_started",
    "recording_included",
    "recording_excluded",
    "pipeline_completed",
]
type ProgressFact = str | int | float | bool | None


class DigitPipelineError(ValueError):
    """Raised when a digit feature extraction request is invalid."""


@dataclass(frozen=True, slots=True)
class DigitPipelineSpec:
    """Configuration for one strict, reproducible digit extraction cohort."""

    feature_spec: FeatureSpec
    digits: tuple[int, ...] = DIGITS
    sessions: tuple[str, ...] = ()
    subject_pattern: str = "*"
    session_pattern: str = "Sesion*"
    duplicate_policy: DuplicatePolicy = "mean"
    pre_context_ms: int = 0
    post_context_ms: int = 0
    swipe_guard_ms: int = 0
    sequence_spec: SequenceSpec | None = None

    def __post_init__(self) -> None:
        if self.sequence_spec is not None and set(self.sequence_spec.sensors) != set(
            self.feature_spec.sensors
        ):
            raise DigitPipelineError(
                "sequence_spec.sensors must match feature_spec.sensors so both artifacts "
                "describe the same strict cohort"
            )
        if not self.digits or len(set(self.digits)) != len(self.digits):
            raise DigitPipelineError("digits must be unique and non-empty")
        if any(
            isinstance(digit, bool) or not isinstance(digit, int) or digit not in DIGITS
            for digit in self.digits
        ):
            raise DigitPipelineError("digits must contain integers from 0 through 9")
        if len(set(self.sessions)) != len(self.sessions):
            raise DigitPipelineError("sessions must be unique")
        for session in self.sessions:
            if not session or Path(session).name != session or session in {".", ".."}:
                raise DigitPipelineError(f"Unsafe session name: {session!r}")
        if not self.subject_pattern or not self.session_pattern:
            raise DigitPipelineError("subject_pattern and session_pattern must be non-empty")
        if self.duplicate_policy not in {"mean", "first", "error"}:
            raise DigitPipelineError(f"Unknown duplicate policy: {self.duplicate_policy}")
        for name in ("pre_context_ms", "post_context_ms", "swipe_guard_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DigitPipelineError(f"{name} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class DigitPipelineProgress:
    """One timestamped, JSON-ready progress event for logs or user feedback."""

    timestamp_utc: str
    event: ProgressEventName
    processed_recordings: int
    included_recordings: int
    excluded_recordings: int
    recording_id: str | None = None
    reason_code: str | None = None
    facts: Mapping[str, ProgressFact] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable event document."""

        return asdict(self)


type ProgressCallback = Callable[[DigitPipelineProgress], None]


@dataclass(frozen=True, slots=True)
class DigitPipelineSummary:
    """Cohort and exclusion facts that belong beside every feature artifact."""

    dataset_root: str
    started_at_utc: str
    completed_at_utc: str
    configured_digits: tuple[int, ...]
    configured_sessions: tuple[str, ...]
    configured_sensors: tuple[str, ...]
    indexed_recordings: int
    selected_recordings: int
    included_recordings: int
    excluded_recordings: int
    included_subjects: int
    included_sessions: int
    feature_columns: int
    exclusion_counts: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary document."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class DigitPipelineResult:
    """Model-ready features plus a separate per-recording QA ledger."""

    feature_table: pd.DataFrame
    qa_table: pd.DataFrame
    summary: DigitPipelineSummary
    sequence_bundle: SequenceBundle | None = None

    @property
    def subject_ids(self) -> tuple[str, ...]:
        """Return stable IDs suitable for subject-disjoint split generation."""

        if self.feature_table.empty:
            return ()
        return tuple(sorted(self.feature_table["subject_id"].astype(str).unique()))


def build_digit_feature_dataset(
    root: str | Path,
    spec: DigitPipelineSpec,
    *,
    progress: ProgressCallback | None = None,
) -> DigitPipelineResult:
    """Index, strictly segment, crop, and featurize HuMIdb digit recordings.

    A recording is included only when every sensor in ``feature_spec.sensors``
    is data-bearing, both touch streams parse, the digit action stream is
    strictly valid, a clean post-digit swipe boundary exists, and each cropped
    motion stream meets ``minimum_rows``.  Exclusions remain in ``qa_table``.

    The callback receives UTC-stamped events and can be wired directly into an
    experiment JSONL logger. Callback exceptions intentionally propagate so a
    caller never believes an unlogged extraction completed successfully.
    """

    started_at = _utc_now()
    dataset_root = Path(root).expanduser().resolve()
    records = index_digit_recordings(
        dataset_root,
        digits=spec.digits,
        sensors=spec.feature_spec.sensors,
        subject_pattern=spec.subject_pattern,
        session_pattern=spec.session_pattern,
    )
    selected = tuple(
        record for record in records if not spec.sessions or record.session_id in spec.sessions
    )
    if not selected:
        session_note = spec.sessions or (spec.session_pattern,)
        raise DigitPipelineError(f"No digit recordings matched configured sessions {session_note}")

    processed = included = excluded = 0
    _emit(
        progress,
        "pipeline_started",
        processed,
        included,
        excluded,
        facts={
            "indexed_recordings": len(records),
            "selected_recordings": len(selected),
            "configured_sensor_count": len(spec.feature_spec.sensors),
        },
    )

    metadata_cache: dict[str, tuple[Mapping[str, ProgressFact] | None, str | None]] = {}
    samples: list[DigitFeatureSample] = []
    qa_rows: list[dict[str, ProgressFact]] = []
    exclusion_counts: Counter[str] = Counter()

    for record in selected:
        qa = _qa_base(record, spec.feature_spec.sensors)
        missing = tuple(
            sensor for sensor in spec.feature_spec.sensors if record.sensor_path(sensor) is None
        )
        if missing:
            _exclude(
                qa,
                code="missing_required_sensor",
                detail=f"Unavailable or non-numeric sensors: {', '.join(missing)}",
            )
            qa["qa__unavailable_sensors"] = "|".join(missing)
            processed += 1
            excluded += 1
            exclusion_counts["missing_required_sensor"] += 1
            qa_rows.append(qa)
            _emit_exclusion(progress, processed, included, excluded, record, qa)
            continue

        device_metadata, metadata_error = _cached_device_metadata(
            dataset_root, record.subject_id, metadata_cache
        )
        if metadata_error is not None or device_metadata is None:
            _exclude(qa, code="metadata_parse", detail=metadata_error or "Unknown metadata error")
            processed += 1
            excluded += 1
            exclusion_counts["metadata_parse"] += 1
            qa_rows.append(qa)
            _emit_exclusion(progress, processed, included, excluded, record, qa)
            continue
        qa["qa__device_model"] = device_metadata.get("model")

        try:
            digit_touch = load_touch(record.touch_path)
        except DigitDataError as exc:
            _exclude(qa, code="digit_touch_parse", detail=str(exc))
            processed += 1
            excluded += 1
            exclusion_counts["digit_touch_parse"] += 1
            qa_rows.append(qa)
            _emit_exclusion(progress, processed, included, excluded, record, qa)
            continue
        _add_touch_qa(qa, "digit", digit_touch.diagnostics)

        try:
            swipe_touch = load_touch(record.swipe_path)
        except DigitDataError as exc:
            _exclude(qa, code="swipe_touch_parse", detail=str(exc))
            processed += 1
            excluded += 1
            exclusion_counts["swipe_touch_parse"] += 1
            qa_rows.append(qa)
            _emit_exclusion(progress, processed, included, excluded, record, qa)
            continue
        _add_touch_qa(qa, "swipe", swipe_touch.diagnostics)

        try:
            window = derive_oracle_window(
                digit_touch,
                swipe_touch,
                pre_context_ms=spec.pre_context_ms,
                post_context_ms=spec.post_context_ms,
                swipe_guard_ms=spec.swipe_guard_ms,
                strict=True,
            )
        except DigitDataError as exc:
            _exclude(qa, code="oracle_segmentation", detail=str(exc))
            processed += 1
            excluded += 1
            exclusion_counts["oracle_segmentation"] += 1
            qa_rows.append(qa)
            _emit_exclusion(progress, processed, included, excluded, record, qa)
            continue

        qa.update(
            {
                "qa__stroke_start_ms": window.stroke_start_ms,
                "qa__stroke_end_ms": window.stroke_end_ms,
                "qa__stroke_duration_ms": window.stroke_duration_ms,
                "qa__stroke_count": window.stroke_count,
                "qa__crop_start_ms": window.crop_start_ms,
                "qa__crop_end_ms": window.crop_end_ms,
                "qa__post_swipe_start_ms": window.post_swipe_start_ms,
            }
        )

        cropped_signals: dict[str, pd.DataFrame] = {}
        sensor_failure: tuple[str, str] | None = None
        for sensor in spec.feature_spec.sensors:
            sensor_path = record.sensor_path(sensor)
            if sensor_path is None:  # guarded above; retained for type narrowing
                raise DigitPipelineError(f"Indexed sensor unexpectedly unavailable: {sensor}")
            sensor_key = _sensor_key(sensor)
            try:
                loaded = load_sensor(sensor_path, duplicate_policy=spec.duplicate_policy)
            except SignalFormatError as exc:
                sensor_failure = ("sensor_parse", f"{sensor}: {exc}")
                break
            cropped = crop_signal_to_window(loaded, window)
            qa[f"qa__raw_rows__{sensor_key}"] = loaded.raw_rows
            qa[f"qa__duplicates_removed__{sensor_key}"] = loaded.duplicate_rows_removed
            qa[f"qa__orientation_conflicts__{sensor_key}"] = loaded.orientation_conflict_timestamps
            qa[f"qa__cropped_rows__{sensor_key}"] = len(cropped)
            if len(cropped) < spec.feature_spec.minimum_rows:
                sensor_failure = (
                    "insufficient_cropped_rows",
                    f"{sensor}: {len(cropped)} rows; need {spec.feature_spec.minimum_rows}",
                )
                break
            cropped_signals[sensor] = cropped

        if sensor_failure is not None:
            code, detail = sensor_failure
            _exclude(qa, code=code, detail=detail)
            processed += 1
            excluded += 1
            exclusion_counts[code] += 1
            qa_rows.append(qa)
            _emit_exclusion(progress, processed, included, excluded, record, qa)
            continue

        samples.append(
            DigitFeatureSample(
                sample_id=record.recording_id,
                subject_id=record.subject_id,
                session_id=record.session_id,
                digit=record.digit,
                signals=cropped_signals,
                device_metadata=device_metadata,
                task_start_ms=window.stroke_start_ms,
            )
        )
        qa["status"] = "included"
        qa["exclusion_code"] = None
        qa["exclusion_detail"] = None
        qa_rows.append(qa)
        processed += 1
        included += 1
        _emit(
            progress,
            "recording_included",
            processed,
            included,
            excluded,
            recording_id=record.recording_id,
            facts={
                "subject_id": record.subject_id,
                "session_id": record.session_id,
                "digit": record.digit,
                "stroke_duration_ms": window.stroke_duration_ms,
            },
        )

    sequence_bundle: SequenceBundle | None = None
    if samples:
        feature_table = build_digit_feature_table(samples, spec.feature_spec)
        _assert_model_table_is_motion_only(feature_table)
        if spec.sequence_spec is not None:
            # Built from the same cropped windows, so the tensor and the
            # handcrafted table always describe an identical set of recordings.
            sequence_bundle = build_sequence_bundle(samples, spec.sequence_spec)
    else:
        feature_table = pd.DataFrame(columns=list(IDENTIFIER_COLUMNS))

    qa_table = pd.DataFrame.from_records(qa_rows)
    qa_table = qa_table.sort_values(
        ["subject_id", "session_id", "label", "sample_id"], kind="stable"
    ).reset_index(drop=True)
    completed_at = _utc_now()
    summary = DigitPipelineSummary(
        dataset_root=str(dataset_root),
        started_at_utc=started_at,
        completed_at_utc=completed_at,
        configured_digits=spec.digits,
        configured_sessions=spec.sessions,
        configured_sensors=spec.feature_spec.sensors,
        indexed_recordings=len(records),
        selected_recordings=len(selected),
        included_recordings=included,
        excluded_recordings=excluded,
        included_subjects=(
            int(feature_table["subject_id"].astype(str).nunique()) if not feature_table.empty else 0
        ),
        included_sessions=(
            int(feature_table[["subject_id", "session_id"]].drop_duplicates().shape[0])
            if not feature_table.empty
            else 0
        ),
        feature_columns=len(feature_table.columns),
        exclusion_counts=dict(sorted(exclusion_counts.items())),
    )
    _emit(
        progress,
        "pipeline_completed",
        processed,
        included,
        excluded,
        facts={
            "included_subjects": summary.included_subjects,
            "included_sessions": summary.included_sessions,
            "feature_columns": summary.feature_columns,
        },
    )
    return DigitPipelineResult(feature_table, qa_table, summary, sequence_bundle)


def _cached_device_metadata(
    root: Path,
    subject_id: str,
    cache: dict[str, tuple[Mapping[str, ProgressFact] | None, str | None]],
) -> tuple[Mapping[str, ProgressFact] | None, str | None]:
    cached = cache.get(subject_id)
    if cached is not None:
        return cached
    try:
        source = load_subject_metadata(root / subject_id / "info.json")
        device: Mapping[str, ProgressFact] = {
            "model": _metadata_scalar(source.get("model")),
            "screen_width_px": _metadata_scalar(source.get("screenWidth")),
            "screen_height_px": _metadata_scalar(source.get("screenHeight")),
            "digit_canvas_width_px": _metadata_scalar(source.get("numberWidth")),
            "digit_canvas_height_px": _metadata_scalar(source.get("numberHeight")),
        }
        result: tuple[Mapping[str, ProgressFact] | None, str | None] = (device, None)
    except (MetadataFormatError, OSError, UnicodeError) as exc:
        result = (None, str(exc))
    cache[subject_id] = result
    return result


def _metadata_scalar(value: Any) -> ProgressFact:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


def _qa_base(record: DigitRecording, sensors: tuple[str, ...]) -> dict[str, ProgressFact]:
    return {
        "sample_id": record.recording_id,
        "subject_id": record.subject_id,
        "session_id": record.session_id,
        "label": record.digit,
        "status": "pending",
        "exclusion_code": None,
        "exclusion_detail": None,
        "qa__requested_sensors": "|".join(sensors),
        "qa__available_sensor_count": sum(
            record.sensor_path(sensor) is not None for sensor in sensors
        ),
        "qa__unavailable_sensors": "|".join(record.unavailable_sensors),
    }


def _add_touch_qa(qa: dict[str, ProgressFact], name: str, diagnostics: Any) -> None:
    qa[f"qa__{name}_rows"] = diagnostics.rows
    qa[f"qa__{name}_down_events"] = diagnostics.down_events
    qa[f"qa__{name}_up_events"] = diagnostics.up_events
    qa[f"qa__{name}_completed_strokes"] = diagnostics.completed_strokes
    qa[f"qa__{name}_monotonic_timestamps"] = diagnostics.monotonic_timestamps
    qa[f"qa__{name}_issues"] = "|".join(diagnostics.issues)


def _exclude(qa: dict[str, ProgressFact], *, code: str, detail: str) -> None:
    qa["status"] = "excluded"
    qa["exclusion_code"] = code
    qa["exclusion_detail"] = detail


def _emit_exclusion(
    callback: ProgressCallback | None,
    processed: int,
    included: int,
    excluded: int,
    record: DigitRecording,
    qa: Mapping[str, ProgressFact],
) -> None:
    _emit(
        callback,
        "recording_excluded",
        processed,
        included,
        excluded,
        recording_id=record.recording_id,
        reason_code=str(qa["exclusion_code"]),
        facts={
            "subject_id": record.subject_id,
            "session_id": record.session_id,
            "digit": record.digit,
        },
    )


def _emit(
    callback: ProgressCallback | None,
    event: ProgressEventName,
    processed: int,
    included: int,
    excluded: int,
    *,
    recording_id: str | None = None,
    reason_code: str | None = None,
    facts: Mapping[str, ProgressFact] | None = None,
) -> None:
    if callback is None:
        return
    callback(
        DigitPipelineProgress(
            timestamp_utc=_utc_now(),
            event=event,
            processed_recordings=processed,
            included_recordings=included,
            excluded_recordings=excluded,
            recording_id=recording_id,
            reason_code=reason_code,
            facts=facts or {},
        )
    )


def _assert_model_table_is_motion_only(table: pd.DataFrame) -> None:
    unsafe = [
        str(column)
        for column in table.columns
        if "touch" in str(column).casefold() or "swipe" in str(column).casefold()
    ]
    if unsafe:
        raise DigitPipelineError(f"Touch/swipe data leaked into model columns: {unsafe}")
    unexpected = [
        str(column)
        for column in table.columns
        if column not in IDENTIFIER_COLUMNS
        and not str(column).startswith(("feature__", "control__", "device__"))
    ]
    if unexpected:
        raise DigitPipelineError(f"Unclassified model-table columns: {unexpected}")


def _sensor_key(sensor: str) -> str:
    return sensor.removeprefix("sensor_").removesuffix(".csv")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
