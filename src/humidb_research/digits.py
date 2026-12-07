"""Leakage-aware indexing and oracle segmentation for HuMIdb digit tasks.

Touch data is used only to locate the handwritten stroke interval.  Model
inputs come from task-level sensor files, and cropped frames expose relative
time rather than the epoch timestamps stored by HuMIdb.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from humidb_research.dataset import iter_task_instances
from humidb_research.signals import SENSOR_SCHEMAS, LoadedSignal

DIGITS = tuple(range(10))
STRICT_MOTION_SENSORS = (
    "sensor_nacc.csv",
    "sensor_lacc.csv",
    "sensor_gyro.csv",
)
TOUCH_COLUMNS = ("timestamp_ms", "orientation", "x", "y", "pressure", "action")

ACTION_DOWN = 0
ACTION_UP = 1
ACTION_MOVE = 2
VALID_ACTIONS = frozenset({ACTION_DOWN, ACTION_UP, ACTION_MOVE})


class DigitDataError(ValueError):
    """Raised when a digit recording cannot be indexed, parsed, or segmented."""


@dataclass(frozen=True, slots=True)
class TouchStroke:
    """One complete DOWN-to-UP touch stroke, with inclusive millisecond bounds."""

    start_ms: int
    end_ms: int


@dataclass(frozen=True, slots=True)
class TouchDiagnostics:
    """Action-sequence and timing facts retained for quality-control manifests."""

    rows: int
    down_events: int
    up_events: int
    completed_strokes: int
    monotonic_timestamps: bool
    orientation_values: tuple[float, ...]
    issues: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return not self.issues


@dataclass(frozen=True, slots=True)
class LoadedTouch:
    """A parsed HuMIdb touch stream in original row order."""

    frame: pd.DataFrame
    path: Path
    strokes: tuple[TouchStroke, ...]
    diagnostics: TouchDiagnostics


@dataclass(frozen=True, slots=True)
class DigitRecording:
    """Paths and immutable labels for one subject/session/digit recording."""

    subject_id: str
    session_id: str
    digit: int
    task_path: Path
    touch_path: Path
    swipe_path: Path
    sensor_paths: tuple[tuple[str, Path], ...]
    unavailable_sensors: tuple[str, ...]

    @property
    def recording_id(self) -> str:
        return f"{self.subject_id}/{self.session_id}/FINGER_{self.digit}"

    def sensor_path(self, sensor: str) -> Path | None:
        """Return a data-bearing sensor path, or ``None`` when unavailable."""

        return dict(self.sensor_paths).get(sensor)

    def has_sensors(self, sensors: Iterable[str]) -> bool:
        available = dict(self.sensor_paths)
        return all(sensor in available for sensor in sensors)


@dataclass(frozen=True, slots=True)
class OracleWindow:
    """An inclusive sensor crop anchored to touch-derived digit boundaries."""

    stroke_start_ms: int
    stroke_end_ms: int
    crop_start_ms: int
    crop_end_ms: int
    stroke_count: int
    post_swipe_start_ms: int | None
    issues: tuple[str, ...]

    @property
    def stroke_duration_ms(self) -> int:
        return self.stroke_end_ms - self.stroke_start_ms


def index_digit_recordings(
    root: str | Path,
    *,
    digits: Iterable[int] = DIGITS,
    sensors: Iterable[str] = STRICT_MOTION_SENSORS,
    subject_pattern: str = "*",
    session_pattern: str = "Sesion*",
) -> tuple[DigitRecording, ...]:
    """Index HuMIdb digit folders without loading their signal arrays.

    Every task is retained even when a requested sensor is unavailable.  This
    makes modality coverage explicit and lets callers construct either an
    ablation-specific cohort or a strict complete-case cohort with
    :meth:`DigitRecording.has_sensors`.
    """

    digit_values = _validate_digits(digits)
    sensor_names = _validate_sensors(sensors)
    tasks = tuple(f"FINGER_{digit}" for digit in digit_values)
    records: list[DigitRecording] = []

    for instance in iter_task_instances(
        root,
        tasks=tasks,
        subject_pattern=subject_pattern,
        session_pattern=session_pattern,
    ):
        digit = int(instance.task.removeprefix("FINGER_"))
        touch_path = instance.path / f"f_{digit}_touch.csv"
        swipe_path = instance.path / "swipe.csv"
        if not touch_path.is_file():
            raise DigitDataError(f"Missing digit touch file: {touch_path}")
        if not swipe_path.is_file():
            raise DigitDataError(f"Missing post-task swipe file: {swipe_path}")

        available: list[tuple[str, Path]] = []
        unavailable: list[str] = []
        for sensor in sensor_names:
            sensor_path = instance.path / "SENSORS" / sensor
            if _has_numeric_row(sensor_path):
                available.append((sensor, sensor_path))
            else:
                unavailable.append(sensor)
        records.append(
            DigitRecording(
                subject_id=instance.subject_id,
                session_id=instance.session_id,
                digit=digit,
                task_path=instance.path,
                touch_path=touch_path,
                swipe_path=swipe_path,
                sensor_paths=tuple(available),
                unavailable_sensors=tuple(unavailable),
            )
        )
    return tuple(records)


def load_touch(path: str | Path) -> LoadedTouch:
    """Load a HuMIdb touch file and diagnose, but do not repair, its action stream."""

    source = Path(path)
    if not source.is_file():
        raise DigitDataError(f"Touch file does not exist: {source}")
    try:
        frame = pd.read_csv(source, sep=r"\s+", header=None)
    except pd.errors.EmptyDataError as exc:
        raise DigitDataError(f"Touch file is empty: {source}") from exc
    if frame.shape[1] != len(TOUCH_COLUMNS):
        raise DigitDataError(
            f"{source} has {frame.shape[1]} columns; expected {len(TOUCH_COLUMNS)}"
        )
    frame.columns = list(TOUCH_COLUMNS)
    try:
        frame = frame.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise DigitDataError(f"Non-numeric value in touch file: {source}") from exc
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise DigitDataError(f"Non-finite value in touch file: {source}")

    timestamp = frame["timestamp_ms"]
    if ((timestamp % 1) != 0).any():
        raise DigitDataError(f"Timestamps must be integer milliseconds: {source}")
    action = frame["action"]
    if ((action % 1) != 0).any():
        raise DigitDataError(f"Touch actions must be integers: {source}")
    frame["timestamp_ms"] = timestamp.astype("int64")
    frame["action"] = action.astype("int8")
    invalid_actions = sorted(set(frame["action"]) - VALID_ACTIONS)
    if invalid_actions:
        raise DigitDataError(f"Unknown touch actions {invalid_actions} in {source}")

    strokes, diagnostics = _diagnose_touch(frame)
    return LoadedTouch(frame=frame, path=source, strokes=strokes, diagnostics=diagnostics)


def derive_oracle_window(
    digit_touch: LoadedTouch,
    swipe_touch: LoadedTouch | None = None,
    *,
    pre_context_ms: int = 0,
    post_context_ms: int = 0,
    swipe_guard_ms: int = 0,
    strict: bool = True,
) -> OracleWindow:
    """Derive a touch-oracle interval while excluding the post-task swipe.

    The digit interval spans the first DOWN through the last UP, including all
    valid pen-up gaps in multi-stroke digits.  If a swipe stream is supplied,
    earlier stray swipe gestures are ignored and the first complete gesture
    that intersects or follows the digit is used as the contamination boundary.
    A strict window rejects malformed digit streams and overlapping/missing
    post-task swipe boundaries.
    """

    before = _nonnegative_ms(pre_context_ms, "pre_context_ms")
    after = _nonnegative_ms(post_context_ms, "post_context_ms")
    guard = _nonnegative_ms(swipe_guard_ms, "swipe_guard_ms")
    if strict and digit_touch.diagnostics.issues:
        joined = ", ".join(digit_touch.diagnostics.issues)
        raise DigitDataError(f"Unsafe oracle segmentation for {digit_touch.path}: {joined}")
    down_rows = digit_touch.frame.loc[digit_touch.frame["action"] == ACTION_DOWN]
    up_rows = digit_touch.frame.loc[digit_touch.frame["action"] == ACTION_UP]
    if down_rows.empty or up_rows.empty:
        raise DigitDataError(f"Cannot derive stroke bounds from {digit_touch.path}")

    start_ms = int(down_rows.iloc[0]["timestamp_ms"])
    end_ms = int(up_rows.iloc[-1]["timestamp_ms"])
    if end_ms < start_ms:
        raise DigitDataError(f"Digit stroke ends before it starts: {digit_touch.path}")

    issues = list(digit_touch.diagnostics.issues)
    swipe_start: int | None = None
    if swipe_touch is not None:
        issues.extend(f"swipe:{issue}" for issue in swipe_touch.diagnostics.issues)
        candidate = next((stroke for stroke in swipe_touch.strokes if stroke.end_ms > end_ms), None)
        if candidate is None:
            issues.append("post_swipe_not_found")
        else:
            swipe_start = candidate.start_ms
            if swipe_start <= end_ms:
                issues.append("post_swipe_overlaps_digit")

    issues = list(dict.fromkeys(issues))
    if strict and issues:
        joined = ", ".join(issues)
        raise DigitDataError(f"Unsafe oracle segmentation for {digit_touch.path}: {joined}")

    crop_start = start_ms - before
    crop_end = end_ms + after
    if swipe_start is not None and swipe_start > end_ms:
        crop_end = min(crop_end, swipe_start - guard - 1)
        crop_end = max(crop_end, end_ms)

    return OracleWindow(
        stroke_start_ms=start_ms,
        stroke_end_ms=end_ms,
        crop_start_ms=crop_start,
        crop_end_ms=crop_end,
        stroke_count=digit_touch.diagnostics.completed_strokes,
        post_swipe_start_ms=swipe_start,
        issues=tuple(issues),
    )


def crop_signal_to_window(
    signal: LoadedSignal | pd.DataFrame,
    window: OracleWindow,
) -> pd.DataFrame:
    """Crop a sensor stream and replace epoch time with stroke-relative time.

    The returned frame never contains ``timestamp_ms``.  This prevents models
    from exploiting the fixed 0-to-9 task chronology or collection date through
    an absolute timestamp feature.
    """

    source = signal.frame if isinstance(signal, LoadedSignal) else signal
    if "timestamp_ms" not in source.columns:
        raise DigitDataError("Sensor frame must contain a timestamp_ms column")
    timestamp = source["timestamp_ms"]
    mask = timestamp.between(window.crop_start_ms, window.crop_end_ms, inclusive="both")
    cropped = source.loc[mask].copy()
    relative_time = cropped.pop("timestamp_ms").astype("int64") - window.stroke_start_ms
    cropped.insert(0, "time_ms", relative_time)
    return cropped.reset_index(drop=True)


def _diagnose_touch(frame: pd.DataFrame) -> tuple[tuple[TouchStroke, ...], TouchDiagnostics]:
    timestamps = frame["timestamp_ms"].astype("int64").tolist()
    actions = frame["action"].astype("int8").tolist()
    issues: list[str] = []

    def note(issue: str) -> None:
        if issue not in issues:
            issues.append(issue)

    if any(current < previous for previous, current in pairwise(timestamps)):
        note("non_monotonic_timestamps")

    active_start: int | None = None
    strokes: list[TouchStroke] = []
    for timestamp_ms, action in zip(timestamps, actions, strict=True):
        if action == ACTION_DOWN:
            if active_start is not None:
                note("down_while_active")
            active_start = timestamp_ms
        elif action == ACTION_MOVE:
            if active_start is None:
                note("move_without_down")
        elif active_start is None:
            note("up_without_down")
        else:
            if timestamp_ms < active_start:
                note("stroke_ends_before_start")
            else:
                strokes.append(TouchStroke(active_start, timestamp_ms))
            active_start = None
    if active_start is not None:
        note("unfinished_stroke")

    orientations = tuple(sorted(float(value) for value in frame["orientation"].unique()))
    diagnostics = TouchDiagnostics(
        rows=len(frame),
        down_events=actions.count(ACTION_DOWN),
        up_events=actions.count(ACTION_UP),
        completed_strokes=len(strokes),
        monotonic_timestamps="non_monotonic_timestamps" not in issues,
        orientation_values=orientations,
        issues=tuple(issues),
    )
    return tuple(strokes), diagnostics


def _validate_digits(digits: Iterable[int]) -> tuple[int, ...]:
    values = tuple(digits)
    if not values:
        raise DigitDataError("At least one digit is required")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value not in DIGITS
        for value in values
    ):
        raise DigitDataError(f"Digits must be unique integers from 0 through 9: {values!r}")
    if len(set(values)) != len(values):
        raise DigitDataError(f"Duplicate digits are not allowed: {values!r}")
    return values


def _validate_sensors(sensors: Iterable[str]) -> tuple[str, ...]:
    names = tuple(sensors)
    if not names:
        raise DigitDataError("At least one sensor is required")
    if len(set(names)) != len(names):
        raise DigitDataError("Duplicate sensor names are not allowed")
    unknown = tuple(name for name in names if name not in SENSOR_SCHEMAS)
    if unknown:
        raise DigitDataError(f"Unknown HuMIdb sensors: {unknown!r}")
    return names


def _nonnegative_ms(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DigitDataError(f"{name} must be a non-negative integer")
    return value


def _has_numeric_row(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle):
            if line_number == 4:
                break
            fields = line.split()
            if len(fields) < 3:
                continue
            try:
                if all(math.isfinite(float(field)) for field in fields):
                    return True
            except ValueError:
                continue
    return False
