"""Load HuMIdb's headerless, whitespace-delimited sensor recordings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

TRIAXIAL_COLUMNS = ("timestamp_ms", "orientation", "x", "y", "z")
SCALAR_COLUMNS = ("timestamp_ms", "orientation", "value")

SENSOR_SCHEMAS: dict[str, tuple[str, ...]] = {
    "sensor_gyro.csv": TRIAXIAL_COLUMNS,
    "sensor_lacc.csv": TRIAXIAL_COLUMNS,
    "sensor_magn.csv": TRIAXIAL_COLUMNS,
    "sensor_nacc.csv": TRIAXIAL_COLUMNS,
    "sensor_grav.csv": SCALAR_COLUMNS,
    "sensor_humd.csv": SCALAR_COLUMNS,
    "sensor_ligh.csv": SCALAR_COLUMNS,
    "sensor_prox.csv": SCALAR_COLUMNS,
    "sensor_temp.csv": SCALAR_COLUMNS,
}

DuplicatePolicy = Literal["mean", "first", "error"]


class SignalFormatError(ValueError):
    """Raised when a sensor recording does not match the known HuMIdb format."""


@dataclass(frozen=True, slots=True)
class LoadedSignal:
    """A normalized recording plus data-quality facts for the run manifest."""

    frame: pd.DataFrame
    path: Path
    raw_rows: int
    unique_timestamps: int
    duplicate_rows_removed: int
    orientation_conflict_timestamps: int


def load_sensor(
    path: str | Path,
    *,
    duplicate_policy: DuplicatePolicy = "mean",
) -> LoadedSignal:
    """Read one sensor file and resolve duplicate millisecond timestamps.

    For ``mean``, numeric signal channels are averaged and the first orientation
    value is retained per timestamp. Duplicate resolution happens before callers
    resample or create overlapping windows. ``first`` supports a no-smoothing
    sensitivity analysis; ``error`` is useful for strict diagnostics.
    """

    source = Path(path)
    columns = SENSOR_SCHEMAS.get(source.name)
    if columns is None:
        raise SignalFormatError(f"Unknown HuMIdb sensor filename: {source.name}")
    if duplicate_policy not in {"mean", "first", "error"}:
        raise SignalFormatError(f"Unknown duplicate policy: {duplicate_policy}")
    if not source.is_file():
        raise SignalFormatError(f"Sensor file does not exist: {source}")

    try:
        frame = pd.read_csv(source, sep=r"\s+", header=None)
    except pd.errors.EmptyDataError:
        frame = pd.DataFrame(columns=columns)

    if frame.shape[1] != len(columns):
        raise SignalFormatError(
            f"{source} has {frame.shape[1]} columns; expected {len(columns)} for {source.name}"
        )
    frame.columns = list(columns)
    try:
        frame = frame.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise SignalFormatError(f"Non-numeric value in sensor file: {source}") from exc
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise SignalFormatError(f"Non-finite value in sensor file: {source}")

    raw_rows = len(frame)
    if frame.empty:
        return LoadedSignal(frame, source, 0, 0, 0, 0)

    timestamp = frame["timestamp_ms"]
    if timestamp.isna().any() or ((timestamp % 1) != 0).any():
        raise SignalFormatError(f"Timestamps must be integer milliseconds: {source}")
    frame["timestamp_ms"] = timestamp.astype("int64")
    frame = frame.sort_values("timestamp_ms", kind="stable").reset_index(drop=True)

    unique_timestamps = int(frame["timestamp_ms"].nunique())
    duplicates_removed = raw_rows - unique_timestamps
    conflicts = int(
        (frame.groupby("timestamp_ms", sort=False)["orientation"].nunique(dropna=False) > 1).sum()
    )
    if duplicates_removed and duplicate_policy == "error":
        raise SignalFormatError(
            f"{source} contains {duplicates_removed} rows with repeated timestamps"
        )
    if duplicates_removed and duplicate_policy == "first":
        frame = frame.drop_duplicates("timestamp_ms", keep="first").reset_index(drop=True)
    elif duplicates_removed and duplicate_policy == "mean":
        aggregation = {
            column: "first" if column == "orientation" else "mean"
            for column in columns
            if column != "timestamp_ms"
        }
        frame = frame.groupby("timestamp_ms", as_index=False, sort=True).agg(aggregation)

    return LoadedSignal(
        frame=frame,
        path=source,
        raw_rows=raw_rows,
        unique_timestamps=unique_timestamps,
        duplicate_rows_removed=duplicates_removed,
        orientation_conflict_timestamps=conflicts,
    )
