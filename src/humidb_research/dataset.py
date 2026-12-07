"""Lightweight HuMIdb layout discovery without loading sensor arrays."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class DatasetLayoutError(ValueError):
    """Raised when the configured HuMIdb directory is unusable."""


@dataclass(frozen=True, slots=True)
class TaskInstance:
    subject_id: str
    session_id: str
    task: str
    path: Path


@dataclass(frozen=True, slots=True)
class SensorRecord:
    subject_id: str
    session_id: str
    task: str
    sensor: str
    path: Path


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    root: str
    subjects: int
    sessions: int
    task_instances: int
    sensor_files: int
    data_bearing_sensor_files: int
    non_data_sensor_files: int
    missing_sensor_files: int
    task_counts: dict[str, int]
    sensor_counts: dict[str, int]
    data_bearing_sensor_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_subjects(root: str | Path, subject_pattern: str = "*") -> tuple[Path, ...]:
    """Return subject folders identified by a sibling ``info.json`` file."""

    dataset_root = Path(root)
    if not dataset_root.is_dir():
        raise DatasetLayoutError(f"Dataset root is not a directory: {dataset_root}")
    try:
        candidates = dataset_root.glob(subject_pattern)
        subjects = [
            candidate
            for candidate in candidates
            if candidate.is_dir() and (candidate / "info.json").is_file()
        ]
    except (NotImplementedError, ValueError) as exc:
        raise DatasetLayoutError(f"Invalid subject glob pattern: {subject_pattern!r}") from exc
    if not subjects:
        raise DatasetLayoutError(
            f"No HuMIdb subject directories containing info.json found under {dataset_root} "
            f"with pattern {subject_pattern!r}"
        )
    return tuple(sorted(subjects, key=lambda path: _natural_key(path.name)))


def discover_subject_ids(root: str | Path, subject_pattern: str = "*") -> tuple[str, ...]:
    return tuple(path.name for path in discover_subjects(root, subject_pattern))


def discover_complete_subject_ids(
    root: str | Path,
    *,
    sessions: Iterable[str],
    tasks: Iterable[str],
    sensors: Iterable[str],
    subject_pattern: str = "*",
) -> tuple[str, ...]:
    """Return subjects with every required non-empty sensor recording.

    This strict cohort is intended for closed-set enrolment/probe experiments,
    where silently losing an identity from one partition would invalidate the
    protocol. The resulting cohort is persisted in the run manifest.
    """

    session_names = _safe_names(sessions, "session")
    task_names = _safe_names(tasks, "task")
    sensor_names = _safe_names(sensors, "sensor")
    eligible: list[str] = []
    for subject in discover_subjects(root, subject_pattern):
        if all(
            _is_data_bearing_sensor_file(subject / session / task / "SENSORS" / sensor)
            for session in session_names
            for task in task_names
            for sensor in sensor_names
        ):
            eligible.append(subject.name)
    if not eligible:
        raise DatasetLayoutError(
            "No subject has complete coverage for all configured sessions, tasks, and sensors"
        )
    return tuple(eligible)


def iter_task_instances(
    root: str | Path,
    *,
    tasks: Iterable[str],
    subject_pattern: str = "*",
    session_pattern: str = "Sesion*",
) -> Iterator[TaskInstance]:
    """Yield task folders in stable subject/session/task order."""

    task_names = _safe_names(tasks, "task")
    for subject in discover_subjects(root, subject_pattern):
        sessions = sorted(
            (path for path in subject.glob(session_pattern) if path.is_dir()),
            key=lambda path: _natural_key(path.name),
        )
        for session in sessions:
            for task in task_names:
                task_path = session / task
                if task_path.is_dir():
                    yield TaskInstance(subject.name, session.name, task, task_path)


def iter_sensor_records(
    root: str | Path,
    *,
    tasks: Iterable[str],
    sensors: Iterable[str],
    subject_pattern: str = "*",
    session_pattern: str = "Sesion*",
) -> Iterator[SensorRecord]:
    """Yield existing task-level sensor CSV files without reading their contents."""

    sensor_names = _safe_names(sensors, "sensor")
    instances = iter_task_instances(
        root,
        tasks=tasks,
        subject_pattern=subject_pattern,
        session_pattern=session_pattern,
    )
    for instance in instances:
        sensor_root = instance.path / "SENSORS"
        for sensor in sensor_names:
            sensor_path = sensor_root / sensor
            if sensor_path.is_file():
                yield SensorRecord(
                    instance.subject_id,
                    instance.session_id,
                    instance.task,
                    sensor,
                    sensor_path,
                )


def summarize_dataset(
    root: str | Path,
    *,
    tasks: Iterable[str],
    sensors: Iterable[str],
    subject_pattern: str = "*",
    session_pattern: str = "Sesion*",
) -> DatasetSummary:
    """Count configured data availability without loading full signal arrays."""

    dataset_root = Path(root).resolve()
    subjects = discover_subjects(dataset_root, subject_pattern)
    task_names = _safe_names(tasks, "task")
    sensor_names = _safe_names(sensors, "sensor")
    task_counts: Counter[str] = Counter()
    sensor_counts: Counter[str] = Counter()
    data_bearing_counts: Counter[str] = Counter()
    session_keys: set[tuple[str, str]] = set()
    missing = 0
    non_data = 0

    for instance in iter_task_instances(
        dataset_root,
        tasks=task_names,
        subject_pattern=subject_pattern,
        session_pattern=session_pattern,
    ):
        session_keys.add((instance.subject_id, instance.session_id))
        task_counts[instance.task] += 1
        for sensor in sensor_names:
            sensor_path = instance.path / "SENSORS" / sensor
            if sensor_path.is_file():
                sensor_counts[sensor] += 1
                if _is_data_bearing_sensor_file(sensor_path):
                    data_bearing_counts[sensor] += 1
                else:
                    non_data += 1
            else:
                missing += 1

    return DatasetSummary(
        root=str(dataset_root),
        subjects=len(subjects),
        sessions=len(session_keys),
        task_instances=sum(task_counts.values()),
        sensor_files=sum(sensor_counts.values()),
        data_bearing_sensor_files=sum(data_bearing_counts.values()),
        non_data_sensor_files=non_data,
        missing_sensor_files=missing,
        task_counts=dict(sorted(task_counts.items())),
        sensor_counts=dict(sorted(sensor_counts.items())),
        data_bearing_sensor_counts=dict(sorted(data_bearing_counts.items())),
    )


def _safe_names(values: Iterable[str], kind: str) -> tuple[str, ...]:
    names = tuple(values)
    if not names:
        raise DatasetLayoutError(f"At least one {kind} name is required")
    for name in names:
        if not name or Path(name).name != name or name in {".", ".."}:
            raise DatasetLayoutError(f"Unsafe {kind} name: {name!r}")
    if len(set(names)) != len(names):
        raise DatasetLayoutError(f"Duplicate {kind} names are not allowed")
    return names


def _natural_key(value: str) -> tuple[str, ...]:
    return tuple(
        f"#{int(part):020d}" if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", value)
    )


def _is_data_bearing_sensor_file(path: Path) -> bool:
    """Distinguish numeric recordings from empty or schema-only sensor files."""

    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle):
            if line_number == 4:
                break
            tokens = line.split()
            if len(tokens) < 3:
                continue
            try:
                values = (float(token) for token in tokens)
                if all(math.isfinite(value) for value in values):
                    return True
            except ValueError:
                continue
    return False
