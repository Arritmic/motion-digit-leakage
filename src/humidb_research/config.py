"""Typed loading and validation for versioned experiment configurations."""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml


class ConfigError(ValueError):
    """Raised when an experiment configuration is missing or invalid."""


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Dataset discovery settings."""

    root: Path
    subject_pattern: str
    session_pattern: str
    tasks: tuple[str, ...]
    sensors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Subject-holdout ratios or closed-set session-holdout membership."""

    strategy: str
    train: float
    validation: float
    test: float
    seed: int
    train_sessions: tuple[str, ...]
    validation_sessions: tuple[str, ...]
    test_sessions: tuple[str, ...]
    require_complete_subjects: bool

    @property
    def ratios(self) -> dict[str, float]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Validated core settings plus the complete merged YAML document."""

    source: Path
    project_root: Path
    name: str
    seed: int
    deterministic: bool
    data: DataConfig
    split: SplitConfig
    output_root: Path
    document: dict[str, Any]

    def resolved_document(self) -> dict[str, Any]:
        """Return the merged config with effective environment-overridden paths."""

        resolved = copy.deepcopy(self.document)
        experiment = cast(dict[str, Any], resolved.setdefault("experiment", {}))
        experiment.update(
            {"name": self.name, "seed": self.seed, "deterministic": self.deterministic}
        )
        data = cast(dict[str, Any], resolved.setdefault("data", {}))
        data.update(
            {
                "root": str(self.data.root),
                "subject_pattern": self.data.subject_pattern,
                "session_pattern": self.data.session_pattern,
                "tasks": list(self.data.tasks),
                "sensors": list(self.data.sensors),
            }
        )
        split = cast(dict[str, Any], resolved.setdefault("split", {}))
        split.update(
            {
                "strategy": self.split.strategy,
                **self.split.ratios,
                "seed": self.split.seed,
            }
        )
        if self.split.strategy == "session_holdout":
            split.update(
                {
                    "train_sessions": list(self.split.train_sessions),
                    "validation_sessions": list(self.split.validation_sessions),
                    "test_sessions": list(self.split.test_sessions),
                    "require_complete_subjects": self.split.require_complete_subjects,
                }
            )
        output = cast(dict[str, Any], resolved.setdefault("output", {}))
        output["root"] = str(self.output_root)
        return resolved


def load_config(path: str | Path, *, require_data: bool = False) -> ExperimentConfig:
    """Load YAML, recursively merge ``extends``, and validate core fields.

    Relative paths are resolved from the project directory containing
    ``configs/``. ``HUMIDB_DATA_ROOT`` and ``HUMIDB_OUTPUT_ROOT`` take precedence
    over the YAML values when set.
    """

    source = Path(path).expanduser().resolve()
    document = _load_document(source, stack=())
    project_root = _project_root_for(source)

    experiment = _mapping(document.get("experiment"), "experiment")
    data = _mapping(document.get("data"), "data")
    split = _mapping(document.get("split"), "split")
    output = _mapping(document.get("output"), "output")

    name = _string(experiment.get("name"), "experiment.name")
    seed = _integer(experiment.get("seed", 2026), "experiment.seed")
    deterministic = _boolean(experiment.get("deterministic", True), "experiment.deterministic")

    data_root_value = os.environ.get("HUMIDB_DATA_ROOT") or _string(data.get("root"), "data.root")
    data_root = _resolve_path(data_root_value, project_root)
    output_root_value = os.environ.get("HUMIDB_OUTPUT_ROOT") or _string(
        output.get("root", "output"), "output.root"
    )
    output_root = _resolve_path(output_root_value, project_root)

    data_config = DataConfig(
        root=data_root,
        subject_pattern=_string(data.get("subject_pattern", "*"), "data.subject_pattern"),
        session_pattern=_string(data.get("session_pattern", "Sesion*"), "data.session_pattern"),
        tasks=_strings(data.get("tasks"), "data.tasks"),
        sensors=_strings(data.get("sensors"), "data.sensors"),
    )

    split_config = SplitConfig(
        strategy=_string(split.get("strategy", "subject_holdout"), "split.strategy"),
        train=_number(split.get("train", 0.70), "split.train"),
        validation=_number(split.get("validation", 0.15), "split.validation"),
        test=_number(split.get("test", 0.15), "split.test"),
        seed=_integer(split.get("seed", seed), "split.seed"),
        train_sessions=_optional_strings(split.get("train_sessions"), "split.train_sessions"),
        validation_sessions=_optional_strings(
            split.get("validation_sessions"), "split.validation_sessions"
        ),
        test_sessions=_optional_strings(split.get("test_sessions"), "split.test_sessions"),
        require_complete_subjects=_boolean(
            split.get("require_complete_subjects", True), "split.require_complete_subjects"
        ),
    )
    _validate_split(split_config)

    if require_data and not data_root.is_dir():
        raise ConfigError(
            f"HuMIdb root does not exist or is not a directory: {data_root}. "
            "Set HUMIDB_DATA_ROOT or edit data.root."
        )

    return ExperimentConfig(
        source=source,
        project_root=project_root,
        name=name,
        seed=seed,
        deterministic=deterministic,
        data=data_config,
        split=split_config,
        output_root=output_root,
        document=document,
    )


def _load_document(source: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    if source in stack:
        chain = " -> ".join(str(item) for item in (*stack, source))
        raise ConfigError(f"Circular config inheritance: {chain}")
    if not source.is_file():
        raise ConfigError(f"Configuration file does not exist: {source}")

    try:
        loaded: Any = yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {source}: {exc}") from exc

    current = dict(_mapping(loaded, f"root of {source}"))
    parent_value = current.pop("extends", None)
    if parent_value is None:
        return current
    parent_name = _string(parent_value, f"extends in {source}")
    parent_path = (source.parent / parent_name).resolve()
    parent = _load_document(parent_path, stack=(*stack, source))
    return _deep_merge(parent, current)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        previous = result.get(key)
        if isinstance(previous, dict) and isinstance(value, dict):
            result[key] = _deep_merge(previous, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _project_root_for(source: Path) -> Path:
    for parent in source.parents:
        if parent.name == "configs":
            return parent.parent.resolve()
    return source.parent.resolve()


def _resolve_path(value: str, base: Path) -> Path:
    expanded = Path(os.path.expandvars(value)).expanduser()
    if not expanded.is_absolute():
        expanded = base / expanded
    return expanded.resolve()


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{field} must be a mapping")
    return cast(Mapping[str, Any], value)


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field} must be a non-empty string")
    return value.strip()


def _strings(value: Any, field: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ConfigError(f"{field} must be a non-empty list of strings")
    values = tuple(_string(item, field) for item in value)
    if not values:
        raise ConfigError(f"{field} must not be empty")
    if len(set(values)) != len(values):
        raise ConfigError(f"{field} contains duplicate values")
    return values


def _optional_strings(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    return _strings(value, field)


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{field} must be an integer")
    if value < 0:
        raise ConfigError(f"{field} must be non-negative")
    return int(value)


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{field} must be finite")
    return result


def _boolean(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{field} must be true or false")
    return value


def _validate_split(split: SplitConfig) -> None:
    if split.strategy == "subject_holdout":
        ratios = split.ratios
        if any(value <= 0.0 for value in ratios.values()):
            raise ConfigError("All split ratios must be greater than zero")
        if not math.isclose(sum(ratios.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ConfigError(f"Split ratios must sum to 1.0, got {sum(ratios.values()):.12g}")
        return
    if split.strategy == "session_holdout":
        sessions = {
            "train": set(split.train_sessions),
            "validation": set(split.validation_sessions),
            "test": set(split.test_sessions),
        }
        if any(not values for values in sessions.values()):
            raise ConfigError("Every session-holdout partition must list at least one session")
        for name, values in sessions.items():
            for other_name, other_values in sessions.items():
                if name < other_name and values & other_values:
                    raise ConfigError(f"Session leakage between {name} and {other_name}")
        if not split.require_complete_subjects:
            raise ConfigError(
                "session_holdout currently requires split.require_complete_subjects=true"
            )
        return
    raise ConfigError("split.strategy must be 'subject_holdout' or 'session_holdout'")
