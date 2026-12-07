"""Timestamped, provenance-rich orchestration for classical digit baselines."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import socket
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, TextIO, cast

import pandas as pd

from humidb_research import __version__
from humidb_research.features import FeatureSelectionSpec, feature_catalog, feature_columns
from humidb_research.models import ModelResult, ModelSpec, fit_evaluate_model


class ExperimentError(ValueError):
    """Raised when a run cannot be created without corrupting provenance."""


@dataclass(frozen=True, slots=True)
class ClassicalRunSpec:
    """Evaluation policy not already described by the resolved data config."""

    name: str
    seed: int = 2026
    inner_cv_folds: int = 0
    n_jobs: int = 1
    sensor_ablation: tuple[str, ...] = ()
    persist_estimators: bool = True
    evaluation_splits: tuple[str, ...] = ("train", "validation", "test")
    feature_selection: FeatureSelectionSpec = field(default_factory=FeatureSelectionSpec)

    def __post_init__(self) -> None:
        if not self.name:
            raise ExperimentError("Run name must be non-empty")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ExperimentError("seed must be a non-negative integer")
        if self.inner_cv_folds not in {0} and self.inner_cv_folds < 2:
            raise ExperimentError("inner_cv_folds must be zero or at least two")
        if self.n_jobs == 0:
            raise ExperimentError("n_jobs cannot be zero")
        if not self.evaluation_splits or len(set(self.evaluation_splits)) != len(
            self.evaluation_splits
        ):
            raise ExperimentError("evaluation_splits must be non-empty and unique")
        unknown = set(self.evaluation_splits) - {"train", "validation", "test"}
        if unknown:
            raise ExperimentError(f"Unknown evaluation splits: {sorted(unknown)}")


@dataclass(frozen=True, slots=True)
class ClassicalRunResult:
    run_id: str
    directory: Path
    summary: pd.DataFrame
    started_at_utc: str
    completed_at_utc: str


class EventLogger:
    """Append-only JSON Lines logger with a UTC timestamp on every event."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._started = perf_counter()
        self._handle: TextIO | None = None

    def __enter__(self) -> EventLogger:
        self._handle = self.path.open("x", encoding="utf-8")
        return self

    def log(self, event: str, **fields: Any) -> None:
        if self._handle is None:
            raise ExperimentError("Event logger is not open")
        record = {
            "timestamp_utc": _utc_now(),
            "elapsed_seconds": perf_counter() - self._started,
            "event": event,
            **fields,
        }
        json.dump(record, self._handle, sort_keys=True, ensure_ascii=False)
        self._handle.write("\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def assign_subject_splits(
    table: pd.DataFrame,
    assignment: Mapping[str, str],
) -> pd.DataFrame:
    """Attach persisted subject split membership and reject missing/leaked IDs."""

    required = {"sample_id", "subject_id", "session_id", "label"}
    missing = required - set(table.columns)
    if missing:
        raise ExperimentError(f"Feature table is missing columns: {sorted(missing)}")
    invalid_values = set(assignment.values()) - {"train", "validation", "test"}
    if invalid_values:
        raise ExperimentError(f"Unknown split assignment values: {sorted(invalid_values)}")
    result = table.copy()
    subjects = result["subject_id"].astype(str)
    result["split"] = subjects.map(assignment)
    if result["split"].isna().any():
        missing_subjects = sorted(set(subjects[result["split"].isna()]))[:10]
        raise ExperimentError(
            f"Subjects missing from persisted split assignment: {missing_subjects}"
        )
    unused = set(assignment) - set(subjects)
    if unused:
        raise ExperimentError(f"Split assignment contains absent subjects: {sorted(unused)[:10]}")
    return result


def run_classical_benchmark(
    table: pd.DataFrame,
    *,
    resolved_config: Mapping[str, Any],
    run_spec: ClassicalRunSpec,
    model_specs: Sequence[ModelSpec],
    output_root: str | Path,
    feature_cache_key: str | None = None,
    feature_table_sha256: str | None = None,
    created_at: datetime | None = None,
) -> ClassicalRunResult:
    """Run models sequentially and persist metrics, predictions, and provenance.

    A fresh directory is created exclusively. Every model receives the same
    frozen feature table and subject split. Partial output is retained with a
    ``failed`` status and timestamped error event when an estimator raises.
    """

    if not model_specs:
        raise ExperimentError("At least one model specification is required")
    if len({spec.name for spec in model_specs}) != len(model_specs):
        raise ExperimentError("Model specification names must be unique")
    _validate_json_document(resolved_config, "resolved_config")
    calculated_sha = dataframe_sha256(table)
    if feature_table_sha256 is not None and feature_table_sha256 != calculated_sha:
        raise ExperimentError("Provided feature-table SHA-256 does not match the table")
    feature_table_sha256 = calculated_sha

    started_datetime = (created_at or datetime.now(UTC)).astimezone(UTC)
    started_at = _format_utc(started_datetime)
    config_document = cast(dict[str, Any], _json_roundtrip(dict(resolved_config)))
    config_sha = _document_sha256(config_document)
    run_document = {
        "run_spec": asdict(run_spec),
        "model_specs": [_model_spec_document(spec) for spec in model_specs],
        "resolved_config_sha256": config_sha,
        "feature_table_sha256": feature_table_sha256,
        "feature_cache_key": feature_cache_key,
    }
    run_sha = _document_sha256(run_document)
    run_id = _run_id(run_spec.name, started_datetime, run_sha)
    run_directory = Path(output_root).expanduser().resolve() / "runs" / run_id
    try:
        run_directory.mkdir(parents=True, exist_ok=False)
        (run_directory / "models").mkdir()
    except FileExistsError as exc:
        raise ExperimentError(f"Refusing to reuse existing run directory: {run_directory}") from exc

    _write_json(run_directory / "config.resolved.json", config_document)
    _write_json(run_directory / "run_spec.json", run_document)
    _write_dataframe(run_directory / "feature_index.csv", _feature_index(table))
    _write_dataframe(
        run_directory / "feature_selection.csv",
        _feature_selection_audit(table, run_spec),
    )
    provenance = _provenance(
        started_at=started_at,
        config_sha=config_sha,
        feature_table_sha=feature_table_sha256,
        feature_cache_key=feature_cache_key,
    )
    provenance["status"] = "running"
    _write_json(run_directory / "provenance.json", provenance)

    summary_rows: list[dict[str, Any]] = []
    log_path = run_directory / "events.jsonl"
    try:
        with EventLogger(log_path) as logger:
            logger.log(
                "run_started",
                run_id=run_id,
                samples=len(table),
                subjects=int(table["subject_id"].nunique()),
                feature_table_sha256=feature_table_sha256,
            )
            for specification in model_specs:
                logger.log(
                    "model_started",
                    model=specification.name,
                    family=specification.family,
                    feature_group=specification.feature_group,
                )
                selected = feature_columns(
                    table,
                    specification.feature_group,
                    sensors=run_spec.sensor_ablation,
                    selection=(
                        run_spec.feature_selection
                        if specification.feature_group == "handcrafted"
                        else None
                    ),
                )
                result = fit_evaluate_model(
                    table,
                    specification,
                    feature_columns=selected,
                    seed=run_spec.seed,
                    inner_cv_folds=run_spec.inner_cv_folds,
                    n_jobs=run_spec.n_jobs,
                    evaluation_splits=run_spec.evaluation_splits,
                )
                _write_model_result(run_directory, result, run_spec.persist_estimators)
                summary_rows.append(_summary_row(result))
                reported = cast(dict[str, Any], result.metrics["splits"])
                logger.log(
                    "model_completed",
                    model=specification.name,
                    feature_count=len(result.feature_columns),
                    fit_seconds=result.fit_seconds,
                    prediction_seconds=result.prediction_seconds,
                    validation_accuracy=result.metrics["splits"]["validation"]["accuracy"],
                    test_accuracy=(reported["test"]["accuracy"] if "test" in reported else None),
                    test_macro_f1=(reported["test"]["macro_f1"] if "test" in reported else None),
                )
            summary = pd.DataFrame.from_records(summary_rows).sort_values(
                ["validation_accuracy", "test_accuracy"], ascending=False
            )
            _write_dataframe(run_directory / "model_comparison.csv", summary)
            completed_at = _utc_now()
            _write_json(
                run_directory / "run_summary.json",
                {
                    "schema_version": 1,
                    "run_id": run_id,
                    "status": "complete",
                    "started_at_utc": started_at,
                    "completed_at_utc": completed_at,
                    "models_completed": len(summary_rows),
                    "best_model_by_validation_accuracy": str(summary.iloc[0]["model"]),
                    "feature_table_sha256": feature_table_sha256,
                },
            )
            provenance["status"] = "complete"
            provenance["completed_at_utc"] = completed_at
            _replace_json(run_directory / "provenance.json", provenance)
            logger.log("run_completed", run_id=run_id, models_completed=len(summary_rows))
    except (Exception, KeyboardInterrupt) as exc:
        failed_at = _utc_now()
        provenance["status"] = "failed"
        provenance["failed_at_utc"] = failed_at
        provenance["failure_type"] = type(exc).__name__
        _replace_json(run_directory / "provenance.json", provenance)
        # The logger may itself be the source of failure; preserve a small
        # standalone record without masking the original exception.
        try:
            with log_path.open("a", encoding="utf-8") as handle:
                json.dump(
                    {
                        "timestamp_utc": failed_at,
                        "event": "run_failed",
                        "exception_type": type(exc).__name__,
                        "message": str(exc),
                    },
                    handle,
                    sort_keys=True,
                )
                handle.write("\n")
        except OSError:
            pass
        raise
    return ClassicalRunResult(run_id, run_directory, summary, started_at, completed_at)


def dataframe_sha256(table: pd.DataFrame) -> str:
    """Hash a canonical CSV representation of a model table."""

    payload = table.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.12g",
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_model_result(run_directory: Path, result: ModelResult, persist: bool) -> None:
    model_directory = run_directory / "models" / _safe_slug(result.specification.name)
    model_directory.mkdir(exist_ok=False)
    metrics = {
        "schema_version": 1,
        "model": _model_spec_document(result.specification),
        "feature_columns": list(result.feature_columns),
        "categorical_columns": list(result.categorical_columns),
        "feature_count": len(result.feature_columns),
        "best_parameters": result.best_parameters,
        "inner_cv_best_accuracy": result.inner_cv_best_score,
        "started_at_utc": _format_utc(result.started_at),
        "finished_at_utc": _format_utc(result.finished_at),
        "fit_seconds": result.fit_seconds,
        "prediction_seconds": result.prediction_seconds,
        **result.metrics,
    }
    _write_json(model_directory / "metrics.json", metrics)
    _write_dataframe(model_directory / "predictions.csv", result.predictions)
    if persist:
        try:
            joblib = importlib.import_module("joblib")
        except ModuleNotFoundError as exc:  # pragma: no cover - sklearn installs joblib
            raise ExperimentError("joblib is required to persist fitted estimators") from exc
        joblib.dump(result.estimator, model_directory / "estimator.joblib")


def _summary_row(result: ModelResult) -> dict[str, Any]:
    validation = result.metrics["splits"]["validation"]
    test = result.metrics["splits"].get("test")
    return {
        "model": result.specification.name,
        "family": result.specification.family,
        "feature_group": result.specification.feature_group,
        "feature_count": len(result.feature_columns),
        "reduction": result.specification.reduction,
        "reduction_size": result.specification.reduction_size or None,
        "fit_seconds": result.fit_seconds,
        "prediction_seconds": result.prediction_seconds,
        "inner_cv_best_accuracy": result.inner_cv_best_score,
        "validation_accuracy": validation["accuracy"],
        "validation_macro_f1": validation["macro_f1"],
        "test_accuracy": test["accuracy"] if test is not None else None,
        "test_balanced_accuracy": test["balanced_accuracy"] if test is not None else None,
        "test_macro_f1": test["macro_f1"] if test is not None else None,
        "test_top_3_accuracy": test["top_3_accuracy"] if test is not None else None,
        "test_subject_macro_accuracy": (
            test["subject_macro_accuracy"] if test is not None else None
        ),
    }


def _feature_index(table: pd.DataFrame) -> pd.DataFrame:
    columns = ["sample_id", "subject_id", "session_id", "label", "split"]
    missing = set(columns) - set(table.columns)
    if missing:
        raise ExperimentError(f"Model table is missing index columns: {sorted(missing)}")
    return table.loc[:, columns].copy()


def _feature_selection_audit(
    table: pd.DataFrame,
    run_spec: ClassicalRunSpec,
) -> pd.DataFrame:
    """Record which motion columns can enter the primary model matrix.

    This is the dataframe equivalent of an explicit ``drop(columns=...)``
    operation.  Identifiers, chronology, orientation, and ``device__`` columns
    never appear in this catalog because the primary model starts from the
    ``feature__`` namespace only.  The boolean column then shows the effect of
    the user's include/drop patterns within that safe namespace.
    """

    available = feature_columns(
        table,
        "handcrafted",
        sensors=run_spec.sensor_ablation,
    )
    selected = set(
        feature_columns(
            table,
            "handcrafted",
            sensors=run_spec.sensor_ablation,
            selection=run_spec.feature_selection,
        )
    )
    catalog = feature_catalog(table)
    audit = catalog.loc[catalog["column"].isin(available)].copy()
    audit["selected"] = audit["column"].isin(selected)
    audit["decision"] = audit["selected"].map({True: "keep", False: "drop"})
    return audit.sort_values("column").reset_index(drop=True)


def _provenance(
    *,
    started_at: str,
    config_sha: str,
    feature_table_sha: str,
    feature_cache_key: str | None,
) -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    # sktime and numba back the MiniRocket baseline, so a run that used
    # them is not reproducible without their versions. They record as None when
    # the 'ml' extra is absent, which is itself the useful fact.
    for name in (
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "sktime",
        "numba",
        "torch",
        "xgboost",
        "humidb-research",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "schema_version": 1,
        "started_at_utc": started_at,
        "command": list(sys.argv),
        "working_directory": str(Path.cwd()),
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": packages,
        "humidb_research": __version__,
        "git_commit": _git_commit(),
        "resolved_config_sha256": config_sha,
        "feature_table_sha256": feature_table_sha,
        "feature_cache_key": feature_cache_key,
    }


def _git_commit() -> str | None:
    """Read HEAD without spawning a subprocess, including from notebook kernels."""

    git_directory: Path | None = None
    for candidate in (Path.cwd(), *Path.cwd().parents):
        entry = candidate / ".git"
        if entry.is_dir():
            git_directory = entry
            break
        if entry.is_file():
            try:
                marker = entry.read_text(encoding="utf-8").strip()
            except OSError:
                return None
            if marker.startswith("gitdir:"):
                configured = Path(marker.removeprefix("gitdir:").strip())
                git_directory = (
                    configured if configured.is_absolute() else (candidate / configured).resolve()
                )
                break
    if git_directory is None:
        return None

    try:
        head = (git_directory / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head.startswith("ref:"):
        return head or None

    reference = head.removeprefix("ref:").strip()
    try:
        value = (git_directory / reference).read_text(encoding="utf-8").strip()
        return value or None
    except OSError:
        pass
    try:
        packed = (git_directory / "packed-refs").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in packed:
        if line.startswith(("#", "^")):
            continue
        fields = line.split()
        if len(fields) == 2 and fields[1] == reference:
            return fields[0]
    return None


def _model_spec_document(specification: ModelSpec) -> dict[str, Any]:
    return {
        "name": specification.name,
        "family": specification.family,
        "feature_group": specification.feature_group,
        "parameters": dict(specification.parameters),
        "search_space": {key: list(values) for key, values in specification.search_space.items()},
        "reduction": specification.reduction,
        "reduction_size": specification.reduction_size or None,
    }


def _run_id(name: str, timestamp: datetime, digest: str) -> str:
    return f"{timestamp.strftime('%Y%m%dT%H%M%SZ')}-{_safe_slug(name)}-{digest[:10]}"


def _safe_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-") or "experiment"


def _write_dataframe(path: Path, table: pd.DataFrame) -> None:
    if path.exists():
        raise ExperimentError(f"Refusing to overwrite experiment artifact: {path}")
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        _dump_json(document, handle)


def _replace_json(path: Path, document: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise ExperimentError(f"Refusing to reuse temporary provenance path: {temporary}")
    with temporary.open("x", encoding="utf-8") as handle:
        _dump_json(document, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _dump_json(document: Mapping[str, Any], handle: TextIO) -> None:
    json.dump(document, handle, indent=2, sort_keys=True, ensure_ascii=False)
    handle.write("\n")


def _validate_json_document(document: Mapping[str, Any], name: str) -> None:
    try:
        json.dumps(document, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ExperimentError(f"{name} must contain finite JSON-compatible values") from exc


def _json_roundtrip(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def _document_sha256(document: Mapping[str, Any]) -> str:
    payload = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _format_utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _utc_now() -> str:
    return _format_utc(datetime.now(UTC))
