"""Script-oriented orchestration for the HuMIdb motion-only digit study."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO, cast

import pandas as pd

from humidb_research.config import ExperimentConfig
from humidb_research.dataset import discover_subject_ids
from humidb_research.digit_pipeline import (
    DigitPipelineProgress,
    DigitPipelineResult,
    DigitPipelineSpec,
    build_digit_feature_dataset,
)
from humidb_research.experiments import (
    ClassicalRunResult,
    ClassicalRunSpec,
    assign_subject_splits,
    dataframe_sha256,
    run_classical_benchmark,
)
from humidb_research.models import ModelSpec
from humidb_research.reporting import ClassificationResult, write_result_bundle
from humidb_research.sequences import write_sequence_bundle
from humidb_research.splits import make_subject_split


class DigitStudyError(ValueError):
    """Raised when a script-oriented digit experiment is invalid."""


@dataclass(frozen=True, slots=True)
class DigitExtractionArtifact:
    """Paths and checksums produced by one immutable extraction."""

    directory: Path
    features: Path
    qa: Path
    feature_catalog: Path
    events: Path
    summary: Path
    subject_split: Path
    config_sha256: str
    feature_table_sha256: str
    included_recordings: int
    sequences: Path | None = None


@dataclass(frozen=True, slots=True)
class LoadedDigitFeatures:
    """A local feature table and any verified extraction metadata."""

    table: pd.DataFrame
    source: Path
    metadata: Mapping[str, Any]
    checksum_verified: bool


@dataclass(frozen=True, slots=True)
class DigitBenchmarkArtifact:
    """Classical run plus aggregate-only report paths."""

    run: ClassicalRunResult
    report_summary: Path
    selected_model: str | None
    result_jsons: tuple[Path, ...]
    figure_pngs: tuple[Path, ...]


def extract_digit_features(
    config: ExperimentConfig,
    pipeline_spec: DigitPipelineSpec,
    *,
    data_root: str | Path | None = None,
    study_root: str | Path | None = None,
    name: str | None = None,
    progress_every: int = 500,
    created_at: datetime | None = None,
) -> DigitExtractionArtifact:
    """Run strict oracle extraction and write a reusable immutable artifact."""

    if config.split.strategy != "subject_holdout":
        raise DigitStudyError("Digit content inference requires split.strategy=subject_holdout")
    if isinstance(progress_every, bool) or progress_every < 1:
        raise DigitStudyError("progress_every must be a positive integer")

    effective_data_root = (
        Path(data_root).expanduser().resolve() if data_root is not None else config.data.root
    )
    if not effective_data_root.is_dir():
        raise DigitStudyError(f"HuMIdb data root is not a directory: {effective_data_root}")
    effective_study_root = _study_root(config, study_root)
    experiment_name = name or config.name
    resolved = _effective_extraction_document(
        config,
        pipeline_spec,
        data_root=effective_data_root,
        experiment_name=experiment_name,
    )
    config_sha = _document_sha256(resolved)
    timestamp = (created_at or datetime.now(UTC)).astimezone(UTC)
    run_id = (
        f"{timestamp.strftime('%Y%m%dT%H%M%SZ')}-{_safe_slug(experiment_name)}-{config_sha[:10]}"
    )
    directory = effective_study_root / "extractions" / run_id
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise DigitStudyError(f"Refusing to reuse extraction directory: {directory}") from exc

    config_path = directory / "config.resolved.json"
    events_path = directory / "events.jsonl"
    _write_json_exclusive(config_path, resolved)

    with events_path.open("x", encoding="utf-8") as event_handle:
        _write_event(
            event_handle,
            {
                "timestamp_utc": _utc_now(),
                "event": "extraction_started",
                "config_sha256": config_sha,
                "data_root": str(effective_data_root),
            },
        )

        def record_progress(event: DigitPipelineProgress) -> None:
            is_milestone = (
                event.processed_recordings > 0 and event.processed_recordings % progress_every == 0
            )
            if (
                event.event in {"pipeline_started", "pipeline_completed", "recording_excluded"}
                or is_milestone
            ):
                _write_event(event_handle, event.to_dict())

        try:
            pipeline_result = build_digit_feature_dataset(
                effective_data_root,
                pipeline_spec,
                progress=record_progress,
            )
            table, split_document = _assign_frozen_split(
                pipeline_result,
                config,
                effective_data_root,
                pipeline_spec.subject_pattern,
            )
            artifact = _write_extraction_tables(
                directory,
                table,
                pipeline_result,
                split_document,
                config_sha=config_sha,
                pipeline_spec=pipeline_spec,
            )
            _write_event(
                event_handle,
                {
                    "timestamp_utc": _utc_now(),
                    "event": "extraction_completed",
                    "included_recordings": artifact.included_recordings,
                    "feature_table_sha256": artifact.feature_table_sha256,
                },
            )
            return artifact
        except Exception as exc:
            _write_event(
                event_handle,
                {
                    "timestamp_utc": _utc_now(),
                    "event": "extraction_failed",
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                },
            )
            raise


def load_digit_features(source: str | Path) -> LoadedDigitFeatures:
    """Load a feature CSV or extraction directory, verifying new artifacts."""

    requested = Path(source).expanduser().resolve()
    feature_path = requested / "features.csv" if requested.is_dir() else requested
    if not feature_path.is_file():
        raise DigitStudyError(f"Feature table does not exist: {feature_path}")
    table = pd.read_csv(
        feature_path,
        dtype={"sample_id": "string", "subject_id": "string", "session_id": "string"},
    )
    required = {"sample_id", "subject_id", "session_id", "label", "split"}
    missing = required - set(table.columns)
    if missing:
        raise DigitStudyError(f"Feature table is missing columns: {sorted(missing)}")

    summary_path = feature_path.parent / "pipeline_summary.json"
    metadata: dict[str, Any] = {}
    verified = False
    if summary_path.is_file():
        try:
            metadata = cast(dict[str, Any], json.loads(summary_path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            raise DigitStudyError(f"Invalid extraction summary: {summary_path}") from exc
        if int(metadata.get("schema_version", 1)) >= 2:
            expected = str(metadata.get("feature_table_sha256", ""))
            actual = dataframe_sha256(table)
            if not expected or actual != expected:
                raise DigitStudyError(f"Feature-table checksum mismatch: {feature_path}")
            verified = True
    return LoadedDigitFeatures(table, feature_path, metadata, verified)


def run_digit_benchmark(
    loaded: LoadedDigitFeatures,
    *,
    resolved_config: Mapping[str, Any],
    run_spec: ClassicalRunSpec,
    model_specs: Sequence[ModelSpec],
    study_root: str | Path,
    write_plots: bool = True,
    report_model: str | None = None,
    created_at: datetime | None = None,
) -> DigitBenchmarkArtifact:
    """Run one feature selection and write aggregate result/figure bundles."""

    run = run_classical_benchmark(
        loaded.table,
        resolved_config=resolved_config,
        run_spec=run_spec,
        model_specs=model_specs,
        output_root=Path(study_root).expanduser().resolve() / "development",
        feature_cache_key=(
            str(loaded.metadata.get("feature_cache_key"))
            if loaded.metadata.get("feature_cache_key") is not None
            else None
        ),
        feature_table_sha256=dataframe_sha256(loaded.table),
        created_at=created_at,
    )
    selected = _select_report_model(run.summary, report_model)
    result_jsons: list[Path] = []
    figure_pngs: list[Path] = []
    if selected is not None:
        for split in ("validation", "test"):
            result = _classification_result_from_run(
                run,
                resolved_config,
                run_spec,
                selected,
                split,
            )
            if result is None:
                continue
            bundle = write_result_bundle(run.directory / "shareable", result)
            result_jsons.append(bundle.json)
            if write_plots:
                _configure_matplotlib_cache()
                from humidb_research.plotting import plot_classification_report

                figures = plot_classification_report(result, run.directory / "figures")
                figure_pngs.extend(
                    (
                        figures.confusion.raw.png,
                        figures.confusion.normalized.png,
                        figures.per_class_recall.png,
                    )
                )
        if write_plots:
            figure_pngs.extend(_write_benchmark_comparison_plots(run, loaded.table, selected))

    summary_path = run.directory / "report_summary.json"
    _write_json_exclusive(
        summary_path,
        {
            "schema_version": 1,
            "created_at_utc": _utc_now(),
            "run_id": run.run_id,
            "run_directory": str(run.directory),
            "feature_source": str(loaded.source),
            "feature_source_checksum_verified": loaded.checksum_verified,
            "feature_selection": run_spec.feature_selection.document(),
            "evaluation_splits": list(run_spec.evaluation_splits),
            "test_partition_evaluated": "test" in run_spec.evaluation_splits,
            "selected_report_model": selected,
            "result_jsons": [str(path) for path in result_jsons],
            "figure_pngs": [str(path) for path in figure_pngs],
        },
    )
    return DigitBenchmarkArtifact(
        run=run,
        report_summary=summary_path,
        selected_model=selected,
        result_jsons=tuple(result_jsons),
        figure_pngs=tuple(figure_pngs),
    )


def _assign_frozen_split(
    pipeline_result: DigitPipelineResult,
    config: ExperimentConfig,
    data_root: Path,
    subject_pattern: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    all_subjects = discover_subject_ids(data_root, subject_pattern)
    split = make_subject_split(
        all_subjects,
        train=config.split.train,
        validation=config.split.validation,
        test=config.split.test,
        seed=config.split.seed,
    )
    full_assignment = split.assignment()
    available_assignment = {
        subject: full_assignment[subject] for subject in pipeline_result.subject_ids
    }
    table = assign_subject_splits(pipeline_result.feature_table, available_assignment)
    return table, split.to_dict()


def _write_extraction_tables(
    directory: Path,
    table: pd.DataFrame,
    pipeline_result: DigitPipelineResult,
    split_document: Mapping[str, Any],
    *,
    config_sha: str,
    pipeline_spec: DigitPipelineSpec,
) -> DigitExtractionArtifact:
    from humidb_research.features import feature_catalog

    feature_sha = dataframe_sha256(table)
    features_path = directory / "features.csv"
    qa_path = directory / "qa.csv"
    catalog_path = directory / "feature_catalog.csv"
    split_path = directory / "subject_split.json"
    summary_path = directory / "pipeline_summary.json"
    _write_dataframe_exclusive(features_path, table)
    _write_dataframe_exclusive(qa_path, pipeline_result.qa_table)
    _write_dataframe_exclusive(catalog_path, feature_catalog(table))
    _write_json_exclusive(split_path, split_document)
    split_counts = table["split"].value_counts().sort_index().to_dict()
    split_subjects = (
        table[["subject_id", "split"]]
        .drop_duplicates()["split"]
        .value_counts()
        .sort_index()
        .to_dict()
    )
    sequence_manifest: Mapping[str, Any] | None = None
    sequences_path: Path | None = None
    if pipeline_result.sequence_bundle is not None:
        # The tensor is ordered by the same rows as the feature table, so the
        # frozen split applies to it without a second assignment step.
        sequences_path = directory / "sequences"
        sequence_manifest = write_sequence_bundle(sequences_path, pipeline_result.sequence_bundle)
    _write_json_exclusive(
        summary_path,
        {
            "schema_version": 2,
            **pipeline_result.summary.to_dict(),
            "config_sha256": config_sha,
            "feature_table_sha256": feature_sha,
            "feature_extractor_spec": asdict(pipeline_spec.feature_spec),
            "digit_pipeline_spec": asdict(pipeline_spec),
            "split_counts": split_counts,
            "split_subject_counts": split_subjects,
            "sequence_manifest": sequence_manifest,
        },
    )
    return DigitExtractionArtifact(
        directory=directory,
        features=features_path,
        qa=qa_path,
        feature_catalog=catalog_path,
        events=directory / "events.jsonl",
        summary=summary_path,
        subject_split=split_path,
        config_sha256=config_sha,
        feature_table_sha256=feature_sha,
        included_recordings=len(table),
        sequences=sequences_path,
    )


def _classification_result_from_run(
    run: ClassicalRunResult,
    resolved_config: Mapping[str, Any],
    run_spec: ClassicalRunSpec,
    model_name: str,
    split: str,
) -> ClassificationResult | None:
    metrics_path = run.directory / "models" / _safe_slug(model_name) / "metrics.json"
    document = cast(dict[str, Any], json.loads(metrics_path.read_text(encoding="utf-8")))
    splits = cast(dict[str, Any], document["splits"])
    if split not in splits:
        return None
    metrics = cast(dict[str, Any], splits[split])
    excluded = {"samples", "subjects", "per_class", "confusion_matrix"}
    aggregate = {key: float(value) for key, value in metrics.items() if key not in excluded}
    experiment = cast(Mapping[str, Any], resolved_config.get("experiment", {}))
    run_document = cast(
        dict[str, Any],
        json.loads((run.directory / "run_spec.json").read_text(encoding="utf-8")),
    )
    confusion = tuple(
        tuple(int(value) for value in row)
        for row in cast(Sequence[Sequence[int]], metrics["confusion_matrix"])
    )
    return ClassificationResult(
        run_id=run.run_id,
        experiment=str(experiment.get("name", run_spec.name)),
        model=model_name,
        sensor_set=tuple(_sensor_key(sensor) for sensor in run_spec.sensor_ablation) or ("motion",),
        split=split,
        seed=run_spec.seed,
        started_at=_parse_utc(str(document["started_at_utc"])),
        finished_at=_parse_utc(str(document["finished_at_utc"])),
        n_samples=int(metrics["samples"]),
        metrics=aggregate,
        class_labels=tuple(str(digit) for digit in range(10)),
        confusion=confusion,
        per_class_metrics=cast(Mapping[str, Mapping[str, float]], metrics["per_class"]),
        config_sha256=str(run_document["resolved_config_sha256"]),
        parameters={
            "model": document["model"],
            "feature_count": document["feature_count"],
            "feature_columns": document["feature_columns"],
            "best_parameters": document["best_parameters"],
            "inner_cv_best_accuracy": document["inner_cv_best_accuracy"],
            "feature_selection": run_spec.feature_selection.document(),
        },
        provenance={
            "feature_table_sha256": run_document["feature_table_sha256"],
            "development_only": split != "test",
            "test_partition_evaluated": "test" in run_spec.evaluation_splits,
        },
    )


def _select_report_model(summary: pd.DataFrame, requested: str | None) -> str | None:
    if requested is not None:
        if requested not in set(summary["model"].astype(str)):
            raise DigitStudyError(f"Report model was not run: {requested}")
        return requested
    candidates = summary.loc[
        (summary["feature_group"] == "handcrafted")
        & summary["family"].isin(
            {"logistic_regression", "rbf_svm", "random_forest", "xgboost", "mlp"}
        )
    ]
    if candidates.empty:
        return None
    ordered = candidates.sort_values(
        ["validation_macro_f1", "validation_accuracy"],
        ascending=False,
    )
    return str(ordered.iloc[0]["model"])


def _write_benchmark_comparison_plots(
    run: ClassicalRunResult,
    table: pd.DataFrame,
    selected_model: str,
) -> tuple[Path, ...]:
    _configure_matplotlib_cache()
    from humidb_research.plotting import plot_control_comparison, plot_duration_control

    created_at = datetime.now(UTC)
    summary = run.summary.sort_values("validation_macro_f1")
    all_controls = plot_control_comparison(
        summary["model"].astype(str).tolist(),
        [float(value) for value in summary["validation_macro_f1"]],
        run.directory / "figures",
        experiment=run.run_id,
        metric="macro_f1",
        split="validation",
        created_at=created_at,
    )
    paths = [all_controls.png]
    legitimate = summary.loc[summary["model"] != "chronology-control"]
    if len(legitimate) != len(summary):
        safe_controls = plot_control_comparison(
            legitimate["model"].astype(str).tolist(),
            [float(value) for value in legitimate["validation_macro_f1"]],
            run.directory / "figures",
            experiment=run.run_id,
            metric="macro_f1",
            split="validation",
            created_at=created_at,
            variant="chronology-excluded",
        )
        paths.append(safe_controls.png)

    predictions_path = run.directory / "models" / _safe_slug(selected_model) / "predictions.csv"
    predictions = pd.read_csv(predictions_path, dtype={"sample_id": "string"})
    validation = predictions.loc[predictions["split"] == "validation"]
    if not validation.empty and "control__duration_s" in table:
        durations = table.set_index("sample_id")["control__duration_s"]
        aligned = validation["sample_id"].map(durations)
        duration_figure = plot_duration_control(
            [float(value) for value in aligned],
            [bool(value) for value in validation["correct"]],
            run.directory / "figures",
            experiment=run.run_id,
            model=selected_model,
            sensor_set=("motion",),
            split="validation",
            created_at=created_at,
        )
        paths.append(duration_figure.png)
    return tuple(paths)


def _effective_extraction_document(
    config: ExperimentConfig,
    pipeline_spec: DigitPipelineSpec,
    *,
    data_root: Path,
    experiment_name: str,
) -> dict[str, Any]:
    document = config.resolved_document()
    experiment = cast(dict[str, Any], document.setdefault("experiment", {}))
    experiment["name"] = experiment_name
    data = cast(dict[str, Any], document.setdefault("data", {}))
    data["root"] = str(data_root)
    document["script_digit_pipeline"] = asdict(pipeline_spec)
    return document


def _study_root(config: ExperimentConfig, requested: str | Path | None) -> Path:
    if requested is not None:
        return Path(requested).expanduser().resolve()
    return config.output_root / "digit_motion_study"


def _configure_matplotlib_cache() -> None:
    """Use a writable process-independent cache on restricted workstations."""

    if "MPLCONFIGDIR" in os.environ:
        return
    cache = Path(tempfile.gettempdir()) / "humidb-research-matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)


def _write_dataframe_exclusive(path: Path, table: pd.DataFrame) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        table.to_csv(handle, index=False, lineterminator="\n", float_format="%.12g")


def _write_json_exclusive(path: Path, document: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def _write_event(handle: TextIO, document: Mapping[str, Any]) -> None:
    json.dump(document, handle, sort_keys=True, ensure_ascii=False)
    handle.write("\n")
    handle.flush()
    os.fsync(handle.fileno())


def _document_sha256(document: Mapping[str, Any]) -> str:
    payload = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _safe_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-") or "experiment"


def _sensor_key(sensor: str) -> str:
    return Path(sensor).name.removeprefix("sensor_").removesuffix(".csv")


def _parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
