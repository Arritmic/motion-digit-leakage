"""Headless, publication-ready plots for aggregate digit-classification results."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from humidb_research.reporting import (
    ClassificationResult,
    ReportingError,
    artifact_stem,
    format_utc,
)

Normalization = Literal["none", "true", "predicted", "all"]
type ConfusionLike = Sequence[Sequence[int | float]] | np.ndarray


@dataclass(frozen=True, slots=True)
class FigurePaths:
    """Raster and vector copies of one publication figure."""

    png: Path
    pdf: Path


@dataclass(frozen=True, slots=True)
class ConfusionFigurePaths:
    """Raw-count and row-normalized confusion figures."""

    raw: FigurePaths
    normalized: FigurePaths


@dataclass(frozen=True, slots=True)
class ClassificationFigurePaths:
    """Standard confusion and per-class views for one classification result."""

    confusion: ConfusionFigurePaths
    per_class_recall: FigurePaths


def normalize_confusion(confusion: ConfusionLike, normalization: Normalization) -> np.ndarray:
    """Validate and normalize a confusion matrix without producing NaNs."""

    matrix = _as_confusion(confusion)
    if normalization == "none":
        return matrix.copy()
    if normalization == "true":
        denominators = matrix.sum(axis=1, keepdims=True)
    elif normalization == "predicted":
        denominators = matrix.sum(axis=0, keepdims=True)
    elif normalization == "all":
        denominators = np.asarray([[matrix.sum()]])
    else:
        raise ReportingError(f"unknown confusion normalization: {normalization}")
    normalized: np.ndarray = np.divide(
        matrix,
        denominators,
        out=np.zeros_like(matrix, dtype=float),
        where=denominators != 0,
    )
    return normalized


def per_class_recall(confusion: ConfusionLike) -> np.ndarray:
    """Return recall in row/class order, with zero for an unsupported class."""

    normalized = normalize_confusion(confusion, "true")
    return np.diag(normalized)


def plot_confusion_matrix(
    confusion: ConfusionLike,
    class_labels: Sequence[str],
    output_dir: str | Path,
    *,
    experiment: str,
    model: str,
    sensor_set: Sequence[str],
    split: str = "test",
    normalization: Normalization = "none",
    created_at: datetime | None = None,
    title: str | None = None,
    dpi: int = 300,
) -> FigurePaths:
    """Plot one raw or normalized confusion matrix as PNG and vector PDF."""

    timestamp = created_at or datetime.now(UTC)
    matrix = normalize_confusion(confusion, normalization)
    labels = _validate_labels(class_labels, matrix.shape[0])
    suffix = {
        "none": "raw",
        "true": "normalized-true",
        "predicted": "normalized-predicted",
        "all": "normalized-all",
    }[normalization]
    plot_title = title or (
        "Confusion matrix (counts)"
        if normalization == "none"
        else f"Confusion matrix ({normalization}-normalized)"
    )
    size = max(5.2, min(9.0, 0.62 * len(labels) + 1.7))
    with plt.rc_context(publication_style()):
        figure, axis = plt.subplots(figsize=(size, size - 0.3), constrained_layout=True)
        image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", aspect="equal")
        colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        colorbar.set_label("Count" if normalization == "none" else "Proportion")
        axis.set(
            title=plot_title,
            xlabel="Predicted digit",
            ylabel="True digit",
            xticks=np.arange(len(labels)),
            yticks=np.arange(len(labels)),
            xticklabels=labels,
            yticklabels=labels,
        )
        maximum = float(matrix.max(initial=0.0))
        threshold = maximum * 0.52
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = float(matrix[row, column])
                annotation = f"{value:.0f}" if normalization == "none" else f"{value:.2f}"
                axis.text(
                    column,
                    row,
                    annotation,
                    ha="center",
                    va="center",
                    fontsize=7.5 if len(labels) >= 10 else 9,
                    color="white" if value > threshold and maximum > 0 else "#202020",
                )
        axis.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True)
        paths = _save_figure(
            figure,
            output_dir,
            created_at=timestamp,
            experiment=experiment,
            model=model,
            sensor_set=sensor_set,
            split=split,
            artifact=f"confusion-{suffix}",
            title=plot_title,
            description=f"Aggregate {suffix} confusion matrix for {model} on {split}",
            dpi=dpi,
        )
        plt.close(figure)
    return paths


def plot_classification_report(
    result: ClassificationResult,
    output_dir: str | Path,
    *,
    created_at: datetime | None = None,
    chance: float | None = 0.1,
    dpi: int = 300,
) -> ClassificationFigurePaths:
    """Save the standard three-figure report for one aggregate result."""

    timestamp = created_at or result.finished_at
    confusion = plot_confusion_matrices(
        result.confusion,
        result.class_labels,
        output_dir,
        experiment=result.experiment,
        model=result.model,
        sensor_set=result.sensor_set,
        split=result.split,
        created_at=timestamp,
        dpi=dpi,
    )
    recall = plot_per_class_recall(
        result.confusion,
        result.class_labels,
        output_dir,
        experiment=result.experiment,
        model=result.model,
        sensor_set=result.sensor_set,
        split=result.split,
        chance=chance,
        created_at=timestamp,
        dpi=dpi,
    )
    return ClassificationFigurePaths(confusion=confusion, per_class_recall=recall)


def plot_confusion_matrices(
    confusion: ConfusionLike,
    class_labels: Sequence[str],
    output_dir: str | Path,
    *,
    experiment: str,
    model: str,
    sensor_set: Sequence[str],
    split: str = "test",
    created_at: datetime | None = None,
    dpi: int = 300,
) -> ConfusionFigurePaths:
    """Save the required raw and true-class-normalized confusion views."""

    timestamp = created_at or datetime.now(UTC)
    return ConfusionFigurePaths(
        raw=plot_confusion_matrix(
            confusion,
            class_labels,
            output_dir,
            experiment=experiment,
            model=model,
            sensor_set=sensor_set,
            split=split,
            normalization="none",
            created_at=timestamp,
            dpi=dpi,
        ),
        normalized=plot_confusion_matrix(
            confusion,
            class_labels,
            output_dir,
            experiment=experiment,
            model=model,
            sensor_set=sensor_set,
            split=split,
            normalization="true",
            created_at=timestamp,
            dpi=dpi,
        ),
    )


def plot_per_class_recall(
    confusion: ConfusionLike,
    class_labels: Sequence[str],
    output_dir: str | Path,
    *,
    experiment: str,
    model: str,
    sensor_set: Sequence[str],
    split: str = "test",
    chance: float | None = 0.1,
    created_at: datetime | None = None,
    dpi: int = 300,
) -> FigurePaths:
    """Plot class recall and its macro average."""

    timestamp = created_at or datetime.now(UTC)
    matrix = _as_confusion(confusion)
    labels = _validate_labels(class_labels, matrix.shape[0])
    values = per_class_recall(matrix)
    macro = float(values.mean())
    _validate_probability(chance, "chance")
    with plt.rc_context(publication_style()):
        figure, axis = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
        bars = axis.bar(labels, values, color="#2A6F97", edgecolor="white", linewidth=0.6)
        axis.axhline(
            macro,
            color="#D1495B",
            linestyle="--",
            linewidth=1.5,
            label=f"Macro recall = {macro:.3f}",
        )
        if chance is not None:
            axis.axhline(
                chance,
                color="#6C757D",
                linestyle=":",
                linewidth=1.3,
                label=f"Chance = {chance:.3f}",
            )
        axis.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=2, fontsize=8)
        axis.set(
            title="Recall by handwritten digit",
            xlabel="True digit",
            ylabel="Recall",
            ylim=(0.0, 1.06),
        )
        axis.legend(loc="lower right", frameon=False)
        paths = _save_figure(
            figure,
            output_dir,
            created_at=timestamp,
            experiment=experiment,
            model=model,
            sensor_set=sensor_set,
            split=split,
            artifact="per-class-recall",
            title="Recall by handwritten digit",
            description=f"Aggregate per-class recall for {model} on {split}",
            dpi=dpi,
        )
        plt.close(figure)
    return paths


def plot_sensor_ablation(
    results: Iterable[ClassificationResult],
    output_dir: str | Path,
    *,
    metric: str = "accuracy",
    created_at: datetime | None = None,
    dpi: int = 300,
) -> FigurePaths:
    """Compare sensor sets for one experiment/model/split, aggregating repeated seeds."""

    records = tuple(results)
    if not records:
        raise ReportingError("sensor ablation requires at least one result")
    experiments = {record.experiment for record in records}
    models = {record.model for record in records}
    splits = {record.split for record in records}
    if len(experiments) != 1 or len(models) != 1 or len(splits) != 1:
        raise ReportingError("sensor ablation results must share experiment, model, and split")
    grouped: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for record in records:
        if metric not in record.metrics:
            raise ReportingError(f"result {record.run_id!r} has no metric {metric!r}")
        grouped[record.sensor_set].append(record.metrics[metric])

    summaries: list[tuple[str, float, float, list[float]]] = []
    for sensors, values in grouped.items():
        array = np.asarray(values, dtype=float)
        mean = float(array.mean())
        error = 0.0 if len(array) < 2 else float(1.96 * array.std(ddof=1) / math.sqrt(len(array)))
        summaries.append((" + ".join(sensors), mean, error, values))
    summaries.sort(key=lambda item: item[1])
    labels = [item[0] for item in summaries]
    means = np.asarray([item[1] for item in summaries])
    errors = np.asarray([item[2] for item in summaries])
    timestamp = created_at or datetime.now(UTC)
    experiment = next(iter(experiments))
    model = next(iter(models))
    split = next(iter(splits))

    with plt.rc_context(publication_style()):
        height = max(3.6, 0.52 * len(labels) + 1.6)
        figure, axis = plt.subplots(figsize=(7.2, height), constrained_layout=True)
        positions = np.arange(len(labels))
        axis.barh(
            positions,
            means,
            xerr=errors,
            color="#4C956C",
            alpha=0.9,
            error_kw={"ecolor": "#333333", "capsize": 3, "linewidth": 1},
        )
        for position, (_, _, _, values) in zip(positions, summaries, strict=True):
            offsets = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else np.zeros(1)
            axis.scatter(values, position + offsets, color="#1B4332", s=18, zorder=3)
        axis.set(
            title=f"Sensor ablation: {metric.replace('_', ' ')}",
            xlabel=metric.replace("_", " ").title(),
            ylabel="Sensor set",
            yticks=positions,
            yticklabels=labels,
        )
        _probability_axis_if_applicable(axis, means)
        paths = _save_figure(
            figure,
            output_dir,
            created_at=timestamp,
            experiment=experiment,
            model=model,
            sensor_set=("sensor-ablation",),
            split=split,
            artifact=f"sensor-ablation-{metric}",
            title=f"Sensor ablation: {metric}",
            description=f"Aggregate sensor ablation for {model} on {split}",
            dpi=dpi,
        )
        plt.close(figure)
    return paths


def plot_control_comparison(
    control_names: Sequence[str],
    values: Sequence[float],
    output_dir: str | Path,
    *,
    experiment: str,
    metric: str = "accuracy",
    split: str = "test",
    errors: Sequence[float] | None = None,
    chance: float | None = 0.1,
    created_at: datetime | None = None,
    variant: str | None = None,
    dpi: int = 300,
) -> FigurePaths:
    """Compare leakage controls and motion models without exposing sample identities.

    ``variant`` distinguishes two comparisons drawn from the same run, such as
    the full control set and the same set with the chronology probe removed. It
    belongs in the artifact name rather than the experiment name because the
    experiment slug is truncated, which would silently collide.
    """

    labels = tuple(_nonempty_text(value, "control name") for value in control_names)
    scores = _finite_vector(values, "control values")
    if len(labels) != len(scores) or not labels:
        raise ReportingError("control_names and values must have the same non-zero length")
    uncertainty = None if errors is None else _finite_vector(errors, "control errors")
    if uncertainty is not None and (len(uncertainty) != len(scores) or np.any(uncertainty < 0)):
        raise ReportingError("errors must be non-negative and match values")
    _validate_probability(chance, "chance")
    ordering = np.argsort(scores)
    timestamp = created_at or datetime.now(UTC)
    with plt.rc_context(publication_style()):
        figure, axis = plt.subplots(
            figsize=(7.2, max(3.8, 0.48 * len(labels) + 1.7)), constrained_layout=True
        )
        positions = np.arange(len(labels))
        sorted_errors = None if uncertainty is None else uncertainty[ordering]
        axis.barh(
            positions,
            scores[ordering],
            xerr=sorted_errors,
            color="#6C8EBF",
            error_kw={"ecolor": "#333333", "capsize": 3},
        )
        axis.set(
            title=f"Leakage and performance controls: {metric.replace('_', ' ')}",
            xlabel=metric.replace("_", " ").title(),
            ylabel="Control or model",
            yticks=positions,
            yticklabels=np.asarray(labels, dtype=object)[ordering],
        )
        if chance is not None:
            axis.axvline(chance, color="#D1495B", linestyle="--", label=f"Chance = {chance:.3f}")
            axis.legend(frameon=False, loc="lower right")
        _probability_axis_if_applicable(axis, scores)
        paths = _save_figure(
            figure,
            output_dir,
            created_at=timestamp,
            experiment=experiment,
            model="control-comparison",
            sensor_set=("controls",),
            split=split,
            artifact=(
                f"control-comparison-{metric}-{variant}"
                if variant
                else f"control-comparison-{metric}"
            ),
            title=f"Control comparison: {metric}" + (f" ({variant})" if variant else ""),
            description=f"Aggregate leakage-control comparison on {split}",
            dpi=dpi,
        )
        plt.close(figure)
    return paths


def plot_duration_control(
    durations_seconds: Sequence[float],
    correct: Sequence[bool | int],
    output_dir: str | Path,
    *,
    experiment: str,
    model: str,
    sensor_set: Sequence[str],
    split: str = "test",
    quantile_bins: int = 10,
    chance: float | None = 0.1,
    created_at: datetime | None = None,
    dpi: int = 300,
) -> FigurePaths:
    """Plot accuracy versus duration quantile with Wilson intervals and bin counts."""

    durations = _finite_vector(durations_seconds, "durations_seconds")
    outcomes = np.asarray(correct)
    if durations.size == 0 or durations.size != outcomes.size:
        raise ReportingError("durations_seconds and correct must have the same non-zero length")
    if np.any(durations < 0):
        raise ReportingError("durations_seconds cannot be negative")
    if not np.all(np.isin(outcomes, (False, True, 0, 1))):
        raise ReportingError("correct must contain only booleans or 0/1")
    outcomes = outcomes.astype(float)
    validated_bins = _integer_at_least(quantile_bins, "quantile_bins", minimum=1)
    _validate_probability(chance, "chance")

    bin_indices = _quantile_bin_indices(durations, min(validated_bins, len(durations)))
    used_bins = int(bin_indices.max(initial=0)) + 1
    medians = np.empty(used_bins, dtype=float)
    accuracies = np.empty(used_bins, dtype=float)
    lower = np.empty(used_bins, dtype=float)
    upper = np.empty(used_bins, dtype=float)
    counts = np.empty(used_bins, dtype=int)
    for bin_index in range(used_bins):
        selected = bin_indices == bin_index
        counts[bin_index] = int(selected.sum())
        medians[bin_index] = float(np.median(durations[selected]))
        successes = int(outcomes[selected].sum())
        accuracies[bin_index] = successes / counts[bin_index]
        lower[bin_index], upper[bin_index] = _wilson_interval(successes, counts[bin_index])

    timestamp = created_at or datetime.now(UTC)
    with plt.rc_context(publication_style()):
        figure, (accuracy_axis, count_axis) = plt.subplots(
            2,
            1,
            figsize=(7.2, 5.8),
            sharex=True,
            gridspec_kw={"height_ratios": (3, 1)},
            constrained_layout=True,
        )
        accuracy_axis.errorbar(
            medians,
            accuracies,
            # At 0%/100%, Wilson endpoints can miss the point estimate by
            # machine epsilon. Matplotlib rejects even tiny negative lengths.
            yerr=np.maximum(0.0, np.vstack((accuracies - lower, upper - accuracies))),
            marker="o",
            color="#2A6F97",
            linewidth=1.7,
            capsize=3,
            label="Binned accuracy (95% Wilson CI)",
        )
        overall = float(outcomes.mean())
        accuracy_axis.axhline(
            overall, color="#4C956C", linestyle="--", label=f"Overall = {overall:.3f}"
        )
        if chance is not None:
            accuracy_axis.axhline(
                chance, color="#D1495B", linestyle=":", label=f"Chance = {chance:.3f}"
            )
        accuracy_axis.set(title="Duration-control diagnostic", ylabel="Accuracy", ylim=(0, 1.03))
        accuracy_axis.legend(frameon=False, fontsize=8)
        width = _bar_width(medians)
        count_axis.bar(medians, counts, width=width, color="#ADB5BD", edgecolor="white")
        count_axis.set(xlabel="Median recording duration in quantile bin (s)", ylabel="n")
        paths = _save_figure(
            figure,
            output_dir,
            created_at=timestamp,
            experiment=experiment,
            model=model,
            sensor_set=sensor_set,
            split=split,
            artifact="duration-control",
            title="Duration-control diagnostic",
            description=f"Aggregate duration-versus-correctness diagnostic for {model} on {split}",
            dpi=dpi,
        )
        plt.close(figure)
    return paths


def plot_duration_by_class(
    durations_seconds: Sequence[float],
    labels: Sequence[str],
    class_labels: Sequence[str],
    output_dir: str | Path,
    *,
    experiment: str,
    split: str = "test",
    created_at: datetime | None = None,
    dpi: int = 300,
) -> FigurePaths:
    """Plot recording-duration distributions by digit to expose label leakage."""

    durations = _finite_vector(durations_seconds, "durations_seconds")
    observed = np.asarray(labels, dtype=object)
    classes = tuple(_nonempty_text(value, "class label") for value in class_labels)
    if durations.size == 0 or durations.size != observed.size:
        raise ReportingError("durations_seconds and labels must have the same non-zero length")
    if np.any(durations < 0) or not classes or len(set(classes)) != len(classes):
        raise ReportingError("durations must be non-negative and class_labels unique")
    unknown = set(str(value) for value in observed).difference(classes)
    if unknown:
        raise ReportingError(f"observed labels are absent from class_labels: {sorted(unknown)}")
    groups = [durations[observed == label] for label in classes]
    if any(group.size == 0 for group in groups):
        raise ReportingError("every class must have at least one duration")

    timestamp = created_at or datetime.now(UTC)
    with plt.rc_context(publication_style()):
        figure, axis = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        boxes = axis.boxplot(
            groups,
            showfliers=False,
            showmeans=True,
            patch_artist=True,
            medianprops={"color": "#D1495B", "linewidth": 1.5},
            meanprops={"marker": "o", "markerfacecolor": "#1B4332", "markeredgecolor": "none"},
        )
        for patch in boxes["boxes"]:
            patch.set_facecolor("#A9D6E5")
        axis.set_xticks(np.arange(1, len(classes) + 1), classes)
        axis.set(
            title="Recording duration by handwritten digit",
            xlabel="Digit",
            ylabel="Duration (s)",
        )
        paths = _save_figure(
            figure,
            output_dir,
            created_at=timestamp,
            experiment=experiment,
            model="duration-control",
            sensor_set=("duration",),
            split=split,
            artifact="duration-by-class",
            title="Recording duration by handwritten digit",
            description=f"Aggregate duration distribution by class on {split}",
            dpi=dpi,
        )
        plt.close(figure)
    return paths


def _save_figure(
    figure: Figure,
    output_dir: str | Path,
    *,
    created_at: datetime,
    experiment: str,
    model: str,
    sensor_set: Sequence[str],
    split: str,
    artifact: str,
    title: str,
    description: str,
    dpi: int,
) -> FigurePaths:
    validated_dpi = _integer_at_least(dpi, "dpi", minimum=72)
    stem = artifact_stem(
        created_at=created_at,
        experiment=experiment,
        model=model,
        sensor_set=sensor_set,
        split=split,
        artifact=artifact,
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = FigurePaths(destination / f"{stem}.png", destination / f"{stem}.pdf")
    if paths.png.exists() or paths.pdf.exists():
        existing = paths.png if paths.png.exists() else paths.pdf
        raise ReportingError(f"Refusing to overwrite existing figure: {existing}")
    created = created_at.astimezone(UTC)
    png_metadata = {
        "Software": "humidb-research",
        "Title": title,
        "Description": description,
        "Creation Time": format_utc(created),
    }
    pdf_metadata = {
        "Creator": "humidb-research",
        "Title": title,
        "Subject": description,
        "Keywords": "HuMIdb, motion privacy, digit inference",
        "CreationDate": created,
    }
    try:
        with paths.png.open("xb") as handle:
            figure.savefig(
                handle,
                format="png",
                dpi=validated_dpi,
                bbox_inches="tight",
                facecolor="white",
                metadata=png_metadata,
            )
        with paths.pdf.open("xb") as handle:
            figure.savefig(
                handle,
                format="pdf",
                bbox_inches="tight",
                facecolor="white",
                metadata=pdf_metadata,
            )
    except FileExistsError as exc:
        raise ReportingError(f"Refusing to overwrite existing figure: {exc.filename}") from exc
    return paths


def _as_confusion(confusion: ConfusionLike) -> np.ndarray:
    matrix = np.asarray(confusion, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ReportingError("confusion must be a non-empty square matrix")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ReportingError("confusion values must be finite and non-negative")
    if matrix.sum() <= 0:
        raise ReportingError("confusion must contain at least one observation")
    return matrix


def _validate_labels(labels: Sequence[str], expected: int) -> tuple[str, ...]:
    values = tuple(_nonempty_text(label, "class label") for label in labels)
    if len(values) != expected or len(set(values)) != len(values):
        raise ReportingError("class labels must be unique and match the confusion dimensions")
    return values


def _nonempty_text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReportingError(f"{name} must be a non-empty string")
    return value.strip()


def _finite_vector(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ReportingError(f"{name} must be a finite one-dimensional sequence")
    return array


def _validate_probability(value: object, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ReportingError(f"{name} must be between zero and one")
    numeric = float(value)
    if not math.isfinite(numeric) or not 0 <= numeric <= 1:
        raise ReportingError(f"{name} must be between zero and one")


def _integer_at_least(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ReportingError(f"{name} must be an integer of at least {minimum}")
    return int(value)


def _probability_axis_if_applicable(axis: Axes, values: np.ndarray) -> None:
    if values.size and np.all((values >= 0) & (values <= 1)):
        axis.set_xlim(0, 1.03)


def _quantile_bin_indices(values: np.ndarray, requested_bins: int) -> np.ndarray:
    if np.all(values == values[0]):
        return np.zeros(len(values), dtype=int)
    edges = np.unique(np.quantile(values, np.linspace(0, 1, requested_bins + 1)))
    return np.searchsorted(edges[1:-1], values, side="right")


def _wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))
    radius /= denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def _bar_width(values: np.ndarray) -> float:
    if len(values) < 2:
        return max(0.08, float(values[0]) * 0.08 if values[0] else 0.08)
    positive_steps = np.diff(np.unique(values))
    if positive_steps.size == 0:
        return 0.08
    return max(0.02, float(positive_steps.min()) * 0.7)


def publication_style() -> dict[Any, Any]:
    """Return an explicit light plotting theme independent of IDE settings."""

    return {
        "figure.dpi": 120,
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": "#202020",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#202020",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "xtick.color": "#202020",
        "ytick.color": "#202020",
        "grid.color": "#777777",
        "grid.alpha": 0.22,
        "grid.linewidth": 0.6,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
