"""Classical classification baselines and leakage-safe model selection."""

from __future__ import annotations

import importlib
import math
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import pandas as pd


class ModelError(ValueError):
    """Raised when a model specification or evaluation table is invalid."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """A fully named estimator, feature family, and optional inner-CV search."""

    name: str
    family: str
    feature_group: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    search_space: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    reduction: str | None = None
    reduction_size: int = 0

    def __post_init__(self) -> None:
        if not self.name or not self.family or not self.feature_group:
            raise ModelError("Model name, family, and feature_group must be non-empty")
        if self.reduction is not None:
            if self.reduction not in {"pca", "select_k_best"}:
                raise ModelError(f"Unknown reduction: {self.reduction}")
            if self.reduction_size < 1:
                raise ModelError("reduction_size must be at least one when reduction is set")
        elif self.reduction_size:
            raise ModelError("reduction_size requires a reduction")
        if self.family not in {
            "uniform_chance",
            "majority",
            "logistic_regression",
            "rbf_svm",
            "random_forest",
            "xgboost",
            "mlp",
        }:
            raise ModelError(f"Unknown model family: {self.family}")
        if any(not values for values in self.search_space.values()):
            raise ModelError("Every hyperparameter search-space entry must be non-empty")


@dataclass(slots=True)
class ModelResult:
    """A fitted estimator plus JSON-ready measurements and sample predictions."""

    specification: ModelSpec
    estimator: Any
    feature_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    best_parameters: dict[str, Any]
    inner_cv_best_score: float | None
    started_at: datetime
    finished_at: datetime
    fit_seconds: float
    prediction_seconds: float
    metrics: dict[str, Any]
    predictions: pd.DataFrame


def recommended_model_specs(*, tune: bool = False) -> tuple[ModelSpec, ...]:
    """Return controls and strong classical baselines in increasing complexity."""

    logistic_search: Mapping[str, tuple[Any, ...]] = (
        {"model__C": (0.01, 0.1, 1.0, 10.0, 100.0)} if tune else {}
    )
    svm_search: Mapping[str, tuple[Any, ...]] = (
        {
            "model__C": (0.1, 1.0, 10.0, 100.0),
            "model__gamma": ("scale", 0.001, 0.01, 0.1),
        }
        if tune
        else {}
    )
    forest_search: Mapping[str, tuple[Any, ...]] = (
        {
            "model__max_features": ("sqrt", 0.5, 1.0),
            "model__min_samples_leaf": (1, 2, 4),
        }
        if tune
        else {}
    )
    return (
        ModelSpec("chance", "uniform_chance", "handcrafted"),
        ModelSpec("majority", "majority", "handcrafted"),
        ModelSpec("duration-control", "logistic_regression", "duration"),
        ModelSpec("chronology-control", "logistic_regression", "chronology"),
        ModelSpec("orientation-control", "logistic_regression", "orientation"),
        ModelSpec("device-control", "logistic_regression", "device_metadata"),
        ModelSpec(
            "handcrafted-logistic",
            "logistic_regression",
            "handcrafted",
            parameters={"C": 1.0},
            search_space=logistic_search,
        ),
        ModelSpec(
            "handcrafted-rbf-svm",
            "rbf_svm",
            "handcrafted",
            parameters={"C": 10.0, "gamma": "scale"},
            search_space=svm_search,
        ),
        ModelSpec(
            "handcrafted-random-forest",
            "random_forest",
            "handcrafted",
            parameters={"n_estimators": 500, "min_samples_leaf": 1},
            search_space=forest_search,
        ),
        ModelSpec(
            "handcrafted-xgboost",
            "xgboost",
            "handcrafted",
            # CPU histogram training is portable; set device="cuda" explicitly
            # in a custom ModelSpec when reserving the GPU for this model.
            parameters={"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05},
            search_space={"model__max_depth": (3, 5), "model__reg_lambda": (1.0, 10.0)}
            if tune
            else {},
        ),
        ModelSpec(
            "handcrafted-mlp",
            "mlp",
            "handcrafted",
            parameters={"hidden_layer_sizes": (128, 64), "alpha": 0.01, "max_iter": 300},
            search_space={"model__alpha": (0.001, 0.01, 0.1)} if tune else {},
        ),
    )


def fit_evaluate_model(
    table: pd.DataFrame,
    specification: ModelSpec,
    *,
    feature_columns: Sequence[str],
    seed: int,
    split_column: str = "split",
    label_column: str = "label",
    subject_column: str = "subject_id",
    sample_column: str = "sample_id",
    inner_cv_folds: int = 0,
    n_jobs: int = 1,
    evaluation_splits: Sequence[str] = ("train", "validation", "test"),
) -> ModelResult:
    """Fit on ``train`` only and report train/validation/test independently.

    When a search space is present, hyperparameters are selected exclusively by
    subject-grouped folds within the training partition. The validation and test
    rows remain untouched by fitting and inner-CV selection.
    """

    sklearn = _sklearn_modules()
    columns = tuple(feature_columns)
    _validate_model_table(
        table,
        columns,
        split_column=split_column,
        label_column=label_column,
        subject_column=subject_column,
        sample_column=sample_column,
    )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ModelError("seed must be a non-negative integer")
    categorical = tuple(column for column in columns if not _is_numeric(table[column]))
    numeric = tuple(column for column in columns if column not in categorical)
    estimator = _build_estimator(
        specification,
        numeric_columns=numeric,
        categorical_columns=categorical,
        seed=seed,
        n_jobs=n_jobs,
        sklearn=sklearn,
    )

    training = table.loc[table[split_column] == "train"]
    train_x = training.loc[:, columns]
    train_y = training[label_column].to_numpy(dtype=int)
    groups = training[subject_column].astype(str).to_numpy()

    best_parameters: dict[str, Any] = {}
    inner_score: float | None = None
    fit_warnings: list[str] = []
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    if specification.search_space:
        if inner_cv_folds < 2:
            raise ModelError(
                f"{specification.name} defines a search space; inner_cv_folds must be >= 2"
            )
        unique_groups = np.unique(groups)
        if len(unique_groups) < inner_cv_folds:
            raise ModelError(
                f"Need at least {inner_cv_folds} training subjects for grouped inner CV"
            )
        splitter = sklearn["model_selection"].StratifiedGroupKFold(
            n_splits=inner_cv_folds,
            shuffle=True,
            random_state=seed,
        )
        search = sklearn["model_selection"].GridSearchCV(
            estimator,
            param_grid={key: list(values) for key, values in specification.search_space.items()},
            scoring="accuracy",
            cv=splitter,
            refit=True,
            n_jobs=n_jobs,
            return_train_score=False,
            error_score="raise",
        )
        search.fit(train_x, train_y, groups=groups)
        estimator = search.best_estimator_
        best_parameters = {key: _json_scalar(value) for key, value in search.best_params_.items()}
        inner_score = float(search.best_score_)
    else:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            estimator.fit(train_x, train_y)
        fit_warnings = [str(item.message) for item in captured]
        # sklearn MLP catches KeyboardInterrupt itself and returns partial
        # weights. Do not silently publish that as a completed fixed-budget run.
        if any("Training interrupted by user" in message for message in fit_warnings):
            raise ModelError("Estimator training was interrupted; no completed result is reported")
        for item in captured:
            warnings.warn(item.message, item.category, stacklevel=2)
    fit_seconds = time.perf_counter() - started

    prediction_started = time.perf_counter()
    predictions, metrics = _predict_and_measure(
        estimator,
        table,
        columns,
        split_column=split_column,
        label_column=label_column,
        subject_column=subject_column,
        sample_column=sample_column,
        evaluation_splits=evaluation_splits,
        sklearn=sklearn,
    )
    prediction_seconds = time.perf_counter() - prediction_started
    metrics["training_warnings"] = fit_warnings
    if specification.family == "mlp":
        fitted_mlp = estimator.named_steps["model"]
        metrics["training_diagnostics"] = {
            "iterations": int(fitted_mlp.n_iter_),
            "max_iter": int(fitted_mlp.max_iter),
            "iteration_budget_exhausted": fitted_mlp.n_iter_ >= fitted_mlp.max_iter,
            "final_training_loss": float(fitted_mlp.loss_),
        }
    finished_at = datetime.now(UTC)
    return ModelResult(
        specification=specification,
        estimator=estimator,
        feature_columns=columns,
        categorical_columns=categorical,
        best_parameters=best_parameters,
        inner_cv_best_score=inner_score,
        started_at=started_at,
        finished_at=finished_at,
        fit_seconds=fit_seconds,
        prediction_seconds=prediction_seconds,
        metrics=metrics,
        predictions=predictions,
    )


def _build_estimator(
    specification: ModelSpec,
    *,
    numeric_columns: tuple[str, ...],
    categorical_columns: tuple[str, ...],
    seed: int,
    n_jobs: int,
    sklearn: Mapping[str, Any],
) -> Any:
    preprocessing_steps: list[tuple[str, Any, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = sklearn["pipeline"].Pipeline(
            [
                ("impute", sklearn["impute"].SimpleImputer(strategy="median")),
                ("scale", sklearn["preprocessing"].StandardScaler()),
            ]
        )
        preprocessing_steps.append(("numeric", numeric_pipeline, list(numeric_columns)))
    if categorical_columns:
        categorical_pipeline = sklearn["pipeline"].Pipeline(
            [
                ("impute", sklearn["impute"].SimpleImputer(strategy="most_frequent")),
                (
                    "one_hot",
                    sklearn["preprocessing"].OneHotEncoder(
                        handle_unknown="ignore", sparse_output=True
                    ),
                ),
            ]
        )
        preprocessing_steps.append(("categorical", categorical_pipeline, list(categorical_columns)))
    if not preprocessing_steps:
        raise ModelError(f"No usable feature columns for {specification.name}")
    preprocessor = sklearn["compose"].ColumnTransformer(
        preprocessing_steps,
        remainder="drop",
        sparse_threshold=0.3,
    )

    parameters = dict(specification.parameters)
    if specification.family == "uniform_chance":
        model = sklearn["dummy"].DummyClassifier(strategy="uniform", random_state=seed)
    elif specification.family == "majority":
        model = sklearn["dummy"].DummyClassifier(strategy="most_frequent")
    elif specification.family == "logistic_regression":
        model = sklearn["linear_model"].LogisticRegression(
            C=float(parameters.pop("C", 1.0)),
            max_iter=int(parameters.pop("max_iter", 3000)),
            random_state=seed,
            solver=str(parameters.pop("solver", "lbfgs")),
            **parameters,
        )
    elif specification.family == "rbf_svm":
        model = sklearn["svm"].SVC(
            C=float(parameters.pop("C", 10.0)),
            gamma=parameters.pop("gamma", "scale"),
            probability=True,
            random_state=seed,
            cache_size=float(parameters.pop("cache_size", 2048.0)),
            **parameters,
        )
    elif specification.family == "random_forest":
        model = sklearn["ensemble"].RandomForestClassifier(
            n_estimators=int(parameters.pop("n_estimators", 500)),
            min_samples_leaf=int(parameters.pop("min_samples_leaf", 1)),
            max_features=parameters.pop("max_features", "sqrt"),
            random_state=seed,
            n_jobs=n_jobs,
            **parameters,
        )
    elif specification.family == "xgboost":
        try:
            xgboost = importlib.import_module("xgboost")
        except ModuleNotFoundError as exc:
            raise ModelError("XGBoost requires the optional 'ml' extra (xgboost>=2,<4)") from exc
        defaults = {
            "n_estimators": 400,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "device": "cpu",
            "objective": "multi:softprob",
            "num_class": 10,
            "eval_metric": "mlogloss",
            "random_state": seed,
            "n_jobs": n_jobs,
        }
        if parameters.get("early_stopping_rounds"):
            raise ModelError("XGBoost early stopping needs a separate subject-grouped eval set")
        model = xgboost.XGBClassifier(**(defaults | parameters))
    elif specification.family == "mlp":
        # sklearn's early_stopping=True randomly splits ROWS, not subjects.
        # Keep it disabled; select regularization with the grouped inner CV.
        if parameters.get("early_stopping", False):
            raise ModelError("MLP row-random early stopping is not subject-grouped")
        defaults = {
            "hidden_layer_sizes": (128, 64),
            "alpha": 0.01,
            "max_iter": 300,
            "batch_size": 128,
            "early_stopping": False,
            "random_state": seed,
        }
        model = importlib.import_module("sklearn.neural_network").MLPClassifier(
            **(defaults | parameters)
        )
    else:  # guarded by ModelSpec, retained for defensive callers
        raise ModelError(f"Unknown model family: {specification.family}")

    steps: list[tuple[str, Any]] = [("preprocess", preprocessor)]
    reducer = _build_reduction(specification, seed=seed, sklearn=sklearn)
    if reducer is not None:
        # Placed inside the pipeline so it is fitted on the training fold only,
        # exactly like the scaler. Fitting a PCA on the full table first would
        # let held-out subjects shape the basis the model sees.
        steps.append(("reduce", reducer))
    steps.append(("model", model))
    return sklearn["pipeline"].Pipeline(steps)


def _build_reduction(
    specification: ModelSpec,
    *,
    seed: int,
    sklearn: Mapping[str, Any],
) -> Any:
    """Return an optional dimensionality-reduction step, or ``None``."""

    if specification.reduction is None:
        return None
    if specification.reduction == "pca":
        return sklearn["decomposition"].PCA(
            n_components=specification.reduction_size,
            random_state=seed,
            svd_solver="randomized",
        )
    # Univariate ANOVA F selection keeps named original features, which stays
    # auditable in a way PCA components do not.
    return sklearn["feature_selection"].SelectKBest(
        score_func=sklearn["feature_selection"].f_classif,
        k=specification.reduction_size,
    )


def _predict_and_measure(
    estimator: Any,
    table: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    split_column: str,
    label_column: str,
    subject_column: str,
    sample_column: str,
    evaluation_splits: Sequence[str],
    sklearn: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[pd.DataFrame] = []
    metrics_by_split: dict[str, Any] = {}
    classes = np.asarray(estimator.classes_, dtype=int)
    expected_classes = np.arange(10, dtype=int)
    if not np.array_equal(classes, expected_classes):
        raise ModelError(
            "Training partition must contain every digit 0-9; "
            f"estimator classes are {classes.tolist()}"
        )
    split_names = tuple(evaluation_splits)
    if not split_names or len(set(split_names)) != len(split_names):
        raise ModelError("evaluation_splits must be non-empty and unique")
    unknown = set(split_names) - {"train", "validation", "test"}
    if unknown:
        raise ModelError(f"Unknown evaluation splits: {sorted(unknown)}")
    for split_name in split_names:
        subset = table.loc[table[split_column] == split_name]
        if subset.empty:
            raise ModelError(f"Evaluation split is empty: {split_name}")
        x = subset.loc[:, columns]
        truth = subset[label_column].to_numpy(dtype=int)
        predicted = np.asarray(estimator.predict(x), dtype=int)
        probabilities = np.asarray(estimator.predict_proba(x), dtype=float)
        if probabilities.shape != (len(subset), 10):
            raise ModelError(f"Expected a 10-column probability matrix, got {probabilities.shape}")
        sums = probabilities.sum(axis=1, keepdims=True)
        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.allclose(sums, 1.0, rtol=1e-5, atol=1e-7)
        ):
            raise ModelError("Estimator returned invalid class probabilities")
        # XGBoost emits float32 probabilities: after conversion to float64,
        # their tiny sum error can exceed sklearn's float64 log-loss tolerance.
        probabilities /= sums
        prediction = subset[
            [sample_column, subject_column, "session_id", label_column, split_column]
        ].copy()
        prediction = prediction.rename(columns={label_column: "true_label"})
        prediction["predicted_label"] = predicted
        prediction["correct"] = predicted == truth
        prediction["confidence"] = probabilities.max(axis=1)
        # libsvm's calibrated probability argmax need not equal SVC.predict.
        # Preserve the historical confidence field, but make its meaning clear
        # and record the probability actually assigned to the predicted class.
        prediction["predicted_class_probability"] = probabilities[
            np.arange(len(predicted)), predicted
        ]
        prediction["probability_argmax_label"] = classes[probabilities.argmax(axis=1)]
        for index, label in enumerate(classes):
            prediction[f"probability_{label}"] = probabilities[:, index]
        rows.append(prediction)
        metrics_by_split[split_name] = _classification_metrics(
            truth,
            predicted,
            probabilities,
            subset[subject_column].astype(str).to_numpy(),
            sklearn,
        )
    combined = pd.concat(rows, ignore_index=True)
    return combined, {"splits": metrics_by_split}


def _classification_metrics(
    truth: np.ndarray[Any, np.dtype[np.int64]],
    predicted: np.ndarray[Any, np.dtype[np.int64]],
    probabilities: np.ndarray[Any, np.dtype[np.float64]],
    subjects: np.ndarray[Any, np.dtype[Any]],
    sklearn: Mapping[str, Any],
) -> dict[str, Any]:
    metric = sklearn["metrics"]
    labels = list(range(10))
    precision, recall, f1, support = metric.precision_recall_fscore_support(
        truth,
        predicted,
        labels=labels,
        zero_division=0,
    )
    confusion = metric.confusion_matrix(truth, predicted, labels=labels)
    correct = predicted == truth
    per_subject = (
        pd.DataFrame({"subject": subjects, "correct": correct}).groupby("subject")["correct"].mean()
    )
    return {
        "samples": len(truth),
        "subjects": len(per_subject),
        "accuracy": float(metric.accuracy_score(truth, predicted)),
        "balanced_accuracy": float(metric.balanced_accuracy_score(truth, predicted)),
        "macro_f1": float(metric.f1_score(truth, predicted, average="macro", zero_division=0)),
        "weighted_f1": float(
            metric.f1_score(truth, predicted, average="weighted", zero_division=0)
        ),
        "top_3_accuracy": float(
            metric.top_k_accuracy_score(truth, probabilities, k=3, labels=labels)
        ),
        "log_loss": float(metric.log_loss(truth, probabilities, labels=labels)),
        "subject_macro_accuracy": float(per_subject.mean()),
        "subject_accuracy_std": float(per_subject.std(ddof=0)),
        "per_class": {
            str(label): {
                "precision": float(precision[label]),
                "recall": float(recall[label]),
                "f1": float(f1[label]),
                "support": int(support[label]),
            }
            for label in labels
        },
        "confusion_matrix": confusion.astype(int).tolist(),
    }


def _validate_model_table(
    table: pd.DataFrame,
    feature_columns: tuple[str, ...],
    *,
    split_column: str,
    label_column: str,
    subject_column: str,
    sample_column: str,
) -> None:
    required = {
        split_column,
        label_column,
        subject_column,
        sample_column,
        "session_id",
        *feature_columns,
    }
    missing = required - set(table.columns)
    if missing:
        raise ModelError(f"Model table is missing columns: {sorted(missing)}")
    if not feature_columns:
        raise ModelError("At least one feature column is required")
    if table.empty or table[sample_column].duplicated().any() or table[sample_column].isna().any():
        raise ModelError("Model table must have unique, non-null sample IDs")
    actual_splits = set(table[split_column].astype(str))
    expected_splits = {"train", "validation", "test"}
    if actual_splits != expected_splits:
        raise ModelError(
            f"Expected split values {sorted(expected_splits)}, got {sorted(actual_splits)}"
        )
    for split_name in expected_splits:
        subset = table.loc[table[split_column] == split_name]
        if subset.empty:
            raise ModelError(f"{split_name} split is empty")
        observed = set(pd.to_numeric(subset[label_column], errors="coerce"))
        if observed != set(range(10)):
            raise ModelError(f"{split_name} split does not contain every digit 0-9")
    assignment_counts = table.groupby(subject_column, dropna=False)[split_column].nunique()
    if (assignment_counts != 1).any():
        offenders = assignment_counts[assignment_counts != 1].index.astype(str).tolist()[:5]
        raise ModelError(f"Subject leakage across partitions: {offenders}")
    numeric_columns = [column for column in feature_columns if _is_numeric(table[column])]
    if numeric_columns:
        matrix = table[numeric_columns].to_numpy(dtype=float)
        # Missing cells are handled by train-fitted imputers; infinities are not.
        if np.isinf(matrix).any():
            raise ModelError("Numeric features contain infinite values")


def _is_numeric(series: pd.Series[Any]) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series.dtype))


def _sklearn_modules() -> dict[str, Any]:
    try:
        return {
            name: importlib.import_module(f"sklearn.{name}")
            for name in (
                "compose",
                "decomposition",
                "dummy",
                "ensemble",
                "feature_selection",
                "impute",
                "linear_model",
                "metrics",
                "model_selection",
                "pipeline",
                "preprocessing",
                "svm",
            )
        }
    except ModuleNotFoundError as exc:
        raise ModelError(
            "scikit-learn is required for classical baselines; install the project's 'ml' extra"
        ) from exc


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return cast(Any, value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ModelError("A hyperparameter result is non-finite")
    return value
