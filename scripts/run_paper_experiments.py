"""Curated extraction and classical recipes; only experiments used in the paper.

Run from the repository root after installing the package. The `aligned` and
`legacy` recipes deliberately remain separate: changing preprocessing would
invalidate a reproduction of the historical MiniRocket/position comparison.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from humidb_research.config import load_config
from humidb_research.digit_pipeline import DigitPipelineSpec
from humidb_research.digit_study import (
    LoadedDigitFeatures,
    extract_digit_features,
    load_digit_features,
    run_digit_benchmark,
)
from humidb_research.experiments import ClassicalRunSpec
from humidb_research.features import FeatureSpec
from humidb_research.models import ModelSpec, recommended_model_specs
from humidb_research.sequences import SequenceSpec, load_sequence_bundle

STRICT = ("sensor_nacc.csv", "sensor_lacc.csv", "sensor_gyro.csv")
STRICT_GRAVITY = (*STRICT, "sensor_grav.csv")
FIVE = (*STRICT_GRAVITY, "sensor_magn.csv")
CLASSICAL = ("handcrafted-rbf-svm", "handcrafted-random-forest", "handcrafted-xgboost")
SENSOR_ARMS = {
    "nacc": ("sensor_nacc.csv",),
    "lacc": ("sensor_lacc.csv",),
    "gyro": ("sensor_gyro.csv",),
    "strict": STRICT,
    "strict_gravity": STRICT_GRAVITY,
    "strict_magnetometer": (*STRICT, "sensor_magn.csv"),
}


def extraction_spec(recipe: str) -> DigitPipelineSpec:
    """Frozen published preprocessing; model fitting never sees touch coordinates."""
    sensors = {
        "aligned": STRICT_GRAVITY,
        "legacy": STRICT_GRAVITY,
        "five-sensor": FIVE,
        "accelerometer": ("sensor_nacc.csv",),
    }[recipe]
    sequence = None
    if recipe in {"aligned", "legacy"}:
        sequence = SequenceSpec(
            sensors=sensors,
            length=128,
            representation="axes_and_magnitude",
            length_policy="duration_normalized",
            normalization="none" if recipe == "aligned" else "per_sample_zscore",
            alignment="shared_overlap" if recipe == "aligned" else "per_sensor_legacy",
            resample_filter="antialias" if recipe == "aligned" else "none",
        )
    # Handcrafted features used 50-Hz interpolation WITHOUT anti-alias filtering.
    # The corrected sequence tensor has its own, separate filtering setting.
    return DigitPipelineSpec(
        feature_spec=FeatureSpec(sensors=sensors, resample_hz=50, resample_filter="none"),
        sequence_spec=sequence,
        session_pattern="Sesion*",
    )


def require_recipe(directory: Path, recipe: str) -> dict:
    """Reject a wrong cohort/preprocessor rather than silently relabel the result."""
    document = json.loads((directory / "config.resolved.json").read_text())
    pipeline = document["script_digit_pipeline"]
    expected = extraction_spec(recipe)
    feature = pipeline["feature_spec"]
    if tuple(feature["sensors"]) != expected.feature_spec.sensors:
        raise ValueError(f"{recipe} needs sensors {expected.feature_spec.sensors}")
    if feature["representation"] != "axes_and_magnitude" or feature["resample_hz"] != 50:
        raise ValueError("Published handcrafted recipes require axes + magnitude at 50 Hz")
    if feature.get("resample_filter", "none") != "none":
        raise ValueError("Historical handcrafted recipes used unfiltered interpolation")
    if pipeline["session_pattern"] != "Sesion*" or pipeline.get("sessions"):
        raise ValueError("Published recipes include all sessions")
    if any(pipeline.get(key, 0) for key in ("pre_context_ms", "post_context_ms", "swipe_guard_ms")):
        raise ValueError("Published recipes use the unexpanded oracle window")
    if expected.sequence_spec is not None:
        actual = load_sequence_bundle(directory / "sequences").spec
        if actual != expected.sequence_spec:
            raise ValueError(f"Sequence preprocessing does not match the {recipe} recipe")
    return document


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="create a private immutable extraction")
    extract.add_argument(
        "--recipe", choices=["aligned", "legacy", "five-sensor", "accelerometer"], required=True
    )
    extract.add_argument("--data-root", type=Path, required=True)
    extract.add_argument("--output-root", type=Path, default=Path("output/paper"))
    for name in ("classical", "sensor-ablation", "chronology", "minirocket"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--features", type=Path, required=True, help="extraction directory")
        cmd.add_argument("--output-root", type=Path, default=Path("output/paper"))
        cmd.add_argument(
            "--evaluate-test",
            action="store_true",
            help="authorize retrospective test scoring; never use it to tune",
        )
        cmd.add_argument("--jobs", type=int, default=4)
        if name == "classical":
            cmd.add_argument(
                "--model",
                action="append",
                choices=CLASSICAL,
                help="repeat to run a subset; defaults to all three",
            )
    return root


def main() -> int:
    args = parser().parse_args()
    config = load_config("configs/data.yaml")
    if args.command == "extract":
        artifact = extract_digit_features(
            config,
            extraction_spec(args.recipe),
            data_root=args.data_root,
            study_root=args.output_root,
            name=f"paper-{args.recipe}",
        )
        if not artifact.included_recordings:
            raise ValueError(f"No recordings survived extraction; inspect {artifact.qa}")
        print(artifact.directory)
        return 0
    recipe = {
        "classical": "aligned",
        "sensor-ablation": "five-sensor",
        "chronology": "accelerometer",
        "minirocket": "legacy",
    }[args.command]
    document = require_recipe(args.features, recipe)
    loaded = load_digit_features(args.features)
    if not loaded.checksum_verified:
        raise ValueError("An extraction with a verified feature-table checksum is required")
    document["public_recipe"] = args.command
    document["test_policy"] = "retrospective" if args.evaluate_test else "development_only"
    run_spec = ClassicalRunSpec(
        name=f"paper-{args.command}",
        n_jobs=args.jobs,
        evaluation_splits=("train", "validation", "test")
        if args.evaluate_test
        else ("train", "validation"),
    )
    models = {spec.name: spec for spec in recommended_model_specs()}
    if args.command == "sensor-ablation":
        # Select columns on ONE complete five-sensor cohort, never re-extract per arm.
        for name, sensors in SENSOR_ARMS.items():
            result = run_digit_benchmark(
                loaded,
                resolved_config=document,
                run_spec=replace(run_spec, name=f"paper-sensors-{name}", sensor_ablation=sensors),
                model_specs=[models["handcrafted-rbf-svm"]],
                study_root=args.output_root,
            )
            print(result.run.directory)
        return 0
    if args.command == "minirocket":
        from humidb_research.sequence_models import (
            MiniRocketSpec,
            bundle_from_split_document,
            minirocket_feature_table,
        )

        bundle = load_sequence_bundle(args.features / "sequences")
        splits = bundle_from_split_document(
            bundle, json.loads((args.features / "subject_split.json").read_text())
        )
        table, transform = minirocket_feature_table(bundle, splits, MiniRocketSpec())
        document["minirocket"] = transform
        loaded = LoadedDigitFeatures(table, loaded.source, loaded.metadata, False)
        specs = [
            ModelSpec(
                "minirocket-pca256-svm",
                "rbf_svm",
                "handcrafted",
                reduction="pca",
                reduction_size=256,
            )
        ]
    else:
        names = args.model or CLASSICAL if args.command == "classical" else ("chronology-control",)
        specs = [models[name] for name in names]
    result = run_digit_benchmark(
        loaded,
        resolved_config=document,
        run_spec=run_spec,
        model_specs=specs,
        study_root=args.output_root,
    )
    print(result.run.directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
