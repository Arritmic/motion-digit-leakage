#!/usr/bin/env python
"""Controlled, EXPLORATORY phone/participant-mixing experiments.

This separate runner deliberately permits participant overlap only for the
mixed-recordings diagnostic. It does not alter the original subject-safe runner
or final-test ledger. Prepare freezes both assignments BEFORE either is trained.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import sys
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from humidb_research.digit_study import load_digit_features
from humidb_research.sequences import _sha256_file, load_sequence_bundle

PROTOCOLS = ("seen_phone_unseen_subject", "mixed_recordings")
UNSEEN_PHONE = "unseen_phone_unseen_subject"
ALL_PROTOCOLS = (UNSEEN_PHONE, *PROTOCOLS)
SPLITS = ("train", "validation", "test")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    # Never overwrite a protocol, score or interrupted attempt.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def make_assignments(
    table: pd.DataFrame, seed: int = 2026, holdout_fraction: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same cohort AND exact phone/digit/split counts; only grouping differs.

    Phone models with <3 participants cannot have different people in all three
    splits. Exclude them from BOTH protocols using metadata only. For each
    remaining phone model, round each holdout to at least one participant.
    Consequently the realized global split is not necessarily 70/15/15.
    """
    if not 0 < holdout_fraction < 0.5 or seed < 0:
        raise ValueError("Invalid holdout fraction or seed")
    table = table.copy().reset_index(drop=True)
    required = ["sample_id", "subject_id", "session_id", "label", "device__model"]
    if not set(required) <= set(table) or table[required].isna().any().any():
        raise ValueError("Missing identifiers, label or phone model")
    if table.sample_id.duplicated().any() or not set(table.label) <= set(range(10)):
        raise ValueError("Duplicate samples or invalid digit labels")
    for column in ("sample_id", "subject_id", "session_id", "device__model"):
        table[column] = table[column].astype(str)
    # Conservative normalization of model spelling; not a hardware-ID inference.
    table["phone_model"] = table["device__model"].str.strip().str.casefold()
    if table.phone_model.isin(("", "unknown", "nan", "null", "none")).any():
        raise ValueError("Unknown phone model")
    if table.groupby("subject_id").phone_model.nunique().gt(1).any():
        raise ValueError("A participant has multiple phone models")
    counts = table.groupby("phone_model").subject_id.nunique()
    eligible = counts[counts >= 3].index
    excluded = table[~table.phone_model.isin(eligible)].copy()
    excluded["reason"] = "phone model has fewer than three retained participants"
    kept = table[table.phone_model.isin(eligible)].copy().reset_index(drop=True)
    if kept.empty:
        raise ValueError("No phone models have at least three participants")
    rng = np.random.default_rng(seed)
    assignment = {}
    for _, group in kept.groupby("phone_model", sort=True):
        subjects = rng.permutation(sorted(group.subject_id.unique()))
        n = max(1, int(np.floor(len(subjects) * holdout_fraction + 0.5)))
        n = min(n, (len(subjects) - 1) // 2)
        for name, members in zip(
            SPLITS, (subjects[2 * n :], subjects[:n], subjects[n : 2 * n]), strict=True
        ):
            assignment.update(dict.fromkeys(members, name))
    kept[PROTOCOLS[0]] = kept.subject_id.map(assignment)
    kept[PROTOCOLS[1]] = kept[PROTOCOLS[0]]
    # Keep complete recordings indivisible. Randomize split labels within each
    # phone/digit stratum: exact support matching, without choosing by accuracy.
    mixed_rng = np.random.default_rng(seed + 1)
    for indices in kept.groupby(["phone_model", "label"], sort=True).groups.values():
        kept.loc[indices, PROTOCOLS[1]] = mixed_rng.permutation(
            kept.loc[indices, PROTOCOLS[0]].to_numpy()
        )
    audit_assignments(kept)
    return kept, excluded


def audit_assignments(table: pd.DataFrame) -> dict[str, Any]:
    if table.sample_id.duplicated().any():
        raise ValueError("Duplicate recording IDs")
    result: dict[str, Any] = {}
    present = (*PROTOCOLS, UNSEEN_PHONE) if UNSEEN_PHONE in table else PROTOCOLS
    for protocol in present:
        if set(table[protocol]) != set(SPLITS):
            raise ValueError("Invalid protocol assignments")
        train = table[table[protocol] == "train"]
        train_subjects = set(train.subject_id)
        train_sessions = set(zip(train.subject_id, train.session_id, strict=True))
        metrics = {}
        for split in SPLITS:
            part = table[table[protocol] == split]
            if set(part.label) != set(range(10)):
                raise ValueError("Every split must contain all ten digits")
            if protocol != UNSEEN_PHONE and set(part.phone_model) != set(train.phone_model):
                raise ValueError("Phone model coverage differs across splits")
            sessions = set(zip(part.subject_id, part.session_id, strict=True))
            metrics[split] = {
                "recordings": len(part),
                "participants": part.subject_id.nunique(),
                "phone_models": part.phone_model.nunique(),
                "phone_models_seen_in_train": len(set(part.phone_model) & set(train.phone_model)),
                "phone_model_names": sorted(part.phone_model.unique()),
                "sessions": len(sessions),
                "participants_seen_in_train": len(set(part.subject_id) & train_subjects),
                "sessions_seen_in_train": len(sessions & train_sessions),
                "fraction_recordings_from_train_participants": float(
                    part.subject_id.isin(train_subjects).mean()
                ),
                "digit_counts": {str(k): int(v) for k, v in part.label.value_counts().items()},
            }
        if protocol != PROTOCOLS[1] and table.groupby("subject_id")[protocol].nunique().gt(1).any():
            raise ValueError("Subject leakage in the unseen-subject protocol")
        if (
            protocol == UNSEEN_PHONE
            and table.groupby("phone_model")[protocol].nunique().gt(1).any()
        ):
            raise ValueError("Phone model leakage across partitions")
        if protocol == PROTOCOLS[1] and not metrics["test"]["participants_seen_in_train"]:
            raise ValueError("Mixed-recordings diagnostic has no participant overlap")
        result[protocol] = metrics
    counts = [table.groupby(["phone_model", "label", p]).size() for p in PROTOCOLS]
    if list(counts[0].index) != list(counts[1].index) or not np.array_equal(counts[0], counts[1]):
        raise ValueError("Phone/digit/split recording counts are not exactly matched")
    return result


def add_phone_assignments(table: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Seeded phone-group permutation; choose contiguous cuts by counts only.

    Target the earlier validation/test recording counts, never its accuracies.
    Groups stay intact: exact phone/digit count matching is impossible here.
    No split-seed search or performance-based cohort selection is performed.
    """
    audit_assignments(table)
    table = table.copy()
    sizes = table.groupby("phone_model", sort=True).size()
    if len(sizes) < 5 or seed < 0:
        raise ValueError("Need >=5 phone models and a nonnegative seed")
    phones = np.random.default_rng(seed).permutation(sizes.index.to_numpy())
    target = table[PROTOCOLS[0]].value_counts()
    # Require >=2 validation/test models so phone-cluster intervals are possible,
    # and at least one training model. Tie-breaking is deterministic (first cut).
    cuts = np.arange(2, len(phones) - 2)
    counts = sizes.loc[phones].to_numpy().cumsum()
    n_val = int(cuts[np.argmin(abs(counts[cuts - 1] - target["validation"]))])
    remaining = phones[n_val:]
    cuts = np.arange(2, len(remaining))
    counts = sizes.loc[remaining].to_numpy().cumsum()
    n_test = int(cuts[np.argmin(abs(counts[cuts - 1] - target["test"]))])
    lookup = {
        **dict.fromkeys(phones[:n_val], "validation"),
        **dict.fromkeys(remaining[:n_test], "test"),
        **dict.fromkeys(remaining[n_test:], "train"),
    }
    table[UNSEEN_PHONE] = table.phone_model.map(lookup)
    audit_assignments(table)
    return table


def extend_phone_protocol(parent: Path, output_root: Path, seed: int) -> Path:
    """Freeze an ADDITIONAL suite; never edit or rerun the existing two arms."""
    original = read_json(parent / "protocol.json")
    if (
        _sha256_file(parent / "protocol.json")
        != read_json(parent / "protocol.sha256.json")["sha256"]
    ):
        raise ValueError("Parent protocol changed")
    for filename, expected in original["input_sha256"].items():
        if _sha256_file(Path(filename)) != expected:
            raise ValueError(f"Parent input changed: {filename}")
    table = pd.read_csv(parent / "assignments.csv", dtype={"subject_id": str, "session_id": str})
    table = add_phone_assignments(table, seed)
    started = datetime.now(UTC)
    suite = output_root / (started.strftime("%Y%m%dT%H%M%S%fZ") + "-phone-disjoint")
    suite.mkdir(parents=True, exist_ok=False)
    table.to_csv(suite / "assignments.csv", index=False)
    shutil.copy2(parent / "excluded_recordings.csv", suite / "excluded_recordings.csv")
    write_json(suite / "split_audit.json", audit_assignments(table))
    extra = [
        parent / "protocol.json",
        suite / "assignments.csv",
        suite / "excluded_recordings.csv",
        suite / "split_audit.json",
    ]
    document = {
        **original,
        "created_at_utc": started.isoformat(),
        "parent_suite": str(parent.resolve()),
        "protocols": [UNSEEN_PHONE],
        "phone_split_seed": seed,
        "split_rule": "seeded permutation of whole phone models; prefix cuts closest to parent "
        "validation/test recording counts, minimum two models per holdout; rest train",
        "comparison_note": "same eligible cohort and recipe, but not exactly count-matched; "
        "added after the first two results were known; exploratory only",
        "input_sha256": {
            **original["input_sha256"],
            **{str(p.resolve()): _sha256_file(p) for p in extra},
        },
    }
    write_json(suite / "protocol.json", document)
    write_json(suite / "protocol.sha256.json", {"sha256": _sha256_file(suite / "protocol.json")})
    print(f"Prepared: {suite}", flush=True)
    return suite


def load_inputs(extraction: Path) -> tuple[Any, pd.DataFrame]:
    bundle = load_sequence_bundle(extraction / "sequences")
    spec = bundle.spec
    if (spec.alignment, spec.resample_filter, spec.normalization) != (
        "shared_overlap",
        "antialias",
        "none",
    ):
        raise ValueError("This study requires aligned, anti-aliased, raw-unit sequences")
    loaded = load_digit_features(extraction)
    table = loaded.table
    if not loaded.checksum_verified or table.sample_id.duplicated().any():
        raise ValueError("Unverified feature metadata")
    if set(table.sample_id) != set(bundle.sample_ids):
        raise ValueError("Sequence and metadata cohorts differ")
    table = table.set_index("sample_id").loc[list(bundle.sample_ids)].reset_index()
    for column, expected in (
        ("subject_id", bundle.subject_ids),
        ("session_id", bundle.session_ids),
        ("label", bundle.labels),
    ):
        if not np.array_equal(table[column].astype(str), np.asarray(expected).astype(str)):
            raise ValueError(f"Metadata/sequence row mismatch: {column}")
    table = table[["sample_id", "subject_id", "session_id", "label", "device__model", "split"]]
    table = table.rename(columns={"split": "original_split"})
    table["sequence_row"] = np.arange(len(table))
    return bundle, table


def prepare(source_run: Path, output_root: Path, seed: int, fraction: float) -> Path:
    from humidb_research.motion_transformer import TransformerSpec

    source = read_json(source_run / "run_spec.json")
    original_metrics = read_json(source_run / "metrics.json")
    # Freeze the already-selected 31-epoch budget, avoiding new epoch selection
    # and extra inner training. This never reuses pretrained weights.
    spec = replace(TransformerSpec(**source["model"]), epochs=original_metrics["selected_epochs"])
    if spec.contrastive != "none" or spec.augmented or spec.drop_channels:
        raise ValueError("Choose the unaugmented supervised source recipe")
    extraction = Path(source["source_extraction"])
    _, table = load_inputs(extraction)
    kept, excluded = make_assignments(table, seed, fraction)
    started = datetime.now(UTC)
    suite = output_root / (started.strftime("%Y%m%dT%H%M%S%fZ") + "-matched-protocols")
    suite.mkdir(parents=True, exist_ok=False)
    kept.to_csv(suite / "assignments.csv", index=False)
    excluded.to_csv(suite / "excluded_recordings.csv", index=False)
    audit = audit_assignments(kept)
    write_json(suite / "split_audit.json", audit)
    files = [
        source_run / "run_spec.json",
        source_run / "metrics.json",
        extraction / "features.csv",
        extraction / "subject_split.json",
        extraction / "sequences/sequence_manifest.json",
        suite / "assignments.csv",
        suite / "excluded_recordings.csv",
        suite / "split_audit.json",
    ]
    document = {
        "created_at_utc": started.isoformat(),
        "source_run": str(source_run.resolve()),
        "extraction": str(extraction.resolve()),
        "model": asdict(spec),
        "source_selected_epochs": original_metrics["selected_epochs"],
        "model_seed": spec.seed,
        "split_seed": seed,
        "row_shuffle_seed": seed + 1,
        "nominal_holdout_fraction": fraction,
        "protocols": list(PROTOCOLS),
        "cohort_rule": "phone models with >=3 retained participants; identical in both protocols",
        "split_rule": "per-model subject holdouts rounded with minimum 1 each; random row "
        "protocol permutes these assignments within phone model and digit",
        "epoch_rule": "fixed historical selected budget; no stopping or selection on new splits",
        "status": "frozen_exploratory_protocol_not_a_new_final_test",
        "original_holdout_repartitioned": True,
        "metadata_network_input": False,
        "input_sha256": {str(p.resolve()): _sha256_file(p) for p in files},
    }
    write_json(suite / "protocol.json", document)
    write_json(suite / "protocol.sha256.json", {"sha256": _sha256_file(suite / "protocol.json")})
    print(f"Prepared: {suite}", flush=True)
    return suite


def fit_protocol(suite: Path, protocol: str, device_name: str, authorize: bool) -> Path:
    import torch

    from humidb_research.experiments import EventLogger, _provenance
    from humidb_research.generalization import subject_cluster_bootstrap
    from humidb_research.models import _classification_metrics, _sklearn_modules
    from humidb_research.motion_transformer import (
        SensorPatchEncoder,
        TransformerSpec,
        _fit,
        _predict,
        _seed,
    )
    from humidb_research.plotting import plot_confusion_matrices

    if not authorize:
        raise ValueError("Pass --authorize-exploratory-repartition after user approval")
    if protocol not in ALL_PROTOCOLS:
        raise ValueError("Unknown protocol")
    frozen_sha = read_json(suite / "protocol.sha256.json")["sha256"]
    if _sha256_file(suite / "protocol.json") != frozen_sha:
        raise ValueError("Frozen protocol changed")
    config = read_json(suite / "protocol.json")
    if protocol not in config["protocols"]:
        raise ValueError("Protocol not frozen for this suite")
    for filename, expected in config["input_sha256"].items():
        if _sha256_file(Path(filename)) != expected:
            raise ValueError(f"Frozen input changed: {filename}")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    bundle, metadata = load_inputs(Path(config["extraction"]))
    table = pd.read_csv(suite / "assignments.csv", dtype={"subject_id": str, "session_id": str})
    audit_assignments(table)
    indices = table.sequence_row.to_numpy(dtype=int)
    if not np.array_equal(metadata.iloc[indices].sample_id, table.sample_id):
        raise ValueError("Frozen row association changed")
    spec = TransformerSpec(**config["model"])
    torch.set_num_threads(spec.cpu_threads)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    directory = suite / protocol
    directory.mkdir(exist_ok=False)  # Includes failed attempts: never silent retry/rescore.
    started = datetime.now(UTC)
    run_config = {
        "protocol": protocol,
        "protocol_sha256": frozen_sha,
        "model": asdict(spec),
        "channels": list(bundle.channel_names),
        "length": bundle.spec.length,
        "selection": "fixed epoch budget from historical validation-selected source",
        "test_status": "exploratory new assignment; original final ledger untouched",
        "metadata_network_input": False,
    }
    write_json(directory / "run_spec.json", run_config)
    snapshot = directory / "source_snapshot"
    snapshot.mkdir()
    for path in [Path(__file__), *Path("src/humidb_research").glob("*.py")]:
        shutil.copy2(path, snapshot / path.name)
    provenance = _provenance(
        started_at=started.isoformat(),
        config_sha=frozen_sha,
        feature_table_sha=_sha256_file(suite / "assignments.csv"),
        feature_cache_key=None,
    )
    provenance.update(
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        installed_packages={
            d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
        },
        source_sha256={p.name: _sha256_file(p) for p in snapshot.iterdir()},
    )
    write_json(directory / "provenance.json", provenance)
    try:
        with EventLogger(directory / "events.jsonl") as logger:
            logger.log("run_started", protocol=protocol, started_at_utc=started.isoformat())
            # Keep test recordings out of training tensor storage entirely.
            development = np.flatnonzero(table[protocol].to_numpy() != "test")
            dev_table = table.iloc[development].reset_index(drop=True)
            train = np.flatnonzero(dev_table[protocol].to_numpy() == "train")
            x = torch.from_numpy(bundle.values[dev_table.sequence_row.to_numpy()].copy())
            y = torch.from_numpy(dev_table.label.to_numpy(dtype=np.int64))
            _seed(spec.seed)
            model = SensorPatchEncoder(bundle.channel_names, bundle.spec.length, spec)
            model.fit_normalization(x[train])
            model.to(device)
            fit_started = time.perf_counter()
            _fit(model, x, y, train, None, spec, spec.epochs, device, logger, "fixed_budget_fit")
            fit_seconds = time.perf_counter() - fit_started
            checkpoint = directory / "checkpoint.pt"
            torch.save({"state_dict": model.cpu().state_dict(), "config": run_config}, checkpoint)
            model.to(device)
            checkpoint_sha = _sha256_file(checkpoint)
            logger.log("checkpoint_frozen", sha256=checkpoint_sha, epochs=spec.epochs)
            metrics, timings, intervals, phone_intervals = {}, {}, {}, {}
            for split in SPLITS:
                if split == "test":
                    logger.log("test_scoring_started", checkpoint_sha256=checkpoint_sha)
                    part = table[table[protocol] == "test"].reset_index(drop=True)
                    values = torch.from_numpy(bundle.values[part.sequence_row.to_numpy()].copy())
                    query = np.arange(len(part))
                else:
                    query = np.flatnonzero(dev_table[protocol].to_numpy() == split)
                    part, values = dev_table.iloc[query].copy(), x
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                before = time.perf_counter()
                probability, _ = _predict(model, values, query, spec.batch_size, device)
                timings[split] = time.perf_counter() - before
                # Stored float32 softmax sums can differ from 1 by ~1e-7.
                probability = probability.astype(np.float64)
                probability /= probability.sum(axis=1, keepdims=True)
                frame = (
                    part[
                        [
                            "sample_id",
                            "subject_id",
                            "session_id",
                            "label",
                            "phone_model",
                            "original_split",
                        ]
                    ]
                    .rename(columns={"label": "true_label"})
                    .copy()
                )
                frame["split"] = split
                frame["predicted_label"] = probability.argmax(axis=1)
                frame["correct"] = frame.true_label == frame.predicted_label
                for digit in range(10):
                    frame[f"probability_{digit}"] = probability[:, digit]
                frame.to_csv(directory / f"{split}_predictions.csv", index=False)
                metrics[split] = _classification_metrics(
                    frame.true_label.to_numpy(),
                    frame.predicted_label.to_numpy(),
                    probability,
                    frame.subject_id.to_numpy(),
                    _sklearn_modules(),
                )
                logger.log("split_scored", split=split, accuracy=metrics[split]["accuracy"])
                if split != "train":
                    intervals[split] = [v.to_dict() for v in subject_cluster_bootstrap(frame)]
                    if protocol == UNSEEN_PHONE:
                        phone_intervals[split] = [
                            v.to_dict()
                            for v in subject_cluster_bootstrap(frame, subject_column="phone_model")
                        ]
                    plot_confusion_matrices(
                        metrics[split]["confusion_matrix"],
                        [str(i) for i in range(10)],
                        directory / "figures",
                        experiment=protocol,
                        model="transformer",
                        sensor_set=("strict-motion-plus-gravity",),
                        split=split,
                    )
                    for key in ("phone_model", "subject_id"):
                        frame.groupby(key).agg(
                            recordings=("correct", "size"),
                            accuracy=("correct", "mean"),
                            participants=("subject_id", "nunique"),
                        ).to_csv(directory / f"{split}_by_{key}.csv")
            result = {
                "splits": metrics,
                "intervals": intervals,
                "phone_cluster_intervals": phone_intervals,
                "fit_seconds": fit_seconds,
                "inference_seconds": timings,
                "epochs": spec.epochs,
                "parameters": sum(p.numel() for p in model.parameters()),
                "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None,
                "checkpoint_sha256": checkpoint_sha,
                "test_evaluated": True,
                "completed_at_utc": datetime.now(UTC).isoformat(),
                "predictions_sha256": {
                    name: _sha256_file(directory / f"{name}_predictions.csv") for name in SPLITS
                },
            }
            write_json(directory / "metrics.json", result)
            logger.log("run_completed", test_accuracy=metrics["test"]["accuracy"])
            print(f"Completed {protocol}: {metrics['test']['accuracy']:.4%} test", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        write_json(
            directory / "failure.json",
            {
                "type": type(exc).__name__,
                "message": str(exc),
                "timestamp_utc": datetime.now(UTC).isoformat(),
            },
        )
        raise
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source-run", type=Path, required=True)
    prep.add_argument(
        "--output-root", type=Path, default=Path("output/digit_motion_study/protocol_comparisons")
    )
    # These affect the split only, not network features/hyperparameters.
    prep.add_argument("--split-seed", type=int, default=2026)
    prep.add_argument("--holdout-fraction", type=float, default=0.15)
    extension = sub.add_parser("extend-phone", help="Add phone-disjoint arm in a NEW suite")
    extension.add_argument("--suite", type=Path, required=True, help="Existing two-protocol suite")
    extension.add_argument("--split-seed", type=int, default=2026)
    extension.add_argument(
        "--output-root", type=Path, default=Path("output/digit_motion_study/protocol_comparisons")
    )
    run = sub.add_parser("run")
    run.add_argument("--suite", type=Path, required=True)
    run.add_argument("--protocol", choices=ALL_PROTOCOLS, action="append")
    run.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run.add_argument("--authorize-exploratory-repartition", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source_run, args.output_root, args.split_seed, args.holdout_fraction)
    elif args.command == "extend-phone":
        extend_phone_protocol(args.suite, args.output_root, args.split_seed)
    else:
        for protocol in args.protocol or read_json(args.suite / "protocol.json")["protocols"]:
            fit_protocol(args.suite, protocol, args.device, args.authorize_exploratory_repartition)
    return 0


if __name__ == "__main__":
    sys.exit(main())
