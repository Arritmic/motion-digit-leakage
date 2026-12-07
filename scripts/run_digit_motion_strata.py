#!/usr/bin/env python
"""Frozen unseen-phone motion stratification and matched removal experiments.

prepare: native-sensor QA/score, TRAIN-only cutoffs, immutable masks and plan.
run: nine fixed-budget fits (3 arms x 3 seeds), validation only.
test: saved-checkpoint inference after ALL fits; explicit retrospective consent.
summarize: common-evaluation-set tables, paired cluster intervals, white plots.

The low group is a relative motion proxy, NOT a table/hand ground-truth label.
Never tune --low-fraction, model, or seeds using these retrospective test scores.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from analyze_motion_context_pairs import paired_interval
from run_motion_context_ablation import inputs, now, phone_subset, read, score, write

from humidb_research.experiments import EventLogger
from humidb_research.models import _classification_metrics, _sklearn_modules
from humidb_research.motion_context import ContextPatchEncoder
from humidb_research.motion_stratification import (
    GROUPS,
    assign_motion_groups,
    audit_assignments,
    fit_motion_rule,
    matched_random_keep,
    native_statistics,
)
from humidb_research.motion_transformer import TransformerSpec, _fit, _predict, _seed
from humidb_research.sequences import _sha256_file
from humidb_research.signals import load_sensor

ARMS = ("all", "no_low", "random_matched")
EVALUATIONS = ("all", "low", "medium", "high", "uncertain", "no_low", "random_matched")
SENSORS = ("nacc", "lacc", "gyro", "grav")


def new_directory(root: Path, suffix: str) -> Path:
    directory = root / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + suffix)
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def native_row(row: dict, data_root: Path) -> tuple[dict, list[dict]]:
    """Reopen ONLY motion files; reuse already-established oracle boundaries.

    Absolute time is used only to locate samples. It is never fed to the model
    or motion classifier. Window endpoints match the four-sensor shared span.
    """
    origin = row["control__start_ms"]
    starts = [row[f"control__start_ms__{s}"] for s in SENSORS]
    ends = [
        a + 1000 * row[f"control__duration_s__{s}"] for a, s in zip(starts, SENSORS, strict=True)
    ]
    start, end = origin + max(starts), origin + min(ends)
    result = {"sample_id": row["sample_id"], "duration_s": (end - start) / 1000}
    uncertain, hashes = False, []
    for sensor in ("nacc", "lacc", "gyro"):
        path = data_root / row["sample_id"] / "SENSORS" / f"sensor_{sensor}.csv"
        if not path.resolve().is_relative_to(data_root.resolve()):
            raise ValueError("Unsafe sample path")
        digest = _sha256_file(path)
        loaded = load_sensor(path, duplicate_policy="mean")
        frame = loaded.frame
        cropped = frame[frame.timestamp_ms.between(start - 1e-3, end + 1e-3)]
        stats = native_statistics(cropped.timestamp_ms.to_numpy(), cropped[list("xyz")].to_numpy())
        # A long unobserved edge can also make a short native window misleading.
        covered = cropped.timestamp_ms.iloc[-1] - cropped.timestamp_ms.iloc[0]
        stats["coverage_fraction"] = float(covered / (end - start))
        result.update({f"{sensor}_{key}": value for key, value in stats.items()})
        uncertain |= stats["qa_uncertain"] or stats["coverage_fraction"] < 0.8
        hashes.append({"path": str(path), "sha256": digest, "bytes": path.stat().st_size})
    result["qa_uncertain"] = uncertain
    gravity = np.array([result[f"nacc_mean_{a}"] for a in "xyz"])
    norm = np.linalg.norm(gravity)
    result["horizontal_screen_proxy"] = float(abs(gravity[2]) / norm) if norm > 0 else 0.0
    return result, hashes


def prepare(args: argparse.Namespace) -> Path:
    spec = TransformerSpec(**read(args.config))
    if spec.contrastive != "none" or spec.augmented or spec.drop_channels:
        raise ValueError("This controlled experiment uses the fixed unaugmented compact baseline")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        raise ValueError("Training seeds must be distinct and nonnegative")
    extraction = args.features.resolve()
    if Path(read(args.phone_suite / "protocol.json")["extraction"]).resolve() != extraction:
        raise ValueError("Parent protocol uses a different extraction")
    suite = new_directory(args.output_root, "motion-strata")
    # Freeze design choices BEFORE looking at any new scores or signal distributions.
    plan = {
        "created_at_utc": now(),
        "arms": list(ARMS),
        "seeds": args.seeds,
        "model": asdict(spec),
        "low_fraction": args.low_fraction,
        "random_removal_seed": args.removal_seed,
        "bootstrap_seed": 2026,
        "bootstrap_resamples": 5000,
        "budget": "identical fixed epochs, no stopping/selection; update counts reported",
        "test_policy": "retrospective; all fits finish before any new test scoring",
        "score_rule": "max TRAIN empirical CDF ranks of native lacc dynamic RMS and gyro RMS",
        "qa_rule": (
            "any native nacc/lacc/gyro constant vector, <8 rows, gap/span >0.1, or coverage <0.8"
        ),
        "uncertain_policy": "retain and report separately, never call invalid sensors low motion",
        "removal_rule": "same train-derived cutoffs in all splits, not per-split percentiles",
        "random_control": "exact retained counts per split x participant x digit; random sessions",
        "interpretation": "relative motion proxy; no table/hand ground truth",
        "phone_suite": str(args.phone_suite.resolve()),
        "extraction": str(extraction),
        "data_root": str(args.data_root.resolve()),
    }
    write(suite / "design.json", plan)
    print(f"Design frozen: {suite}", flush=True)
    bundle, table = inputs(extraction)
    bundle, table = phone_subset(bundle, table, args.phone_suite)
    rows, ledger = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = pool.map(lambda r: native_row(r, args.data_root), table.to_dict("records"))
        for i, (row, hashes) in enumerate(jobs, 1):
            rows.append(row)
            ledger.extend(hashes)
            if i % 500 == 0:
                print(f"Native motion audit: {i}/{len(table)}", flush=True)
    native = pd.DataFrame(rows)
    if not np.allclose(native.duration_s, bundle.durations_s, rtol=0, atol=1e-6):
        raise ValueError("Native windows disagree with cached physical spans")
    base = table[["sample_id", "subject_id", "session_id", "label", "split", "phone_model"]]
    frame = base.merge(native, on="sample_id", validate="one_to_one", sort=False)
    rule = fit_motion_rule(frame, args.low_fraction)
    write(suite / "motion_rule.json", rule)
    frame = assign_motion_groups(frame, rule)
    frame["keep_random_matched"] = matched_random_keep(frame, args.removal_seed)
    # A check on preprocessing dependence, diagnostic only; no cohort changes.
    for sensor in ("lacc", "gyro"):
        axis = [bundle.channel_names.index(f"{sensor}__{a}") for a in "xyz"]
        x = bundle.values[:, axis].astype(float)
        if sensor == "lacc":
            x = x - x.mean(axis=2, keepdims=True)
        frame[f"cached_{sensor}_rms"] = np.sqrt(np.mean(np.sum(x**2, axis=1), axis=1))
    frame.to_csv(suite / "assignments.csv", index=False)
    audit_assignments(frame).to_csv(suite / "cohort_audit.csv", index=False)
    pd.DataFrame(ledger).to_csv(suite / "native_source_sha256.csv", index=False)
    sources = [
        Path(__file__),
        Path("scripts/run_motion_context_ablation.py"),
        Path("scripts/analyze_motion_context_pairs.py"),
        *Path("src/humidb_research").glob("*.py"),
    ]
    source_hashes = {}
    for path in sources:
        path = path.resolve()
        relative = path.relative_to(Path.cwd())
        target = suite / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        source_hashes[str(path)] = _sha256_file(path)
    dependencies = [
        args.config.resolve(),
        suite / "design.json",
        suite / "motion_rule.json",
        suite / "assignments.csv",
        suite / "cohort_audit.csv",
        suite / "native_source_sha256.csv",
        extraction / "features.csv",
        extraction / "pipeline_summary.json",
        extraction / "subject_split.json",
        extraction / "config.resolved.json",
        *[
            extraction / "sequences" / p
            for p in (
                "sequences.npz",
                "sequence_index.csv",
                "sequence_manifest.json",
                "resampling_audit.csv",
            )
        ],
        *[
            args.phone_suite / p
            for p in ("protocol.json", "protocol.sha256.json", "assignments.csv")
        ],
    ]
    protocol = {
        **plan,
        "frozen_at_utc": now(),
        "source_sha256": source_hashes,
        "input_sha256": {str(p.resolve()): _sha256_file(p) for p in dependencies},
        "native_hash_policy": (
            "raw files hashed at audit; downstream fits consume frozen statistics/cache"
        ),
        "cohort": len(frame),
        "tensor_shape": list(bundle.values.shape),
    }
    write(suite / "protocol.json", protocol)
    write(suite / "protocol.sha256.json", {"sha256": _sha256_file(suite / "protocol.json")})
    print(pd.read_csv(suite / "cohort_audit.csv").to_string(index=False), flush=True)
    print(f"Prepared: {suite}", flush=True)
    return suite


def verified(suite: Path) -> dict:
    if _sha256_file(suite / "protocol.json") != read(suite / "protocol.sha256.json")["sha256"]:
        raise ValueError("Protocol changed")
    config = read(suite / "protocol.json")
    for category in ("input_sha256", "source_sha256"):
        for path, digest in config[category].items():
            if _sha256_file(Path(path)) != digest:
                raise ValueError(f"Frozen {category} changed: {path}")
    return config


def load_frozen(suite: Path, config: dict) -> tuple:
    bundle, source = inputs(Path(config["extraction"]))
    bundle, source = phone_subset(bundle, source, Path(config["phone_suite"]))
    table = pd.read_csv(suite / "assignments.csv", dtype={"subject_id": str, "sample_id": str})
    for key in ("sample_id", "subject_id", "session_id", "label", "split", "phone_model"):
        if not np.array_equal(table[key].astype(str), source[key].astype(str)):
            raise ValueError(f"Frozen row order/metadata changed: {key}")
    audit_assignments(table)
    return bundle, table


def mask_for(frame: pd.DataFrame, subset: str) -> np.ndarray:
    if subset == "all":
        return np.ones(len(frame), dtype=bool)
    if subset in ("no_low", "random_matched"):
        return frame[f"keep_{subset}"].to_numpy(dtype=bool)
    if subset not in GROUPS:
        raise ValueError(f"Unknown evaluation group: {subset}")
    return (frame.motion_group == subset).to_numpy()


def run(suite: Path, device_name: str, *, test: bool, authorize: bool = False) -> None:
    if test and not authorize:
        raise ValueError("Pass --authorize-retrospective-test explicitly")
    config = verified(suite)
    jobs = [(arm, seed) for arm in config["arms"] for seed in config["seeds"]]
    if test and any(not (suite / f"{a}-seed{s}/metrics.json").exists() for a, s in jobs):
        raise ValueError("Complete ALL planned fits before test scoring")
    bundle, table = load_frozen(suite, config)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    dev = table.split != "test"
    dev_table = table[dev].reset_index(drop=True)
    # Test samples never enter the training tensor or normalization.
    x = torch.from_numpy(bundle.values[dev.to_numpy()].copy())
    y = torch.from_numpy(dev_table.label.to_numpy(dtype=np.int64))
    validation = np.flatnonzero(dev_table.split == "validation")
    for arm, seed in jobs:
        directory = suite / f"{arm}-seed{seed}"
        spec = replace(TransformerSpec(**config["model"]), seed=seed)
        torch.set_num_threads(spec.cpu_threads)
        _seed(seed)
        model = ContextPatchEncoder(bundle.channel_names, bundle.spec.length, spec)
        train = np.flatnonzero((dev_table.split == "train") & mask_for(dev_table, arm))
        if test:
            saved = read(directory / "metrics.json")
            if _sha256_file(directory / "checkpoint.pt") != saved["checkpoint_sha256"]:
                raise ValueError("Checkpoint changed")
            target = directory / "retrospective_test"
            if (target / "metrics.json").exists():
                if (
                    _sha256_file(target / "predictions.csv")
                    != read(target / "metrics.json")["predictions_sha256"]
                ):
                    raise ValueError("Saved test predictions changed")
                continue
            checkpoint = torch.load(directory / "checkpoint.pt", weights_only=True)
            if checkpoint["run_spec"] != read(directory / "run_spec.json"):
                raise ValueError("Checkpoint/config mismatch")
            model.load_state_dict(checkpoint["state_dict"])
            model.to(device)
            if (
                _sha256_file(directory / "validation_predictions.csv")
                != saved["predictions_sha256"]
            ):
                raise ValueError("Stored validation predictions changed")
            old = pd.read_csv(directory / "validation_predictions.csv")
            if old.sample_id.tolist() != dev_table.iloc[validation].sample_id.tolist():
                raise ValueError("Validation IDs changed")
            probability, _ = _predict(model, x, validation, spec.batch_size, device)
            probability = probability.astype(float)
            probability /= probability.sum(axis=1, keepdims=True)
            if not np.allclose(
                probability, old[[f"probability_{d}" for d in range(10)]], atol=1e-6, rtol=0
            ):
                raise ValueError("Validation reproduction failed; no test scored")
            target.mkdir(exist_ok=False)
            write(
                target / "opening.json",
                {
                    "started_at_utc": now(),
                    "retrospective": True,
                    "checkpoint_sha256": saved["checkpoint_sha256"],
                },
            )
            query = table.split == "test"
            result = score(
                model,
                torch.from_numpy(bundle.values[query].copy()),
                table[query],
                spec,
                device,
                target / "predictions.csv",
            )
            write(
                target / "metrics.json",
                {
                    "completed_at_utc": now(),
                    "splits": {"test": result},
                    "checkpoint_sha256": saved["checkpoint_sha256"],
                    "predictions_sha256": _sha256_file(target / "predictions.csv"),
                    "validation_reproduced": True,
                    "test_evaluated": True,
                },
            )
            print(f"{arm} seed {seed}: full test {result['accuracy']:.4%}", flush=True)
            continue
        if (directory / "metrics.json").exists():
            saved = read(directory / "metrics.json")
            for filename, key in (
                ("checkpoint.pt", "checkpoint_sha256"),
                ("validation_predictions.csv", "predictions_sha256"),
            ):
                if _sha256_file(directory / filename) != saved[key]:
                    raise ValueError("Completed run changed")
            print(f"Verified completed run: {directory.name}", flush=True)
            continue
        directory.mkdir(exist_ok=False)
        run_spec = {
            "arm": arm,
            "model": asdict(spec),
            "channels": list(bundle.channel_names),
            "length": bundle.spec.length,
            "train_recordings": len(train),
            "optimizer_updates": int(np.ceil(len(train) / spec.batch_size)) * spec.epochs,
            "protocol_sha256": _sha256_file(suite / "protocol.json"),
        }
        # Convert tuple-valued spec fields once, so checkpoint and JSON compare exactly.
        run_spec = json.loads(json.dumps(run_spec))
        write(directory / "run_spec.json", run_spec)
        dev_table.iloc[train][["sample_id"]].to_csv(directory / "training_ids.csv", index=False)
        write(
            directory / "provenance.json",
            {
                "started_at_utc": now(),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "packages": {
                    d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                },
                "source_sha256": config["source_sha256"],
            },
        )
        try:
            with EventLogger(directory / "events.jsonl") as logger:
                model.fit_normalization(x[train])
                model.to(device)
                _seed(seed)
                started = time.perf_counter()
                _fit(model, x, y, train, None, spec, spec.epochs, device, logger, "fixed_fit")
                seconds = time.perf_counter() - started
                torch.save(
                    {"state_dict": model.cpu().state_dict(), "run_spec": run_spec},
                    directory / "checkpoint.pt",
                )
                model.to(device)
                result = score(
                    model,
                    x[validation],
                    dev_table.iloc[validation],
                    spec,
                    device,
                    directory / "validation_predictions.csv",
                )
                write(
                    directory / "metrics.json",
                    {
                        "completed_at_utc": now(),
                        "splits": {"validation": result},
                        "fit_seconds": seconds,
                        "epochs": spec.epochs,
                        "test_evaluated": False,
                        "parameters": sum(p.numel() for p in model.parameters()),
                        "checkpoint_sha256": _sha256_file(directory / "checkpoint.pt"),
                        "predictions_sha256": _sha256_file(
                            directory / "validation_predictions.csv"
                        ),
                        "training_ids_sha256": _sha256_file(directory / "training_ids.csv"),
                    },
                )
                logger.log("completed", validation_accuracy=result["accuracy"])
                print(f"{arm} seed {seed}: full validation {result['accuracy']:.4%}", flush=True)
        except (Exception, KeyboardInterrupt) as exc:
            write(directory / "failure.json", {"at_utc": now(), "error": repr(exc)})
            raise


def summarize(suite: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from humidb_research.plotting import plot_confusion_matrices, publication_style

    config = verified(suite)
    table = pd.read_csv(suite / "assignments.csv", dtype={"subject_id": str, "sample_id": str})
    report = new_directory(suite, "report")
    rows, predictions, hashes = [], {}, {}
    for split in ("validation", "test"):
        part = table[table.split == split].reset_index(drop=True)
        for arm in config["arms"]:
            for seed in config["seeds"]:
                directory = suite / f"{arm}-seed{seed}"
                target = directory if split == "validation" else directory / "retrospective_test"
                metrics_file = target / "metrics.json"
                if not metrics_file.exists():
                    raise ValueError(f"Incomplete result: {metrics_file}")
                path = target / (
                    "validation_predictions.csv" if split == "validation" else "predictions.csv"
                )
                metrics = read(metrics_file)
                digest = _sha256_file(path)
                if digest != metrics["predictions_sha256"]:
                    raise ValueError(f"Predictions changed: {path}")
                hashes[str(path.resolve())] = digest
                frame = pd.read_csv(path, dtype={"sample_id": str, "subject_id": str})
                for key, source_key in (
                    ("sample_id", "sample_id"),
                    ("true_label", "label"),
                    ("phone_model", "phone_model"),
                    ("subject_id", "subject_id"),
                ):
                    if not np.array_equal(frame[key].astype(str), part[source_key].astype(str)):
                        raise ValueError("Predictions not aligned with frozen cohort")
                predictions[split, arm, seed] = frame
                for evaluation in EVALUATIONS:
                    mask = mask_for(part, evaluation)
                    selected = frame[mask]
                    if selected.empty:
                        continue
                    probability = selected[[f"probability_{d}" for d in range(10)]].to_numpy()
                    measured = _classification_metrics(
                        selected.true_label.to_numpy(),
                        selected.predicted_label.to_numpy(),
                        probability,
                        selected.subject_id.to_numpy(),
                        _sklearn_modules(),
                    )
                    rows.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "split": split,
                            "evaluation": evaluation,
                            "recordings": len(selected),
                            "coverage": len(selected) / len(part),
                            "participants": selected.subject_id.nunique(),
                            "phone_models": selected.phone_model.nunique(),
                            "accuracy": measured["accuracy"],
                            "balanced_accuracy": measured["balanced_accuracy"],
                            "macro_f1": measured["macro_f1"],
                            "completed_at_utc": metrics["completed_at_utc"],
                            "fit_seconds": read(directory / "metrics.json")["fit_seconds"],
                        }
                    )
                    if (
                        split == "test"
                        and seed == config["seeds"][0]
                        and (arm, evaluation)
                        in (
                            ("all", "low"),
                            ("all", "no_low"),
                            ("no_low", "no_low"),
                        )
                    ):
                        plot_confusion_matrices(
                            measured["confusion_matrix"],
                            list(map(str, range(10))),
                            report / "figures",
                            experiment=f"train-{arm}-eval-{evaluation}",
                            model="transformer",
                            sensor_set=("strictgrav",),
                            split=split,
                        )
    results = pd.DataFrame(rows)
    results.to_csv(report / "results.csv", index=False)
    aggregate = (
        results.groupby(["arm", "split", "evaluation"], sort=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            macro_f1_mean=("macro_f1", "mean"),
            recordings=("recordings", "first"),
            coverage=("coverage", "first"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
        .reset_index()
    )
    aggregate.to_csv(report / "aggregate.csv", index=False)
    paired = []
    for split in ("validation", "test"):
        part = table[table.split == split].reset_index(drop=True)
        for evaluation in EVALUATIONS:
            mask = mask_for(part, evaluation)
            if not mask.any():
                continue
            for arm, reference in (
                ("no_low", "all"),
                ("random_matched", "all"),
                ("no_low", "random_matched"),
            ):
                difference = []
                for seed in config["seeds"]:
                    a, b = predictions[split, arm, seed], predictions[split, reference, seed]
                    difference.append(
                        (a.predicted_label == a.true_label).to_numpy().astype(float)
                        - (b.predicted_label == b.true_label).to_numpy().astype(float)
                    )
                difference = np.stack(difference, axis=1)[mask]
                for cluster in ("subject_id", "phone_model"):
                    if part.loc[mask, cluster].nunique() < 2:
                        continue
                    interval = paired_interval(
                        difference,
                        part.loc[mask, cluster].to_numpy(),
                        resamples=config["bootstrap_resamples"],
                        seed=config["bootstrap_seed"],
                    )
                    interval["clusters"] = interval.pop("participants")
                    paired.append(
                        {
                            "split": split,
                            "evaluation": evaluation,
                            "arm": arm,
                            "reference": reference,
                            "cluster": cluster,
                            **interval,
                        }
                    )
    pd.DataFrame(paired).to_csv(report / "paired_intervals.csv", index=False)
    # Distributions are diagnostic: no additional exclusions or cutoff tuning.
    table.groupby(["split", "motion_group", "label"]).size().rename(
        "recordings"
    ).reset_index().to_csv(report / "motion_digit_counts.csv", index=False)
    table.groupby(["split", "phone_model", "motion_group"]).size().rename(
        "recordings"
    ).reset_index().to_csv(report / "motion_phone_counts.csv", index=False)
    numeric = [
        "lacc_dynamic_rms",
        "gyro_rms",
        "nacc_dynamic_rms",
        "duration_s",
        "lacc_effective_hz",
        "gyro_effective_hz",
        "horizontal_screen_proxy",
    ]
    table.groupby(["split", "motion_group"])[numeric].median().to_csv(
        report / "motion_group_medians.csv"
    )
    group_counts = table.groupby(["split", "motion_group"]).agg(
        recordings=("sample_id", "size"),
        participants=("subject_id", "nunique"),
        phone_models=("phone_model", "nunique"),
    )
    group_counts.to_csv(report / "motion_group_counts.csv")
    correlations = {
        s: float(table[[native, f"cached_{s}_rms"]].corr(method="spearman").iloc[0, 1])
        for s, native in (("lacc", "lacc_dynamic_rms"), ("gyro", "gyro_rms"))
    }
    write(
        report / "diagnostics.json",
        {
            "native_cached_spearman": correlations,
            "qa_uncertain": int(table.qa_uncertain.sum()),
            "support_labels_available": False,
        },
    )
    with plt.rc_context(publication_style()):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        labels = ["all", "low", "medium", "high", "uncertain", "no_low"]
        for ax, split in zip(axes, ("validation", "test"), strict=True):
            for offset, arm in zip((-0.18, 0, 0.18), ARMS, strict=True):
                subset = (
                    aggregate[(aggregate.split == split) & (aggregate.arm == arm)]
                    .set_index("evaluation")
                    .reindex(labels)
                )
                ax.errorbar(
                    np.arange(len(labels)) + offset,
                    subset.accuracy_mean * 100,
                    yerr=subset.accuracy_sd.fillna(0) * 100,
                    fmt="o",
                    capsize=3,
                    label=f"train: {arm}",
                )
            ax.set_xticks(range(len(labels)), labels, rotation=25)
            ax.set(
                xlabel="Same evaluation recordings for every model",
                ylabel="Accuracy (%) ± seed SD",
                title=split.capitalize(),
            )
            ax.legend(fontsize=8)
        fig.savefig(report / "accuracy_by_motion.png", dpi=200, facecolor="white")
        fig.savefig(report / "accuracy_by_motion.pdf", facecolor="white")
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        colors = dict(zip(GROUPS, ("#277da8", "#e5a329", "#b83a49", "#777777"), strict=True))
        for ax, split in zip(axes, ("train", "validation", "test"), strict=True):
            for group in GROUPS:
                selected = table[(table.split == split) & (table.motion_group == group)]
                ax.scatter(
                    np.maximum(selected.lacc_dynamic_rms, 1e-7),
                    np.maximum(selected.gyro_rms, 1e-7),
                    s=5,
                    alpha=0.4,
                    color=colors[group],
                    label=f"{group} (n={len(selected)})",
                    rasterized=True,
                )
            ax.set(
                xscale="log",
                yscale="log",
                xlabel="Native lacc dynamic RMS (m/s²)",
                ylabel="Native gyro RMS (rad/s)",
                title=split,
            )
            ax.legend(fontsize=7)
        fig.savefig(report / "motion_distribution.png", dpi=200, facecolor="white")
        fig.savefig(report / "motion_distribution.pdf", facecolor="white")
        plt.close(fig)
    write(
        report / "provenance.json",
        {
            "created_at_utc": now(),
            "protocol_sha256": _sha256_file(suite / "protocol.json"),
            "prediction_sha256": hashes,
            "source_sha256": config["source_sha256"],
        },
    )
    lines = [
        "# Motion-stratified unseen-phone digit experiment",
        "",
        f"Generated UTC: {now()}",
        "",
        "Relative motion groups are not verified table/hand labels. "
        "Test results are retrospective.",
        "",
        "| Training subset | Evaluation subset | Validation accuracy ± SD | "
        "Test accuracy ± SD | Test n | Coverage |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        for evaluation in EVALUATIONS:
            selected = aggregate[
                (aggregate.arm == arm) & (aggregate.evaluation == evaluation)
            ].set_index("split")
            if "test" not in selected.index or "validation" not in selected.index:
                continue
            val, test = selected.loc["validation"], selected.loc["test"]
            lines.append(
                f"| {arm} | {evaluation} | {val.accuracy_mean:.2%} "
                f"± {val.accuracy_sd * 100:.2f} pp | "
                f"{test.accuracy_mean:.2%} ± {test.accuracy_sd * 100:.2f} pp | "
                f"{int(test.recordings)} | {test.coverage:.1%} |"
            )
    lines += [
        "",
        "![Accuracy](accuracy_by_motion.png)",
        "",
        "![Motion distribution](motion_distribution.png)",
        "",
        "See results.csv for every seed/timestamp, "
        "aggregate.csv for balanced accuracy and macro-F1, "
        "and paired_intervals.csv for same-recording participant/phone-cluster comparisons.",
    ]
    (report / "results.md").write_text("\n".join(lines) + "\n")
    print(f"Report: {report}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--features", type=Path, required=True)
    prep.add_argument("--phone-suite", type=Path, required=True)
    prep.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/digit_context_derivatives_rtx2080.json"),
    )
    prep.add_argument(
        "--data-root", type=Path, required=True
    )
    prep.add_argument(
        "--output-root", type=Path, default=Path("output/digit_motion_study/motion_stratification")
    )
    prep.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    prep.add_argument(
        "--low-fraction",
        type=float,
        default=1 / 3,
        help="Train-only lower quantile; freeze before outcomes",
    )
    prep.add_argument(
        "--removal-seed",
        type=int,
        default=2026,
        help="Fixed random subset, separate from training seeds",
    )
    prep.add_argument("--workers", type=int, default=4)
    for name in ("run", "test", "summarize"):
        command = sub.add_parser(name)
        command.add_argument("--suite", type=Path, required=True)
        if name != "summarize":
            command.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
        if name == "test":
            command.add_argument("--authorize-retrospective-test", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "summarize":
        summarize(args.suite)
    else:
        run(
            args.suite,
            args.device,
            test=args.command == "test",
            authorize=getattr(args, "authorize_retrospective_test", False),
        )


if __name__ == "__main__":
    main()
