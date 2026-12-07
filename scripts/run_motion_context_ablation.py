#!/usr/bin/env python
"""Matched orientation/derivative/integral experiments; no original files mutated.

Example:
  python scripts/run_motion_context_ablation.py prepare --features EXTRACTION \
    --config configs/experiments/digit_context_derivatives_rtx2080.json
  python scripts/run_motion_context_ablation.py run --suite SUITE --device cuda
  python scripts/run_motion_context_ablation.py test --suite SUITE --device cuda \
    --authorize-retrospective-test

Prepare freezes ALL arms/seeds/inputs before training. Run scores validation only
after a fixed epoch budget, with no early stopping or checkpoint selection.
Test requires ALL planned training runs complete and uses their saved weights.
An interrupted attempt is preserved and requires a new suite (never overwritten).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from humidb_research.digit_study import load_digit_features
from humidb_research.experiments import EventLogger
from humidb_research.models import _classification_metrics, _sklearn_modules
from humidb_research.motion_context import ContextPatchEncoder, derived_channels
from humidb_research.motion_transformer import (
    TransformerSpec,
    _fit,
    _predict,
    _seed,
    development_partitions,
)
from humidb_research.sequence_models import bundle_from_split_document
from humidb_research.sequences import _sha256_file, load_sequence_bundle

# FLEXIBLE: CLI --arm selects from this prespecified list BEFORE training.
# Public arms match the manuscript. Duration is a shortcut control.
# Integrated acceleration is the final staged addition, NOT measured velocity.
ARMS = {
    "baseline": (False, False, False, False),
    "derivatives": (False, True, False, False),
    "duration_control": (False, False, False, True),
    "orientation_derivatives_integrals": (True, True, True, False),
    "derivatives_integrals": (False, True, True, False),
}
# No channel-removal experiments are part of this paper's context comparison.
DROPPED_CHANNELS: dict[str, tuple[str, ...]] = {}


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def now() -> str:
    return datetime.now(UTC).isoformat()


def inputs(extraction: Path) -> tuple[Any, pd.DataFrame]:
    bundle = load_sequence_bundle(extraction / "sequences")
    spec = bundle.spec
    if (spec.alignment, spec.resample_filter, spec.normalization, spec.length_policy) != (
        "shared_overlap",
        "antialias",
        "none",
        "duration_normalized",
    ):
        raise ValueError("Requires verified shared-overlap, anti-aliased raw-unit sequences")
    loaded = load_digit_features(extraction)
    if not loaded.checksum_verified or loaded.table.sample_id.duplicated().any():
        raise ValueError("Unverified or duplicated metadata")
    if set(loaded.table.sample_id) != set(bundle.sample_ids):
        raise ValueError("Metadata and tensor cohorts differ")
    table = loaded.table.set_index("sample_id").loc[list(bundle.sample_ids)].reset_index()
    for column, expected in (
        ("label", bundle.labels),
        ("subject_id", bundle.subject_ids),
        ("session_id", bundle.session_ids),
    ):
        if not np.array_equal(table[column].astype(str), np.asarray(expected).astype(str)):
            raise ValueError(f"Metadata row mismatch: {column}")
    splits = bundle_from_split_document(bundle, read(extraction / "subject_split.json"))
    if not np.array_equal(splits, table.split):
        raise ValueError("Metadata and frozen split disagree")
    development_partitions(bundle, splits, TransformerSpec())
    # Cross-check cached physical spans against all four independent audit rows.
    audit = pd.DataFrame(bundle.resampling_audit)
    span = pd.Series(bundle.durations_s, index=bundle.sample_ids)
    if len(audit) != 4 * len(table) or audit.duplicated(["sample_id", "sensor"]).any():
        raise ValueError("Incomplete resampling audit")
    if not np.allclose(
        audit.target_realized_hz.to_numpy(),
        (bundle.spec.length - 1) / audit.sample_id.map(span).to_numpy(),
        rtol=1e-6,
    ):
        raise ValueError("Physical durations disagree with resampling audit")
    return bundle, table


def phone_subset(bundle: Any, table: pd.DataFrame, parent: Path) -> tuple[Any, pd.DataFrame]:
    """Reuse exact frozen phone-model-disjoint assignments; never create a new split."""
    document = read(parent / "protocol.json")
    if _sha256_file(parent / "protocol.json") != read(parent / "protocol.sha256.json")["sha256"]:
        raise ValueError("Parent phone protocol changed")
    for filename, digest in document["input_sha256"].items():
        if _sha256_file(Path(filename)) != digest:
            raise ValueError(f"Parent phone input changed: {filename}")
    assignments = pd.read_csv(
        parent / "assignments.csv", dtype={"sample_id": str, "subject_id": str, "session_id": str}
    )
    return apply_phone_assignments(bundle, table, assignments)


def apply_phone_assignments(
    bundle: Any, table: pd.DataFrame, assignments: pd.DataFrame
) -> tuple[Any, pd.DataFrame]:
    """Validate identifiers, metadata and whole-phone/participant grouping before use."""
    protocol = "unseen_phone_unseen_subject"
    if assignments.sample_id.duplicated().any():
        raise ValueError("Duplicate phone-protocol samples")
    if not set(assignments.sample_id) <= set(table.sample_id):
        raise ValueError("Phone protocol contains unknown recordings")
    mask = table.sample_id.isin(assignments.sample_id).to_numpy()
    kept = table.loc[mask].copy().reset_index(drop=True)
    expected = assignments.set_index("sample_id").loc[kept.sample_id].reset_index()
    for column in ("subject_id", "session_id", "label"):
        if not np.array_equal(kept[column].astype(str), expected[column].astype(str)):
            raise ValueError(f"Phone-protocol metadata mismatch: {column}")
    phones = kept["device__model"].astype(str).str.strip().str.casefold()
    if not np.array_equal(phones, expected.phone_model):
        raise ValueError("Phone model metadata mismatch")
    kept["phone_model"] = phones
    kept["split"] = expected[protocol].to_numpy()
    if set(kept.split) != {"train", "validation", "test"}:
        raise ValueError("Incomplete phone split")
    for key in ("subject_id", "phone_model"):
        if kept.groupby(key).split.nunique().gt(1).any():
            raise ValueError(f"Phone protocol leaks {key} across splits")
    for _, part in kept.groupby("split"):
        if set(part.label) != set(range(10)):
            raise ValueError("Every phone split must contain all ten digits")
    return bundle.select(mask), kept


def prepare(args: argparse.Namespace) -> Path:
    spec = TransformerSpec(**read(args.config))
    if spec.contrastive != "none" or spec.augmented or spec.drop_channels:
        raise ValueError("This controlled runner requires supervised, unaugmented full inputs")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        raise ValueError("Use distinct nonnegative training seeds")
    phone_suite = getattr(args, "phone_suite", None)
    arms = args.arm or (
        ["baseline", "derivatives_integrals"]
        if phone_suite
        else ["baseline", "derivatives", "derivatives_integrals", "duration_control"]
    )
    if len(set(arms)) != len(arms) or "baseline" not in arms:
        raise ValueError("Use unique arms including baseline")
    extraction = args.features.resolve()
    bundle, table = inputs(extraction)
    if phone_suite:
        if Path(read(phone_suite / "protocol.json")["extraction"]).resolve() != extraction:
            raise ValueError("Use the same extraction as the parent phone protocol")
        bundle, table = phone_subset(bundle, table, phone_suite)
    suite = args.output_root / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-context")
    suite.mkdir(parents=True, exist_ok=False)
    # Capture orientation from sensor metadata, NEVER from touch or task labels.
    columns = [c for c in table if c.startswith("control__orientation_")]
    audit = {}
    for split, part in table.groupby("split"):
        audit[split] = {
            "recordings": len(part),
            "participants": int(part.subject_id.nunique()),
            "columns": {
                c: {str(k): int(v) for k, v in part[c].value_counts().items()} for c in columns
            },
        }
    if any(ARMS[arm][0] for arm in arms):
        write(suite / "orientation_audit.json", audit)
    extra_columns = ["phone_model"] if phone_suite else []
    assignments = table[
        ["sample_id", "subject_id", "session_id", "label", "split", *extra_columns]
    ].copy()
    assignments.to_csv(suite / "assignments.csv", index=False)
    if phone_suite:
        write(
            suite / "split_audit.json",
            {
                name: {
                    "recordings": len(part),
                    "participants": int(part.subject_id.nunique()),
                    "phone_models": int(part.phone_model.nunique()),
                    "phone_model_names": sorted(part.phone_model.unique()),
                }
                for name, part in table.groupby("split")
            },
        )
    snapshot = suite / "source_snapshot"
    snapshot.mkdir()
    for path in [Path(__file__), *Path("src/humidb_research").glob("*.py")]:
        shutil.copy2(path, snapshot / path.name)
    files = [
        args.config.resolve(),
        extraction / "features.csv",
        extraction / "subject_split.json",
        *[
            extraction / "sequences" / name
            for name in (
                "sequences.npz",
                "sequence_index.csv",
                "sequence_manifest.json",
                "resampling_audit.csv",
            )
        ],
        suite / "assignments.csv",
    ]
    config = {
        "created_at_utc": now(),
        "extraction": str(extraction),
        "model": asdict(spec),
        "seeds": args.seeds,
        "arms": arms,
        "dropped_channels": {
            arm: list(DROPPED_CHANNELS[arm]) for arm in arms if arm in DROPPED_CHANNELS
        },
        "shape": list(bundle.values.shape),
        "split_protocol": "original participant-disjoint; phone models may overlap",
        "epoch_rule": "fixed 31-epoch historical budget by default; no new stopping/selection",
        "derived_rule": "central differences of cached filtered waveform; dt=shared span/(T-1)",
        "integral_rule": "zero-origin device-frame trapezoidal lacc integral; not true velocity",
        "orientation_rule": "nacc first portrait/landscape; train-centered, bias-free FiLM",
        "duration_control": "log shared sensor-overlap duration; same FiLM context mechanism",
        "test_policy": "optional retrospective scoring only after ALL planned fits complete",
        "input_sha256": {str(p.resolve()): _sha256_file(p) for p in files},
        "source_sha256": {p.name: _sha256_file(p) for p in snapshot.iterdir()},
    }
    if phone_suite:
        config.update(
            phone_suite=str(phone_suite.resolve()),
            split_protocol=(
                "phone-model-disjoint AND participant-disjoint; fixed earlier assignment"
            ),
        )
        config["input_sha256"].update(
            {
                str(p.resolve()): _sha256_file(p)
                for p in (
                    phone_suite / "protocol.json",
                    phone_suite / "protocol.sha256.json",
                    phone_suite / "assignments.csv",
                    suite / "split_audit.json",
                )
            }
        )
    write(suite / "protocol.json", config)
    write(suite / "protocol.sha256.json", {"sha256": _sha256_file(suite / "protocol.json")})
    print(f"Prepared: {suite}", flush=True)
    return suite


def verified(suite: Path) -> dict[str, Any]:
    if _sha256_file(suite / "protocol.json") != read(suite / "protocol.sha256.json")["sha256"]:
        raise ValueError("Protocol changed")
    config = read(suite / "protocol.json")
    for name, digest in config["input_sha256"].items():
        if _sha256_file(Path(name)) != digest:
            raise ValueError(f"Input changed: {name}")
    for name, digest in config["source_sha256"].items():
        live = Path(__file__) if name == Path(__file__).name else Path("src/humidb_research") / name
        if _sha256_file(live) != digest:
            raise ValueError(f"Code changed since freezing: {name}; prepare a new suite")
    return config


def pack(bundle: Any, table: pd.DataFrame, arm: str) -> tuple[Any, tuple, tuple]:
    orientation, derivatives, integrated, duration = ARMS[arm]
    values, channels = derived_channels(
        bundle.values,
        bundle.channel_names,
        bundle.durations_s,
        derivatives=derivatives,
        integrated=integrated,
    )
    dropped = DROPPED_CHANNELS.get(arm, ())
    if dropped:
        missing = sorted(set(dropped) - set(channels))
        if missing:
            raise ValueError(f"Missing dropped channels: {missing}")
        keep = [i for i, name in enumerate(channels) if name not in dropped]
        values, channels = values[:, keep], tuple(channels[i] for i in keep)
    context, names = [], []
    if orientation:
        portrait = table["control__orientation_first__nacc"].to_numpy(dtype=np.float32)
        if not np.isin(portrait, [0, 1]).all():
            raise ValueError("Orientation must be portrait=1 or landscape=0")
        context.append(portrait)
        names.append("portrait")
    if duration:
        context.append(np.log(bundle.durations_s).astype(np.float32))
        names.append("log_overlap_duration_s")
    if context:
        constant = np.repeat(np.stack(context, axis=1)[:, :, None], bundle.spec.length, axis=2)
        values = np.concatenate([values, constant], axis=1)
    return values, channels, tuple(names)


def score(model: Any, x: Any, part: pd.DataFrame, spec: Any, device: Any, path: Path) -> dict:
    probability, _ = _predict(model, x, np.arange(len(part)), spec.batch_size, device)
    probability = probability.astype(np.float64)
    probability /= probability.sum(axis=1, keepdims=True)
    frame = part[["sample_id", "subject_id", "session_id", "label", "split"]].copy()
    if "phone_model" in part:
        frame["phone_model"] = part.phone_model.to_numpy()
    frame = frame.rename(columns={"label": "true_label"})
    frame["predicted_label"] = probability.argmax(axis=1)
    frame["correct"] = frame.true_label == frame.predicted_label
    for digit in range(10):
        frame[f"probability_{digit}"] = probability[:, digit]
    if path.exists():
        raise FileExistsError(path)
    frame.to_csv(path, index=False)
    return _classification_metrics(
        frame.true_label.to_numpy(),
        frame.predicted_label.to_numpy(),
        probability,
        frame.subject_id.to_numpy(),
        _sklearn_modules(),
    )


def run(suite: Path, device_name: str, *, test: bool, authorize: bool = False) -> None:
    if test and not authorize:
        raise ValueError("Pass --authorize-retrospective-test explicitly")
    config = verified(suite)
    jobs = [(arm, seed) for arm in config["arms"] for seed in config["seeds"]]
    if test and any(
        not (suite / f"{arm}-seed{seed}" / "metrics.json").exists() for arm, seed in jobs
    ):
        raise ValueError("Finish ALL frozen training runs before any test scoring")
    bundle, table = inputs(Path(config["extraction"]))
    if config.get("phone_suite"):
        bundle, table = phone_subset(bundle, table, Path(config["phone_suite"]))
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    for arm in config["arms"]:
        values, channels, context = pack(bundle, table, arm)
        # No test recordings reach the training tensor, optimizer or normalization.
        dev = np.flatnonzero(table.split.to_numpy() != "test")
        dev_table = table.iloc[dev].reset_index(drop=True)
        train = np.flatnonzero(dev_table.split.to_numpy() == "train")
        validation = np.flatnonzero(dev_table.split.to_numpy() == "validation")
        x = torch.from_numpy(values[dev].copy())
        y = torch.from_numpy(dev_table.label.to_numpy(dtype=np.int64))
        for seed in config["seeds"]:
            spec = replace(TransformerSpec(**config["model"]), seed=seed)
            torch.set_num_threads(spec.cpu_threads)
            directory = suite / f"{arm}-seed{seed}"
            if not test and (directory / "metrics.json").exists():
                saved = read(directory / "metrics.json")
                if _sha256_file(directory / "checkpoint.pt") != saved["checkpoint_sha256"]:
                    raise ValueError("Completed checkpoint changed")
                print(f"Verified completed run, skipping {directory.name}", flush=True)
                continue
            _seed(seed)
            model = ContextPatchEncoder(channels, bundle.spec.length, spec, context)
            if test:
                saved = read(directory / "metrics.json")
                if _sha256_file(directory / "checkpoint.pt") != saved["checkpoint_sha256"]:
                    raise ValueError("Checkpoint changed")
                target = directory / "retrospective_test"
                if (target / "metrics.json").exists():
                    continue
                checkpoint = torch.load(directory / "checkpoint.pt", weights_only=True)
                if json.loads(json.dumps(checkpoint["run_spec"])) != read(
                    directory / "run_spec.json"
                ):
                    raise ValueError("Checkpoint config mismatch")
                model.load_state_dict(checkpoint["state_dict"])
                model.to(device)
                old = pd.read_csv(directory / "validation_predictions.csv")
                probability, _ = _predict(model, x, validation, spec.batch_size, device)
                probability = probability.astype(np.float64)
                probability /= probability.sum(axis=1, keepdims=True)
                expected = old[[f"probability_{d}" for d in range(10)]].to_numpy()
                if not np.allclose(probability, expected, atol=1e-6, rtol=0):
                    raise ValueError("Validation reproduction failed; no test scored")
                target.mkdir(exist_ok=False)
                query = np.flatnonzero(table.split.to_numpy() == "test")
                write(
                    target / "opening.json",
                    {
                        "started_at_utc": now(),
                        "checkpoint_sha256": saved["checkpoint_sha256"],
                        "status": "retrospective; original final-test ledger unchanged",
                    },
                )
                result = score(
                    model,
                    torch.from_numpy(values[query].copy()),
                    table.iloc[query],
                    spec,
                    device,
                    target / "predictions.csv",
                )
                write(
                    target / "metrics.json",
                    {
                        "splits": {"test": result},
                        "completed_at_utc": now(),
                        "checkpoint_sha256": saved["checkpoint_sha256"],
                        "predictions_sha256": _sha256_file(target / "predictions.csv"),
                        "validation_reproduced": True,
                        "test_evaluated": True,
                    },
                )
                print(f"{arm} seed {seed}: test {result['accuracy']:.4%}", flush=True)
                continue
            directory.mkdir(exist_ok=False)
            run_spec = {
                "arm": arm,
                "model": asdict(spec),
                "channels": list(channels),
                "context_names": list(context),
                "length": bundle.spec.length,
                "protocol_sha256": _sha256_file(suite / "protocol.json"),
            }
            write(directory / "run_spec.json", run_spec)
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
                    # Match minibatch/dropout RNG across arms even if parameter counts differ.
                    _seed(seed)
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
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
                            "peak_gpu_bytes": torch.cuda.max_memory_allocated(device)
                            if device.type == "cuda"
                            else None,
                        },
                    )
                    logger.log("completed", validation_accuracy=result["accuracy"])
                    print(f"{arm} seed {seed}: validation {result['accuracy']:.4%}", flush=True)
            except (Exception, KeyboardInterrupt) as exc:
                write(directory / "failure.json", {"at_utc": now(), "error": repr(exc)})
                raise


def summarize(suite: Path) -> Path:
    import matplotlib.pyplot as plt

    from humidb_research.plotting import plot_confusion_matrices, publication_style

    config = verified(suite)
    report = suite / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-report")
    report.mkdir(exist_ok=False)
    rows = []
    for arm in config["arms"]:
        for seed in config["seeds"]:
            directory = suite / f"{arm}-seed{seed}"
            if not (directory / "metrics.json").exists():
                continue
            result = read(directory / "metrics.json")
            for split, path in (
                ("validation", directory / "metrics.json"),
                ("test", directory / "retrospective_test/metrics.json"),
            ):
                if not path.exists():
                    continue
                metrics = read(path)["splits"][split]
                rows.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "split": split,
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "fit_seconds": result["fit_seconds"],
                        "parameters": result["parameters"],
                        "completed_at_utc": read(path)["completed_at_utc"],
                    }
                )
                # Representative seed is frozen in advance, not the winning seed.
                if seed == config["seeds"][0] and arm in (
                    "baseline",
                    "derivatives",
                    "orientation_derivatives_integrals",
                    "derivatives_integrals",
                ):
                    plot_confusion_matrices(
                        metrics["confusion_matrix"],
                        list(map(str, range(10))),
                        report / "figures",
                        experiment=arm,
                        model="transformer",
                        sensor_set=("strictgrav",),
                        split=split,
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(report / "results.csv", index=False)
    aggregate = (
        frame.groupby(["arm", "split"], sort=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            fit_seconds_mean=("fit_seconds", "mean"),
            seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    aggregate.to_csv(report / "aggregate.csv", index=False)
    baseline = frame[frame.arm == "baseline"][["seed", "split", "accuracy"]]
    paired = frame.merge(baseline, on=["seed", "split"], suffixes=("", "_baseline"))
    paired["delta_accuracy_pp"] = 100 * (paired.accuracy - paired.accuracy_baseline)
    paired.to_csv(report / "paired_seed_deltas.csv", index=False)
    with plt.rc_context(publication_style()):
        fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
        for split, marker in (("validation", "o"), ("test", "s")):
            part = aggregate[aggregate.split == split].set_index("arm").reindex(config["arms"])
            if part.accuracy_mean.notna().any():
                ax.errorbar(
                    np.arange(len(part)) + (0.1 if split == "test" else -0.1),
                    part.accuracy_mean * 100,
                    yerr=part.accuracy_sd.fillna(0) * 100,
                    fmt=marker,
                    capsize=4,
                    label=split,
                )
        ax.set_xticks(
            np.arange(len(config["arms"])), [a.replace("_", "\n") for a in config["arms"]]
        )
        ax.set_ylabel("Accuracy (%), mean ± training-seed SD")
        ax.set_title(
            "Matched motion ablation; unseen phones and participants"
            if config.get("phone_suite")
            else "Matched feature/context ablation; fixed participant split"
        )
        ax.legend()
        fig.savefig(report / "accuracy.png", dpi=200, facecolor="white")
        fig.savefig(report / "accuracy.pdf", facecolor="white")
        plt.close(fig)
    lines = [
        "# Context and derived-motion ablation",
        "",
        f"Generated UTC: {now()}",
        "",
        "All runs use the same cohort/split and fixed epoch budget. Test rows, if present, "
        "are retrospective. SD measures training-seed variation, not population uncertainty.",
        "",
        "| Arm | Split | Seeds | Accuracy mean ± SD | Macro-F1 | Fit seconds |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in aggregate.itertuples():
        lines.append(
            f"| {row.arm} | {row.split} | {row.seeds} | "
            f"{row.accuracy_mean:.2%} ± {row.accuracy_sd * 100:.2f} pp | "
            f"{row.macro_f1_mean:.2%} | {row.fit_seconds_mean:.1f} |"
        )
    lines += [
        "",
        "![Accuracy](accuracy.png)",
        "",
        "See results.csv for every seed and timestamp; "
        "paired_seed_deltas.csv for baseline-matched comparisons.",
    ]
    (report / "results.md").write_text("\n".join(lines) + "\n")
    print(f"Report: {report}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--features", type=Path, required=True)
    prep.add_argument("--config", type=Path, required=True)
    prep.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    prep.add_argument("--arm", choices=list(ARMS), action="append")
    prep.add_argument(
        "--phone-suite",
        type=Path,
        help="Reuse a frozen phone-disjoint protocol; defaults to baseline + derivatives_integrals",
    )
    prep.add_argument(
        "--output-root", type=Path, default=Path("output/digit_motion_study/context_ablation")
    )
    for name in ("run", "test", "summarize"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--suite", type=Path, required=True)
        if name != "summarize":
            cmd.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
        if name == "test":
            cmd.add_argument("--authorize-retrospective-test", action="store_true")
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
