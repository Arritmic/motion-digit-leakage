"""One frozen-checkpoint test opening, without fitting or model selection.

The opening ledger is exclusive: subsequent invocations must use the recorded
result, not try another model against this test. This is a local workflow guard,
not an access-control boundary. Failed openings retain their ledger for audit.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from humidb_research.experiments import EventLogger, _provenance
from humidb_research.generalization import subject_cluster_bootstrap
from humidb_research.models import _classification_metrics, _sklearn_modules
from humidb_research.motion_transformer import SensorPatchEncoder, TransformerSpec, _predict, _seed
from humidb_research.plotting import plot_confusion_matrices, plot_per_class_recall
from humidb_research.sequence_models import bundle_from_split_document
from humidb_research.sequences import _sha256_file, load_sequence_bundle


def _json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def evaluate_final_test(
    run: Path,
    *,
    expected_checkpoint_sha256: str,
    output_root: Path,
    authorize_test: bool = False,
    device_name: str = "cuda",
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 2026,
    retrospective: bool = False,
) -> Path:
    """Score ONLY the explicitly selected checkpoint; defaults do not open test.

    No model/feature/normalization/augmentation options: all are read from the
    checkpoint. Checkpoint hash must be supplied BEFORE seeing test predictions.
    Source training and validation artifacts remain untouched. Use a distinct
    temporary output_root for synthetic tests, never the real-study ledger.
    """
    if not authorize_test:
        raise ValueError("Explicit authorization is required to open the final test")
    if bootstrap_resamples < 100 or bootstrap_seed < 0:
        raise ValueError("Use at least 100 bootstrap resamples and a nonnegative seed")
    ledger = output_root / "test_opening.json"
    if ledger.exists():
        raise ValueError(f"Test opening already recorded in {ledger}; inspect that result")
    checkpoint_path = run / "checkpoint.pt"
    checkpoint_sha = _sha256_file(checkpoint_path)
    if checkpoint_sha != expected_checkpoint_sha256:
        raise ValueError("Checkpoint differs from the explicitly frozen SHA256")
    source_provenance = json.loads((run / "provenance.json").read_text())
    if source_provenance["status"] != "completed":
        raise ValueError("Source development run must be completed")
    if source_provenance["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError("Checkpoint hash does not match development provenance")
    # Only load trusted local artifacts; never unpickle arbitrary downloaded models.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    source_spec = json.loads((run / "run_spec.json").read_text())
    if json.dumps(config, sort_keys=True) != json.dumps(source_spec, sort_keys=True):
        raise ValueError("Checkpoint config differs from development run_spec")
    if config.get("test_evaluated") is not False:
        raise ValueError("Expected a development checkpoint with an unscored test")
    extraction = Path(config["source_extraction"])
    split_path = extraction / "subject_split.json"
    if _sha256_file(split_path) != config["subject_split_sha256"]:
        raise ValueError("Frozen subject split hash mismatch")
    manifest_path = extraction / "sequences/sequence_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest != config["source_manifest"]:
        raise ValueError("Frozen sequence manifest mismatch")
    bundle = load_sequence_bundle(extraction / "sequences")  # Verifies tensor/QA hashes.
    splits = bundle_from_split_document(bundle, json.loads(split_path.read_text()))
    subjects = np.asarray(bundle.subject_ids)
    for subject in np.unique(subjects):
        if len(set(splits[subjects == subject])) != 1:
            raise ValueError("Subject leakage across frozen partitions")
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Expected all three frozen partitions")
    channels = tuple(config["channels"])
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("Checkpoint channels must be nonempty and unique")
    keep = [bundle.channel_names.index(name) for name in channels]
    if bundle.spec.length != config["length"]:
        raise ValueError("Sequence length mismatch")
    validation = np.flatnonzero(splits == "validation")
    test = np.flatnonzero(splits == "test")
    if len(np.unique(subjects[test])) < 2 or set(bundle.labels[test]) != set(range(10)):
        raise ValueError("Test requires at least two participants and all ten digits")
    saved = pd.read_csv(run / "predictions.csv", dtype={"sample_id": str, "subject_id": str})
    if saved.sample_id.duplicated().any() or not set(saved.split) <= {"train", "validation"}:
        raise ValueError("Source predictions must contain unique development-only IDs")
    saved = saved[saved.split == "validation"].set_index("sample_id")
    validation_ids = np.asarray(bundle.sample_ids)[validation]
    if set(saved.index) != set(validation_ids):
        raise ValueError("Source validation cohort mismatch")
    saved = saved.loc[validation_ids]
    if not np.array_equal(saved.true_label, bundle.labels[validation]) or not np.array_equal(
        saved.subject_id, subjects[validation]
    ):
        raise ValueError("Source validation labels/participants mismatch")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    spec = TransformerSpec(**config["model"])
    torch.set_num_threads(spec.cpu_threads)
    _seed(spec.seed)  # Match development's deterministic cuDNN settings, not a new fit.
    model = SensorPatchEncoder(channels, config["length"], spec)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.requires_grad_(False)
    model.to(device)

    started = datetime.now(UTC)
    directory = output_root / (started.strftime("%Y%m%dT%H%M%S%fZ") + "-frozen-test")
    protocol = {
        "frozen_at_utc": started.isoformat(),
        "source_run": str(run.resolve()),
        "source_checkpoint_sha256": checkpoint_sha,
        "source_run_spec_sha256": _sha256_file(run / "run_spec.json"),
        "source_predictions_sha256": _sha256_file(run / "predictions.csv"),
        "source_manifest_sha256": _sha256_file(manifest_path),
        "source_config": config,
        "selected_epochs": checkpoint["selected_epochs"],
        "authorization": "User explicitly requested final test opening; CLI confirmed",
        "selection": (
            "Retrospective paper comparison; not a new confirmatory test"
            if retrospective
            else "One checkpoint selected by development accuracy before test opening"
        ),
        "retrospective": retrospective,
        "refit": False,
        "inference": "eval mode; float32; argmax; no augmentation, ensembling or calibration",
        "primary_metric": "accuracy",
        "secondary_metrics": ["macro_f1", "balanced_accuracy", "top_3_accuracy"],
        "bootstrap": {
            "unit": "participant",
            "resamples": bootstrap_resamples,
            "seed": bootstrap_seed,
            "confidence": 0.95,
        },
        "test_samples": len(test),
        "test_subjects": len(np.unique(subjects[test])),
        "device": device_name,
        "caution": "Subject-disjoint, not phone-model-disjoint; oracle touch boundaries, "
        "fixed digit order and remaining gap/aliasing limits. One training seed. "
        "After opening, this test must not be used for further confirmatory tuning.",
    }
    output_root.mkdir(parents=True, exist_ok=True)
    # Exclusive reservation BEFORE any test inference. Never overwrite the ledger
    # to hide another attempt; failed openings must be investigated explicitly.
    with ledger.open("x", encoding="utf-8") as stream:
        json.dump({"directory": str(directory.resolve()), "protocol": protocol}, stream, indent=2)
        stream.write("\n")
    directory.mkdir(exist_ok=False)
    _json(directory / "run_spec.json", protocol)
    provenance = _provenance(
        started_at=started.isoformat(),
        config_sha=hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
        feature_table_sha=manifest["sequences_sha256"],
        feature_cache_key=manifest["spec_key"],
    )
    provenance.update(
        status="running",
        test_evaluated=False,
        test_scoring_started=False,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda,
    )
    _json(directory / "provenance.json", provenance)
    try:
        snapshot = directory / "source_snapshot"
        snapshot.mkdir()
        for source in [*Path(__file__).parent.glob("*.py"), Path(sys.argv[0])]:
            if source.is_file():
                (snapshot / source.name).write_bytes(source.read_bytes())
        provenance["source_sha256"] = {p.name: _sha256_file(p) for p in snapshot.iterdir()}
        (directory / "checkpoint.pt").write_bytes(checkpoint_path.read_bytes())
        if _sha256_file(directory / "checkpoint.pt") != checkpoint_sha:
            raise ValueError("Frozen checkpoint changed during preparation")
        with EventLogger(directory / "events.jsonl") as logger:
            logger.log("protocol_frozen", protocol=protocol)
            # Prove the current inference code reproduces the selected model BEFORE
            # exposing any test prediction. Tolerances are fixed, never tuned on test.
            x = torch.from_numpy(bundle.values[validation][:, keep].copy())
            probability, _ = _predict(model, x, np.arange(len(x)), spec.batch_size, device)
            expected = saved[[f"probability_{i}" for i in range(10)]].to_numpy()
            np.testing.assert_array_equal(probability.argmax(1), saved.predicted_label)
            np.testing.assert_allclose(probability, expected, atol=1e-6, rtol=1e-6)
            check = {
                "samples": len(validation),
                "changed_labels": 0,
                "max_probability_error": float(np.abs(probability - expected).max()),
            }
            _json(directory / "validation_reproduction.json", check)
            logger.log("validation_reproduced", **check)
            provenance["test_scoring_started"] = True
            _json(directory / "provenance.json", provenance)
            logger.log(
                "test_scoring_started", samples=len(test), subjects=len(np.unique(subjects[test]))
            )
            x = torch.from_numpy(bundle.values[test][:, keep].copy())
            probability, _ = _predict(model, x, np.arange(len(x)), spec.batch_size, device)
            if not np.isfinite(probability).all() or not np.allclose(
                probability.sum(1), 1, atol=1e-6
            ):
                raise ValueError("Invalid test probabilities")
            provenance["test_evaluated"] = True
            frame = bundle.frame().iloc[test][["sample_id", "subject_id", "session_id", "label"]]
            frame = frame.rename(columns={"label": "true_label"}).copy()
            frame["split"] = "test"
            frame["predicted_label"] = probability.argmax(1)
            frame["correct"] = frame.true_label == frame.predicted_label
            frame["confidence"] = probability.max(1)
            for i in range(10):
                frame[f"probability_{i}"] = probability[:, i]
            frame.to_csv(directory / "predictions.csv", index=False)
            metrics = _classification_metrics(
                bundle.labels[test],
                probability.argmax(1),
                probability,
                subjects[test],
                _sklearn_modules(),
            )
            intervals = subject_cluster_bootstrap(
                frame, resamples=bootstrap_resamples, seed=bootstrap_seed
            )
            result = {
                "splits": {"test": metrics},
                "test_intervals": [i.to_dict() for i in intervals],
                "test_evaluated": True,
                "checkpoint_sha256": checkpoint_sha,
            }
            _json(directory / "metrics.json", result)
            frame.groupby("subject_id").agg(
                samples=("correct", "size"), accuracy=("correct", "mean")
            ).to_csv(directory / "participant_metrics.csv")
            pd.DataFrame(metrics["per_class"]).T.rename_axis("digit").to_csv(
                directory / "per_class_metrics.csv"
            )
            plot_confusion_matrices(
                metrics["confusion_matrix"],
                [str(i) for i in range(10)],
                directory / "figures",
                experiment="frozen-final-test",
                model="transformer",
                sensor_set=("strict-motion-plus-gravity",),
                split="test",
            )
            plot_per_class_recall(
                metrics["confusion_matrix"],
                [str(i) for i in range(10)],
                directory / "figures",
                experiment="frozen-final-test",
                model="transformer",
                sensor_set=("strict-motion-plus-gravity",),
                split="test",
            )
            logger.log(
                "test_evaluation_completed",
                accuracy=metrics["accuracy"],
                macro_f1=metrics["macro_f1"],
            )
        provenance.update(
            status="completed", predictions_sha256=_sha256_file(directory / "predictions.csv")
        )
    except (Exception, KeyboardInterrupt) as exc:
        provenance.update(status="failed", error=str(exc))
        raise
    finally:
        provenance["completed_at_utc"] = datetime.now(UTC).isoformat()
        _json(directory / "provenance.json", provenance)
    print(f"final-test artifacts: {directory}\ntest accuracy: {metrics['accuracy']:.4%}")
    return directory
