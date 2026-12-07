#!/usr/bin/env python
"""Paired participant-cluster uncertainty for a completed context ablation.

Resample participants, keeping all recordings AND matched training-seed results
together. This interval conditions on the three trained seeds and the fixed
protocol; it is not uncertainty over new training seeds or phone splits.
No model fitting, checkpoint selection or additional test inference takes place.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from humidb_research.sequences import _sha256_file


def paired_interval(
    difference: np.ndarray, subjects: np.ndarray, *, resamples: int, seed: int
) -> dict:
    """Difference is [recording, matched training seed], in correctness units."""
    if difference.ndim != 2 or len(subjects) != len(difference):
        raise ValueError("Expected aligned recordings by seeds")
    if not np.isfinite(difference).all() or resamples < 100:
        raise ValueError("Invalid difference or too few resamples")
    unique, index = np.unique(subjects, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("At least two participants required")
    counts = np.bincount(index)
    totals = np.bincount(index, weights=difference.mean(axis=1))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(resamples, len(unique)))
    samples = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "delta_accuracy_pp": float(difference.mean() * 100),
        "lower_95_pp": float(np.quantile(samples, 0.025) * 100),
        "upper_95_pp": float(np.quantile(samples, 0.975) * 100),
        "participants": len(unique),
        "recordings": len(subjects),
        "training_seeds": difference.shape[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.add_argument(
        "--cluster-column",
        choices=["subject_id", "phone_model"],
        default="subject_id",
        help="Resample people or whole phone models",
    )
    args = parser.parse_args()
    config = json.loads((args.suite / "protocol.json").read_text())
    output = args.suite / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-paired-analysis")
    output.mkdir(exist_ok=False)
    rows, hashes, equivalence = [], {}, []
    for split in ("validation", "test"):
        predictions = {}
        for arm in config["arms"]:
            for seed in config["seeds"]:
                directory = args.suite / f"{arm}-seed{seed}"
                relative = (
                    "validation_predictions.csv"
                    if split == "validation"
                    else "retrospective_test/predictions.csv"
                )
                path = directory / relative
                if not path.exists():
                    continue
                digest = _sha256_file(path)
                metrics_path = (
                    directory / "metrics.json"
                    if split == "validation"
                    else directory / "retrospective_test/metrics.json"
                )
                if digest != json.loads(metrics_path.read_text())["predictions_sha256"]:
                    raise ValueError(f"Prediction checksum changed: {path}")
                frame = pd.read_csv(path, dtype={"subject_id": str, "sample_id": str})
                predictions[arm, seed] = frame
                hashes[str(path.resolve())] = digest
        if not predictions:
            continue
        if len(predictions) != len(config["arms"]) * len(config["seeds"]):
            raise ValueError(f"Incomplete {split} prediction suite")
        reference = predictions["baseline", config["seeds"][0]]
        if args.cluster_column not in reference:
            raise ValueError(f"Missing cluster column: {args.cluster_column}")
        for frame in predictions.values():
            for column in ("sample_id", "subject_id", "true_label", "split", args.cluster_column):
                if not np.array_equal(frame[column], reference[column]):
                    raise ValueError(f"Predictions not paired: {column}")
        for arm in config["arms"]:
            differences = []
            for seed in config["seeds"]:
                a, b = predictions[arm, seed], predictions["baseline", seed]
                differences.append(
                    (a.predicted_label == a.true_label).to_numpy().astype(float)
                    - (b.predicted_label == b.true_label).to_numpy().astype(float)
                )
            rows.append(
                {
                    "arm": arm,
                    "split": split,
                    **paired_interval(
                        np.stack(differences, axis=1),
                        reference[args.cluster_column].to_numpy(),
                        resamples=args.resamples,
                        seed=args.bootstrap_seed,
                    ),
                }
            )
        for left, right in (
            ("baseline", "orientation"),
            ("derivatives", "orientation_derivatives"),
        ):
            if left not in config["arms"] or right not in config["arms"]:
                continue
            for seed in config["seeds"]:
                a, b = predictions[left, seed], predictions[right, seed]
                cols = [f"probability_{d}" for d in range(10)]
                equivalence.append(
                    {
                        "split": split,
                        "seed": seed,
                        "left": left,
                        "right": right,
                        "different_predictions": int(
                            (a.predicted_label != b.predicted_label).sum()
                        ),
                        "max_probability_difference": float(
                            np.abs(a[cols].to_numpy() - b[cols].to_numpy()).max()
                        ),
                    }
                )
    result = pd.DataFrame(rows)
    result["cluster_column"] = args.cluster_column
    if args.cluster_column == "phone_model":
        result = result.rename(columns={"participants": "phone_models"})
    name = (
        "paired_phone_intervals.csv"
        if args.cluster_column == "phone_model"
        else ("paired_participant_intervals.csv")
    )
    result.to_csv(output / name, index=False)
    pd.DataFrame(equivalence).to_csv(output / "orientation_equivalence.csv", index=False)
    provenance = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "resamples": args.resamples,
        "bootstrap_seed": args.bootstrap_seed,
        "method": "paired cluster bootstrap of seed-mean correctness delta",
        "cluster_column": args.cluster_column,
        "interpretation": "conditional on trained seeds; exploratory, unadjusted intervals",
        "input_sha256": hashes,
        "source_sha256": _sha256_file(Path(__file__)),
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(result.to_string(index=False))
    print(f"Paired analysis: {output}")


if __name__ == "__main__":
    main()
