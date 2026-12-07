"""Training-only rate/gap audit and optional exact-cohort comparison.

This does not score models or inspect validation/test signal distributions.
Run after a v3 extraction; keep acquisition-gap sensitivity separate from a
fixed-Hz mitigation claim or a model tuned to these diagnostics.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from humidb_research.sequence_models import bundle_from_split_document
from humidb_research.sequences import _sha256_file, load_sequence_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--output-root", type=Path, default=Path("output/digit_motion_study/diagnostics")
    )
    args = parser.parse_args()
    bundle = load_sequence_bundle(args.features / "sequences")
    if not bundle.resampling_audit:
        parser.error("Need a v3 extraction with a verified resampling audit")
    split_path = args.features / "subject_split.json"
    split = bundle_from_split_document(bundle, json.loads(split_path.read_text()))
    reference = None
    if args.reference:
        old = load_sequence_bundle(args.reference / "sequences")
        reference = {
            "path": str(args.reference.resolve()),
            "sample_ids_equal": old.sample_ids == bundle.sample_ids,
            "subjects_equal": old.subject_ids == bundle.subject_ids,
            "labels_equal": bool(np.array_equal(old.labels, bundle.labels)),
            "split_document_equal": split_path.read_bytes()
            == (args.reference / "subject_split.json").read_bytes(),
        }
        if not all(value for key, value in reference.items() if key != "path"):
            parser.error("Reference cohort/split differs; do not silently compare changed cohorts")
    training_ids = np.array(bundle.sample_ids)[split == "train"]
    audit = pd.DataFrame(bundle.resampling_audit)
    audit = audit[audit.sample_id.isin(training_ids)].copy()
    duration = (audit.source_rows - 1) / audit.source_effective_hz
    audit["largest_gap_fraction"] = audit.maximum_gap_s / duration
    fractions = audit.groupby("sensor")[["filter_applied", "upsampling", "short_padding"]].mean()
    quantiles = audit[
        [
            "source_median_hz",
            "source_effective_hz",
            "uniform_realized_hz",
            "target_realized_hz",
            "timestamp_gap_cv",
            "maximum_gap_s",
            "largest_gap_fraction",
        ]
    ].quantile([0, 0.5, 0.95, 1])
    outliers = audit[audit.largest_gap_fraction > 0.1]
    result = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "test_evaluated": False,
        "distribution_partition": "train",
        "source": str(args.features.resolve()),
        "manifest_sha256": _sha256_file(args.features / "sequences/sequence_manifest.json"),
        "split_sha256": _sha256_file(split_path),
        "reference_cohort_check": reference,
        "training_samples": len(training_ids),
        "sensor_windows": len(audit),
        "fractions_by_sensor": fractions.to_dict("index"),
        "quantiles": quantiles.to_dict(),
        "windows_with_gap_over_10_percent": len(outliers),
        "strokes_with_gap_over_10_percent": int(outliers.sample_id.nunique()),
        "outlier_rule": "largest native timestamp gap > 10% of native cropped span; diagnostic "
        "only, NOT an exclusion applied to this study",
    }
    directory = args.output_root / (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-sequence-preprocessing"
    )
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    outliers.to_csv(directory / "training_gap_outliers.csv", index=False)
    fractions.to_csv(directory / "filter_fractions.csv")
    quantiles.to_csv(directory / "training_quantiles.csv")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.style.context("default"):
        figure, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor="white")
        bins = np.geomspace(1, 2000, 45)
        for name, label in (
            ("source_effective_hz", "Native effective"),
            ("target_realized_hz", "128-point output"),
        ):
            axes[0].hist(audit[name], bins=bins, histtype="step", linewidth=2, label=label)
        axes[0].set(
            xscale="log",
            xlabel="Hz",
            ylabel="Training sensor windows",
            title="Interpolation is not new measurement bandwidth",
        )
        axes[0].legend()
        axes[1].hist(audit.largest_gap_fraction, bins=50, color="#467ba6", log=True)
        axes[1].axvline(0.1, color="#a24d41", linestyle="--", label="Diagnostic threshold: 10%")
        axes[1].set(
            xlabel="Largest timestamp gap / native window span",
            ylabel="Training sensor windows (log scale)",
            title="Acquisition gaps remain",
        )
        axes[1].legend()
        figure.tight_layout()
        figure.savefig(directory / "training_rate_gap_audit.png", dpi=180, facecolor="white")
        plt.close(figure)
    print(json.dumps(result, indent=2))
    print(f"audit artifacts: {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
