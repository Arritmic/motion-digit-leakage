"""Recompute the descriptive statistics quoted in the manuscript text.

Reads saved artifacts only: no fitting, no inference and no new test opening.
Every input is optional, so each block can be recomputed as soon as the
corresponding experiment exists. Results are printed as JSON.

  python scripts/report_paper_statistics.py --extraction "$ALIGNED" \
      --extraction "$ACCEL" --extraction "$FIVE" --final-test "$P_TEST" \
      --motion-suite "$MOTION" --comparisons "$COMPARISONS"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

# Declared before training in configs/experiments/digit_hard_negatives_rtx2080.json.
CONFUSABLE_PAIRS = ((4, 9), (6, 8), (3, 6), (1, 7))
# |g_z| / |g| above this value marks a near-horizontal screen.
HORIZONTAL_THRESHOLD = 0.95


def extraction_statistics(extraction: Path) -> dict[str, Any]:
    """Cohort counts and, when both columns exist, the gravity/x-axis correlation."""
    summary = json.loads((extraction / "pipeline_summary.json").read_text())
    qa = pd.read_csv(extraction / "qa.csv", usecols=["subject_id"], dtype=str)
    result: dict[str, Any] = {
        "extraction": extraction.name,
        "participant_folders": int(qa.subject_id.nunique()),
        "digit_recordings": int(summary["indexed_recordings"]),
        "eligible_recordings": int(summary["included_recordings"]),
        "eligible_participants": int(summary["included_subjects"]),
        "exclusion_counts": summary.get("exclusion_counts", {}),
    }
    columns = ["device__model", "feature__grav__value__mean", "feature__nacc__x__mean"]
    header = pd.read_csv(extraction / "features.csv", nrows=0).columns
    available = [column for column in columns if column in header]
    features = pd.read_csv(extraction / "features.csv", usecols=available)
    if "device__model" in features:
        result["phone_models"] = int(features.device__model.nunique())
    if {"feature__grav__value__mean", "feature__nacc__x__mean"} <= set(features.columns):
        result["gravity_vs_nacc_x_mean_correlation"] = float(
            features.feature__grav__value__mean.corr(features.feature__nacc__x__mean)
        )
    return result


def final_test_statistics(directory: Path) -> dict[str, Any]:
    """Participant and session spread of the frozen P test predictions."""
    predictions = pd.read_csv(directory / "predictions.csv", dtype={"subject_id": str})
    correct = predictions.true_label == predictions.predicted_label
    participants = correct.groupby(predictions.subject_id).mean() * 100
    sessions = correct.groupby(predictions.session_id).mean() * 100
    return {
        "recordings": len(predictions),
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean() * 100),
        "participants": len(participants),
        "participants_above_20_percent": int((participants > 20).sum()),
        "participants_at_least_50_percent": float((participants >= 50).mean() * 100),
        "session_accuracy": {name: float(value) for name, value in sessions.items()},
        "confusable_pair_errors": pair_errors(predictions),
    }


def motion_statistics(suite: Path) -> dict[str, Any]:
    """Low-motion diagnostics on the U test split with train-defined groups."""
    table = pd.read_csv(suite / "assignments.csv", dtype={"subject_id": str})
    test = table[table.split == "test"]
    low = test[test.motion_group == "low"]
    medians = test.groupby("motion_group")[["gyro_rms", "duration_s"]].median()
    return {
        "test_recordings": len(test),
        "test_outside_low_percent": float((test.motion_group != "low").mean() * 100),
        "low_median_gyro_rms_rad_s": float(medians.loc["low", "gyro_rms"]),
        "low_near_horizontal_percent": float(
            (low.horizontal_screen_proxy >= HORIZONTAL_THRESHOLD).mean() * 100
        ),
        "median_duration_s": {name: float(value) for name, value in medians.duration_s.items()},
    }


def pair_errors(predictions: pd.DataFrame) -> int:
    """Mutual errors a->b or b->a summed over the declared confusable pairs."""
    truth, predicted = predictions.true_label, predictions.predicted_label
    return int(
        sum(
            (((truth == a) & (predicted == b)) | ((truth == b) & (predicted == a))).sum()
            for a, b in CONFUSABLE_PAIRS
        )
    )


def comparison_statistics(directory: Path) -> list[dict[str, Any]]:
    """Test accuracy and pair errors for each checkpoint of a comparison set."""
    rows = []
    for record in pd.read_csv(directory / "evaluations.csv").to_dict("records"):
        predictions = pd.read_csv(Path(record["evaluation"]) / "predictions.csv")
        if "split" in predictions:
            predictions = predictions[predictions.split == "test"]
        rows.append(
            {
                "variant": record["variant"],
                "accuracy": float((predictions.true_label == predictions.predicted_label).mean() * 100),
                "confusable_pair_errors": pair_errors(predictions),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extraction", type=Path, action="append", default=[])
    parser.add_argument("--final-test", type=Path, help="frozen P test directory")
    parser.add_argument("--motion-suite", type=Path, help="motion-stratification suite")
    parser.add_argument("--comparisons", type=Path, help="evaluate_paper_comparisons.py output")
    args = parser.parse_args()
    if not (args.extraction or args.final_test or args.motion_suite or args.comparisons):
        parser.error("Give at least one saved artifact")
    report: dict[str, Any] = {}
    if args.extraction:
        report["extractions"] = [extraction_statistics(path) for path in args.extraction]
    if args.final_test:
        report["final_test"] = final_test_statistics(args.final_test)
    if args.motion_suite:
        report["motion"] = motion_statistics(args.motion_suite)
    if args.comparisons:
        report["comparisons"] = comparison_statistics(args.comparisons)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
