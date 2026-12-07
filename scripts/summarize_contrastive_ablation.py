"""Create readable figures and paired intervals from a completed contrastive study.

No model fitting, test scoring or silent cohort intersections. Individual seed
comparisons are exploratory and are not independent replications of the cohort.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from humidb_research.generalization import paired_subject_bootstrap
from humidb_research.sequences import _sha256_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    document = json.loads((args.study / "study.json").read_text())
    if document["status"] != "completed":
        parser.error("Study must be complete; partial attempts remain in their original logs")
    summary = pd.read_csv(args.study / "summary.csv")
    if summary.empty or summary.duplicated(["variant", "seed"]).any():
        parser.error("Empty or duplicate study arms")
    directory = args.study / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-analysis")
    directory.mkdir(parents=True, exist_ok=False)
    comparisons, intervals, sources = [], [], []
    frames = {}
    for row in summary.itertuples():
        run = Path(row.run)
        metric = json.loads((run / "metrics.json").read_text())
        bounds = next(i for i in metric["validation_intervals"] if i["metric"] == "accuracy")
        intervals.append(bounds)
        path = run / "predictions.csv"
        frame = pd.read_csv(path, dtype={"sample_id": str, "subject_id": str})
        frame = frame[frame.split == "validation"].sort_values("sample_id").reset_index(drop=True)
        if frame.empty or frame.sample_id.duplicated().any():
            parser.error("Empty or duplicate validation IDs")
        frames[row.variant, row.seed] = frame
        sources.append({"path": str(path.resolve()), "sha256": _sha256_file(path)})
    for seed in summary.seed.unique():
        variants = summary.loc[summary.seed == seed, "variant"].tolist()
        for right, left in combinations(variants, 2):
            if (left, seed) not in frames or (right, seed) not in frames:
                continue
            a, b = frames[left, seed], frames[right, seed]
            ids = ["sample_id", "subject_id", "true_label"]
            if not a[ids].equals(b[ids]):
                parser.error("Validation cohort/label mismatch; comparison refused")
            comparisons.append(
                {
                    "left": left,
                    "right": right,
                    "seed": int(seed),
                    "differences": [
                        paired_subject_bootstrap(
                            a, b, metric=metric, resamples=args.resamples, seed=2026
                        )
                        for metric in ("accuracy", "macro_f1")
                    ],
                }
            )
    result = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "test_evaluated": False,
        "sources": sources,
        "comparisons": comparisons,
        "caution": "Exploratory subject-bootstrap intervals, not selection-adjusted; "
        "pretraining has extra compute; evaluation is NOT device-disjoint.",
    }
    (directory / "comparisons.json").write_text(json.dumps(result, indent=2) + "\n")
    # These are POST-HOC diagnostics of predeclared pairs, never inputs to mining.
    # A mutual error counts a->b or b->a among ALL examples of either digit;
    # other-class errors are not hidden by renormalizing into a binary task.
    pair_rows = []
    for pair in document["config"].get("negative_pairs", []):
        a, b = map(int, pair.split(":"))
        for (variant, seed), frame in frames.items():
            subset = frame[frame.true_label.isin([a, b])]
            mutual = ((subset.true_label == a) & (subset.predicted_label == b)) | (
                (subset.true_label == b) & (subset.predicted_label == a)
            )
            pair_rows.append(
                {
                    "pair": pair,
                    "variant": variant,
                    "seed": int(seed),
                    "support": len(subset),
                    "mutual_errors": int(mutual.sum()),
                    "mutual_error_rate": float(mutual.mean()),
                    "ten_class_accuracy_on_pair": float(
                        (subset.true_label == subset.predicted_label).mean()
                    ),
                }
            )
    if pair_rows:
        pd.DataFrame(pair_rows).to_csv(directory / "pair_diagnostics.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.style.context("default"):
        figure, ax = plt.subplots(figsize=(9, 4), facecolor="white")
        accuracy = summary.accuracy.to_numpy() * 100
        errors = np.array(
            [
                [accuracy[i] - b["lower"] * 100, b["upper"] * 100 - accuracy[i]]
                for i, b in enumerate(intervals)
            ]
        ).T
        positions = np.arange(len(summary))
        ax.bar(positions, accuracy, color="#467ba6", yerr=errors, capsize=5)
        ax.set_xticks(positions, [f"{r.variant}\nseed {r.seed}" for r in summary.itertuples()])
        ax.axhline(10, linestyle="--", color="#a24d41", label="Uniform chance: 10%")
        ax.set(
            ylabel="Validation accuracy (%)",
            ylim=(0, 100),
            title="Aligned / filtered / raw-unit inputs; participant-bootstrap 95% intervals",
        )
        for pos, score in zip(positions, accuracy, strict=True):
            ax.text(pos, 2, f"{score:.2f}%", ha="center", color="white")
        ax.legend()
        figure.tight_layout()
        figure.savefig(directory / "accuracy_comparison.png", dpi=180, facecolor="white")
        plt.close(figure)
        if pair_rows:
            table = pd.DataFrame(pair_rows)
            table["arm"] = table.variant + " / " + table.seed.astype(str)
            figure, ax = plt.subplots(figsize=(10, 4), facecolor="white")
            (100 * table.pivot(index="pair", columns="arm", values="mutual_error_rate")).plot.bar(
                ax=ax, rot=0
            )
            ax.set(
                ylabel="Mutual digit errors / all pair examples (%)",
                title="User-declared digit pairs (validation diagnostic, not mining input)",
            )
            figure.tight_layout()
            figure.savefig(directory / "pair_confusions.png", dpi=180, facecolor="white")
            plt.close(figure)
    print(json.dumps(result, indent=2))
    print(f"analysis artifacts: {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
