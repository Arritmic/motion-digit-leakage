#!/usr/bin/env python
"""Independently check saved protocol predictions and create comparison figures.

No training, inference, checkpoint selection or test-driven tuning occurs here.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from run_digit_protocol_comparison import (
    PROTOCOLS,
    SPLITS,
    UNSEEN_PHONE,
    audit_assignments,
    read_json,
    write_json,
)

from humidb_research.models import _classification_metrics, _sklearn_modules
from humidb_research.sequences import _sha256_file

TITLES = ("Seen phones, unseen people", "Mixed recordings (seen people/sessions)")


def summarize(suite: Path, phone_suite: Path | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = read_json(suite / "protocol.json")
    if _sha256_file(suite / "protocol.json") != read_json(suite / "protocol.sha256.json")["sha256"]:
        raise ValueError("Frozen protocol changed")
    for filename, expected in config["input_sha256"].items():
        if _sha256_file(Path(filename)) != expected:
            raise ValueError(f"Frozen input changed: {filename}")
    assignments = pd.read_csv(suite / "assignments.csv", dtype={"subject_id": str})
    audit = audit_assignments(assignments)
    roots = dict.fromkeys(PROTOCOLS, suite)
    protocols, titles = PROTOCOLS, TITLES
    if phone_suite is not None:
        phone_config = read_json(phone_suite / "protocol.json")
        if (
            _sha256_file(phone_suite / "protocol.json")
            != read_json(phone_suite / "protocol.sha256.json")["sha256"]
        ):
            raise ValueError("Phone protocol changed")
        if (
            Path(phone_config["parent_suite"]).resolve() != suite.resolve()
            or phone_config["model"] != config["model"]
        ):
            raise ValueError("Phone protocol does not extend this cohort and model recipe")
        for filename, expected in phone_config["input_sha256"].items():
            if _sha256_file(Path(filename)) != expected:
                raise ValueError(f"Phone frozen input changed: {filename}")
        extended = pd.read_csv(phone_suite / "assignments.csv", dtype={"subject_id": str})
        pd.testing.assert_frame_equal(assignments, extended[assignments.columns])
        assignments = extended
        audit = audit_assignments(assignments)
        roots[UNSEEN_PHONE] = phone_suite
        protocols = (UNSEEN_PHONE, *PROTOCOLS)
        titles = ("Unseen phones, unseen people", *TITLES)
    rows, results, tests = [], {}, {}
    for protocol in protocols:
        run = roots[protocol] / protocol
        result = read_json(run / "metrics.json")
        results[protocol] = result
        if _sha256_file(run / "checkpoint.pt") != result["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed")
        for split in SPLITS:
            path = run / f"{split}_predictions.csv"
            if _sha256_file(path) != result["predictions_sha256"][split]:
                raise ValueError("Predictions changed")
            predicted = pd.read_csv(path, dtype={"subject_id": str, "session_id": str})
            expected = assignments[assignments[protocol] == split].set_index("sample_id")
            if predicted.sample_id.duplicated().any() or set(expected.index) != set(
                predicted.sample_id
            ):
                raise ValueError("Predictions do not match the frozen recording assignment")
            expected = expected.loc[predicted.sample_id]
            for actual_column, expected_column in (
                ("true_label", "label"),
                ("subject_id", "subject_id"),
                ("phone_model", "phone_model"),
            ):
                np.testing.assert_array_equal(predicted[actual_column], expected[expected_column])
            probability = predicted[[f"probability_{d}" for d in range(10)]].to_numpy()
            probability /= probability.sum(axis=1, keepdims=True)
            metrics = _classification_metrics(
                predicted.true_label.to_numpy(),
                predicted.predicted_label.to_numpy(),
                probability,
                predicted.subject_id.to_numpy(),
                _sklearn_modules(),
            )
            for name in ("accuracy", "macro_f1", "balanced_accuracy", "top_3_accuracy"):
                np.testing.assert_allclose(metrics[name], result["splits"][split][name], atol=1e-12)
            np.testing.assert_array_equal(
                metrics["confusion_matrix"], result["splits"][split]["confusion_matrix"]
            )
            rows.append(
                {
                    "protocol": protocol,
                    "split": split,
                    **{
                        k: metrics[k]
                        for k in ("accuracy", "macro_f1", "balanced_accuracy", "top_3_accuracy")
                    },
                    **audit[protocol][split],
                    "fit_seconds": result["fit_seconds"],
                    "inference_seconds": result["inference_seconds"][split],
                    "epochs": result["epochs"],
                    "completed_at_utc": result["completed_at_utc"],
                }
            )
            if split == "test":
                tests[protocol] = predicted
    created = datetime.now(UTC)
    directory = suite / "reports" / created.strftime("%Y%m%dT%H%M%S%fZ")
    directory.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(directory / "results.csv", index=False)
    with plt.style.context("default"):
        fig, axes = plt.subplots(
            1,
            len(protocols),
            figsize=(6 * len(protocols), 5),
            layout="constrained",
            facecolor="white",
        )
        for ax, protocol, title in zip(axes, protocols, titles, strict=True):
            counts = np.asarray(results[protocol]["splits"]["test"]["confusion_matrix"])
            normalized = 100 * counts / counts.sum(axis=1, keepdims=True)
            im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=100)
            for i in range(10):
                for j in range(10):
                    ax.text(
                        j,
                        i,
                        f"{normalized[i, j]:.0f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if normalized[i, j] > 50 else "black",
                    )
            accuracy = results[protocol]["splits"]["test"]["accuracy"]
            ax.set(
                xticks=range(10),
                yticks=range(10),
                xlabel="Predicted digit",
                ylabel="True digit",
                title=f"{title}\nTest accuracy {accuracy:.2%}",
            )
            pd.DataFrame(counts).to_csv(
                directory / f"{protocol}_test_confusion_counts.csv", index=False
            )
        fig.colorbar(im, ax=axes, label="Recall within true digit (%)", shrink=0.8)
        for extension in ("png", "pdf"):
            fig.savefig(directory / f"test_confusions.{extension}", dpi=180, facecolor="white")
        plt.close(fig)
        fig, ax = plt.subplots(
            figsize=(5 * len(protocols), 5), layout="constrained", facecolor="white"
        )
        for offset, split, color in ((-0.17, "validation", "#348ABD"), (0.17, "test", "#E88935")):
            values = [100 * results[p]["splits"][split]["accuracy"] for p in protocols]
            ci = [
                next(
                    c
                    for c in results[p][
                        "phone_cluster_intervals" if p == UNSEEN_PHONE else "intervals"
                    ][split]
                    if c["metric"] == "accuracy"
                )
                for p in protocols
            ]
            errors = np.asarray(
                [
                    [v - 100 * c["lower"], 100 * c["upper"] - v]
                    for v, c in zip(values, ci, strict=True)
                ]
            ).T
            bars = ax.bar(
                np.arange(len(protocols)) + offset,
                values,
                0.34,
                label=split,
                color=color,
                yerr=errors,
                capsize=4,
            )
            ax.bar_label(bars, fmt="%.2f%%", padding=15)
        ax.set(
            xticks=range(len(protocols)),
            xticklabels=titles,
            ylabel="Accuracy (%)",
            ylim=(0, 100),
            title="Same cohort; phone-disjoint counts differ"
            if phone_suite
            else "Matched phone/digit counts; different participant overlap",
        )
        ax.axhline(10, color="gray", linestyle=":", label="10-class chance")
        ax.legend()
        for extension in ("png", "pdf"):
            fig.savefig(directory / f"protocol_accuracy.{extension}", dpi=180, facecolor="white")
        plt.close(fig)
    a, b = PROTOCOLS
    delta = 100 * (
        results[b]["splits"]["test"]["accuracy"] - results[a]["splits"]["test"]["accuracy"]
    )
    lines = [
        "# Matched phone-model / recording-mixing comparison",
        "",
        f"Generated {created.isoformat()} (UTC). Exploratory: not a new untouched final test.",
        "",
        "| Protocol | Train acc | Validation acc | Test acc | Test macro-F1 | "
        "Test top-3 | Fit seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for protocol, title in zip(protocols, titles, strict=True):
        r = results[protocol]
        s = r["splits"]
        lines.append(
            f"| {title} | {100 * s['train']['accuracy']:.2f} | "
            f"{100 * s['validation']['accuracy']:.2f} | "
            f"{100 * s['test']['accuracy']:.2f} | {100 * s['test']['macro_f1']:.2f} | "
            f"{100 * s['test']['top_3_accuracy']:.2f} | {r['fit_seconds']:.2f} |"
        )
    lines += [
        "",
        f"Mixed minus participant-disjoint test accuracy: **{delta:+.2f} percentage points**.",
        "",
        "The two seen-phone arms use the same eligible recordings and exact "
        "phone-model/digit/split counts. "
        "Test recordings differ; this is not a paired-recording comparison. The mixed model sees "
        "more distinct training people as well as sharing people/sessions with test. This does "
        "not isolate a causal phone effect or quantify pure memorization.",
        "",
        "No phone metadata enters the network. The original two protocols share phone models. "
        "The original 57.74% result uses a larger, different cohort/training set; do not compare "
        "its point estimate as a controlled ablation against these restricted-cohort scores.",
        "",
        "Error bars are 95% cluster-bootstrap intervals (2,000 resamples): phone models for "
        "the phone-disjoint arm, participants for the other arms. They are conditional on "
        "one fitted seed. In the mixed protocol they do not establish new-participant "
        "generalization; they also do not incorporate training-seed uncertainty.",
        "",
        "![Protocol accuracies](protocol_accuracy.png)",
        "",
        "![Test confusion matrices on a shared scale](test_confusions.png)",
        "",
        "[Machine-readable results](results.csv)",
        "",
        "## Timing and checkpoint provenance",
        "",
    ]
    if phone_suite is not None:
        lines += [
            "The added phone-disjoint arm uses the same eligible cohort and model recipe, "
            "but different recording counts and entirely different phone composition per "
            "split. It was added after the first two scores were known. No reruns or "
            "model selection used those scores. This is exploratory, not a causal estimate "
            "of the effect of phone familiarity. Per-split counts are in results.csv.",
            "",
        ]
    for protocol in protocols:
        r = results[protocol]
        lines += [
            f"- {protocol}: completed {r['completed_at_utc']}; "
            f"{r['epochs']} epochs, {r['parameters']:,} parameters; "
            f"checkpoint SHA256 `{r['checkpoint_sha256']}`."
        ]
    (directory / "comparison.md").write_text("\n".join(lines) + "\n")
    write_json(
        directory / "provenance.json",
        {
            "created_at_utc": created.isoformat(),
            "report_script_sha256": _sha256_file(Path(__file__)),
            "protocol_sha256": _sha256_file(suite / "protocol.json"),
            "prediction_checks": "hashes, cohort IDs, metadata association and metrics verified",
            "metric_sources": {p: _sha256_file(roots[p] / p / "metrics.json") for p in protocols},
            "phone_protocol_sha256": _sha256_file(phone_suite / "protocol.json")
            if phone_suite
            else None,
        },
    )
    print(directory)
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--phone-suite", type=Path, help="Optional additional phone-disjoint suite")
    arguments = parser.parse_args()
    summarize(arguments.suite, arguments.phone_suite)
