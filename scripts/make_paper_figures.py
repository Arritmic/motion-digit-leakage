#!/usr/bin/env python
"""Regenerate the three manuscript figures from saved experiment artifacts.

Every plotted value is read from files written by the experiments. Nothing is
retrained and no test inference is run. The script reads:

* one raw HuMIdb recording (touch trajectory and motion files) for Fig. 1,
* the aligned 14 x 128 tensor of that recording from the aligned extraction,
* the saved test predictions of the frozen P model,
* the saved test predictions of the three U baseline seeds (context suite),
* the results table of the motion-stratification report.

  python scripts/make_paper_figures.py --data-root "$DATA_ROOT" \
      --extraction "$ALIGNED" --final-test "$P_TEST" --phone-context "$U_CONTEXT" \
      --motion-report "$MOTION/<printed-report-directory>"
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# Set from the command line in main().
DATABASE = Path()
EXTRACTION = Path()
FINAL_TEST = Path()
UNSEEN_PHONE_SEEDS: list[Path] = []
MOTION_RESULTS = Path()
OUTPUT = Path()

# The manuscript example: a correctly classified test recording with a legible
# single stroke and a realistic posterior (0.846 for 5, residual mass on 3 and
# 7). It illustrates the observation model and is not a typical-accuracy example.
EXAMPLE = "077/Sesion3/FINGER_5"

SENSOR_COLOUR = {"nacc": "#0072B2", "lacc": "#56B4E9", "gyro": "#009E73", "grav": "#CC79A7"}
MAIN = "#0072B2"
REFERENCE = "#E69F00"
NEUTRAL = "#9A9A9A"
WARNING = "#D55E00"
INK = "#222222"

TEXT_WIDTH_IN = 7.0
COLUMN_WIDTH_IN = 3.39


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "lines.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(figure: plt.Figure, name: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
    figure.savefig(OUTPUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)
    print(f"wrote {OUTPUT / name}.pdf and .png")


# ---------------------------------------------------------------------------
# Raw data helpers
# ---------------------------------------------------------------------------


def read_sensor(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    frame = frame.iloc[:, : len(columns)]
    frame.columns = columns
    values = [name for name in columns if name not in ("ts", "orientation")]
    # Repeated timestamps are averaged, matching the extraction policy.
    return frame.groupby("ts", as_index=False)[values].mean()


def read_touch(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    frame = frame.iloc[:, :6]
    frame.columns = ["ts", "orientation", "x", "y", "pressure", "action"]
    return frame


def canvas_size(subject: str) -> tuple[float, float] | None:
    """Read the digit canvas size from info.json, which is key=value text."""

    path = DATABASE / subject / "info.json"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    found = {}
    for key in ("numberWidth", "numberHeight", "screenWidth", "screenHeight"):
        match = re.search(rf"{key}\W*[=:]\W*(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
        if match:
            found[key] = float(match.group(1))
    if "numberWidth" in found and "numberHeight" in found:
        return found["numberWidth"], found["numberHeight"]
    if "screenWidth" in found and "screenHeight" in found:
        return found["screenWidth"], found["screenHeight"]
    return None


def example_window() -> tuple[float, float]:
    qa = pd.read_csv(
        EXTRACTION / "qa.csv",
        usecols=["sample_id", "qa__stroke_start_ms", "qa__stroke_end_ms"],
        dtype={"sample_id": str},
    )
    row = qa.loc[qa.sample_id == EXAMPLE].iloc[0]
    return float(row.qa__stroke_start_ms), float(row.qa__stroke_end_ms)


def example_tensor() -> tuple[np.ndarray, list[str]]:
    index = pd.read_csv(EXTRACTION / "sequences" / "sequence_index.csv", dtype={"sample_id": str})
    position = int(index.index[index.sample_id == EXAMPLE][0])
    with np.load(EXTRACTION / "sequences" / "sequences.npz") as payload:
        values = payload["values"][position].astype(float)
    names = json.loads((EXTRACTION / "sequences" / "sequence_manifest.json").read_text())["channel_names"]
    return values, names


def example_probabilities() -> np.ndarray:
    predictions = pd.read_csv(FINAL_TEST / "predictions.csv", dtype={"sample_id": str})
    row = predictions.loc[predictions.sample_id == EXAMPLE].iloc[0]
    return row[[f"probability_{digit}" for digit in range(10)]].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Figure 1: observation model and evaluated pipeline
# ---------------------------------------------------------------------------


def figure_observation_pipeline() -> None:
    subject, session, task = EXAMPLE.split("/")
    digit = int(task.split("_")[1])
    base = DATABASE / subject / session / task
    touch = read_touch(base / f"f_{digit}_touch.csv")
    start_ms, end_ms = example_window()
    context_ms = 350.0

    sensors = {
        "nacc": read_sensor(base / "SENSORS" / "sensor_nacc.csv", ["ts", "orientation", "x", "y", "z"]),
        "lacc": read_sensor(base / "SENSORS" / "sensor_lacc.csv", ["ts", "orientation", "x", "y", "z"]),
        "gyro": read_sensor(base / "SENSORS" / "sensor_gyro.csv", ["ts", "orientation", "x", "y", "z"]),
        "grav": read_sensor(base / "SENSORS" / "sensor_grav.csv", ["ts", "orientation", "value"]),
    }
    tensor, names = example_tensor()
    probabilities = example_probabilities()

    width, height = TEXT_WIDTH_IN, 2.0
    figure = plt.figure(figsize=(width, height))

    def axes(left: float, bottom: float, w: float, h: float) -> plt.Axes:
        return figure.add_axes([left / width, bottom / height, w / width, h / height])

    title_y = 1.86 / height

    def title(left: float, w: float, text: str) -> None:
        figure.text((left + w / 2) / width, title_y, text, ha="center", va="bottom", fontsize=7.5)

    def arrow(x0: float, x1: float, y: float = 1.0, label: str | None = None, dashed: bool = False) -> None:
        patch = FancyArrowPatch(
            (x0 / width, y / height),
            (x1 / width, y / height),
            transform=figure.transFigure,
            arrowstyle="-|>",
            mutation_scale=7,
            linewidth=0.8,
            linestyle=(0, (2.5, 1.5)) if dashed else "solid",
            color="#555555",
        )
        figure.patches.append(patch)
        if label:
            figure.text((x0 + x1) / 2 / width, (y + 0.07) / height, label, ha="center", va="bottom", fontsize=5.5, color="#555555")

    # (a) Finger trajectory inside a phone outline ---------------------------------
    a_left, a_w = 0.02, 0.86
    ax = axes(a_left, 0.22, a_w, 1.56)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.08, 0.04), 0.84, 1.72, boxstyle="round,pad=0,rounding_size=0.09", linewidth=1.0, edgecolor=INK, facecolor="white"))
    ax.add_patch(FancyBboxPatch((0.14, 0.18), 0.72, 1.44, boxstyle="round,pad=0,rounding_size=0.02", linewidth=0.4, edgecolor="#bbbbbb", facecolor="#f7f7f7"))
    ax.plot([0.42, 0.58], [1.69, 1.69], color=INK, linewidth=1.0, solid_capstyle="round")
    size = canvas_size(subject)
    xs, ys = touch.x.to_numpy(float), touch.y.to_numpy(float)
    if size is None:
        span_x, span_y = xs.max() * 1.15, ys.max() * 1.15
    else:
        span_x, span_y = size
    scale = min(0.66 / span_x, 1.36 / span_y)
    offset_x = 0.5 - scale * span_x / 2
    offset_y = 0.90 + scale * span_y / 2
    px = offset_x + scale * xs
    py = offset_y - scale * ys
    ax.plot(px, py, color=INK, linewidth=1.6, solid_capstyle="round", solid_joinstyle="round")
    ax.plot(px[0], py[0], marker="o", markersize=2.8, color="#555555")
    ax.text(0.5, -0.06, "touch: label and\ntiming only", ha="center", va="top", fontsize=5.5, color="#555555")
    title(a_left, a_w, "(a) Private input")

    # (b) Raw motion around the touch-defined interval ------------------------------
    b_left, b_w = 1.18, 1.92
    rows = [("nacc", r"$\mathbf{a}$ (m/s$^2$)"), ("lacc", r"$\boldsymbol{\ell}$ (m/s$^2$)"), ("gyro", r"$\boldsymbol{\omega}$ (rad/s)"), ("grav", r"$g$ (m/s$^2$)")]
    row_h, gap, bottom0 = 0.335, 0.03, 0.30
    lightness = [1.0, 0.62, 0.35]
    for index, (key, label) in enumerate(rows):
        bottom = bottom0 + (len(rows) - 1 - index) * (row_h + gap)
        sub = axes(b_left, bottom, b_w, row_h)
        frame = sensors[key]
        mask = (frame.ts >= start_ms - context_ms) & (frame.ts <= end_ms + context_ms)
        frame = frame.loc[mask]
        seconds = (frame.ts.to_numpy(float) - start_ms) / 1000.0
        channels = ["value"] if key == "grav" else ["x", "y", "z"]
        for level, channel in zip(lightness, channels, strict=False):
            values = frame[channel].to_numpy(float)
            values = values - values.mean()
            colour = matplotlib.colors.to_rgb(SENSOR_COLOUR[key])
            mixed = tuple(level * c + (1 - level) * 1.0 for c in colour)
            sub.plot(seconds, values, color=mixed, linewidth=0.75)
        sub.axvspan(0.0, (end_ms - start_ms) / 1000.0, color="#e9e9e9", zorder=0, linewidth=0)
        sub.set_xlim(-context_ms / 1000.0, (end_ms - start_ms + context_ms) / 1000.0)
        low, high = sub.get_ylim()
        sub.set_ylim(low, high + 0.55 * (high - low))
        sub.set_yticks([])
        for spine in ("top", "right", "left"):
            sub.spines[spine].set_visible(False)
        sub.text(0.005, 1.0, label, transform=sub.transAxes, ha="left", va="top", fontsize=6, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9))
        if index < len(rows) - 1:
            sub.set_xticks([])
            sub.spines["bottom"].set_visible(False)
        else:
            sub.set_xlabel("Time from first finger contact (s)", labelpad=1)
    figure.text((b_left + b_w * 0.5) / width, (bottom0 + 4 * row_h + 3 * gap + 0.0) / height, "", fontsize=1)
    title(b_left, b_w, "(b) Motion channels")
    arrow(0.86, 1.14, y=1.05, label="window", dashed=True)

    # (c) Aligned conditioned input -----------------------------------------------
    c_left, c_w = 3.43, 1.18
    order = [
        "nacc__x", "nacc__y", "nacc__z", "nacc__magnitude",
        "lacc__x", "lacc__y", "lacc__z", "lacc__magnitude",
        "gyro__x", "gyro__y", "gyro__z", "gyro__magnitude",
        "grav__value", "grav__magnitude",
    ]
    matrix = np.stack([tensor[names.index(name)] for name in order])
    display = (matrix - matrix.mean(axis=1, keepdims=True)) / np.where(
        matrix.std(axis=1, keepdims=True) > 1e-9, matrix.std(axis=1, keepdims=True), 1.0
    )
    heat = axes(c_left, 0.30, c_w, 1.43)
    heat.imshow(display, aspect="auto", cmap="PuOr_r", vmin=-2.5, vmax=2.5, interpolation="nearest")
    for boundary in (3.5, 7.5, 11.5):
        heat.axhline(boundary, color="white", linewidth=1.0)
    heat.set_yticks([1.5, 5.5, 9.5, 12.5])
    heat.set_yticklabels([r"$\mathbf{a}$", r"$\boldsymbol{\ell}$", r"$\boldsymbol{\omega}$", r"$g$"])
    heat.set_xticks([0, 127])
    heat.set_xticklabels(["1", "128"])
    heat.set_xlabel("Aligned sample", labelpad=1)
    heat.tick_params(axis="y", length=0, pad=1.5)
    title(c_left, c_w, "(c) 14 \u00d7 128 input")
    arrow(3.12, 3.30)

    # (d) Evaluated classifier families -------------------------------------------
    d_left, d_w = 4.84, 1.30
    boxes = axes(d_left, 0.22, d_w, 1.56)
    boxes.set_xlim(0, 1)
    boxes.set_ylim(0, 1)
    boxes.axis("off")
    families = [
        ("Handcrafted features (406)", "RBF-SVM, random forest", "white", NEUTRAL),
        ("MiniRocket kernels (9,996)", "PCA to 256, RBF-SVM", "white", REFERENCE),
        ("Sensor patch transformer", "124 tokens, 108k parameters", "#dcebf7", MAIN),
    ]
    for position, (head, detail, face, edge) in enumerate(families):
        y = 0.745 - position * 0.305
        boxes.add_patch(FancyBboxPatch((0.02, y), 0.96, 0.24, boxstyle="round,pad=0,rounding_size=0.04", linewidth=0.9, edgecolor=edge, facecolor=face))
        boxes.text(0.5, y + 0.155, head, ha="center", va="center", fontsize=6.2)
        boxes.text(0.5, y + 0.065, detail, ha="center", va="center", fontsize=5.4, color="#444444")
    boxes.text(0.5, 0.0, "fitted on training participants only", ha="center", va="bottom", fontsize=5.2, style="italic", color="#555555")
    title(d_left, d_w, "(d) Classifiers")
    arrow(4.63, 4.82)

    # (e) Posterior of the frozen transformer --------------------------------------
    e_left, e_w = 6.36, 0.58
    bars = axes(e_left, 0.30, e_w, 1.43)
    predicted = int(np.argmax(probabilities))
    colours = [MAIN if digit_index == predicted else "#cfcfcf" for digit_index in range(10)]
    bars.barh(range(10), probabilities, color=colours, height=0.72)
    bars.set_ylim(9.6, -0.6)
    bars.set_yticks(range(10))
    bars.set_xlim(0, 1)
    bars.set_xticks([0, 1])
    bars.set_xlabel("Probability", labelpad=1)
    bars.tick_params(axis="y", length=0, pad=1.5)
    for spine in ("top", "right"):
        bars.spines[spine].set_visible(False)
    title(e_left, e_w, "(e) Prediction")
    arrow(6.15, 6.30)

    save(figure, "fig1_observation_pipeline")
    print(f"  example {EXAMPLE}: predicted {predicted} with p={probabilities[predicted]:.3f}, duration {(end_ms - start_ms) / 1000:.3f} s, canvas {size}")


# ---------------------------------------------------------------------------
# Figure 2: confusion matrices of the two principal results
# ---------------------------------------------------------------------------


def row_normalised_confusion(frame: pd.DataFrame) -> np.ndarray:
    counts = pd.crosstab(frame.true_label, frame.predicted_label).reindex(index=range(10), columns=range(10), fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0).to_numpy()


def figure_confusions() -> None:
    participant = pd.read_csv(FINAL_TEST / "predictions.csv", dtype={"subject_id": str})
    phone = pd.concat([pd.read_csv(path, dtype={"subject_id": str}) for path in UNSEEN_PHONE_SEEDS], ignore_index=True)
    panels = [
        ("(a) P: unseen participants", participant),
        ("(b) U: unseen participants and phones", phone),
    ]
    figure, axes_list = plt.subplots(1, 2, figsize=(COLUMN_WIDTH_IN, 1.78), gridspec_kw={"wspace": 0.16})
    image = None
    for ax, (label, frame) in zip(axes_list, panels, strict=True):
        matrix = row_normalised_confusion(frame)
        accuracy = float((frame.true_label == frame.predicted_label).mean() * 100)
        image = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=0.75)
        for i in range(10):
            for j in range(10):
                value = matrix[i, j]
                if i == j or value >= 0.10:
                    ax.text(j, i, f"{value * 100:.0f}", ha="center", va="center", fontsize=4.3, color="white" if value > 0.42 else INK)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.tick_params(length=0, pad=1.2, labelsize=5.2)
        ax.set_xlabel("Predicted digit", labelpad=1, fontsize=6)
        if ax is axes_list[0]:
            ax.set_ylabel("True digit", labelpad=1, fontsize=6)
        else:
            ax.set_yticklabels([])
        ax.set_title(f"{label}\naccuracy {accuracy:.1f}%", fontsize=6.2, pad=2.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)
        print(f"  {label}: n={len(frame)}, accuracy={accuracy:.2f}%")
    colourbar = figure.colorbar(image, ax=axes_list, fraction=0.025, pad=0.02)
    colourbar.ax.tick_params(labelsize=5, length=1.5, width=0.4)
    colourbar.outline.set_linewidth(0.4)
    colourbar.set_ticks([0, 0.25, 0.5, 0.75])
    colourbar.set_ticklabels(["0", "25", "50", "75"])
    colourbar.set_label("Share of true digit (%)", fontsize=5.2, labelpad=1.5)
    save(figure, "fig2_confusions")


# ---------------------------------------------------------------------------
# Figure 3: participant spread and motion-level analysis
# ---------------------------------------------------------------------------


def figure_participants_and_motion() -> None:
    participants = pd.read_csv(FINAL_TEST / "participant_metrics.csv", dtype={"subject_id": str})
    results = pd.read_csv(MOTION_RESULTS)
    test = results.loc[results.split == "test"].copy()
    test["accuracy"] = test["accuracy"] * 100

    figure, (left, right) = plt.subplots(
        1, 2, figsize=(COLUMN_WIDTH_IN, 1.40), gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.42}
    )

    # (a) Participant accuracy distribution on P.
    accuracy = participants.accuracy.to_numpy(float) * 100
    left.hist(accuracy, bins=np.arange(0, 105, 10), color="#9ecae1", edgecolor=MAIN, linewidth=0.5)
    left.axvline(10, color=WARNING, linestyle=(0, (2, 1.5)), linewidth=0.8)
    left.axvline(accuracy.mean(), color=MAIN, linewidth=0.9)
    left.text(11.5, left.get_ylim()[1] * 0.74, "chance", color=WARNING, fontsize=5.3, va="top", rotation=90)
    left.text(accuracy.mean() - 1.5, left.get_ylim()[1] * 0.97, f"mean {accuracy.mean():.1f}%", color=MAIN, fontsize=5.3, va="top", ha="right")
    left.set_xlim(0, 100)
    left.set_xlabel("Participant accuracy (%)", labelpad=1)
    left.set_ylabel("Participants", labelpad=1)
    left.set_title("(a) P: 75 test participants", fontsize=6.4, pad=2.5)
    for spine in ("top", "right"):
        left.spines[spine].set_visible(False)

    # (b) Motion groups for the all-data model, then retraining on the same retained set.
    def summary(arm: str, evaluation: str) -> tuple[float, float]:
        rows = test.loc[(test.arm == arm) & (test.evaluation == evaluation), "accuracy"]
        return float(rows.mean()), float(rows.std(ddof=1))

    groups = [("Low", "all", "low"), ("Medium", "all", "medium"), ("High", "all", "high")]
    positions = [0, 1, 2]
    for position, (_, arm, evaluation) in zip(positions, groups, strict=True):
        mean, sd = summary(arm, evaluation)
        right.bar(position, mean, width=0.62, color=MAIN, yerr=sd, error_kw={"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6})
    retained = [("all", MAIN, "all recordings"), ("no_low", REFERENCE, "low motion removed"), ("random_matched", NEUTRAL, "matched random removal")]
    for offset, (arm, colour, label) in enumerate(retained):
        mean, sd = summary(arm, "no_low")
        right.bar(3.85 + offset * 0.62, mean, width=0.56, color=colour, yerr=sd, label=label, error_kw={"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6})
        print(f"  retained test, train={arm}: {mean:.2f} +/- {sd:.2f}")
    for _, arm, evaluation in groups:
        mean, sd = summary(arm, evaluation)
        print(f"  motion {evaluation}: {mean:.2f} +/- {sd:.2f}")
    right.axvline(3.0, color="#cccccc", linewidth=0.5)
    right.set_xticks([0, 1, 2, 4.47])
    right.set_xticklabels(["Low", "Med.", "High", "Outside low\n64.7% of test"], fontsize=5.3)
    right.set_ylim(45, 77)
    right.set_ylabel("Test accuracy (%)", labelpad=1)
    right.set_title("(b) U: native motion level", fontsize=6.4, pad=2.5)
    right.legend(title="training data", title_fontsize=5.2, loc="upper right", frameon=False, fontsize=5.0, handlelength=0.9, borderaxespad=0.1, labelspacing=0.2)
    for spine in ("top", "right"):
        right.spines[spine].set_visible(False)
    right.tick_params(axis="x", length=0, pad=1.5)
    save(figure, "fig3_participants_motion")


def main() -> None:
    global DATABASE, EXTRACTION, FINAL_TEST, UNSEEN_PHONE_SEEDS, MOTION_RESULTS, OUTPUT, EXAMPLE

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="HuMIdb participant folders")
    parser.add_argument("--extraction", type=Path, required=True, help="aligned extraction")
    parser.add_argument("--final-test", type=Path, required=True, help="frozen P test directory")
    parser.add_argument("--phone-context", type=Path, required=True, help="U context-ablation suite")
    parser.add_argument("--motion-report", type=Path, required=True, help="motion-strata report")
    parser.add_argument("--example", default=EXAMPLE, help="recording shown in Fig. 1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--output", type=Path, default=Path("output/paper/figures"))
    parser.add_argument("--only", choices=["fig1", "fig2", "fig3"])
    args = parser.parse_args()
    DATABASE, EXTRACTION, FINAL_TEST, OUTPUT = args.data_root, args.extraction, args.final_test, args.output
    UNSEEN_PHONE_SEEDS = [
        args.phone_context / f"baseline-seed{seed}" / "retrospective_test" / "predictions.csv"
        for seed in args.seeds
    ]
    MOTION_RESULTS = args.motion_report / "results.csv"
    EXAMPLE = args.example

    configure_style()
    if args.only in (None, "fig1"):
        figure_observation_pipeline()
    if args.only in (None, "fig2"):
        figure_confusions()
    if args.only in (None, "fig3"):
        figure_participants_and_motion()


if __name__ == "__main__":
    main()
