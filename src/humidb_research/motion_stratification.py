"""Motion-level proxies, not ground-truth phone-support labels.

All cutoffs are fitted on TRAINING recordings. Neither digit labels nor model
predictions enter the motion score. Native timestamp weighting avoids treating
the duration-normalized transformer grid as a fixed physical sampling rate.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

MOTION_COLUMNS = ("lacc_dynamic_rms", "gyro_rms")
GROUPS = ("low", "medium", "high", "uncertain")


def native_statistics(timestamps: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    """Trapezoidal time-weighted moments of native, deduplicated triaxial data.

    No learned filtering, interpolation to a fixed length, or per-record z-score.
    RMS units are the original sensor units. Constant signals are QA warnings, NOT
    automatically evidence for a table. Long gaps also make the proxy uncertain.
    """
    time = np.asarray(timestamps, dtype=np.float64) / 1000
    x = np.asarray(values, dtype=np.float64)
    if time.ndim != 1 or x.shape != (len(time), 3) or len(time) < 2:
        raise ValueError("Expected at least two triaxial samples")
    if not np.isfinite(time).all() or not np.isfinite(x).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Non-finite values or non-increasing time")
    # Subtraction before division prevents loss of relative-time precision.
    time = (np.asarray(timestamps, dtype=np.float64) - timestamps[0]) / 1000
    gaps = np.diff(time)
    weights = np.r_[gaps[0] / 2, (gaps[:-1] + gaps[1:]) / 2, gaps[-1] / 2]
    weights /= time[-1]
    mean = np.sum(x * weights[:, None], axis=0)
    centered = x - mean
    constant = bool(np.all(np.ptp(x, axis=0) == 0))
    return {
        "rms": float(np.sqrt(np.sum(np.sum(x**2, axis=1) * weights))),
        "dynamic_rms": float(np.sqrt(np.sum(np.sum(centered**2, axis=1) * weights))),
        "mean_x": float(mean[0]),
        "mean_y": float(mean[1]),
        "mean_z": float(mean[2]),
        "rows": len(time),
        "effective_hz": float((len(time) - 1) / time[-1]),
        "largest_gap_fraction": float(gaps.max() / time[-1]),
        "repeated_vector_fraction": float(np.mean(np.all(np.diff(x, axis=0) == 0, axis=1))),
        "constant_vector": constant,
        "qa_uncertain": bool(constant or len(time) < 8 or gaps.max() / time[-1] > 0.1),
    }


def rank_score(frame: pd.DataFrame, rule: dict[str, Any]) -> np.ndarray:
    """Maximum of two training empirical CDF ranks: low requires BOTH low."""
    ranks = []
    for column in MOTION_COLUMNS:
        reference = np.asarray(rule["sorted_training_values"][column], dtype=float)
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Motion magnitudes must be finite and nonnegative")
        ranks.append(np.searchsorted(reference, values, side="right") / len(reference))
    return cast(np.ndarray, np.max(ranks, axis=0))


def fit_motion_rule(frame: pd.DataFrame, low_fraction: float = 1 / 3) -> dict[str, Any]:
    """FLEXIBLE: freeze low_fraction BEFORE any outcome analysis.

    Default divides QA-valid training recordings into approximate thirds. These
    are RELATIVE motion categories; even the low third is not a calibrated desk
    detector. Apply the same empirical CDFs and cutoffs to unseen phone models.
    """
    if not 0 < low_fraction < 0.5:
        raise ValueError("low_fraction must be in (0, 0.5)")
    train = frame[(frame.split == "train") & ~frame.qa_uncertain]
    if len(train) < 10:
        raise ValueError("Too few QA-valid training recordings")
    rule: dict[str, Any] = {
        "fit_split": "train",
        "fit_recordings": len(train),
        "low_fraction": low_fraction,
        "score": "max(training_ECDF(lacc_dynamic_rms), training_ECDF(gyro_rms))",
        "sorted_training_values": {
            c: np.sort(train[c].to_numpy(dtype=float)).tolist() for c in MOTION_COLUMNS
        },
    }
    scores = rank_score(train, rule)
    rule["low_cutoff"], rule["high_cutoff"] = map(
        float, np.quantile(scores, [low_fraction, 1 - low_fraction])
    )
    if rule["low_cutoff"] >= rule["high_cutoff"]:
        raise ValueError("Degenerate training motion cutoffs")
    return rule


def assign_motion_groups(frame: pd.DataFrame, rule: dict[str, Any]) -> pd.DataFrame:
    result = frame.copy()
    score = rank_score(frame, rule)
    result["motion_score"] = score
    result["motion_group"] = np.where(
        score <= rule["low_cutoff"],
        "low",
        np.where(score <= rule["high_cutoff"], "medium", "high"),
    )
    result.loc[result.qa_uncertain, "motion_group"] = "uncertain"
    result["keep_no_low"] = result.motion_group != "low"
    return result


def matched_random_keep(frame: pd.DataFrame, seed: int) -> np.ndarray:
    """Match retained counts EXACTLY per split x participant x digit.

    This controls training size, digit balance and participant/phone composition.
    It randomly chooses sessions/recordings, ignoring their motion. The retained
    subsets intentionally overlap; independence would destroy the size match.
    """
    if frame.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs")
    ordered = frame.reset_index(drop=True)
    keep = np.zeros(len(ordered), dtype=bool)
    rng = np.random.default_rng(seed)
    for _, part in ordered.groupby(["split", "subject_id", "label"], sort=True):
        part = part.sort_values("sample_id")
        count = int(part.keep_no_low.sum())
        keep[rng.choice(part.index.to_numpy(), count, replace=False)] = True
    return keep


def audit_assignments(frame: pd.DataFrame) -> pd.DataFrame:
    """Never rebalance by moving a phone or a participant between partitions."""
    if frame.sample_id.duplicated().any() or set(frame.split) != {"train", "validation", "test"}:
        raise ValueError("Invalid cohort/splits")
    for key in ("subject_id", "phone_model"):
        if frame.groupby(key).split.nunique().gt(1).any():
            raise ValueError(f"Split leakage: {key}")
    rows = []
    for split, part in frame.groupby("split"):
        for name, selected in (
            ("all", part),
            ("no_low", part[part.keep_no_low]),
            ("random_matched", part[part.keep_random_matched]),
        ):
            if set(selected.label) != set(range(10)):
                raise ValueError(f"Missing digit in {split}/{name}")
            rows.append(
                {
                    "split": split,
                    "subset": name,
                    "recordings": len(selected),
                    "coverage": len(selected) / len(part),
                    "participants": selected.subject_id.nunique(),
                    "phone_models": selected.phone_model.nunique(),
                    **{f"digit_{d}": int((selected.label == d).sum()) for d in range(10)},
                }
            )
        keys = ["subject_id", "label"]
        a = part[part.keep_no_low].groupby(keys).size()
        b = part[part.keep_random_matched].groupby(keys).size()
        if not a.equals(b):
            raise ValueError("Random control does not match retained person/digit counts")
    return pd.DataFrame(rows)
