"""Deterministic group splits that keep each subject in exactly one partition."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any


class SplitError(ValueError):
    """Raised when a leakage-safe split cannot be constructed."""


@dataclass(frozen=True, slots=True)
class SubjectSplit:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    seed: int
    ratios: dict[str, float]

    def validate(self) -> None:
        partitions = {
            "train": set(self.train),
            "validation": set(self.validation),
            "test": set(self.test),
        }
        for name, values in partitions.items():
            sequence = getattr(self, name)
            if len(values) != len(sequence):
                raise SplitError(f"Duplicate subject ID within {name} split")
            if not values:
                raise SplitError(f"{name} split is empty")
        assert_disjoint_groups(partitions)

    def assignment(self) -> dict[str, str]:
        self.validate()
        return {
            subject: split_name
            for split_name in ("train", "validation", "test")
            for subject in getattr(self, split_name)
        }

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "strategy": "subject_holdout",
            "unit": "subject_id",
            **asdict(self),
        }


@dataclass(frozen=True, slots=True)
class SessionHoldoutSplit:
    """Closed-set cohort with disjoint enrolment/validation/probe sessions."""

    cohort_subjects: tuple[str, ...]
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    dataset_subjects: int

    def validate(self) -> None:
        if len(set(self.cohort_subjects)) != len(self.cohort_subjects):
            raise SplitError("Duplicate subject in session-holdout cohort")
        if not self.cohort_subjects:
            raise SplitError("Session-holdout cohort is empty")
        if len(self.cohort_subjects) > self.dataset_subjects:
            raise SplitError("Cohort cannot exceed the discovered dataset subjects")
        groups = {
            "train": set(self.train),
            "validation": set(self.validation),
            "test": set(self.test),
        }
        if any(not values for values in groups.values()):
            raise SplitError("Every session partition must be non-empty")
        if any(len(getattr(self, name)) != len(values) for name, values in groups.items()):
            raise SplitError("Duplicate session within a partition")
        assert_disjoint_groups(groups)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "strategy": "session_holdout",
            "unit": "session_id_within_subject",
            "cohort_subjects": list(self.cohort_subjects),
            "cohort_subject_count": len(self.cohort_subjects),
            "excluded_subject_count": self.dataset_subjects - len(self.cohort_subjects),
            "train": list(self.train),
            "validation": list(self.validation),
            "test": list(self.test),
        }


def make_subject_split(
    subject_ids: Iterable[str],
    *,
    train: float = 0.70,
    validation: float = 0.15,
    test: float = 0.15,
    seed: int = 2026,
) -> SubjectSplit:
    """Assign subjects by a stable seeded hash and approximate requested ratios.

    Stable hashing avoids dependence on input order or a library-specific random
    number generator. Adding subjects can move a boundary, so persist the
    resulting membership in the run manifest rather than regenerating it later.
    """

    ratios = {"train": float(train), "validation": float(validation), "test": float(test)}
    _validate_ratios(ratios)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise SplitError("seed must be non-negative")

    subjects = tuple(subject_ids)
    if any(not isinstance(subject, str) or not subject for subject in subjects):
        raise SplitError("Every subject ID must be a non-empty string")
    if len(set(subjects)) != len(subjects):
        raise SplitError("subject_ids contains duplicates")
    if len(subjects) < len(ratios):
        raise SplitError("At least three subjects are required for non-empty train/validation/test")

    ordered = tuple(sorted(subjects, key=lambda subject: _seeded_hash(subject, seed)))
    counts = _allocate_counts(len(ordered), ratios)
    train_end = counts["train"]
    validation_end = train_end + counts["validation"]
    result = SubjectSplit(
        train=tuple(sorted(ordered[:train_end])),
        validation=tuple(sorted(ordered[train_end:validation_end])),
        test=tuple(sorted(ordered[validation_end:])),
        seed=seed,
        ratios=ratios,
    )
    result.validate()
    return result


def make_session_holdout_split(
    cohort_subjects: Iterable[str],
    *,
    train_sessions: Iterable[str],
    validation_sessions: Iterable[str],
    test_sessions: Iterable[str],
    dataset_subjects: int,
) -> SessionHoldoutSplit:
    """Create a closed-set session protocol from an already-audited cohort."""

    result = SessionHoldoutSplit(
        cohort_subjects=tuple(sorted(cohort_subjects)),
        train=tuple(train_sessions),
        validation=tuple(validation_sessions),
        test=tuple(test_sessions),
        dataset_subjects=dataset_subjects,
    )
    result.validate()
    return result


def assert_disjoint_groups(groups: Mapping[str, set[str]]) -> None:
    """Fail with the overlapping IDs for any pair of named partitions."""

    names = tuple(groups)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            overlap = groups[left_name] & groups[right_name]
            if overlap:
                preview = ", ".join(sorted(overlap)[:5])
                raise SplitError(f"Group leakage between {left_name} and {right_name}: {preview}")


def _seeded_hash(subject: str, seed: int) -> bytes:
    payload = f"humidb-subject-split-v1\0{seed}\0{subject}".encode()
    return hashlib.sha256(payload).digest()


def _validate_ratios(ratios: Mapping[str, float]) -> None:
    if any(not math.isfinite(value) or value <= 0.0 for value in ratios.values()):
        raise SplitError("Split ratios must be finite and greater than zero")
    total = sum(ratios.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise SplitError(f"Split ratios must sum to 1.0, got {total:.12g}")


def _allocate_counts(size: int, ratios: Mapping[str, float]) -> dict[str, int]:
    raw = {name: size * ratio for name, ratio in ratios.items()}
    counts = {name: math.floor(value) for name, value in raw.items()}
    remainder = size - sum(counts.values())
    order = sorted(ratios, key=lambda name: (-(raw[name] - counts[name]), name))
    for name in order[:remainder]:
        counts[name] += 1

    # Small synthetic/debug datasets still receive all three partitions. Move a
    # subject from the most over-allocated viable donor when rounding made zero.
    for empty_name in (name for name, count in counts.items() if count == 0):
        donors = [name for name, count in counts.items() if count > 1]
        if not donors:
            raise SplitError("Not enough subjects to create non-empty partitions")
        donor = max(donors, key=lambda name: (counts[name] - raw[name], counts[name], name))
        counts[donor] -= 1
        counts[empty_name] = 1
    return counts
