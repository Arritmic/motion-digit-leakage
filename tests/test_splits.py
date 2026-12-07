import pytest

from humidb_research.splits import SplitError, make_session_holdout_split, make_subject_split


def test_subject_split_is_deterministic_disjoint_and_complete() -> None:
    subjects = [f"{index:03d}" for index in range(20)]

    first = make_subject_split(subjects, seed=11)
    second = make_subject_split(reversed(subjects), seed=11)

    assert first == second
    assert len(first.assignment()) == len(subjects)
    assert set(first.train).isdisjoint(first.validation)
    assert set(first.train).isdisjoint(first.test)
    assert set(first.validation).isdisjoint(first.test)


def test_smallest_valid_dataset_keeps_all_partitions_nonempty() -> None:
    split = make_subject_split(["001", "002", "003"])

    assert (len(split.train), len(split.validation), len(split.test)) == (1, 1, 1)


def test_duplicate_subjects_are_rejected() -> None:
    with pytest.raises(SplitError, match="duplicates"):
        make_subject_split(["001", "001", "002"])


def test_session_holdout_keeps_closed_set_cohort_and_disjoint_sessions() -> None:
    split = make_session_holdout_split(
        ["001", "002"],
        train_sessions=["Sesion1", "Sesion2", "Sesion3"],
        validation_sessions=["Sesion4"],
        test_sessions=["Sesion5"],
        dataset_subjects=3,
    )

    document = split.to_dict()
    assert document["cohort_subject_count"] == 2
    assert document["excluded_subject_count"] == 1
    assert document["test"] == ["Sesion5"]
