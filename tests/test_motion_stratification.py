"""Train-only cutoffs, physical weighting and matched removal checks."""

import importlib.util
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from humidb_research.motion_stratification import (
    assign_motion_groups,
    audit_assignments,
    fit_motion_rule,
    matched_random_keep,
    native_statistics,
)


def cohort():
    rng = np.random.default_rng(15)
    return pd.DataFrame(
        {
            "sample_id": [f"r{i}" for i in range(180)],
            "subject_id": [f"p{i // 30}" for i in range(180)],
            "session_id": [f"s{(i // 10) % 3}" for i in range(180)],
            "label": np.arange(180) % 10,
            "split": ["train"] * 60 + ["validation"] * 60 + ["test"] * 60,
            "phone_model": [f"phone{i // 30}" for i in range(180)],
            "lacc_dynamic_rms": rng.uniform(0.1, 10, 180),
            "gyro_rms": rng.uniform(0.1, 10, 180),
            "qa_uncertain": False,
        }
    )


def test_native_moments_weight_time_not_number_of_rows():
    # Irregular time: samples at 0, 1 and 10 seconds have unequal weights.
    x = np.array([[0, 0, 0], [1, 0, 0], [10, 0, 0]])
    result = native_statistics(np.array([0, 1000, 10000]), x)
    assert result["mean_x"] == pytest.approx(5)
    assert result["rms"] ** 2 == pytest.approx(45.5)
    assert result["dynamic_rms"] ** 2 == pytest.approx(20.5)
    assert result["qa_uncertain"]
    shifted = native_statistics(np.array([0, 1000, 10000]) + 1_600_000_000_000, x)
    assert shifted == result
    with pytest.raises(ValueError, match="non-increasing"):
        native_statistics(np.array([0, 0, 100]), x)


def test_constant_sensor_is_uncertain_not_a_low_motion_label():
    result = native_statistics(np.arange(100) * 5, np.zeros((100, 3)))
    assert result["qa_uncertain"] and result["constant_vector"]
    frame = cohort()
    rule = fit_motion_rule(frame)
    frame.loc[0, ["lacc_dynamic_rms", "gyro_rms"]] = 0
    frame.loc[0, "qa_uncertain"] = True
    assigned = assign_motion_groups(frame, rule)
    assert assigned.loc[0, "motion_group"] == "uncertain"
    assert assigned.loc[0, "keep_no_low"]


def test_motion_cutoffs_never_fit_validation_test_or_labels():
    frame = cohort()
    rule = fit_motion_rule(frame)
    altered = frame.copy()
    altered.loc[altered.split != "train", ["lacc_dynamic_rms", "gyro_rms"]] *= 1000
    altered["label"] = 9
    assert fit_motion_rule(altered) == rule
    result = assign_motion_groups(altered, rule)
    assert set(result.loc[result.split != "train", "motion_group"]) == {"high"}
    # No forced one-third removal on a test distribution that contains no low signals.
    assert result.loc[result.split == "test", "keep_no_low"].all()


def test_random_removal_exactly_matches_person_digit_split_counts():
    frame = cohort()
    frame = assign_motion_groups(frame, fit_motion_rule(frame))
    frame["keep_random_matched"] = matched_random_keep(frame, 2026)
    audit = audit_assignments(frame)
    assert len(audit) == 9
    np.testing.assert_array_equal(frame.keep_random_matched, matched_random_keep(frame, 2026))
    assert not np.array_equal(frame.keep_random_matched, frame.keep_no_low)
    broken = frame.copy()
    broken.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="leakage"):
        audit_assignments(broken)


def test_small_complete_workflow_and_test_gate(tmp_path, monkeypatch):
    from humidb_research.motion_transformer import TransformerSpec

    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    definition = importlib.util.spec_from_file_location(
        "motion_strata_runner", scripts / "run_digit_motion_strata.py"
    )
    runner = importlib.util.module_from_spec(definition)
    sys.modules[definition.name] = runner
    definition.loader.exec_module(runner)
    table = cohort()
    table = assign_motion_groups(table, fit_motion_rule(table))
    table["keep_random_matched"] = matched_random_keep(table, 2026)
    # Supply every motion proxy used by the report.
    for column in (
        "nacc_dynamic_rms",
        "duration_s",
        "lacc_effective_hz",
        "gyro_effective_hz",
        "horizontal_screen_proxy",
        "cached_lacc_rms",
        "cached_gyro_rms",
    ):
        table[column] = np.linspace(0.1, 1, len(table))
    table.to_csv(tmp_path / "assignments.csv", index=False)
    spec = TransformerSpec(width=8, heads=2, layers=1, epochs=1, batch_size=20, cpu_threads=1)
    config = {
        "arms": list(runner.ARMS),
        "seeds": [1, 2],
        "model": asdict(spec),
        "source_sha256": {},
        "bootstrap_resamples": 100,
        "bootstrap_seed": 2026,
    }
    runner.write(tmp_path / "protocol.json", config)
    values = np.random.default_rng(1).normal(size=(len(table), 3, 16)).astype(np.float32)
    bundle = SimpleNamespace(
        values=values,
        channel_names=("nacc__x", "lacc__x", "gyro__x"),
        spec=SimpleNamespace(length=16),
    )
    monkeypatch.setattr(runner, "verified", lambda _: config)
    monkeypatch.setattr(runner, "load_frozen", lambda *_: (bundle, table))
    with pytest.raises(ValueError, match="explicitly"):
        runner.run(tmp_path, "cpu", test=True)
    with pytest.raises(ValueError, match="ALL"):
        runner.run(tmp_path, "cpu", test=True, authorize=True)
    runner.run(tmp_path, "cpu", test=False)
    assert not list(tmp_path.glob("*/retrospective_test"))
    runner.run(tmp_path, "cpu", test=True, authorize=True)
    for arm in runner.ARMS:
        for seed in config["seeds"]:
            directory = tmp_path / f"{arm}-seed{seed}"
            assert runner.read(directory / "retrospective_test/metrics.json")[
                "validation_reproduced"
            ]
            train_ids = pd.read_csv(directory / "training_ids.csv").sample_id
            assert set(train_ids) <= set(table[table.split == "train"].sample_id)
            if arm == "no_low":
                assert not set(train_ids) & set(table[table.motion_group == "low"].sample_id)
    report = runner.summarize(tmp_path)
    results = pd.read_csv(report / "results.csv")
    assert len(results) == 3 * 2 * 2 * 6  # No uncertain examples in this synthetic cohort.
    assert (report / "paired_intervals.csv").exists()
