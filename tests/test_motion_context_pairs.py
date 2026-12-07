"""Paired uncertainty must preserve participant and training-seed pairing."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _module():
    definition = importlib.util.spec_from_file_location(
        "context_pairs", Path(__file__).parents[1] / "scripts/analyze_motion_context_pairs.py"
    )
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    return module


def test_identical_predictions_have_exact_zero_interval():
    interval = _module().paired_interval(
        np.zeros((6, 3)), np.array(["a"] * 4 + ["b"] * 2), resamples=500, seed=2
    )
    assert interval["delta_accuracy_pp"] == 0
    assert interval["lower_95_pp"] == interval["upper_95_pp"] == 0


def test_seeds_stay_paired_and_recordings_keep_micro_weighting():
    difference = np.array([[1.0, 0.0, -1.0]] * 4 + [[1.0, 1.0, 1.0]] * 2)
    subjects = np.array(["a"] * 4 + ["b"] * 2)
    result = _module().paired_interval(difference, subjects, resamples=1000, seed=3)
    assert result["delta_accuracy_pp"] == pytest.approx(100 / 3)
    assert result["lower_95_pp"] == 0
    assert result["upper_95_pp"] == 100
    assert result["participants"] == 2 and result["training_seeds"] == 3
    assert result == _module().paired_interval(difference, subjects, resamples=1000, seed=3)
