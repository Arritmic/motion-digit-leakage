from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from humidb_research.features import (
    DigitFeatureSample,
    FeatureCacheSpec,
    FeatureError,
    FeatureSelectionSpec,
    FeatureSpec,
    build_digit_feature_table,
    feature_catalog,
    feature_columns,
    get_or_create_feature_cache,
    select_feature_columns,
)
from humidb_research.signals import LoadedSignal


def _loaded_signal(path: Path, *, start_ms: int, phase: float) -> LoadedSignal:
    timestamps = np.arange(start_ms, start_ms + 1000, 20, dtype=np.int64)
    seconds = (timestamps - start_ms) / 1000.0
    frame = pd.DataFrame(
        {
            "timestamp_ms": timestamps,
            "orientation": np.ones(len(timestamps)),
            "x": np.sin(2 * np.pi * seconds + phase),
            "y": np.cos(2 * np.pi * seconds + phase),
            "z": seconds + phase,
        }
    )
    return LoadedSignal(
        frame=frame,
        path=path,
        raw_rows=len(frame),
        unique_timestamps=len(frame),
        duplicate_rows_removed=0,
        orientation_conflict_timestamps=0,
    )


def test_builds_separate_motion_and_leakage_control_columns(tmp_path: Path) -> None:
    samples = [
        DigitFeatureSample(
            sample_id=f"001-Sesion1-{digit}",
            subject_id="001",
            session_id="Sesion1",
            digit=digit,
            signals={
                "sensor_gyro.csv": _loaded_signal(
                    tmp_path / f"gyro-{digit}.csv",
                    start_ms=1_000_000 + digit * 2_000,
                    phase=float(digit),
                )
            },
            device_metadata={"model": "test-phone", "screenWidth": 1080},
        )
        for digit in range(3)
    ]
    spec = FeatureSpec(("sensor_gyro.csv",), representation="axes_and_magnitude")

    table = build_digit_feature_table(samples, spec)

    primary = feature_columns(table, "handcrafted", sensors=["sensor_gyro.csv"])
    chronology = feature_columns(table, "chronology")
    assert primary
    assert all(column.startswith("feature__gyro__") for column in primary)
    assert not set(primary) & set(chronology)
    assert table["control__chronology_rank"].tolist() == [0.0, 0.5, 1.0]
    assert "device__model" in feature_columns(table, "device_metadata")
    assert any("__magnitude__" in column for column in primary)


def test_magnitude_representation_omits_individual_axes(tmp_path: Path) -> None:
    sample = DigitFeatureSample(
        "sample",
        "001",
        "Sesion1",
        0,
        {"sensor_gyro.csv": _loaded_signal(tmp_path / "gyro.csv", start_ms=1_000, phase=0.0)},
    )
    table = build_digit_feature_table(
        [sample], FeatureSpec(("sensor_gyro.csv",), representation="magnitude")
    )

    primary = feature_columns(table, "handcrafted")
    assert primary
    assert all("__magnitude__" in column for column in primary)


def test_accepts_epoch_free_oracle_crop_with_separate_chronology_control() -> None:
    cropped = pd.DataFrame(
        {
            "time_ms": [-20, 0, 20, 40, 60],
            "orientation": [1, 1, 1, 1, 1],
            "x": [0.0, 0.2, 0.4, 0.2, 0.0],
            "y": [0.0, 0.1, 0.3, 0.1, 0.0],
            "z": [0.0, -0.1, -0.2, -0.1, 0.0],
        }
    )
    sample = DigitFeatureSample(
        "oracle-crop",
        "001",
        "Sesion1",
        4,
        {"sensor_gyro.csv": cropped},
        task_start_ms=1_566_000_000_000,
    )

    table = build_digit_feature_table([sample], FeatureSpec(("sensor_gyro.csv",)))

    assert table.loc[0, "control__start_ms"] == 1_566_000_000_000
    assert feature_columns(table, "handcrafted")
    assert all("timestamp" not in column for column in feature_columns(table, "handcrafted"))


def test_feature_cache_is_content_addressed_and_checksum_verified(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "subject_id": ["001", "002"],
            "session_id": ["Sesion1", "Sesion1"],
            "label": [0, 1],
            "feature__gyro__x__mean": [0.1, 0.2],
        }
    )
    spec = FeatureCacheSpec("inventory-sha", FeatureSpec(("sensor_gyro.csv",)))
    calls = 0

    def build() -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return table

    first = get_or_create_feature_cache(tmp_path / "cache", spec, build)
    second = get_or_create_feature_cache(tmp_path / "cache", spec, build)

    assert calls == 1
    assert first.hit is False
    assert second.hit is True
    assert first.key == second.key
    assert second.table["sample_id"].tolist() == ["a", "b"]
    assert second.table["subject_id"].tolist() == ["001", "002"]

    (second.directory / "features.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(FeatureError, match="checksum"):
        get_or_create_feature_cache(tmp_path / "cache", spec, build)


def test_feature_selection_uses_include_union_then_excludes() -> None:
    columns = (
        "feature__nacc__magnitude__mean",
        "feature__nacc__magnitude__rms",
        "feature__nacc__magnitude__spectral_entropy",
        "feature__nacc__x__mean",
    )
    selection = FeatureSelectionSpec(
        include=("feature__*__magnitude__*", "feature__*__x__mean"),
        exclude=("feature__*__*__spectral_*",),
    )

    assert select_feature_columns(columns, selection) == (
        "feature__nacc__magnitude__mean",
        "feature__nacc__magnitude__rms",
        "feature__nacc__x__mean",
    )


def test_feature_selection_rejects_unmatched_patterns_and_empty_result() -> None:
    columns = ("feature__nacc__x__mean",)
    with pytest.raises(FeatureError, match="matched no columns"):
        select_feature_columns(columns, FeatureSelectionSpec(include=("*__missing",)))
    with pytest.raises(FeatureError, match="removed every"):
        select_feature_columns(
            columns,
            FeatureSelectionSpec(exclude=("feature__*",)),
        )


def test_feature_catalog_parses_sensor_channel_and_statistic() -> None:
    table = pd.DataFrame(
        {
            "feature__gyro__magnitude__spectral_entropy": [0.1],
            "control__duration_s": [0.2],
            "device__model": ["phone"],
            "label": [0],
        }
    )

    catalog = feature_catalog(table).set_index("column")

    assert catalog.loc["feature__gyro__magnitude__spectral_entropy"].to_dict() == {
        "family": "feature",
        "sensor": "gyro",
        "channel": "magnitude",
        "statistic": "spectral_entropy",
    }
    assert catalog.loc["control__duration_s", "family"] == "control"
    assert catalog.loc["device__model", "family"] == "device"


def test_default_resampling_is_unchanged_by_the_filter_option() -> None:
    """The recorded pilot numbers must stay reproducible by default."""

    import numpy as np

    from humidb_research.features import FeatureSpec, _resample

    timestamps = np.arange(0, 1000, 5, dtype=np.int64)
    values = np.sin(np.linspace(0.0, 20.0, timestamps.size))
    assert FeatureSpec(sensors=("sensor_nacc.csv",)).resample_filter == "none"
    _, plain = _resample(timestamps, values, 50.0)
    _, explicit = _resample(timestamps, values, 50.0, "none")
    np.testing.assert_array_equal(plain, explicit)


def test_antialiased_resampling_suppresses_out_of_band_energy() -> None:
    import numpy as np

    from humidb_research.features import _resample

    timestamps = np.arange(0, 2000, 5, dtype=np.int64)
    seconds = timestamps / 1000.0
    tone = np.sin(2.0 * np.pi * 60.0 * seconds)
    _, plain = _resample(timestamps, tone, 25.0, "none")
    _, filtered = _resample(timestamps, tone, 25.0, "antialias")
    assert float(np.std(filtered)) < float(np.std(plain))


def test_unknown_resample_filter_is_rejected() -> None:
    import pytest

    from humidb_research.features import FeatureError, FeatureSpec

    with pytest.raises(FeatureError, match="Unknown resample_filter"):
        FeatureSpec(sensors=("sensor_nacc.csv",), resample_filter="lowpass")
