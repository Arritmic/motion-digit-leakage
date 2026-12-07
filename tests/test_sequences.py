"""Tests for the raw-sequence tensor used by DTW and MiniRocket."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from humidb_research.features import DigitFeatureSample
from humidb_research.sequences import (
    SequenceError,
    SequenceSpec,
    antialiased_duration_grid,
    build_sequence_bundle,
    decimate_to_rate,
    load_sequence_bundle,
    sequence_channel_names,
    summarize_bundle,
    write_sequence_bundle,
)

SENSOR = "sensor_nacc.csv"


def _window(rows: int, *, hz: float = 200.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    step = 1000.0 / hz
    return pd.DataFrame(
        {
            "time_ms": np.round(np.arange(rows) * step).astype(np.int64),
            "x": rng.normal(size=rows),
            "y": rng.normal(size=rows),
            "z": rng.normal(size=rows),
            "orientation": np.ones(rows, dtype=int),
        }
    )


def _sample(sample_id: str, subject: str, digit: int, *, rows: int = 400) -> DigitFeatureSample:
    return DigitFeatureSample(
        sample_id=sample_id,
        subject_id=subject,
        session_id="Sesion1",
        digit=digit,
        signals={SENSOR: _window(rows, seed=digit)},
    )


def _bundle(spec: SequenceSpec | None = None) -> tuple[SequenceSpec, object]:
    spec = spec or SequenceSpec(sensors=(SENSOR,), length=32)
    samples = [
        _sample(f"{index:03d}/Sesion1/FINGER_{index % 10}", f"{index:03d}", index % 10)
        for index in range(10)
    ]
    return spec, build_sequence_bundle(samples, spec)


def test_bundle_shape_and_channels() -> None:
    spec, bundle = _bundle()
    assert bundle.values.shape == (10, 4, 32)
    assert bundle.channel_names == ("nacc__magnitude", "nacc__x", "nacc__y", "nacc__z")
    assert bundle.values.dtype == np.float32
    assert set(bundle.subject_ids) == {f"{index:03d}" for index in range(10)}
    assert sequence_channel_names((SENSOR,), spec.representation) == bundle.channel_names


def test_duration_normalized_removes_duration() -> None:
    """Two strokes of very different length must land on the same grid."""

    spec = SequenceSpec(sensors=(SENSOR,), length=32, length_policy="duration_normalized")
    short = _sample("a/Sesion1/FINGER_1", "a", 1, rows=80)
    long = _sample("b/Sesion1/FINGER_1", "b", 1, rows=900)
    bundle = build_sequence_bundle([short, long], spec)
    assert bundle.values.shape == (2, 4, 32)
    # Real durations are retained for the duration control, not for the tensor.
    assert bundle.durations_s[1] > bundle.durations_s[0] * 5


def test_resample_pad_preserves_timing_and_holds_final_value() -> None:
    spec = SequenceSpec(
        sensors=(SENSOR,),
        length=64,
        length_policy="resample_pad",
        resample_hz=50.0,
        normalization="none",
    )
    # 200 rows at 200 Hz is 1.0 s, which is 51 samples at 50 Hz: padding applies.
    bundle = build_sequence_bundle([_sample("a/Sesion1/FINGER_0", "a", 0, rows=200)], spec)
    trace = bundle.values[0, 1]
    assert trace.shape == (64,)
    assert np.allclose(trace[51:], trace[50], atol=1e-5)


def test_per_sample_zscore_standardizes_the_window() -> None:
    spec = SequenceSpec(sensors=(SENSOR,), length=32, normalization="per_sample_zscore")
    _, bundle = _bundle(spec)
    assert np.allclose(bundle.values[0].mean(), 0.0, atol=1e-5)
    assert np.allclose(bundle.values[0].std(), 1.0, atol=1e-4)


def test_per_channel_zscore_standardizes_each_channel() -> None:
    spec = SequenceSpec(sensors=(SENSOR,), length=32, normalization="per_channel_zscore")
    _, bundle = _bundle(spec)
    assert np.allclose(bundle.values[0].mean(axis=1), 0.0, atol=1e-5)


def test_missing_sensor_is_rejected() -> None:
    spec = SequenceSpec(sensors=(SENSOR, "sensor_gyro.csv"), length=16)
    with pytest.raises(SequenceError, match="missing required sensor"):
        build_sequence_bundle([_sample("a/Sesion1/FINGER_0", "a", 0)], spec)


def test_select_preserves_alignment() -> None:
    _, bundle = _bundle()
    mask = np.zeros(10, dtype=bool)
    mask[[1, 4, 7]] = True
    subset = bundle.select(mask)
    assert subset.values.shape[0] == 3
    assert subset.sample_ids == tuple(bundle.sample_ids[i] for i in (1, 4, 7))
    assert np.array_equal(subset.labels, bundle.labels[[1, 4, 7]])


def test_round_trip_through_disk(tmp_path) -> None:
    _, bundle = _bundle()
    manifest = write_sequence_bundle(tmp_path / "sequences", bundle)
    assert manifest["sample_count"] == 10
    restored = load_sequence_bundle(tmp_path / "sequences")
    assert np.array_equal(restored.values, bundle.values)
    assert restored.sample_ids == bundle.sample_ids
    assert restored.channel_names == bundle.channel_names
    assert restored.spec == bundle.spec


def test_write_refuses_to_overwrite(tmp_path) -> None:
    _, bundle = _bundle()
    write_sequence_bundle(tmp_path / "sequences", bundle)
    with pytest.raises(SequenceError, match="Refusing to overwrite"):
        write_sequence_bundle(tmp_path / "sequences", bundle)


def test_corrupted_tensor_is_detected(tmp_path) -> None:
    _, bundle = _bundle()
    directory = tmp_path / "sequences"
    write_sequence_bundle(directory, bundle)
    (directory / "sequences.npz").write_bytes(b"not an npz file")
    with pytest.raises(SequenceError, match="checksum mismatch"):
        load_sequence_bundle(directory)


def test_corrupted_subject_index_is_detected(tmp_path) -> None:
    _, bundle = _bundle()
    write_sequence_bundle(tmp_path, bundle)
    path = tmp_path / "sequence_index.csv"
    path.write_text(path.read_text().replace("000", "bad-subject"))
    with pytest.raises(SequenceError, match=r"index\.csv checksum"):
        load_sequence_bundle(tmp_path)


def test_shared_timeline_keeps_sensors_aligned() -> None:
    # Both sensors measure x=t, but one begins later. Independent stretching
    # makes them disagree; a shared physical grid must make them identical.
    early = pd.DataFrame({"time_ms": [0, 10, 20, 30, 40], "x": [0, 1, 2, 3, 4]})
    late = pd.DataFrame({"time_ms": [10, 20, 30, 40, 50], "x": [1, 2, 3, 4, 5]})
    sample = DigitFeatureSample("a", "s", "Sesion1", 1, {SENSOR: early, "sensor_gyro.csv": late})
    spec = SequenceSpec(
        sensors=(SENSOR, "sensor_gyro.csv"),
        representation="axes",
        length=8,
        normalization="none",
        alignment="shared_overlap",
    )
    bundle = build_sequence_bundle([sample], spec)
    np.testing.assert_allclose(bundle.values[0, 0], bundle.values[0, 1])
    assert bundle.durations_s[0] == pytest.approx(0.03)
    assert spec.document()["builder_version"] == "sequence-v2-aligned"


def test_legacy_spec_keeps_original_fingerprint() -> None:
    assert "alignment" not in SequenceSpec(sensors=(SENSOR,)).document()
    assert "resample_filter" not in SequenceSpec(sensors=(SENSOR,)).document()


def test_v3_filter_attenuates_alias_and_records_realized_rate():
    seconds = np.arange(401, dtype=float) / 200
    target = np.linspace(0, 2, 51)
    tone = np.sin(2 * np.pi * 40 * seconds)
    filtered, facts = antialiased_duration_grid(seconds, tone[None], target)
    naive = np.interp(target, seconds, tone)
    assert filtered[0, 5:-5].std() < naive[5:-5].std() * 0.05
    assert facts["filter_applied"] and facts["target_realized_hz"] == 25
    assert facts["cutoff_hz"] == 10
    assert facts["uniform_realized_hz"] >= 200


def test_v3_irregular_clock_short_windows_and_no_downsampling():
    seconds = np.array([0, 0.005, 0.011, 0.015, 0.020, 0.026], dtype=float)
    result, facts = antialiased_duration_grid(seconds, seconds[None], np.linspace(0, 0.026, 4))
    assert np.isfinite(result).all() and facts["short_padding"]
    assert facts["timestamp_gap_cv"] > 0
    result, facts = antialiased_duration_grid(seconds, seconds[None], np.linspace(0, 0.026, 128))
    assert not facts["filter_applied"] and facts["upsampling"]
    np.testing.assert_allclose(result[0], np.linspace(0, 0.026, 128))


def test_v3_roundtrip_audit_and_physical_magnitude(tmp_path):
    spec = SequenceSpec(
        sensors=(SENSOR,),
        length=32,
        normalization="none",
        alignment="shared_overlap",
        resample_filter="antialias",
    )
    bundle = build_sequence_bundle([_sample("a", "s", 1)], spec)
    np.testing.assert_allclose(
        bundle.values[:, 0], np.linalg.norm(bundle.values[:, 1:], axis=1), rtol=1e-6
    )
    manifest = write_sequence_bundle(tmp_path, bundle)
    assert manifest["spec"]["builder_version"] == "sequence-v3-antialias"
    restored = load_sequence_bundle(tmp_path)
    assert len(restored.resampling_audit) == 1
    np.testing.assert_array_equal(bundle.values, restored.values)
    (tmp_path / "resampling_audit.csv").write_text("corrupted")
    with pytest.raises(SequenceError, match="audit missing or checksum"):
        load_sequence_bundle(tmp_path)


def test_v3_short_stroke_at_epoch_timestamp_keeps_a_uniform_relative_grid():
    frame = _window(20)
    frame["time_ms"] += 1_550_000_000_000
    sample = DigitFeatureSample("a", "s", "Sesion1", 1, {SENSOR: frame})
    spec = SequenceSpec(
        sensors=(SENSOR,),
        length=128,
        normalization="none",
        alignment="shared_overlap",
        resample_filter="antialias",
    )
    result = build_sequence_bundle([sample], spec)
    assert np.isfinite(result.values).all()
    assert result.resampling_audit[0]["target_realized_hz"] == pytest.approx(127 / 0.095)


def test_gravity_channel_names_follow_scalar_schema() -> None:
    assert sequence_channel_names(("sensor_grav.csv",), "axes_and_magnitude") == (
        "grav__magnitude",
        "grav__value",
    )


def test_decimation_attenuates_out_of_band_energy() -> None:
    """A 40 Hz tone must not survive as a false low-frequency component."""

    source_hz = 200.0
    seconds = np.arange(0, 2.0, 1.0 / source_hz)
    tone = np.sin(2.0 * np.pi * 40.0 * seconds)
    _, decimated = decimate_to_rate(seconds, tone, source_hz, 25.0)
    _, naive = np.linspace(0.0, 2.0, 51), np.interp(np.linspace(0.0, 2.0, 51), seconds, tone)
    assert float(np.std(decimated)) < float(np.std(naive))


def test_summary_is_json_ready() -> None:
    _, bundle = _bundle()
    summary = summarize_bundle(bundle)
    assert summary["sample_count"] == 10
    assert summary["channel_count"] == 4
    assert sum(summary["label_counts"].values()) == 10


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("length", 2),
        ("resample_hz", 0.0),
        ("minimum_rows", 1),
    ],
)
def test_invalid_specifications_are_rejected(field: str, value: float) -> None:
    with pytest.raises(SequenceError):
        SequenceSpec(sensors=(SENSOR,), **{field: value})


def test_duplicate_sensors_are_rejected() -> None:
    with pytest.raises(SequenceError, match="unique and non-empty"):
        SequenceSpec(sensors=(SENSOR, SENSOR))
