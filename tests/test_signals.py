from pathlib import Path

import pytest

from humidb_research.signals import SignalFormatError, load_sensor


def test_reads_whitespace_and_collapses_duplicate_timestamps(tmp_path: Path) -> None:
    sensor = tmp_path / "sensor_gyro.csv"
    sensor.write_text(
        "1000 1 1.0 3.0 5.0\n1000 1 3.0 5.0 7.0\n1001 1 9.0 8.0 7.0\n",
        encoding="utf-8",
    )

    loaded = load_sensor(sensor)

    assert loaded.raw_rows == 3
    assert loaded.unique_timestamps == 2
    assert loaded.duplicate_rows_removed == 1
    assert loaded.frame.loc[0, "x"] == pytest.approx(2.0)
    assert list(loaded.frame["timestamp_ms"]) == [1000, 1001]


def test_error_policy_detects_duplicate_timestamps(tmp_path: Path) -> None:
    sensor = tmp_path / "sensor_grav.csv"
    sensor.write_text("1000 1 2.0\n1000 1 3.0\n", encoding="utf-8")

    with pytest.raises(SignalFormatError, match="repeated timestamps"):
        load_sensor(sensor, duplicate_policy="error")


def test_rejects_non_finite_signal_values(tmp_path: Path) -> None:
    sensor = tmp_path / "sensor_gyro.csv"
    sensor.write_text("1000 1 nan 2.0 3.0\n", encoding="utf-8")

    with pytest.raises(SignalFormatError, match="Non-finite"):
        load_sensor(sensor)
