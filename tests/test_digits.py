from pathlib import Path

import pandas as pd
import pytest

from humidb_research.digits import (
    DigitDataError,
    crop_signal_to_window,
    derive_oracle_window,
    index_digit_recordings,
    load_touch,
)


def _write_touch(path: Path, rows: list[tuple[int, int, float, float, float, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(" ".join(str(value) for value in row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _touch_rows(events: list[tuple[int, int]]) -> list[tuple[int, int, float, float, float, int]]:
    return [(timestamp, 1, 10.0, 20.0, 0.5, action) for timestamp, action in events]


def test_indexes_labels_and_reports_sensor_availability(tmp_path: Path) -> None:
    subject = tmp_path / "007"
    (subject / "info.json").parent.mkdir(parents=True)
    (subject / "info.json").write_text("{}\n", encoding="utf-8")
    task = subject / "Sesion1" / "FINGER_3"
    _write_touch(task / "f_3_touch.csv", _touch_rows([(100, 0), (110, 1)]))
    _write_touch(task / "swipe.csv", _touch_rows([(200, 0), (220, 1)]))
    sensors = task / "SENSORS"
    sensors.mkdir()
    (sensors / "sensor_nacc.csv").write_text("100 1 0.0 1.0 2.0\n", encoding="utf-8")
    (sensors / "sensor_gyro.csv").write_text("", encoding="utf-8")

    records = index_digit_recordings(
        tmp_path,
        digits=[3],
        sensors=["sensor_nacc.csv", "sensor_gyro.csv"],
    )

    assert len(records) == 1
    assert records[0].recording_id == "007/Sesion1/FINGER_3"
    assert records[0].sensor_path("sensor_nacc.csv") == sensors / "sensor_nacc.csv"
    assert records[0].sensor_path("sensor_gyro.csv") is None
    assert records[0].unavailable_sensors == ("sensor_gyro.csv",)


def test_loads_valid_multistroke_digit_without_treating_pen_up_as_error(tmp_path: Path) -> None:
    touch = tmp_path / "f_7_touch.csv"
    _write_touch(
        touch,
        _touch_rows([(100, 0), (110, 2), (120, 1), (140, 0), (150, 2), (160, 1)]),
    )

    loaded = load_touch(touch)

    assert loaded.diagnostics.is_valid
    assert loaded.diagnostics.completed_strokes == 2
    assert [(stroke.start_ms, stroke.end_ms) for stroke in loaded.strokes] == [
        (100, 120),
        (140, 160),
    ]


def test_oracle_spans_all_strokes_and_uses_later_clean_swipe(tmp_path: Path) -> None:
    digit_path = tmp_path / "f_7_touch.csv"
    swipe_path = tmp_path / "swipe.csv"
    _write_touch(
        digit_path,
        _touch_rows([(100, 0), (120, 1), (140, 0), (180, 1)]),
    )
    _write_touch(
        swipe_path,
        _touch_rows([(50, 0), (70, 1), (220, 0), (260, 1)]),
    )

    window = derive_oracle_window(
        load_touch(digit_path),
        load_touch(swipe_path),
        pre_context_ms=25,
        post_context_ms=100,
        swipe_guard_ms=10,
    )

    assert window.stroke_start_ms == 100
    assert window.stroke_end_ms == 180
    assert window.stroke_count == 2
    assert window.crop_start_ms == 75
    assert window.crop_end_ms == 209
    assert window.post_swipe_start_ms == 220


@pytest.mark.parametrize(
    ("events", "issue"),
    [
        ([(100, 0), (90, 2), (120, 1)], "non_monotonic_timestamps"),
        ([(100, 0), (110, 0), (120, 1)], "down_while_active"),
        ([(100, 2), (120, 1)], "move_without_down"),
    ],
)
def test_strict_oracle_rejects_unsafe_touch_sequences(
    tmp_path: Path,
    events: list[tuple[int, int]],
    issue: str,
) -> None:
    path = tmp_path / "f_2_touch.csv"
    _write_touch(path, _touch_rows(events))
    loaded = load_touch(path)

    with pytest.raises(DigitDataError, match=issue):
        derive_oracle_window(loaded)


def test_strict_oracle_rejects_swipe_that_overlaps_digit(tmp_path: Path) -> None:
    digit_path = tmp_path / "f_5_touch.csv"
    swipe_path = tmp_path / "swipe.csv"
    _write_touch(digit_path, _touch_rows([(100, 0), (180, 1)]))
    _write_touch(swipe_path, _touch_rows([(170, 0), (220, 1)]))

    with pytest.raises(DigitDataError, match="post_swipe_overlaps_digit"):
        derive_oracle_window(load_touch(digit_path), load_touch(swipe_path))


def test_crop_rebases_time_and_never_exposes_epoch_timestamp(tmp_path: Path) -> None:
    digit_path = tmp_path / "f_0_touch.csv"
    _write_touch(digit_path, _touch_rows([(1_000, 0), (1_100, 1)]))
    window = derive_oracle_window(
        load_touch(digit_path),
        pre_context_ms=10,
        post_context_ms=10,
    )
    sensor = pd.DataFrame(
        {
            "timestamp_ms": [980, 990, 1_000, 1_050, 1_100, 1_110, 1_120],
            "orientation": [1] * 7,
            "x": range(7),
        }
    )

    cropped = crop_signal_to_window(sensor, window)

    assert "timestamp_ms" not in cropped.columns
    assert list(cropped["time_ms"]) == [-10, 0, 50, 100, 110]
    assert list(cropped["x"]) == [1, 2, 3, 4, 5]


def test_rejects_unknown_touch_action(tmp_path: Path) -> None:
    path = tmp_path / "f_1_touch.csv"
    _write_touch(path, _touch_rows([(100, 0), (110, 9)]))

    with pytest.raises(DigitDataError, match="Unknown touch actions"):
        load_touch(path)
