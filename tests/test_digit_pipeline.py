from pathlib import Path

from humidb_research.digit_pipeline import (
    DigitPipelineProgress,
    DigitPipelineSpec,
    build_digit_feature_dataset,
)
from humidb_research.features import FeatureSpec, feature_columns


def _metadata(path: Path, *, model: str = "Test Phone") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "{\n"
        " screenWidth=1080,\n"
        " screenHeight=1920,\n"
        " numberWidth=1060,\n"
        " numberHeight=1408,\n"
        f" model='{model}'\n"
        "}\n",
        encoding="utf-8",
    )


def _touch(path: Path, events: list[tuple[int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{timestamp} 1 100 200 0.5 {action}\n" for timestamp, action in events),
        encoding="utf-8",
    )


def _digit_task(
    root: Path,
    *,
    subject: str,
    session: str,
    digit: int,
    touch_events: list[tuple[int, int]] | None = None,
    sensors: tuple[str, ...] = ("sensor_nacc.csv",),
    sensor_timestamps: tuple[int, ...] = (980, 1000, 1020, 1040, 1060, 1080),
) -> Path:
    task = root / subject / session / f"FINGER_{digit}"
    _touch(
        task / f"f_{digit}_touch.csv",
        touch_events or [(1000, 0), (1020, 2), (1060, 1)],
    )
    _touch(task / "swipe.csv", [(1100, 0), (1140, 1)])
    sensor_root = task / "SENSORS"
    sensor_root.mkdir(parents=True, exist_ok=True)
    for sensor in sensors:
        sensor_root.joinpath(sensor).write_text(
            "".join(
                f"{timestamp} 1 {index / 10} {index / 5} {index / 2}\n"
                for index, timestamp in enumerate(sensor_timestamps)
            ),
            encoding="utf-8",
        )
    return task


def test_builds_real_bridge_with_relative_motion_time_and_device_metadata(
    tmp_path: Path,
) -> None:
    _metadata(tmp_path / "001" / "info.json", model="MI 5s")
    _digit_task(tmp_path, subject="001", session="Sesion1", digit=3)
    _digit_task(tmp_path, subject="001", session="Sesion2", digit=3)
    events: list[DigitPipelineProgress] = []
    spec = DigitPipelineSpec(
        feature_spec=FeatureSpec(("sensor_nacc.csv",), minimum_rows=4),
        digits=(3,),
        sessions=("Sesion1",),
    )

    result = build_digit_feature_dataset(tmp_path, spec, progress=events.append)

    assert result.feature_table["sample_id"].tolist() == ["001/Sesion1/FINGER_3"]
    assert result.subject_ids == ("001",)
    assert result.feature_table.loc[0, "control__start_ms"] == 1000
    assert result.feature_table.loc[0, "control__start_ms__nacc"] == 0
    assert result.feature_table.loc[0, "device__model"] == "MI 5s"
    assert result.feature_table.loc[0, "device__screen_width_px"] == 1080
    assert result.feature_table.loc[0, "device__digit_canvas_height_px"] == 1408
    assert feature_columns(result.feature_table, "handcrafted")
    assert not any(
        token in str(column).casefold()
        for column in result.feature_table.columns
        for token in ("touch", "swipe")
    )
    assert result.qa_table.loc[0, "qa__stroke_start_ms"] == 1000
    assert result.qa_table.loc[0, "qa__stroke_end_ms"] == 1060
    assert result.qa_table.loc[0, "qa__cropped_rows__nacc"] == 4
    assert result.summary.indexed_recordings == 2
    assert result.summary.selected_recordings == 1
    assert result.summary.included_recordings == 1
    assert [event.event for event in events] == [
        "pipeline_started",
        "recording_included",
        "pipeline_completed",
    ]
    assert all(event.timestamp_utc.endswith("Z") for event in events)


def test_records_strict_oracle_and_sensor_exclusions_without_losing_good_rows(
    tmp_path: Path,
) -> None:
    _metadata(tmp_path / "001" / "info.json")
    _digit_task(tmp_path, subject="001", session="Sesion1", digit=0)
    _digit_task(
        tmp_path,
        subject="001",
        session="Sesion1",
        digit=1,
        touch_events=[(1000, 0), (1020, 0), (1060, 1)],
    )
    _digit_task(tmp_path, subject="001", session="Sesion1", digit=2, sensors=())
    events: list[DigitPipelineProgress] = []
    spec = DigitPipelineSpec(
        feature_spec=FeatureSpec(("sensor_nacc.csv",), minimum_rows=4),
        digits=(0, 1, 2),
        sessions=("Sesion1",),
    )

    result = build_digit_feature_dataset(tmp_path, spec, progress=events.append)

    assert result.feature_table["label"].tolist() == [0]
    exclusions = result.qa_table.set_index("label")["exclusion_code"].to_dict()
    assert exclusions[1] == "oracle_segmentation"
    assert exclusions[2] == "missing_required_sensor"
    assert result.summary.included_recordings == 1
    assert result.summary.excluded_recordings == 2
    assert result.summary.exclusion_counts == {
        "missing_required_sensor": 1,
        "oracle_segmentation": 1,
    }
    excluded_events = [event for event in events if event.event == "recording_excluded"]
    assert {event.reason_code for event in excluded_events} == {
        "missing_required_sensor",
        "oracle_segmentation",
    }


def test_returns_qa_ledger_when_every_crop_is_too_short(tmp_path: Path) -> None:
    _metadata(tmp_path / "004" / "info.json")
    _digit_task(
        tmp_path,
        subject="004",
        session="Sesion1",
        digit=8,
        sensor_timestamps=(900, 1000, 1060, 1200),
    )
    spec = DigitPipelineSpec(
        feature_spec=FeatureSpec(("sensor_nacc.csv",), minimum_rows=4),
        digits=(8,),
        sessions=("Sesion1",),
    )

    result = build_digit_feature_dataset(tmp_path, spec)

    assert result.feature_table.empty
    assert list(result.feature_table.columns) == [
        "sample_id",
        "subject_id",
        "session_id",
        "label",
    ]
    assert result.qa_table.loc[0, "exclusion_code"] == "insufficient_cropped_rows"
    assert result.qa_table.loc[0, "qa__cropped_rows__nacc"] == 2
    assert result.summary.exclusion_counts == {"insufficient_cropped_rows": 1}
    assert result.subject_ids == ()
