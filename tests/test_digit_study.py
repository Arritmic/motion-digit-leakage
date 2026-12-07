import json
from datetime import UTC, datetime
from pathlib import Path

from humidb_research.config import load_config
from humidb_research.digit_pipeline import DigitPipelineSpec
from humidb_research.digit_study import extract_digit_features, load_digit_features
from humidb_research.features import FeatureSpec


def _write_subject(root: Path, subject: str) -> None:
    subject_root = root / subject
    subject_root.mkdir(parents=True)
    (subject_root / "info.json").write_text(
        "{\n"
        " screenWidth=1080,\n"
        " screenHeight=1920,\n"
        " numberWidth=1060,\n"
        " numberHeight=1408,\n"
        " model='Test Phone'\n"
        "}\n",
        encoding="utf-8",
    )
    for digit in range(10):
        task = subject_root / "Sesion1" / f"FINGER_{digit}"
        task.mkdir(parents=True)
        (task / f"f_{digit}_touch.csv").write_text(
            "1000 1 100 200 0.5 0\n1020 1 105 205 0.5 2\n1060 1 110 210 0.5 1\n",
            encoding="utf-8",
        )
        (task / "swipe.csv").write_text(
            "1100 1 100 200 0.5 0\n1140 1 110 210 0.5 1\n",
            encoding="utf-8",
        )
        sensors = task / "SENSORS"
        sensors.mkdir()
        (sensors / "sensor_nacc.csv").write_text(
            "980 1 0.0 0.0 0.0\n"
            "1000 1 0.1 0.2 0.3\n"
            "1020 1 0.2 0.3 0.4\n"
            "1040 1 0.3 0.4 0.5\n"
            "1060 1 0.4 0.5 0.6\n"
            "1080 1 0.5 0.6 0.7\n",
            encoding="utf-8",
        )


def test_script_extraction_is_immutable_and_checksum_verified(tmp_path: Path) -> None:
    data_root = tmp_path / "HuMI"
    for subject in ("001", "002", "003", "004"):
        _write_subject(data_root, subject)
    config_path = tmp_path / "configs" / "digit.yaml"
    config_path.parent.mkdir()
    config_path.write_text(
        "experiment:\n"
        "  name: synthetic-digit\n"
        "  seed: 7\n"
        "  deterministic: true\n"
        "data:\n"
        f"  root: {data_root}\n"
        "  subject_pattern: '*'\n"
        "  session_pattern: Sesion1\n"
        "  tasks: [FINGER_0]\n"
        "  sensors: [sensor_nacc.csv]\n"
        "split:\n"
        "  strategy: subject_holdout\n"
        "  train: 0.70\n"
        "  validation: 0.15\n"
        "  test: 0.15\n"
        "  seed: 7\n"
        "output:\n"
        f"  root: {tmp_path / 'output'}\n",
        encoding="utf-8",
    )
    config = load_config(config_path, require_data=True)
    specification = DigitPipelineSpec(
        feature_spec=FeatureSpec(("sensor_nacc.csv",), minimum_rows=4),
        sessions=("Sesion1",),
    )

    artifact = extract_digit_features(
        config,
        specification,
        created_at=datetime(2026, 8, 25, 12, 0, tzinfo=UTC),
        progress_every=10,
    )
    loaded = load_digit_features(artifact.directory)

    assert artifact.included_recordings == 40
    assert loaded.checksum_verified is True
    assert len(loaded.table) == 40
    assert set(loaded.table["split"]) == {"train", "validation", "test"}
    summary = json.loads(artifact.summary.read_text(encoding="utf-8"))
    assert summary["schema_version"] == 2
    assert summary["feature_table_sha256"] == artifact.feature_table_sha256
    events = [json.loads(line) for line in artifact.events.read_text(encoding="utf-8").splitlines()]
    assert events[0]["event"] == "extraction_started"
    assert events[-1]["event"] == "extraction_completed"


def test_report_selection_includes_new_classical_families() -> None:
    import pandas as pd

    from humidb_research.digit_study import _select_report_model

    summary = pd.DataFrame(
        [
            {
                "model": family,
                "family": family,
                "feature_group": "handcrafted",
                "validation_accuracy": score,
                "validation_macro_f1": score,
            }
            for family, score in (("rbf_svm", 0.3), ("xgboost", 0.4), ("mlp", 0.5))
        ]
    )
    assert _select_report_model(summary, None) == "mlp"
    assert _select_report_model(summary.iloc[:2], None) == "xgboost"
