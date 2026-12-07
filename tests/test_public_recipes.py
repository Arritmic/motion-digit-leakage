"""Public recipes must be standalone, explicit and safe by default."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]


def runner():
    definition = importlib.util.spec_from_file_location(
        "paper_recipes", ROOT / "scripts/run_paper_experiments.py"
    )
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    return module


def test_defaults_keep_test_closed_and_legacy_separate():
    module = runner()
    args = module.parser().parse_args(["classical", "--features", "not-opened"])
    assert not args.evaluate_test
    aligned = module.extraction_spec("aligned")
    legacy = module.extraction_spec("legacy")
    assert aligned.feature_spec == legacy.feature_spec
    assert aligned.sequence_spec.alignment == "shared_overlap"
    assert aligned.sequence_spec.resample_filter == "antialias"
    assert aligned.sequence_spec.normalization == "none"
    assert legacy.sequence_spec.alignment == "per_sensor_legacy"
    assert legacy.sequence_spec.resample_filter == "none"
    assert legacy.sequence_spec.normalization == "per_sample_zscore"
    assert len(module.SENSOR_ARMS) == 6


def test_configs_and_citation_are_standalone():
    import yaml
    from humidb_research.config import load_config
    from humidb_research.motion_transformer import TransformerSpec

    config = load_config(ROOT / "configs/data.yaml")
    assert config.project_root == ROOT
    assert config.split.strategy == "subject_holdout"
    for path in (ROOT / "configs/experiments").glob("*.json"):
        TransformerSpec(**json.loads(path.read_text()))
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert citation["license"] == "MIT"
    assert citation["preferred-citation"]["type"] == "article"
    assert citation["preferred-citation"]["url"] == "https://arxiv.org/abs/2609.32117"
    assert "arXiv:2609.32117" in (ROOT / "citation.bib").read_text()
    assert "arXiv:2609.32117" in (ROOT / "README.md").read_text()
    assert "doi" not in citation["preferred-citation"]
    assert (ROOT / "assets/observation_pipeline.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_synthetic_extraction_to_classical_cli(tmp_path, monkeypatch):
    # Synthetic task files exercise the actual CLI and scalar-gravity schema.
    module = runner()
    raw = tmp_path / "HuMI"
    for person in range(8):
        subject = raw / f"{person:03d}"
        subject.mkdir(parents=True)
        (subject / "info.json").write_text("{\n model='Synthetic Phone',\n screenWidth=1080\n}\n")
        for digit in range(10):
            task = subject / "Sesion1" / f"FINGER_{digit}"
            sensors = task / "SENSORS"
            sensors.mkdir(parents=True)
            (task / f"f_{digit}_touch.csv").write_text(
                "1000 1 100 200 0.5 0\n1100 1 101 201 0.5 1\n"
            )
            (task / "swipe.csv").write_text("1200 1 100 200 0.5 0\n1250 1 110 200 0.5 1\n")
            for name in module.STRICT_GRAVITY:
                lines = []
                for i in range(11):
                    values = (
                        "9.81"
                        if name == "sensor_grav.csv"
                        else (f"{(digit + 1) * i / 100} {person / 10 + i / 20} {i * i / 100}")
                    )
                    lines.append(f"{1000 + 10 * i} 1 {values}\n")
                (sensors / name).write_text("".join(lines))
    monkeypatch.chdir(ROOT)
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "paper",
            "extract",
            "--recipe",
            "aligned",
            "--data-root",
            str(raw),
            "--output-root",
            str(output),
        ],
    )
    assert module.main() == 0
    (extraction,) = (output / "extractions").iterdir()
    module.require_recipe(extraction, "aligned")
    with pytest.raises(ValueError, match="preprocessing"):
        module.require_recipe(extraction, "legacy")
    with pytest.raises(ValueError, match="sensors"):
        module.require_recipe(extraction, "five-sensor")
    features = pd.read_csv(extraction / "features.csv")
    assert len(features) == 80
    assert sum(c.startswith("feature__") for c in features) == 406
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "paper",
            "classical",
            "--features",
            str(extraction),
            "--model",
            "handcrafted-rbf-svm",
            "--output-root",
            str(output),
        ],
    )
    assert module.main() == 0
    (run,) = (output / "development/runs").iterdir()
    model = run / "models/handcrafted-rbf-svm"
    predictions = pd.read_csv(model / "predictions.csv")
    assert set(predictions.split) == {"train", "validation"}
    spec = json.loads((run / "run_spec.json").read_text())
    assert spec["run_spec"]["evaluation_splits"] == ["train", "validation"]


def load_script(name):
    definition = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    return module


def test_paper_statistics_from_saved_artifacts(tmp_path):
    module = load_script("report_paper_statistics")
    predictions = pd.DataFrame(
        {
            "subject_id": ["001", "001", "002", "002"],
            "session_id": ["Sesion1", "Sesion2", "Sesion1", "Sesion2"],
            "true_label": [4, 9, 6, 1],
            "predicted_label": [9, 9, 8, 1],
        }
    )
    final = tmp_path / "final"
    final.mkdir()
    predictions.to_csv(final / "predictions.csv", index=False)
    result = module.final_test_statistics(final)
    assert result["accuracy"] == 50.0
    assert result["confusable_pair_errors"] == 2
    assert result["session_accuracy"] == {"Sesion1": 0.0, "Sesion2": 100.0}
    assert result["participants_at_least_50_percent"] == 100.0

    suite = tmp_path / "suite"
    suite.mkdir()
    pd.DataFrame(
        {
            "subject_id": ["001"] * 4,
            "split": ["test", "test", "test", "train"],
            "motion_group": ["low", "low", "high", "low"],
            "gyro_rms": [0.1, 0.2, 0.5, 9.0],
            "duration_s": [0.8, 0.9, 0.6, 9.0],
            "horizontal_screen_proxy": [0.99, 0.5, 0.2, 1.0],
        }
    ).to_csv(suite / "assignments.csv", index=False)
    motion = module.motion_statistics(suite)
    assert motion["low_near_horizontal_percent"] == 50.0
    assert motion["low_median_gyro_rms_rad_s"] == pytest.approx(0.15)
    assert motion["test_outside_low_percent"] == pytest.approx(100 / 3)


def test_figure_and_summary_scripts_expose_their_inputs():
    for name in ("make_paper_figures", "summarize_contrastive_ablation"):
        completed = subprocess.run(
            [sys.executable, str(ROOT / f"scripts/{name}.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "usage" in completed.stdout
