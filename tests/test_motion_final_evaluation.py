"""Synthetic-only test opening: no real held-out examples are accessed here."""

# ruff: noqa: E402
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from humidb_research.motion_final_evaluation import evaluate_final_test
from humidb_research.motion_transformer import SensorPatchEncoder, TransformerSpec, _predict
from humidb_research.sequences import (
    SequenceBundle,
    SequenceSpec,
    _sha256_file,
    write_sequence_bundle,
)


@pytest.fixture
def source(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(4)
    extraction = tmp_path / "extraction"
    bundle = SequenceBundle(
        values=np.random.default_rng(6).normal(size=(100, 2, 16)).astype(np.float32),
        sample_ids=tuple(f"sample{i}" for i in range(100)),
        subject_ids=tuple(f"s{i // 10}" for i in range(100)),
        session_ids=("Sesion1",) * 100,
        labels=np.arange(100) % 10,
        channel_names=("nacc__x", "gyro__x"),
        spec=SequenceSpec(sensors=("sensor_nacc.csv", "sensor_gyro.csv"), length=16),
    )
    write_sequence_bundle(extraction / "sequences", bundle)
    split_path = extraction / "subject_split.json"
    split_path.write_text(
        json.dumps(
            {"train": [f"s{i}" for i in range(6)], "validation": ["s6", "s7"], "test": ["s8", "s9"]}
        )
    )
    spec = TransformerSpec(width=8, layers=1, cpu_threads=1)
    model = SensorPatchEncoder(bundle.channel_names, 16, spec)
    model.fit_normalization(torch.from_numpy(bundle.values[:60]))
    run = tmp_path / "source_run"
    run.mkdir()
    config = {
        "model": asdict(spec),
        "channels": list(bundle.channel_names),
        "length": 16,
        "source_extraction": str(extraction),
        "test_evaluated": False,
        "subject_split_sha256": _sha256_file(split_path),
        "source_manifest": json.loads(
            (extraction / "sequences/sequence_manifest.json").read_text()
        ),
    }
    (run / "run_spec.json").write_text(json.dumps(config))
    torch.save(
        {"config": config, "state_dict": model.state_dict(), "selected_epochs": 1},
        run / "checkpoint.pt",
    )
    sha = _sha256_file(run / "checkpoint.pt")
    (run / "provenance.json").write_text(
        json.dumps({"status": "completed", "checkpoint_sha256": sha})
    )
    probability, _ = _predict(
        model, torch.from_numpy(bundle.values[60:80]), np.arange(20), 64, torch.device("cpu")
    )
    frame = bundle.frame().iloc[60:80].rename(columns={"label": "true_label"}).copy()
    frame["split"] = "validation"
    frame["predicted_label"] = probability.argmax(1)
    for i in range(10):
        frame[f"probability_{i}"] = probability[:, i]
    frame.to_csv(run / "predictions.csv", index=False)
    return run, extraction, sha, bundle


@pytest.mark.parametrize("retrospective", [False, True])
def test_final_evaluation_is_frozen_validation_first_and_test_only(
    source, tmp_path, monkeypatch, retrospective
):
    import humidb_research.motion_final_evaluation as module

    run, _, sha, bundle = source
    output = tmp_path / "final"
    observed = []
    original_predict = module._predict

    def check_predict(model, x, *args):
        assert all(not p.requires_grad for p in model.parameters())
        ledger = json.loads((output / "test_opening.json").read_text())
        from pathlib import Path

        directory = Path(ledger["directory"])
        assert (directory / "run_spec.json").exists()
        expected = bundle.values[60:80] if not observed else bundle.values[80:]
        np.testing.assert_array_equal(x.numpy(), expected)
        if observed:
            assert (directory / "validation_reproduction.json").exists()
        observed.append(len(x))
        return original_predict(model, x, *args)

    def forbidden(*args, **kwargs):
        raise AssertionError("Final evaluation must not fit anything")

    monkeypatch.setattr(module, "_predict", check_predict)
    monkeypatch.setattr(SensorPatchEncoder, "fit_normalization", forbidden)
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    result = evaluate_final_test(
        run,
        expected_checkpoint_sha256=sha,
        output_root=output,
        authorize_test=True,
        device_name="cpu",
        bootstrap_resamples=100,
        retrospective=retrospective,
    )
    assert observed == [20, 20]
    protocol = json.loads((result / "run_spec.json").read_text())
    assert protocol["retrospective"] is retrospective
    assert ("Retrospective" in protocol["selection"]) is retrospective
    frame = pd.read_csv(result / "predictions.csv")
    assert set(frame.split) == {"test"}
    assert set(frame.subject_id) == {"s8", "s9"}
    assert set(frame.sample_id) == set(bundle.sample_ids[80:])
    assert len(frame) == 20 and not frame.sample_id.duplicated().any()
    assert _sha256_file(result / "checkpoint.pt") == sha
    provenance = json.loads((result / "provenance.json").read_text())
    assert provenance["status"] == "completed" and provenance["test_evaluated"]
    assert len(list((result / "figures").glob("*.png"))) == 3
    with pytest.raises(ValueError, match="already recorded"):
        evaluate_final_test(
            run,
            expected_checkpoint_sha256=sha,
            output_root=output,
            authorize_test=True,
            device_name="cpu",
        )


@pytest.mark.parametrize("problem", ["authorization", "hash", "split", "manifest"])
def test_invalid_openings_fail_before_reserving_test(source, tmp_path, problem):
    run, extraction, sha, _ = source
    if problem == "hash":
        sha = "0" * 64
    elif problem == "split":
        with (extraction / "subject_split.json").open("a") as stream:
            stream.write("\n")
    elif problem == "manifest":
        path = extraction / "sequences/sequence_manifest.json"
        doc = json.loads(path.read_text())
        doc["unexpected_change"] = True
        path.write_text(json.dumps(doc))
    output = tmp_path / "final"
    with pytest.raises(ValueError):
        evaluate_final_test(
            run,
            expected_checkpoint_sha256=sha,
            output_root=output,
            authorize_test=problem != "authorization",
            device_name="cpu",
        )
    assert not output.exists()


def test_validation_mismatch_prevents_test_inference_and_preserves_failed_attempt(
    source, tmp_path, monkeypatch
):
    import humidb_research.motion_final_evaluation as module

    run, _, sha, _ = source
    path = run / "predictions.csv"
    frame = pd.read_csv(path)
    frame["predicted_label"] = (frame.predicted_label + 1) % 10
    frame.to_csv(path, index=False)
    observed = []
    original = module._predict

    def predict(*args):
        observed.append(True)
        return original(*args)

    monkeypatch.setattr(module, "_predict", predict)
    output = tmp_path / "final"
    with pytest.raises(AssertionError):
        evaluate_final_test(
            run,
            expected_checkpoint_sha256=sha,
            output_root=output,
            authorize_test=True,
            device_name="cpu",
        )
    assert len(observed) == 1  # Only validation was predicted.
    from pathlib import Path

    result = Path(json.loads((output / "test_opening.json").read_text())["directory"])
    provenance = json.loads((result / "provenance.json").read_text())
    assert provenance["status"] == "failed"
    assert not provenance["test_scoring_started"] and not provenance["test_evaluated"]
    assert not (result / "predictions.csv").exists()
