"""Protocol matching and isolation tests; original subject-safe runner is unchanged."""

import json
import runpy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_digit_protocol_comparison.py"


@pytest.fixture
def api():
    return runpy.run_path(str(SCRIPT))


@pytest.fixture
def metadata():
    rows = []
    for subject in range(31):
        for session in range(2):
            for digit in range(10):
                rows.append(
                    {
                        "sample_id": f"{subject:03}/{session}/{digit}",
                        "subject_id": f"{subject:03}",
                        "session_id": str(session),
                        "device__model": f"phone{subject // 5}",
                        "label": digit,
                        "original_split": "test" if subject >= 12 else "train",
                        "sequence_row": len(rows),
                    }
                )
    return pd.DataFrame(rows)


def test_matched_cohort_disjoint_subjects_and_exact_phone_digit_counts(api, metadata):
    kept, excluded = api["make_assignments"](metadata)
    assert len(excluded) == 20 and set(excluded.subject_id) == {"030"}
    audit = api["audit_assignments"](kept)
    first, mixed = api["PROTOCOLS"]
    assert audit[first]["test"]["participants_seen_in_train"] == 0
    assert audit[first]["test"]["sessions_seen_in_train"] == 0
    assert audit[mixed]["test"]["participants_seen_in_train"] > 0
    assert audit[mixed]["test"]["sessions_seen_in_train"] > 0
    assert set(kept[first]) == set(kept[mixed]) == {"train", "validation", "test"}
    for split in api["SPLITS"]:
        a = kept[kept[first] == split].groupby(["phone_model", "label"]).size()
        b = kept[kept[mixed] == split].groupby(["phone_model", "label"]).size()
        pd.testing.assert_series_equal(a, b)
    again, _ = api["make_assignments"](metadata)
    pd.testing.assert_frame_equal(kept, again)


@pytest.mark.parametrize("corruption", ["duplicate", "missing", "multiple_devices", "unknown"])
def test_invalid_metadata_is_rejected(api, metadata, corruption):
    if corruption == "duplicate":
        metadata.loc[0, "sample_id"] = metadata.loc[1, "sample_id"]
    elif corruption == "missing":
        metadata.loc[0, "device__model"] = None
    elif corruption == "multiple_devices":
        metadata.loc[0, "device__model"] = "another phone"
    else:
        metadata.loc[0, "device__model"] = "unknown"
    with pytest.raises(ValueError):
        api["make_assignments"](metadata)


def test_unseen_subject_guard_and_authorization(api, metadata, tmp_path):
    pytest.importorskip("torch")
    table, _ = api["make_assignments"](metadata)
    first = api["PROTOCOLS"][0]
    table.loc[0, first] = "test" if table.loc[0, first] != "test" else "train"
    with pytest.raises(ValueError, match="Subject leakage"):
        api["audit_assignments"](table)
    with pytest.raises(ValueError, match="authorize"):
        api["fit_protocol"](tmp_path, first, "cpu", False)


def test_cpu_training_normalization_no_test_storage_and_no_overwrite(
    api, metadata, tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    from humidb_research import generalization, motion_transformer
    from humidb_research.sequences import SequenceBundle, SequenceSpec

    spec = motion_transformer.TransformerSpec(
        width=8, layers=1, epochs=1, batch_size=32, cpu_threads=1, learning_rate=0.0003
    )
    extraction = tmp_path / "extraction"
    (extraction / "sequences").mkdir(parents=True)
    for name in ("features.csv", "subject_split.json", "sequences/sequence_manifest.json"):
        (extraction / name).write_text("{}")
    source = tmp_path / "source"
    source.mkdir()
    (source / "run_spec.json").write_text(
        json.dumps(
            {
                "model": asdict(spec),
                "source_extraction": str(extraction),
            }
        )
    )
    (source / "metrics.json").write_text(json.dumps({"selected_epochs": 1}))
    bundle = SequenceBundle(
        values=np.random.default_rng(4).normal(size=(len(metadata), 2, 16)).astype(np.float32),
        sample_ids=tuple(metadata.sample_id),
        subject_ids=tuple(metadata.subject_id),
        session_ids=tuple(metadata.session_id),
        labels=metadata.label.to_numpy(),
        channel_names=("nacc__x", "gyro__x"),
        spec=SequenceSpec(
            sensors=("sensor_nacc.csv", "sensor_gyro.csv"),
            length=16,
            normalization="none",
            alignment="shared_overlap",
            resample_filter="antialias",
        ),
    )
    globals_ = api["prepare"].__globals__
    monkeypatch.setitem(globals_, "load_inputs", lambda _: (bundle, metadata.copy()))
    suite = api["prepare"](source, tmp_path / "runs", 2026, 0.15)
    roles = pd.read_csv(suite / "assignments.csv")
    original_fit = motion_transformer._fit
    observed = []

    def checked_fit(model, x, y, train, stop, *args, **kwargs):
        assert stop is None  # Fixed epoch budget; no test/validation selection.
        torch.testing.assert_close(model.input_mean, x[train].mean((0, 2), keepdim=True))
        protocol = api["PROTOCOLS"][len(observed)]
        development = roles[roles[protocol] != "test"]
        torch.testing.assert_close(
            x, torch.from_numpy(bundle.values[development.sequence_row.to_numpy()])
        )
        np.testing.assert_array_equal(train, np.flatnonzero(development[protocol] == "train"))
        observed.append(len(train))
        return original_fit(model, x, y, train, stop, *args, **kwargs)

    monkeypatch.setattr(motion_transformer, "_fit", checked_fit)
    bootstrap = generalization.subject_cluster_bootstrap
    monkeypatch.setattr(
        generalization,
        "subject_cluster_bootstrap",
        lambda frame, **kwargs: bootstrap(frame, resamples=100, **kwargs),
    )
    for protocol in api["PROTOCOLS"]:
        directory = api["fit_protocol"](suite, protocol, "cpu", True)
        metrics = json.loads((directory / "metrics.json").read_text())
        assert set(metrics["splits"]) == set(api["SPLITS"])
        assert metrics["epochs"] == 1 and metrics["test_evaluated"]
        predictions = pd.read_csv(directory / "test_predictions.csv")
        assert set(predictions.sample_id) == set(roles.loc[roles[protocol] == "test", "sample_id"])
        events = [
            json.loads(line)["event"]
            for line in (directory / "events.jsonl").read_text().splitlines()
        ]
        assert events.index("checkpoint_frozen") < events.index("test_scoring_started")
        with pytest.raises(FileExistsError):
            api["fit_protocol"](suite, protocol, "cpu", True)
    assert len(observed) == 2
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    report_api = runpy.run_path(str(SCRIPT.parent / "summarize_digit_protocols.py"))
    report = report_api["summarize"](suite)
    assert len(pd.read_csv(report / "results.csv")) == 6
    assert (report / "test_confusions.png").is_file()
    # New phone-disjoint arm inherits the cohort/recipe, not the fitted weights.
    phone_suite = api["extend_phone_protocol"](suite, tmp_path / "phone", 2026)
    monkeypatch.setattr(motion_transformer, "_fit", original_fit)
    phone_run = api["fit_protocol"](phone_suite, api["UNSEEN_PHONE"], "cpu", True)
    phone_metrics = json.loads((phone_run / "metrics.json").read_text())
    assert phone_metrics["phone_cluster_intervals"]["test"][0]["subjects"] >= 2
    phone_roles = pd.read_csv(phone_suite / "assignments.csv")
    phone_train = phone_roles[phone_roles[api["UNSEEN_PHONE"]] == "train"]
    checkpoint = torch.load(phone_run / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(
        checkpoint["state_dict"]["input_mean"],
        torch.from_numpy(bundle.values[phone_train.sequence_row.to_numpy()]).mean(
            (0, 2), keepdim=True
        ),
    )
    combined = report_api["summarize"](suite, phone_suite)
    assert len(pd.read_csv(combined / "results.csv")) == 9
    # Reporting is read-only for predictions and refuses changed source bytes.
    prediction_file = suite / api["PROTOCOLS"][1] / "test_predictions.csv"
    prediction_file.write_text(prediction_file.read_text() + "\n")
    with pytest.raises(ValueError, match="Predictions changed"):
        report_api["summarize"](suite)


def test_phone_disjoint_partitions_preserve_cohort_and_reject_overlap(api, metadata):
    table, _ = api["make_assignments"](metadata)
    phones = api["add_phone_assignments"](table, 2026)
    protocol = api["UNSEEN_PHONE"]
    pd.testing.assert_frame_equal(table, phones.drop(columns=protocol))
    pd.testing.assert_frame_equal(phones, api["add_phone_assignments"](table, 2026))
    for column in ("phone_model", "subject_id"):
        groups = [set(phones.loc[phones[protocol] == s, column]) for s in api["SPLITS"]]
        assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    subject = phones.subject_id.iloc[0]
    destination = "test" if phones[protocol].iloc[0] != "test" else "train"
    phones.loc[phones.subject_id == subject, protocol] = destination
    with pytest.raises(ValueError, match="Phone model leakage"):
        api["audit_assignments"](phones)
