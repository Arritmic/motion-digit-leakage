"""Physical units, context isolation and backward-compatible encoder tests."""

import numpy as np
import pytest
import torch

from humidb_research.motion_context import ContextPatchEncoder, derived_channels
from humidb_research.motion_transformer import SensorPatchEncoder, TransformerSpec, _seed


def test_derivatives_and_integrals_use_actual_seconds():
    durations = np.array([1.0, 2.0])
    time = durations[:, None] * np.linspace(0, 1, 17)
    values = np.stack([3 * time] * 3 + [5 * time] * 3, axis=1)
    channels = tuple(f"{s}__{a}" for s in ("lacc", "gyro") for a in "xyz")
    result, names = derived_channels(values, channels, durations, derivatives=True, integrated=True)
    np.testing.assert_allclose(result[:, names.index("lacc__jerk_x")], 3)
    np.testing.assert_allclose(result[:, names.index("gyro__angular_acceleration_x")], 5)
    np.testing.assert_allclose(result[:, names.index("lacc__integral_x")], 1.5 * time**2)
    np.testing.assert_array_equal(result[:, :6], values.astype(np.float32))
    with pytest.raises(ValueError, match="positive"):
        derived_channels(values, channels, np.zeros(2), derivatives=True, integrated=False)


def test_constant_context_is_exactly_no_information():
    torch.set_num_threads(1)
    spec = TransformerSpec(width=8, heads=2, layers=1, dropout=0)
    channels = ("nacc__x", "gyro__x")
    x = torch.randn(6, 2, 16)
    packed = torch.cat([x, torch.ones(6, 1, 16)], dim=1)
    _seed(1)
    baseline = SensorPatchEncoder(channels, 16, spec)
    _seed(1)
    context = ContextPatchEncoder(channels, 16, spec, ("portrait",))
    baseline.fit_normalization(x[:4])
    context.fit_normalization(packed[:4])
    torch.testing.assert_close(baseline.eval()(x), context.eval()(packed), rtol=0, atol=0)
    context(packed).sum().backward()
    assert torch.count_nonzero(context.context_film.weight.grad) == 0
    assert context.context_mean.item() == 1
    assert context.context_scale.item() == 1


def test_context_normalization_train_only_and_checkpoint_roundtrip():
    spec = TransformerSpec(width=8, heads=2, layers=1, dropout=0)
    model = ContextPatchEncoder(("nacc__x",), 16, spec, ("duration",))
    x = torch.zeros(3, 2, 16)
    x[:, 1] = torch.tensor([1.0, 3.0, 100.0])[:, None]
    model.fit_normalization(x[:2])
    assert model.context_mean.item() == 2
    assert model.context_scale.item() == 1
    clone = ContextPatchEncoder(("nacc__x",), 16, spec, ("duration",))
    clone.load_state_dict(model.state_dict())
    torch.testing.assert_close(clone.eval()(x), model.eval()(x))


def test_matched_runner_and_retrospective_checkpoint_reuse(tmp_path, monkeypatch):
    import importlib.util
    from dataclasses import asdict
    from pathlib import Path
    from types import SimpleNamespace

    import pandas as pd

    definition = importlib.util.spec_from_file_location(
        "context_runner", Path(__file__).parents[1] / "scripts/run_motion_context_ablation.py"
    )
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    channels = tuple(f"{s}__{a}" for s in ("nacc", "lacc", "gyro") for a in "xyz")
    channels += ("grav__value",)
    values = np.random.default_rng(8).normal(size=(80, len(channels), 16)).astype(np.float32)
    table = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(80)],
            "subject_id": [f"p{i // 10}" for i in range(80)],
            "session_id": "s1",
            "label": np.arange(80) % 10,
            "split": ["train"] * 40 + ["validation"] * 20 + ["test"] * 20,
            "control__orientation_first__nacc": 1.0,
        }
    )
    bundle = SimpleNamespace(
        values=values,
        channel_names=channels,
        durations_s=np.ones(80),
        spec=SimpleNamespace(length=16),
    )
    model = TransformerSpec(width=8, heads=2, layers=1, epochs=1, batch_size=20, cpu_threads=1)
    config = {
        "arms": ["baseline", "duration_control"],
        "seeds": [1],
        "model": asdict(model),
        "extraction": "unused",
        "source_sha256": {},
    }
    monkeypatch.setattr(module, "verified", lambda _: config)
    monkeypatch.setattr(module, "inputs", lambda _: (bundle, table))
    module.write(tmp_path / "protocol.json", config)
    with pytest.raises(ValueError, match="ALL"):
        module.run(tmp_path, "cpu", test=True, authorize=True)
    module.run(tmp_path, "cpu", test=False)
    left = pd.read_csv(tmp_path / "baseline-seed1/validation_predictions.csv")
    # All synthetic durations are one second: train-centered context is zero.
    right = pd.read_csv(tmp_path / "duration_control-seed1/validation_predictions.csv")
    pd.testing.assert_frame_equal(left, right, check_exact=True)
    assert not list(tmp_path.glob("*/retrospective_test"))
    with pytest.raises(ValueError, match="explicitly"):
        module.run(tmp_path, "cpu", test=True)
    module.run(tmp_path, "cpu", test=True, authorize=True)
    for arm in config["arms"]:
        result = module.read(tmp_path / f"{arm}-seed1/retrospective_test/metrics.json")
        assert result["validation_reproduced"] and result["test_evaluated"]
    report = module.summarize(tmp_path)
    assert (report / "results.csv").exists()


def test_unpublished_arm_is_unavailable_and_baseline_keeps_norms():
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    import pandas as pd

    definition = importlib.util.spec_from_file_location(
        "context_norm_runner", Path(__file__).parents[1] / "scripts/run_motion_context_ablation.py"
    )
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    channels = (
        "grav__magnitude",
        "grav__value",
        *(
            f"{sensor}__{axis}"
            for sensor in ("gyro", "lacc", "nacc")
            for axis in ("magnitude", "x", "y", "z")
        ),
    )
    values = np.arange(2 * len(channels) * 4, dtype=np.float32).reshape(2, len(channels), 4)
    bundle = SimpleNamespace(
        values=values,
        channel_names=channels,
        durations_s=np.ones(2),
        spec=SimpleNamespace(length=4),
    )
    table = pd.DataFrame({"control__orientation_first__nacc": [1.0, 1.0]})
    assert "no_norms" not in module.ARMS
    with pytest.raises(KeyError):
        module.pack(bundle, table, "no_norms")
    baseline, baseline_channels, _ = module.pack(bundle, table, "baseline")
    assert baseline_channels == channels and baseline.shape == values.shape


def test_phone_assignments_are_disjoint_and_preserve_tensor_order():
    import importlib.util
    from pathlib import Path

    import pandas as pd

    from humidb_research.sequences import SequenceBundle, SequenceSpec

    definition = importlib.util.spec_from_file_location(
        "context_phone_runner", Path(__file__).parents[1] / "scripts/run_motion_context_ablation.py"
    )
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    table = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(60)],
            "subject_id": [f"p{i // 10}" for i in range(60)],
            "session_id": "session1",
            "label": np.arange(60) % 10,
            "device__model": ["A"] * 20 + ["B"] * 20 + ["C"] * 20,
        }
    )
    bundle = SequenceBundle(
        values=np.zeros((60, 1, 16), dtype=np.float32),
        sample_ids=tuple(table.sample_id),
        subject_ids=tuple(table.subject_id),
        session_ids=tuple(table.session_id),
        labels=table.label.to_numpy(),
        channel_names=("nacc__x",),
        spec=SequenceSpec(sensors=("sensor_nacc.csv",), length=16),
    )
    assignments = table.copy()
    assignments["phone_model"] = assignments["device__model"].str.lower()
    assignments["unseen_phone_unseen_subject"] = (
        ["train"] * 20 + ["validation"] * 20 + ["test"] * 20
    )
    shuffled = assignments.sample(frac=1, random_state=2)
    selected, kept = module.apply_phone_assignments(bundle, table, shuffled)
    assert selected.sample_ids == bundle.sample_ids
    assert kept.split.tolist() == assignments.unseen_phone_unseen_subject.tolist()
    broken = assignments.copy()
    broken.loc[:9, "unseen_phone_unseen_subject"] = "validation"
    with pytest.raises(ValueError, match="phone_model"):
        module.apply_phone_assignments(bundle, table, broken)
    broken = assignments.copy()
    broken.loc[0, "unseen_phone_unseen_subject"] = "validation"
    with pytest.raises(ValueError, match="subject_id"):
        module.apply_phone_assignments(bundle, table, broken)
    broken = assignments.copy()
    broken.loc[0, "label"] = 9
    with pytest.raises(ValueError, match="metadata mismatch"):
        module.apply_phone_assignments(bundle, table, broken)
