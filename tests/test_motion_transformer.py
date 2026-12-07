"""CPU tests for architecture, training partition isolation and checkpoint reuse."""

# ruff: noqa: E402 -- skip the module before importing optional torch-dependent code
import json
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from humidb_research.motion_transformer import (
    SensorPatchEncoder,
    TransformerSpec,
    development_partitions,
    run_transformer,
)
from humidb_research.sequences import SequenceBundle, SequenceSpec, write_sequence_bundle


def _bundle():
    n = 80
    return SequenceBundle(
        values=np.random.default_rng(5).normal(size=(n, 2, 16)).astype(np.float32),
        sample_ids=tuple(f"sample{i}" for i in range(n)),
        subject_ids=tuple(f"s{i // 10}" for i in range(n)),
        session_ids=("Sesion1",) * n,
        labels=np.arange(n) % 10,
        channel_names=("nacc__x", "gyro__x"),
        spec=SequenceSpec(sensors=("sensor_nacc.csv", "sensor_gyro.csv"), length=16),
    )


def test_forward_gradient_and_checkpoint_roundtrip():
    torch.set_num_threads(1)
    spec = TransformerSpec(width=16, layers=2, dropout=0)
    model = SensorPatchEncoder(("nacc__x", "gyro__x"), 16, spec)
    x = torch.randn(3, 2, 16)
    model.fit_normalization(x)
    model(x).sum().backward()
    assert model.projections[0].weight.grad is not None
    assert model.encode(x).shape == (3, 16)
    assert not torch.equal(model.blocks[0].linear1.weight, model.blocks[1].linear1.weight)
    restored = SensorPatchEncoder(model.channels, 16, spec)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(model.eval()(x), restored.eval()(x))


def test_inner_roles_do_not_use_outer_validation_or_test():
    bundle = _bundle()
    splits = np.array(["train"] * 60 + ["validation"] * 10 + ["test"] * 10)
    fit, stop, train, validation = development_partitions(bundle, splits, TransformerSpec())
    subjects = np.asarray(bundle.subject_ids)
    assert not set(subjects[fit]) & set(subjects[stop])
    assert set(fit) | set(stop) == set(train)
    assert not (set(fit) | set(stop)) & set(validation)
    splits[0] = "test"
    with pytest.raises(ValueError, match="Subject leakage"):
        development_partitions(bundle, splits, TransformerSpec())


def test_cpu_run_has_no_test_outputs(tmp_path):
    bundle = _bundle()
    extraction = tmp_path / "extraction"
    write_sequence_bundle(extraction / "sequences", bundle)
    (extraction / "subject_split.json").write_text(
        json.dumps(
            {"train": [f"s{i}" for i in range(5)], "validation": ["s5", "s6"], "test": ["s7"]}
        )
    )
    run = run_transformer(
        extraction,
        TransformerSpec(width=8, layers=1, epochs=1, batch_size=32, cpu_threads=1),
        output_root=tmp_path / "runs",
        device_name="cpu",
    )
    metrics = json.loads((run / "metrics.json").read_text())
    assert set(metrics["splits"]) == {"train", "validation"}
    assert not metrics["test_evaluated"]
    checkpoint = torch.load(run / "checkpoint.pt", weights_only=True)
    assert "input_scale" in checkpoint["state_dict"]
    with np.load(run / "embeddings.npz") as embeddings:
        assert len(embeddings["sample_ids"]) == 70
    assert (run / "figures/learning_curve.png").exists()


@pytest.mark.parametrize("mode", ["simclr", "supcon", "supcon_pairs", "supcon_hard"])
def test_pretraining_is_fit_only_and_saved(tmp_path, monkeypatch, mode):
    import humidb_research.motion_transformer as module

    bundle = _bundle()
    bundle = replace(
        bundle, spec=replace(bundle.spec, normalization="none", alignment="shared_overlap")
    )
    extraction = tmp_path / "extraction"
    write_sequence_bundle(extraction / "sequences", bundle)
    (extraction / "subject_split.json").write_text(
        json.dumps(
            {"train": [f"s{i}" for i in range(5)], "validation": ["s5", "s6"], "test": ["s7"]}
        )
    )
    observed = []
    original = module._pretrain

    def audited_pretrain(model, x, y, fit, *args, **kwargs):
        observed.append(set(fit))
        assert len(x) == 70  # No test tensors even in the development torch storage.
        assert max(fit) < 50
        torch.testing.assert_close(model.input_mean, x[fit].mean(dim=(0, 2), keepdim=True))
        return original(model, x, y, fit, *args, **kwargs)

    monkeypatch.setattr(module, "_pretrain", audited_pretrain)
    run = run_transformer(
        extraction,
        TransformerSpec(
            width=8,
            layers=1,
            epochs=1,
            batch_size=32,
            cpu_threads=1,
            contrastive="simclr" if mode == "simclr" else "supcon",
            pretrain_epochs=1,
            augmentation_noise_std=0.01,
            augmentation_shift_steps=1,
            positive_policy="all" if mode == "simclr" else "cross_subject",
            negative_pairs=("4:9",) if mode == "supcon_pairs" else (),
            negative_pair_weight=2 if mode == "supcon_pairs" else 1,
            hard_negative_beta=2 if mode == "supcon_hard" else 0,
        ),
        output_root=tmp_path / "runs",
        device_name="cpu",
    )
    assert observed[0] < observed[1] == set(range(50))
    assert (run / "inner_pretrain.pt").exists() and (run / "refit_pretrain.pt").exists()
    assert (run / "pretrain_history.csv").exists()
    assert (run / "figures/pretrain_curve.png").exists()
    checkpoint = torch.load(run / "checkpoint.pt", weights_only=True)
    model = SensorPatchEncoder(
        tuple(checkpoint["config"]["channels"]),
        16,
        TransformerSpec(**checkpoint["config"]["model"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    assert not checkpoint["config"]["test_evaluated"]
    assert "projection_state_dict" not in checkpoint
    pretrain = torch.load(run / "refit_pretrain.pt", weights_only=True)
    assert "projection_state_dict" in pretrain
    if mode in {"supcon_pairs", "supcon_hard"}:
        events = [json.loads(s) for s in (run / "events.jsonl").read_text().splitlines()]
        for event in (e for e in events if e["event"] == "pretrain_epoch_completed"):
            assert event["negative_weight_sum"] == pytest.approx(event["negative_pairs"], rel=1e-6)
            assert event["emphasized_negative_pairs"] > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"contrastive": "supcon"},
        {"pretrain_epochs": 2},
        {"positive_policy": "cross_device"},
        {"contrastive": "simclr", "pretrain_epochs": 2},
        {"temperature": float("nan")},
        {"augmentation_noise_std": -0.1},
        {"pretrain_epochs": 1.5},
        {"hard_negative_beta": 2},
    ],
)
def test_invalid_contrastive_settings_fail_fast(kwargs):
    with pytest.raises(ValueError):
        TransformerSpec(**kwargs)


def test_training_seeds_can_change_without_changing_inner_subjects():
    bundle = _bundle()
    splits = np.array(["train"] * 60 + ["validation"] * 10 + ["test"] * 10)
    first = development_partitions(bundle, splits, TransformerSpec(seed=2026, inner_seed=2026))
    second = development_partitions(bundle, splits, TransformerSpec(seed=2027, inner_seed=2026))
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


def test_ablation_negative_controls_are_isolated_and_keep_shared_budgets():
    import runpy
    from pathlib import Path

    variant_spec = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/run_contrastive_ablation.py")
    )["variant_spec"]
    base = TransformerSpec(
        contrastive="supcon",
        pretrain_epochs=10,
        augmentation_noise_std=0.01,
        inner_seed=2026,
        negative_pairs=("4:9",),
        negative_pair_weight=2,
        hard_negative_beta=2,
    )
    for variant in ("baseline", "augmented", "simclr", "supcon", "supcon_pairs", "supcon_hard"):
        spec = variant_spec(base, variant, 2027)
        assert spec.seed == 2027 and spec.inner_seed == 2026
        assert spec.learning_rate == base.learning_rate and spec.epochs == base.epochs
        assert bool(spec.negative_pairs) == (variant == "supcon_pairs")
        assert (spec.hard_negative_beta > 0) == (variant == "supcon_hard")
        assert (spec.negative_pair_weight > 1) == (variant == "supcon_pairs")
    with pytest.raises(ValueError, match="needs negative_pairs"):
        variant_spec(replace(base, negative_pairs=(), negative_pair_weight=1), "supcon_pairs", 2026)


def test_augmentation_rejects_legacy_normalization_before_creating_run(tmp_path):
    bundle = _bundle()
    extraction = tmp_path / "extraction"
    write_sequence_bundle(extraction / "sequences", bundle)
    (extraction / "subject_split.json").write_text(
        json.dumps(
            {"train": [f"s{i}" for i in range(5)], "validation": ["s5", "s6"], "test": ["s7"]}
        )
    )
    with pytest.raises(ValueError, match="raw-unit"):
        run_transformer(
            extraction,
            TransformerSpec(augmentation_noise_std=0.01),
            output_root=tmp_path / "runs",
            device_name="cpu",
        )
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("weighting", ["none", "pairs", "online"])
def test_cuda_fp16_contrastive_optimizer_step(weighting):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable; exercised separately on the RTX 2080")
    from humidb_research.motion_contrastive import ProjectionHead, contrastive_loss

    torch.manual_seed(2026)
    model = SensorPatchEncoder(("nacc__x", "gyro__x"), 128, TransformerSpec()).cuda()
    projection = ProjectionHead(64, 64).cuda()
    optimizer = torch.optim.AdamW([*model.parameters(), *projection.parameters()], lr=0.001)
    scaler = torch.amp.GradScaler("cuda")
    original = model.projections[0].weight.detach().clone()
    with torch.autocast("cuda", dtype=torch.float16):
        z = projection(model.encode(torch.randn(32, 2, 128, device="cuda")))
    loss, _ = contrastive_loss(
        z,
        temperature=0.1,
        labels=torch.arange(16) % 10,
        domains=torch.arange(16),
        negative_pairs=("4:9",) if weighting == "pairs" else (),
        negative_pair_weight=2 if weighting == "pairs" else 1,
        hard_negative_beta=2 if weighting == "online" else 0,
    )
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    assert torch.isfinite(loss)
    assert not torch.equal(original, model.projections[0].weight)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_device_metadata_is_joined_by_sample_id_and_not_row_position(tmp_path, monkeypatch):
    import pandas as pd

    from humidb_research.digit_study import LoadedDigitFeatures
    from humidb_research.motion_transformer import _device_domains

    bundle = _bundle()
    splits = np.array(["train"] * 50 + ["validation"] * 20 + ["test"] * 10)
    table = bundle.frame().assign(
        split=splits, device__model=[f"phone{i // 20}" for i in range(80)]
    )
    shuffled = table.sample(frac=1, random_state=1)
    monkeypatch.setattr(
        "humidb_research.digit_study.load_digit_features",
        lambda _: LoadedDigitFeatures(shuffled, tmp_path / "features.csv", {}, True),
    )
    codes = _device_domains(tmp_path, bundle, splits)
    assert codes.tolist() == [i // 20 for i in range(80)]
    shuffled.loc[shuffled.sample_id == "sample0", "subject_id"] = "wrong"
    with pytest.raises(ValueError, match="association mismatch"):
        _device_domains(tmp_path, bundle, splits)
    shuffled.loc[shuffled.sample_id == "sample0", "subject_id"] = "s0"
    shuffled.loc[shuffled.sample_id == "sample0", "device__model"] = pd.NA
    with pytest.raises(ValueError, match="Missing/unknown"):
        _device_domains(tmp_path, bundle, splits)
