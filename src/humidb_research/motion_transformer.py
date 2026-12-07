"""Small sensor-patch encoder and subject-safe development training.

No absolute timestamp, duration, phone metadata, touch value, or task index is
passed to the network. The supplied stroke boundaries are still touch-oracle
boundaries, so this is NOT an end-to-end sensor-only segmentation attack.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.amp.grad_scaler import GradScaler

from humidb_research.experiments import EventLogger, _provenance
from humidb_research.generalization import subject_cluster_bootstrap
from humidb_research.models import _classification_metrics, _sklearn_modules
from humidb_research.motion_contrastive import (
    MotionAugmenter,
    ProjectionHead,
    contrastive_loss,
    validate_negative_weighting,
)
from humidb_research.sequence_models import bundle_from_split_document
from humidb_research.sequences import SequenceBundle, _sha256_file, load_sequence_bundle


@dataclass(frozen=True)
class TransformerSpec:
    """Edit these defaults or use CLI overrides; every value is saved with a run."""

    seed: int = 2026
    inner_seed: int | None = (
        None  # Set separately to repeat training seeds on fixed inner subjects.
    )
    patch_size: int = 8
    stride: int = 4
    width: int = 64
    heads: int = 4
    layers: int = 2
    dropout: float = 0.15
    position: str = "sinusoidal"  # 'none' is a useful temporal-order ablation.
    sensor_embedding: bool = True
    epochs: int = 40
    patience: int = 8
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    label_smoothing: float = 0.05
    inner_fraction: float = 0.15
    amp: bool = True  # CUDA FP16; RTX 2080 does not have native BF16 support.
    cpu_threads: int = 4
    drop_channels: tuple[str, ...] = ()  # Exact tensor channel names, e.g. grav__magnitude.
    # All new behavior is opt-in; legacy no-augmentation checkpoints still load.
    augmentation_noise_std: float = 0.0  # Fraction of fit-only channel std, NOT raw SI units.
    augmentation_shift_steps: int = 0  # Shared across sensors; no circular roll.
    contrastive: str = "none"  # none / simclr (unlabeled) / supcon (digit-labeled).
    pretrain_epochs: int = 0  # Fixed ahead of evaluation, repeated fresh for full refit.
    temperature: float = 0.1
    projection_dim: int = 64
    positive_policy: str = "all"  # all / cross_subject / cross_device (phone MODEL string).
    # Optional SUPERVISED negative priors; pairs are undirected and user-declared.
    negative_pairs: tuple[str, ...] = ()  # Example: ("4:9", "6:8", "3:6", "1:7").
    negative_pair_weight: float = 1.0  # Relative prior; mean negative weight stays one.
    hard_negative_beta: float = 0.0  # exp(beta * cosine), detached, train minibatch only.

    def __post_init__(self) -> None:
        for name in (
            "patch_size",
            "stride",
            "width",
            "heads",
            "layers",
            "epochs",
            "patience",
            "batch_size",
            "cpu_threads",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.width % self.heads or self.width % 2:
            raise ValueError("width must be even and divisible by heads")
        if not 0 < self.inner_fraction < 0.5:
            raise ValueError("inner_fraction must be in (0, 0.5)")
        if self.position not in {"sinusoidal", "none"}:
            raise ValueError("position must be sinusoidal or none")
        if not 0 <= self.dropout < 1 or not 0 <= self.label_smoothing < 1:
            raise ValueError("dropout and label_smoothing must be in [0, 1)")
        if self.seed < 0 or self.stride > self.patch_size:
            raise ValueError("seed must be nonnegative and stride cannot skip patches")
        if self.inner_seed is not None and (
            isinstance(self.inner_seed, bool)
            or not isinstance(self.inner_seed, int)
            or self.inner_seed < 0
        ):
            raise ValueError("inner_seed must be a nonnegative integer or None")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative and finite")
        if self.contrastive not in {"none", "simclr", "supcon"}:
            raise ValueError("contrastive must be none, simclr or supcon")
        if self.positive_policy not in {"all", "cross_subject", "cross_device"}:
            raise ValueError("Unknown positive_policy")
        if self.positive_policy != "all" and self.contrastive != "supcon":
            raise ValueError("Domain-conditioned positive_policy requires supcon")
        for name in ("pretrain_epochs", "augmentation_shift_steps", "projection_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.projection_dim < 1 or not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("projection_dim and temperature must be positive")
        if (
            not math.isfinite(self.augmentation_noise_std)
            or not 0 <= self.augmentation_noise_std <= 0.1
        ):
            raise ValueError("augmentation_noise_std must be in [0, 0.1]")
        if (self.contrastive == "none") != (self.pretrain_epochs == 0):
            raise ValueError("Set pretrain_epochs > 0 exactly when enabling contrastive learning")
        if self.contrastive != "none" and self.batch_size < 2:
            raise ValueError("Contrastive batch_size must be at least two")
        if self.contrastive != "none" and (
            not self.augmentation_noise_std and not self.augmentation_shift_steps
        ):
            raise ValueError("Contrastive learning requires non-identical augmented views")
        validate_negative_weighting(
            self.negative_pairs, self.negative_pair_weight, self.hard_negative_beta
        )
        if (self.negative_pairs or self.hard_negative_beta) and self.contrastive != "supcon":
            raise ValueError("Negative weighting requires supcon, not label-free SSL")

    @property
    def augmented(self) -> bool:
        return bool(self.augmentation_noise_std or self.augmentation_shift_steps)


class SensorPatchEncoder(nn.Module):
    """[B,C,T] -> sensor-specific patches + time/sensor IDs -> [B,width].

    Unlike the CSI example, time is NOT averaged before attention. Each sensor
    gets a separate projection (acceleration and angular velocity have different
    units). Joint attention can then connect sensors and different stroke phases.
    """

    position: Tensor
    input_mean: Tensor
    input_scale: Tensor

    def __init__(self, channels: tuple[str, ...], length: int, spec: TransformerSpec) -> None:
        super().__init__()
        if spec.patch_size > length or (length - spec.patch_size) % spec.stride:
            raise ValueError("patch_size/stride must cover the full sequence without a tail")
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("channels must be nonempty and unique")
        self.spec = spec
        self.channels = channels
        sensors = sorted({name.split("__")[0] for name in channels})
        self.groups = [
            [i for i, name in enumerate(channels) if name.split("__")[0] == sensor]
            for sensor in sensors
        ]
        self.projections = nn.ModuleList(
            [
                nn.Conv1d(len(group), spec.width, spec.patch_size, stride=spec.stride)
                for group in self.groups
            ]
        )
        patches = 1 + (length - spec.patch_size) // spec.stride
        position = torch.zeros(1, patches, spec.width)
        if spec.position == "sinusoidal":
            angles = torch.arange(patches).float()[:, None] * torch.exp(
                torch.arange(0, spec.width, 2).float() * (-math.log(10000.0) / spec.width)
            )
            position[0, :, 0::2], position[0, :, 1::2] = angles.sin(), angles.cos()
        self.register_buffer("position", position)
        self.sensor_ids = nn.Parameter(torch.empty(len(sensors), 1, spec.width))
        nn.init.normal_(self.sensor_ids, std=0.02)
        # Construct layers separately: TransformerEncoder clones a layer with
        # identical initial parameters unless explicitly reinitialized.
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    spec.width,
                    spec.heads,
                    dim_feedforward=4 * spec.width,
                    dropout=spec.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(spec.layers)
            ]
        )
        self.norm = nn.LayerNorm(spec.width)
        self.head = nn.Linear(spec.width, 10)
        # Normalization is saved IN the checkpoint and fitted only on the
        # actual fit subjects (inner fit during selection, outer train on refit).
        self.register_buffer("input_mean", torch.zeros(1, len(channels), 1))
        self.register_buffer("input_scale", torch.ones(1, len(channels), 1))

    def fit_normalization(self, values: Tensor) -> None:
        self.input_mean.copy_(values.mean(dim=(0, 2), keepdim=True))
        scale = values.std(dim=(0, 2), keepdim=True, correction=0)
        self.input_scale.copy_(torch.where(scale > 1e-6, scale, 1.0))

    def encode(self, values: Tensor) -> Tensor:
        values = (values - self.input_mean) / self.input_scale
        tokens = []
        for index, (group, projection) in enumerate(
            zip(self.groups, self.projections, strict=True)
        ):
            token = projection(values[:, group]).transpose(1, 2) + self.position
            if self.spec.sensor_embedding:
                token = token + self.sensor_ids[index]
            tokens.append(token)
        encoded = torch.cat(tokens, dim=1)
        for block in self.blocks:
            encoded = block(encoded)
        return cast(Tensor, self.norm(encoded).mean(dim=1))

    def forward(self, values: Tensor) -> Tensor:
        return cast(Tensor, self.head(self.encode(values)))


def development_partitions(
    bundle: SequenceBundle, splits: np.ndarray[Any, Any], spec: TransformerSpec
) -> tuple[np.ndarray[Any, Any], ...]:
    """Select inner stopping subjects ONLY from the frozen outer training set."""
    if splits.shape != (len(bundle.sample_ids),) or not set(splits) <= {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("Invalid split vector")
    subjects = np.asarray(bundle.subject_ids)
    for subject in np.unique(subjects):
        if len(set(splits[subjects == subject])) != 1:
            raise ValueError("Subject leakage across partitions")
    train_subjects = np.unique(subjects[splits == "train"])
    if len(train_subjects) < 3:
        raise ValueError("At least three training subjects are required")
    shuffled = np.random.default_rng(
        spec.seed if spec.inner_seed is None else spec.inner_seed
    ).permutation(train_subjects)
    n_stop = max(1, math.ceil(len(shuffled) * spec.inner_fraction))
    stop = np.flatnonzero(np.isin(subjects, shuffled[:n_stop]))
    fit = np.flatnonzero(np.isin(subjects, shuffled[n_stop:]))
    train, validation = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "validation")
    for name, indices in (
        ("inner_fit", fit),
        ("inner_stop", stop),
        ("train", train),
        ("validation", validation),
    ):
        if set(bundle.labels[indices]) != set(range(10)):
            raise ValueError(f"{name} must contain all ten classes")
    return fit, stop, train, validation


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _predict(
    model: SensorPatchEncoder,
    x: Tensor,
    indices: np.ndarray[Any, Any],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray[Any, Any], ...]:
    model.eval()
    probabilities, embeddings = [], []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            embedding = model.encode(x[indices[start : start + batch_size]].to(device))
            embeddings.append(embedding.cpu().numpy())
            probabilities.append(model.head(embedding).softmax(dim=1).cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(embeddings)


def _fit(
    model: SensorPatchEncoder,
    x: Tensor,
    y: Tensor,
    fit: np.ndarray[Any, Any],
    stop: np.ndarray[Any, Any] | None,
    spec: TransformerSpec,
    epochs: int,
    device: torch.device,
    logger: EventLogger,
    stage: str,
    augmenter: MotionAugmenter | None = None,
) -> int:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay
    )
    # Fixed LR makes the selected epoch budget reproducible on the full refit.
    criterion = nn.CrossEntropyLoss(label_smoothing=spec.label_smoothing)
    amp = spec.amp and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=amp)
    generator = np.random.default_rng(spec.seed)
    best_loss, best_epoch = math.inf, 1
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        total_loss = 0.0
        order = generator.permutation(fit)
        for start in range(0, len(order), spec.batch_size):
            indices = order[start : start + spec.batch_size]
            batch, target = x[indices].to(device), y[indices].to(device)
            if augmenter is not None:
                batch = augmenter(batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = criterion(model(batch), target)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            torch.autograd.backward(scaler.scale(loss))
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(indices)
        event: dict[str, Any] = {
            "stage": stage,
            "epoch": epoch,
            "train_loss": total_loss / len(fit),
        }
        if stop is not None:
            probability, _ = _predict(model, x, stop, spec.batch_size, device)
            truth = y[stop].numpy()
            stop_loss = float(
                -np.log(np.maximum(probability[np.arange(len(stop)), truth], 1e-12)).mean()
            )
            event.update(
                inner_loss=stop_loss,
                inner_accuracy=float((probability.argmax(axis=1) == truth).mean()),
            )
            if stop_loss < best_loss - 1e-5:
                best_loss, best_epoch = stop_loss, epoch
        event["seconds"] = time.perf_counter() - started
        logger.log("epoch_completed", **event)
        print(json.dumps(event), flush=True)
        if stop is not None and epoch - best_epoch >= spec.patience:
            break
    return best_epoch if stop is not None else epochs


def _pretrain(
    model: SensorPatchEncoder,
    x: Tensor,
    y: Tensor,
    fit: np.ndarray[Any, Any],
    domains: Tensor | None,
    spec: TransformerSpec,
    device: torch.device,
    logger: EventLogger,
    stage: str,
    augmenter: MotionAugmenter,
    checkpoint: Path,
) -> None:
    """Fixed-budget pretraining on exactly the current fit indices, never stop/val/test."""
    projection = ProjectionHead(spec.width, spec.projection_dim).to(device)
    parameters = [*model.parameters(), *projection.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=spec.learning_rate, weight_decay=spec.weight_decay)
    amp = spec.amp and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=amp)
    generator = np.random.default_rng(spec.seed)
    for epoch in range(1, spec.pretrain_epochs + 1):
        started = time.perf_counter()
        model.train()
        projection.train()
        order = generator.permutation(fit)
        # Merge a singleton tail so every recording is used and negatives exist.
        batches = list(np.array_split(order, max(1, math.ceil(len(order) / spec.batch_size))))
        if min(map(len, batches)) < 2:
            raise ValueError("Too few fit recordings for contrastive minibatches")
        total_loss = 0.0
        counts: dict[str, float] = {}
        for indices in batches:
            batch = x[indices].to(device)
            views = torch.cat((augmenter(batch), augmenter(batch)))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                projected = projection(model.encode(views))
            # No autocast for normalized similarities / temperature / log-sum-exp.
            loss, facts = contrastive_loss(
                projected,
                temperature=spec.temperature,
                labels=y[indices] if spec.contrastive == "supcon" else None,
                domains=domains[indices] if domains is not None else None,
                negative_pairs=spec.negative_pairs,
                negative_pair_weight=spec.negative_pair_weight,
                hard_negative_beta=spec.hard_negative_beta,
            )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite contrastive loss")
            torch.autograd.backward(scaler.scale(loss))
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(indices)
            for name, count in facts.items():
                counts[name] = counts.get(name, 0) + count
        if spec.positive_policy != "all" and not counts["cross_recording_positive_pairs"]:
            raise ValueError("No cross-domain positives observed; cannot claim domain pairing")
        event = {
            "stage": stage,
            "epoch": epoch,
            "train_loss": total_loss / len(fit),
            "objective": spec.contrastive,
            "positive_policy": spec.positive_policy,
            "listed_digit_pairs": list(spec.negative_pairs),
            "negative_pair_weight": spec.negative_pair_weight,
            "hard_negative_beta": spec.hard_negative_beta,
            "negative_weight_normalization": "per-anchor mean one; detached",
            "fit_recordings": len(fit),
            "seconds": time.perf_counter() - started,
            **counts,
        }
        logger.log("pretrain_epoch_completed", **event)
        print(json.dumps(event), flush=True)
    torch.save(
        {
            "encoder_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "projection_state_dict": {k: v.cpu() for k, v in projection.state_dict().items()},
            "model_spec": asdict(spec),
            "stage": stage,
            "epochs": spec.pretrain_epochs,
        },
        checkpoint,
    )


def _device_domains(
    extraction: Path, bundle: SequenceBundle, splits: np.ndarray[Any, Any]
) -> Tensor:
    """Verified metadata join. Device strings are pair constraints, NOT model inputs."""
    from humidb_research.digit_study import load_digit_features

    loaded = load_digit_features(extraction)
    table = loaded.table
    if not loaded.checksum_verified or table.sample_id.duplicated().any():
        raise ValueError("Device pairing requires a verified, unique feature-table index")
    if "device__model" not in table or set(table.sample_id) != set(bundle.sample_ids):
        raise ValueError("Device metadata missing or cohort mismatch")
    table = table.set_index("sample_id").loc[list(bundle.sample_ids)]
    for actual, expected in (
        (table.subject_id.astype(str), bundle.subject_ids),
        (table.label, bundle.labels),
        (table.split, splits),
    ):
        if not np.array_equal(np.asarray(actual), np.asarray(expected)):
            raise ValueError("Device metadata row association mismatch")
    # Do not infer a common device from missing metadata, or treat unknown as a phone.
    development = table.loc[table.split != "test", "device__model"]
    if (
        development.isna().any()
        or development.astype(str)
        .str.strip()
        .str.lower()
        .isin(("", "unknown", "none", "nan", "null"))
        .any()
    ):
        raise ValueError("Missing/unknown development device model")
    if table[table.split != "test"].groupby("subject_id")["device__model"].nunique().gt(1).any():
        raise ValueError("Each subject must have one resolved device model")
    codes, _ = pd.factorize(
        table["device__model"].astype(str).str.strip().str.casefold(), sort=True
    )
    return torch.from_numpy(codes.astype(np.int64))


def run_transformer(
    extraction: Path, spec: TransformerSpec, *, output_root: Path, device_name: str = "cuda"
) -> Path:
    """Select epoch count on inner subjects, refit, score outer validation once.

    Deliberately has no evaluate-test switch: final sealed evaluation must use
    a frozen saved checkpoint after the study protocol is agreed.
    """
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu for smoke tests")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(spec.cpu_threads)
    bundle = load_sequence_bundle(extraction / "sequences")
    if bundle.spec.length_policy != "duration_normalized":
        raise ValueError("Only duration_normalized is supported until padding masks are exported")
    split_path = extraction / "subject_split.json"
    splits = bundle_from_split_document(bundle, json.loads(split_path.read_text()))
    fit, stop, train, validation = development_partitions(bundle, splits, spec)
    unknown = set(spec.drop_channels) - set(bundle.channel_names)
    if unknown:
        raise ValueError(f"Unknown drop_channels: {sorted(unknown)}")
    keep = [i for i, name in enumerate(bundle.channel_names) if name not in spec.drop_channels]
    channels = tuple(bundle.channel_names[i] for i in keep)
    if spec.augmented and (
        bundle.spec.normalization != "none" or bundle.spec.alignment != "shared_overlap"
    ):
        raise ValueError(
            "Motion augmentation requires raw-unit (normalization=none), "
            "shared_overlap sequences; re-extract, do not invert legacy z-scores"
        )
    if spec.augmentation_shift_steps > bundle.spec.length // 8:
        raise ValueError("augmentation_shift_steps is too large for the sequence length")
    domains = None
    if spec.positive_policy == "cross_subject":
        domains = torch.from_numpy(np.unique(bundle.subject_ids, return_inverse=True)[1])
    elif spec.positive_policy == "cross_device":
        domains = _device_domains(extraction, bundle, splits)
    # Never transfer the test sequences to torch or export test embeddings.
    development = np.sort(np.concatenate((train, validation)))
    mapping = {int(old): new for new, old in enumerate(development)}
    x = torch.from_numpy(bundle.values[development][:, keep].copy())
    y = torch.from_numpy(bundle.labels[development].copy())
    if domains is not None:
        domains = domains[development]

    def local(indices: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.array([mapping[int(i)] for i in indices])

    started = datetime.now(UTC)
    directory = output_root / (started.strftime("%Y%m%dT%H%M%S%fZ") + "-sensor-patch-transformer")
    directory.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((extraction / "sequences/sequence_manifest.json").read_text())
    config = {
        "model": asdict(spec),
        "source_extraction": str(extraction.resolve()),
        "source_manifest": manifest,
        "subject_split_sha256": _sha256_file(split_path),
        "channels": channels,
        "length": bundle.spec.length,
        "device_requested": device_name,
        "test_evaluated": False,
        "selection": "inner training subjects: minimum cross entropy; full train refit",
        "contrastive_protocol": "fixed pretrain budget on inner-fit only, then supervised epoch "
        "selection; fresh pretraining and fine-tuning on outer train; no transductive data",
        "metadata_used_as_network_input": False,
    }
    if spec.positive_policy == "cross_device":
        config["pairing_metadata_sha256"] = _sha256_file(extraction / "features.csv")
    _write_json(directory / "run_spec.json", config)
    fit_set, stop_set = set(fit), set(stop)
    pd.DataFrame(
        {
            "subject_id": bundle.subject_ids,
            "outer_split": splits,
            "inner_role": [
                "fit" if i in fit_set else "stop" if i in stop_set else "not_used_for_selection"
                for i in range(len(splits))
            ],
        }
    ).drop_duplicates().to_csv(directory / "subject_roles.csv", index=False)
    provenance = _provenance(
        started_at=started.isoformat(),
        config_sha=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        feature_table_sha=manifest["sequences_sha256"],
        feature_cache_key=manifest["spec_key"],
    )
    provenance.update(
        status="running",
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
    )
    # A commit ID alone is insufficient when running a dirty working tree.
    sources = [*Path(__file__).parent.glob("*.py"), Path(sys.argv[0])]
    snapshot = directory / "source_snapshot"
    snapshot.mkdir()
    for source in sources:
        if source.is_file():
            (snapshot / source.name).write_bytes(source.read_bytes())
    provenance["source_sha256"] = {p.name: _sha256_file(p) for p in snapshot.iterdir()}
    provenance["installed_packages"] = {
        distribution.metadata["Name"]: distribution.version
        for distribution in importlib.metadata.distributions()
    }
    _write_json(directory / "provenance.json", provenance)
    try:
        with EventLogger(directory / "events.jsonl") as logger:
            logger.log("run_started", config=config)
            _seed(spec.seed)
            model = SensorPatchEncoder(channels, bundle.spec.length, spec)
            model.fit_normalization(x[local(fit)])
            model.to(device)
            parameters = sum(p.numel() for p in model.parameters())

            def prepare(stage: str) -> MotionAugmenter | None:
                if not spec.augmented:
                    return None
                fit_indices = local(fit if stage == "inner" else train)
                # Use actual fit-only std, not the normalization fallback of 1
                # for constant channels: a constant sensor should get zero jitter.
                scale = x[fit_indices].std(dim=(0, 2), keepdim=True, correction=0)
                augmenter = MotionAugmenter(
                    channels,
                    scale,
                    noise_std=spec.augmentation_noise_std,
                    shift_steps=spec.augmentation_shift_steps,
                )
                logger.log(
                    "augmentation_configured",
                    stage=stage,
                    channels=list(channels),
                    fit_channel_std=scale.flatten().tolist(),
                    noise_std_fraction=spec.augmentation_noise_std,
                    shift_steps=spec.augmentation_shift_steps,
                )
                if spec.contrastive != "none":
                    _pretrain(
                        model,
                        x,
                        y,
                        fit_indices,
                        domains,
                        spec,
                        device,
                        logger,
                        f"{stage}_pretrain",
                        augmenter,
                        directory / f"{stage}_pretrain.pt",
                    )
                return augmenter

            augmenter = prepare("inner")
            best_epoch = _fit(
                model,
                x,
                y,
                local(fit),
                local(stop),
                spec,
                spec.epochs,
                device,
                logger,
                "inner_selection",
                augmenter,
            )
            del model
            _seed(spec.seed)
            model = SensorPatchEncoder(channels, bundle.spec.length, spec)
            model.fit_normalization(x[local(train)])
            model.to(device)
            augmenter = prepare("refit")
            _fit(
                model,
                x,
                y,
                local(train),
                None,
                spec,
                best_epoch,
                device,
                logger,
                "full_refit",
                augmenter,
            )
            torch.save(
                {
                    "state_dict": model.cpu().state_dict(),
                    "config": config,
                    "selected_epochs": best_epoch,
                },
                directory / "checkpoint.pt",
            )
            model.to(device)
            rows, embeddings, metrics = [], [], {}
            for name, indices in (("train", train), ("validation", validation)):
                probability, embedding = _predict(model, x, local(indices), spec.batch_size, device)
                predicted = probability.argmax(axis=1)
                frame = (
                    bundle.frame()
                    .iloc[indices][["sample_id", "subject_id", "session_id", "label"]]
                    .rename(columns={"label": "true_label"})
                )
                frame["split"], frame["predicted_label"] = name, predicted
                frame["correct"] = predicted == frame.true_label.to_numpy()
                frame["confidence"] = probability.max(axis=1)
                for digit in range(10):
                    frame[f"probability_{digit}"] = probability[:, digit]
                rows.append(frame)
                embeddings.append(embedding)
                metrics[name] = _classification_metrics(
                    bundle.labels[indices],
                    predicted,
                    probability,
                    np.asarray(bundle.subject_ids)[indices],
                    _sklearn_modules(),
                )
            predictions = pd.concat(rows, ignore_index=True)
            predictions.to_csv(directory / "predictions.csv", index=False)
            np.savez_compressed(
                directory / "embeddings.npz",
                values=np.concatenate(embeddings),
                sample_ids=predictions.sample_id.to_numpy(dtype=str),
            )
            intervals = subject_cluster_bootstrap(rows[1], seed=spec.seed)
            result = {
                "splits": metrics,
                "validation_intervals": [i.to_dict() for i in intervals],
                "selected_epochs": best_epoch,
                "parameters": parameters,
                "test_evaluated": False,
                "pretrain_epochs_per_stage": spec.pretrain_epochs,
                "contrastive": spec.contrastive,
                "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None,
            }
            _write_json(directory / "metrics.json", result)
            _plots(directory, metrics["validation"]["confusion_matrix"])
            logger.log("run_completed", validation_accuracy=metrics["validation"]["accuracy"])
        provenance.update(
            status="completed",
            completed_at_utc=datetime.now(UTC).isoformat(),
            checkpoint_sha256=_sha256_file(directory / "checkpoint.pt"),
            pretrain_checkpoint_sha256={
                p.name: _sha256_file(p) for p in directory.glob("*_pretrain.pt")
            },
        )
    except (Exception, KeyboardInterrupt) as exc:
        provenance.update(
            status="failed", error=str(exc), completed_at_utc=datetime.now(UTC).isoformat()
        )
        raise
    finally:
        _write_json(directory / "provenance.json", provenance)
    print(f"artifacts: {directory}\nvalidation accuracy: {metrics['validation']['accuracy']:.4%}")
    return directory


def _write_json(path: Path, document: Any) -> None:
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _plots(directory: Path, confusion: list[list[int]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from humidb_research.plotting import plot_confusion_matrices

    plot_confusion_matrices(
        confusion,
        [str(i) for i in range(10)],
        directory / "figures",
        experiment="sensor-patch-transformer",
        model="transformer",
        sensor_set=("selected-motion-channels",),
        split="validation",
    )
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    history = pd.DataFrame([e for e in events if e["event"] == "epoch_completed"])
    history.to_csv(directory / "history.csv", index=False)
    pretraining = pd.DataFrame([e for e in events if e["event"] == "pretrain_epoch_completed"])
    if not pretraining.empty:
        pretraining.to_csv(directory / "pretrain_history.csv", index=False)
        with plt.style.context("default"):
            figure, ax = plt.subplots(figsize=(8, 4), facecolor="white")
            for stage, subset in pretraining.groupby("stage"):
                ax.plot(subset.epoch, subset.train_loss, label=str(stage))
            ax.set(xlabel="Epoch", ylabel="Contrastive loss", title="Fit-only pretraining")
            ax.legend()
            figure.tight_layout()
            figure.savefig(directory / "figures/pretrain_curve.png", dpi=180, facecolor="white")
            plt.close(figure)
    with plt.style.context("default"):
        figure, ax = plt.subplots(figsize=(8, 4), facecolor="white")
        for stage, subset in history.groupby("stage"):
            ax.plot(subset.epoch, subset.train_loss, label=f"{stage}: train loss")
        subset = history[history.stage == "inner_selection"]
        ax.plot(subset.epoch, subset.inner_loss, label="inner subjects: unsmoothed CE")
        ax.set(xlabel="Epoch", ylabel="Cross entropy", title="Training history (test sealed)")
        ax.legend()
        figure.tight_layout()
        figure.savefig(directory / "figures/learning_curve.png", dpi=180, facecolor="white")
        plt.close(figure)
