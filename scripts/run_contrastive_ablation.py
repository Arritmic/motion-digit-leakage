"""Serial, development-only contrastive ablations on one corrected sequence cohort.

Example: --features <v3-extraction> --seeds 2026 --device cuda
Change --variants / --seeds to select experiments; JSON controls the shared
architecture and budgets. Never use a test-derived checkpoint for pretraining.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from humidb_research.experiments import EventLogger
from humidb_research.sequences import load_sequence_bundle


def variant_spec(base, variant: str, seed: int):
    """Freeze everything except the declared arm; never harden a control silently.

    Pair priors and beta in JSON supply the two NEW optional arms separately.
    The original four variants always use ordinary (unweighted) negatives.
    """
    if variant not in {"baseline", "augmented", "simclr", "supcon", "supcon_pairs", "supcon_hard"}:
        raise ValueError(f"Unknown variant: {variant}")
    if variant == "supcon_pairs" and not base.negative_pairs:
        raise ValueError("supcon_pairs needs negative_pairs and negative_pair_weight in JSON")
    if variant == "supcon_hard" and base.hard_negative_beta <= 0:
        raise ValueError("supcon_hard needs hard_negative_beta > 0 in JSON")
    spec = replace(
        base,
        seed=seed,
        negative_pairs=base.negative_pairs if variant == "supcon_pairs" else (),
        negative_pair_weight=base.negative_pair_weight if variant == "supcon_pairs" else 1.0,
        hard_negative_beta=base.hard_negative_beta if variant == "supcon_hard" else 0.0,
    )
    if variant in {"baseline", "augmented"}:
        spec = replace(spec, contrastive="none", pretrain_epochs=0, positive_policy="all")
    if variant == "baseline":
        spec = replace(spec, augmentation_noise_std=0, augmentation_shift_steps=0)
    if variant == "simclr":
        spec = replace(spec, contrastive="simclr", positive_policy="all")
    return spec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/digit_hard_negatives_rtx2080.json")
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026])
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["baseline", "augmented", "simclr", "supcon"],
        choices=["baseline", "augmented", "simclr", "supcon", "supcon_pairs", "supcon_hard"],
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--output-root", type=Path, default=Path("output/digit_motion_study/contrastive_studies")
    )
    args = parser.parse_args()
    import pandas as pd

    from humidb_research.motion_transformer import TransformerSpec, run_transformer

    base = TransformerSpec(**json.loads(args.config.read_text()))
    if base.pretrain_epochs < 1 or not base.augmented or base.inner_seed is None:
        parser.error("Suite config needs augmentation, a pretraining budget and a fixed inner_seed")
    if base.contrastive != "supcon":
        parser.error("Suite base config must specify the supervised contrastive variant")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants):
        parser.error("Seeds and variants must be unique")
    if any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be nonnegative")
    for variant in args.variants:
        variant_spec(base, variant, args.seeds[0])  # Validate ALL arms before creating outputs.
    # Fail before training anything if the intended input recipe was not extracted.
    bundle = load_sequence_bundle(args.features / "sequences")
    if (
        bundle.spec.resample_filter != "antialias"
        or bundle.spec.alignment != "shared_overlap"
        or bundle.spec.normalization != "none"
    ):
        parser.error("Suite requires shared_overlap + antialias + normalization=none")
    del bundle
    directory = args.output_root / (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-contrastive-ablation"
    )
    directory.mkdir(parents=True, exist_ok=False)
    document = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "running",
        "features": str(args.features.resolve()),
        "config": asdict(base),
        "seeds": args.seeds,
        "variants": args.variants,
        "negative_pair_source": "user-declared digit hypotheses; not validation/test errors",
        "hardness_source": "detached cosine similarity within current fit minibatch only",
        "test_evaluated": False,
        "caution": "Exploratory single-cohort validation; pretraining adds compute. "
        "Cross-device positive pairs do not make the evaluation device-disjoint.",
    }
    path = directory / "study.json"
    path.write_text(json.dumps(document, indent=2) + "\n")
    rows = []
    try:
        with EventLogger(directory / "events.jsonl") as logger:
            for seed in args.seeds:
                for variant in args.variants:
                    spec = variant_spec(base, variant, seed)
                    # Change only augmentation/contrastive switches. The supervised
                    # epoch cap, stopping rule, inner subjects and LR stay fixed.
                    logger.log("variant_started", variant=variant, seed=seed, config=asdict(spec))
                    run = run_transformer(
                        args.features, spec, output_root=directory / "runs", device_name=args.device
                    )
                    result = json.loads((run / "metrics.json").read_text())
                    metrics = result["splits"]["validation"]
                    rows.append(
                        {
                            "variant": variant,
                            "seed": seed,
                            "run": str(run),
                            "selected_epochs": result["selected_epochs"],
                            "pretrain_epochs_per_stage": spec.pretrain_epochs,
                            **{
                                key: metrics[key]
                                for key in ("accuracy", "macro_f1", "top_3_accuracy")
                            },
                        }
                    )
                    pd.DataFrame(rows).to_csv(directory / "summary.csv", index=False)
                    logger.log("variant_completed", **rows[-1])
        document["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        document.update(status="failed", error=str(exc))
        raise
    finally:
        document["finished_at_utc"] = datetime.now(UTC).isoformat()
        path.write_text(json.dumps(document, indent=2) + "\n")
        print(f"study artifacts: {directory}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
