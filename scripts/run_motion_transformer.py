#!/usr/bin/env python
"""Train a compact sensor-patch encoder; never evaluate the sealed test set.

Example: python scripts/run_motion_transformer.py --features <extraction> --device cuda
Use --config configs/experiments/digit_transformer_rtx2080.json for editable defaults.
CLI values override the JSON config. See docs/REPRODUCING.md.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path


def main() -> int:
    # Delay torch import until after --help so the CLI remains discoverable
    # before the optional deep-learning dependencies have been installed.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--output-root", type=Path, default=Path("output/digit_motion_study/transformers")
    )
    for name in (
        "seed",
        "inner-seed",
        "patch-size",
        "stride",
        "width",
        "heads",
        "layers",
        "epochs",
        "patience",
        "batch-size",
        "cpu-threads",
        "pretrain-epochs",
        "projection-dim",
        "augmentation-shift-steps",
    ):
        parser.add_argument(f"--{name}", type=int)
    for name in (
        "dropout",
        "learning-rate",
        "weight-decay",
        "label-smoothing",
        "inner-fraction",
        "augmentation-noise-std",
        "temperature",
        "negative-pair-weight",
        "hard-negative-beta",
    ):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--position", choices=("sinusoidal", "none"))
    parser.add_argument("--contrastive", choices=("none", "simclr", "supcon"))
    parser.add_argument("--positive-policy", choices=("all", "cross_subject", "cross_device"))
    parser.add_argument(
        "--negative-pair",
        action="append",
        dest="negative_pairs",
        help="repeat undirected pairs, e.g. 4:9; requires --negative-pair-weight > 1",
    )
    parser.add_argument(
        "--clear-negative-pairs",
        action="store_true",
        help="remove JSON pair priors and reset pair weight to one (keeps online beta)",
    )
    parser.add_argument("--sensor-embedding", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--drop-channel",
        action="append",
        dest="drop_channels",
        help="repeat to drop exact tensor channels; unknown names are errors",
    )
    arguments = parser.parse_args()
    from humidb_research.motion_transformer import TransformerSpec, run_transformer

    config = json.loads(arguments.config.read_text()) if arguments.config else {}
    fields = asdict(TransformerSpec())
    unknown = set(config) - set(fields)
    if unknown:
        parser.error(f"Unknown config fields: {sorted(unknown)}")
    config.update({k: v for k, v in vars(arguments).items() if k in fields and v is not None})
    if "drop_channels" in config:
        config["drop_channels"] = tuple(config["drop_channels"])
    if arguments.clear_negative_pairs:
        if arguments.negative_pairs or arguments.negative_pair_weight is not None:
            parser.error("Do not combine --clear-negative-pairs with pair overrides")
        config.update(negative_pairs=(), negative_pair_weight=1.0)
    elif "negative_pairs" in config:
        config["negative_pairs"] = tuple(config["negative_pairs"])
    run_transformer(
        arguments.features,
        TransformerSpec(**config),
        output_root=arguments.output_root,
        device_name=arguments.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
