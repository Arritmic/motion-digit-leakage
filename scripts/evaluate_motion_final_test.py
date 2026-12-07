"""Open the final test once for an explicitly frozen development checkpoint.

No training, hyperparameter search or model selection. The default output root
retains an exclusive opening ledger. Never delete it to try other models.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="completed development model directory"
    )
    parser.add_argument(
        "--checkpoint-sha256", required=True, help="freeze this before seeing test results"
    )
    parser.add_argument(
        "--confirm-final-test",
        action="store_true",
        help="explicitly authorize opening the held-out test",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.add_argument(
        "--output-root", type=Path, default=Path("output/digit_motion_study/final_test")
    )
    args = parser.parse_args()
    if not args.confirm_final_test:
        parser.error("Final test stays closed without --confirm-final-test")
    from humidb_research.motion_final_evaluation import evaluate_final_test

    evaluate_final_test(
        args.run,
        expected_checkpoint_sha256=args.checkpoint_sha256,
        output_root=args.output_root,
        authorize_test=args.confirm_final_test,
        device_name=args.device,
        bootstrap_resamples=args.resamples,
        bootstrap_seed=args.bootstrap_seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
