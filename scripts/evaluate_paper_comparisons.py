"""Retrospective inference for a declared set of frozen paper checkpoints.

Unlike the single selected-model opening, this is NOT a confirmatory evaluation.
No refitting or hyperparameter selection is performed. The entire checkpoint
list and hashes are recorded before scoring the first model. Use only trusted
local checkpoints. Do not use these test scores to select a new configuration.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from humidb_research.motion_final_evaluation import evaluate_final_test
from humidb_research.sequences import _sha256_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--study", type=Path, help="completed contrastive-ablation study")
    source.add_argument("--run", type=Path, action="append", help="repeat frozen model directories")
    parser.add_argument("--authorize-retrospective-test", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output-root", type=Path, default=Path("output/paper/comparisons"))
    args = parser.parse_args()
    if not args.authorize_retrospective_test:
        parser.error("Test scoring requires --authorize-retrospective-test")
    if args.study:
        study = json.loads((args.study / "study.json").read_text())
        if study["status"] != "completed":
            parser.error("Complete the development study before freezing its comparisons")
        records = pd.read_csv(args.study / "summary.csv").to_dict("records")
    else:
        records = [{"variant": path.name, "run": str(path.resolve())} for path in args.run]
    runs = [Path(record["run"]).resolve() for record in records]
    if not runs or len(set(runs)) != len(runs):
        parser.error("Use a nonempty list of distinct checkpoints")
    for record, run in zip(records, runs, strict=True):
        record["run"] = str(run)
        record["checkpoint_sha256"] = _sha256_file(run / "checkpoint.pt")
    directory = args.output_root / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ-comparisons")
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "retrospective": True,
        "status": "running",
        "checkpoints": records,
    }
    manifest_path = directory / "comparison.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    results = []
    try:
        for index, record in enumerate(records):
            result = evaluate_final_test(
                Path(record["run"]),
                expected_checkpoint_sha256=record["checkpoint_sha256"],
                output_root=directory / f"model-{index:02d}",
                authorize_test=True,
                device_name=args.device,
                retrospective=True,
            )
            results.append({**record, "evaluation": str(result)})
            pd.DataFrame(results).to_csv(directory / "evaluations.csv", index=False)
        manifest["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        manifest["finished_at_utc"] = datetime.now(UTC).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
