"""Evaluate the pipeline techniques on LFW; write docs/metrics.md and docs/figures/roc.svg.

Run through ``uv run tasks.py eval``. The first run downloads LFW (about 180 MB)
into data/datasets/lfw, verified against config/datasets.yaml. The full report,
with sampled ROC curves, is written to data/cache/eval/report.json; calibrated
thresholds are copied into config/thresholds.yaml by hand, with a version bump,
after review.
"""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import vaultgate
from vaultgate.errors import VaultGateError
from vaultgate.evaluation.datasets import load_datasets, prepare_lfw
from vaultgate.evaluation.harness import evaluate_technique, point_name
from vaultgate.evaluation.report import render_markdown, roc_svg, to_json
from vaultgate.evaluation.stress import STRESS_SET
from vaultgate.log import configure_logging
from vaultgate.model_store import ModelStore, load_manifest
from vaultgate.pipeline.config import load_pipeline_config
from vaultgate.pipeline.factory import build_pipeline
from vaultgate.pipeline.thresholds import CalibrationStatus, load_thresholds
from vaultgate.policy.config import load_policy

ROOT = Path(__file__).resolve().parent.parent


def _revision() -> str:
    found = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return found.stdout.strip() or "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline",
        type=Path,
        action="append",
        help="pipeline configuration to evaluate (repeatable; default: modern and classic)",
    )
    parser.add_argument(
        "--far", type=float, action="append", help="target FAR to calibrate (repeatable)"
    )
    parser.add_argument("--stress-point", default="far_1e-3")
    parser.add_argument("--datasets", type=Path, default=ROOT / "config" / "datasets.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "datasets" / "lfw")
    parser.add_argument("--models", type=Path, default=ROOT / "config" / "models.yaml")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "data" / "models")
    parser.add_argument("--policy", type=Path, default=ROOT / "config" / "policy.yaml")
    parser.add_argument("--thresholds", type=Path, default=ROOT / "config" / "thresholds.yaml")
    parser.add_argument(
        "--report", type=Path, default=ROOT / "data" / "cache" / "eval" / "report.json"
    )
    parser.add_argument("--markdown", type=Path, default=ROOT / "docs" / "metrics.md")
    parser.add_argument("--figure", type=Path, default=ROOT / "docs" / "figures" / "roc.svg")
    args = parser.parse_args(argv)
    pipelines = args.pipeline or [
        ROOT / "config" / "pipeline.yaml",
        ROOT / "config" / "pipeline.classic.yaml",
    ]
    far_targets = args.far or [1e-2, 1e-3]
    configure_logging("INFO", "text")

    try:
        root, pairs = prepare_lfw(load_datasets(args.datasets), args.data_dir)
        thresholds = load_thresholds(args.thresholds)
        policy = load_policy(args.policy)
        models = ModelStore(load_manifest(args.models), args.models_dir)
        calibrated_names = {point_name(target) for target in far_targets}
        reports = []
        for config_path in pipelines:
            pipeline = build_pipeline(load_pipeline_config(config_path), models)
            technique = thresholds.technique(pipeline.model_id, pipeline.detector_id)
            # Thresholds already in the file are measured as they are, except the
            # ones this run recalibrates.
            fixed = {
                name: point.threshold
                for name, point in technique.operating_points.items()
                if technique.status is not CalibrationStatus.UNCALIBRATED
                and name not in calibrated_names
            }
            print(f"evaluating {technique.label} on {len(pairs)} pairs", flush=True)
            reports.append(
                evaluate_technique(
                    pipeline,
                    root,
                    pairs,
                    far_targets=far_targets,
                    fixed_points=fixed,
                    gate=policy.quality,
                    stress=STRESS_SET,
                    stress_point=args.stress_point,
                )
            )
    except (VaultGateError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    meta = {
        "Generated": f"{datetime.now(UTC):%Y-%m-%d}, vaultgate {vaultgate.__version__}, "
        f"revision `{_revision()}`",
        "Dataset": f"LFW, View 2 protocol (`pairs.txt`, {len(pairs)} pairs in 10 folds)",
        "Quality gate": f"`config/policy.yaml` version {policy.version}",
        "Thresholds measured": f"`config/thresholds.yaml` version {thresholds.version}",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(to_json(reports), indent=2), encoding="utf-8")
    args.markdown.write_text(render_markdown(reports, meta), encoding="utf-8", newline="\n")
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    args.figure.write_text(roc_svg(reports), encoding="utf-8", newline="\n")
    print(f"wrote {args.report}, {args.markdown} and {args.figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
