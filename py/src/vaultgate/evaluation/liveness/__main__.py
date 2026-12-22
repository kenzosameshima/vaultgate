"""Simulate the liveness challenge; write docs/liveness-evaluation.md and its chart.

Run from the repository root with ``uv run python -m vaultgate.evaluation.liveness``. It
needs no dataset, model or camera. The full results go to data/cache/eval/liveness.json.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import vaultgate
from vaultgate.errors import VaultGateError
from vaultgate.evaluation.liveness.experiments import run
from vaultgate.evaluation.liveness.report import chart_svg, render_markdown, to_json
from vaultgate.evaluation.liveness.simulation import simulation_only_gate
from vaultgate.policy.config import load_policy

TRIALS, SEED, MAX_WORKERS = 400, 20261222, 6


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=TRIALS, help="captures per condition")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(MAX_WORKERS, max(1, (os.cpu_count() or 1) // 2)),
        help="processes; the results do not depend on it",
    )
    parser.add_argument("--policy", type=Path, default=Path("config/policy.yaml"))
    parser.add_argument("--markdown", type=Path, default=Path("docs/liveness-evaluation.md"))
    parser.add_argument("--figure", type=Path, default=Path("docs/figures/liveness.svg"))
    parser.add_argument("--report", type=Path, default=Path("data/cache/eval/liveness.json"))
    args = parser.parse_args(argv)
    if min(args.trials, args.workers) < 1 or args.seed < 0:
        parser.error("--trials and --workers must be positive and --seed must not be negative")

    try:
        policy = load_policy(args.policy)
    except (VaultGateError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    results = run(
        simulation_only_gate(policy.liveness),
        policy.lockout.max_failures,
        args.trials,
        args.seed,
        args.workers,
    )
    command = (
        f"uv run python -m vaultgate.evaluation.liveness --trials {args.trials} --seed {args.seed}"
    )
    meta = {
        "Code": f"vaultgate {vaultgate.__version__}",
        "Limits": f"`config/policy.yaml` version {policy.version}, status "
        f"`{policy.liveness.status}`",
    }
    for path in (args.markdown, args.figure, args.report):
        path.parent.mkdir(parents=True, exist_ok=True)
    chart = Path(os.path.relpath(args.figure, args.markdown.parent)).as_posix()
    args.markdown.write_text(
        render_markdown(results, meta, command, chart), encoding="utf-8", newline="\n"
    )
    args.figure.write_text(chart_svg(results), encoding="utf-8", newline="\n")
    args.report.write_text(
        json.dumps(to_json(results), indent=1, allow_nan=False), encoding="utf-8", newline="\n"
    )
    print(f"wrote {args.markdown}, {args.figure} and {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
