"""Download the pinned model weights into data/models and verify their SHA-256.

Run through ``uv run tasks.py fetch-models``. Files that are already present
and valid are left alone; anything that fails verification is not kept.
"""

import argparse
import sys
from pathlib import Path

from vaultgate.errors import ModelUnavailableError
from vaultgate.model_store import download, load_manifest

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "config" / "models.yaml")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "data" / "models")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    failures = 0
    for spec in manifest.models:
        print(f"{spec.id}: {spec.file} ({spec.size:,} bytes, {spec.license})", flush=True)
        try:
            path = download(spec, args.models_dir)
        except (ModelUnavailableError, OSError) as exc:
            failures += 1
            print(f"  FAILED: {exc}", file=sys.stderr)
            continue
        print(f"  ok: {path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
