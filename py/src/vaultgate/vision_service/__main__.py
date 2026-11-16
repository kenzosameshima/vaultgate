"""Run the VisionService as its own process.

    python -m vaultgate.vision_service --source pipeline [--config config/pipeline.yaml]
    python -m vaultgate.vision_service --source synthetic

Once listening, it prints one JSON line on stdout,
``{"event": "listening", "address": "127.0.0.1:50051"}``, so a supervisor (or a
test) can learn the bound port. Logs go to stderr as JSON lines.
"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from vaultgate.errors import ConfigError, EvidenceUnavailableError
from vaultgate.log import configure_logging
from vaultgate.model_store import ModelStore, load_manifest
from vaultgate.pipeline.config import load_pipeline_config
from vaultgate.pipeline.evidence_source import PipelineEvidenceSource
from vaultgate.pipeline.factory import build_frame_source, build_pipeline
from vaultgate.vision_service.errors import LoopbackRequiredError, ServiceStartError
from vaultgate.vision_service.server import serve
from vaultgate.vision_service.source import EvidenceSource, SyntheticEvidenceSource

log = logging.getLogger("vaultgate.vision_service")


def _make_source(args: argparse.Namespace) -> EvidenceSource:
    if args.source == "synthetic":
        log.warning("synthetic evidence source: for tests and demos only, never grants access")
        return SyntheticEvidenceSource()
    config = load_pipeline_config(args.config)
    models = ModelStore(load_manifest(args.models_manifest), args.models_dir)
    pipeline = build_pipeline(config, models)
    log.info(
        "reference pipeline ready",
        extra={"detector_id": pipeline.detector_id, "model_id": pipeline.model_id},
    )
    return PipelineEvidenceSource(build_frame_source(config.acquisition), pipeline)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vaultgate.vision_service", description="Run the VaultGate VisionService."
    )
    parser.add_argument(
        "--source",
        required=True,
        choices=["pipeline", "synthetic"],
        help="'pipeline' runs the reference pipeline; 'synthetic' is for tests and demos "
        "and can never grant access",
    )
    parser.add_argument("--config", type=Path, default=Path("config/pipeline.yaml"))
    parser.add_argument("--models-manifest", type=Path, default=Path("config/models.yaml"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--host", default="127.0.0.1", help="loopback IP to listen on")
    parser.add_argument("--port", type=int, default=50051, help="TCP port; 0 picks a free one")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-format", choices=["json", "text"], default="json")
    args = parser.parse_args(argv)

    configure_logging(args.log_level, args.log_format)
    try:
        server = serve(_make_source(args), host=args.host, port=args.port)
    except (ConfigError, EvidenceUnavailableError, LoopbackRequiredError, ServiceStartError) as exc:
        print(f"error: cannot start the vision service: {exc}", file=sys.stderr)
        return 2

    print(json.dumps({"event": "listening", "address": server.address}), flush=True)
    try:
        server.wait()
    except KeyboardInterrupt:
        log.info("interrupted, stopping")
    finally:
        server.stop(grace=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
