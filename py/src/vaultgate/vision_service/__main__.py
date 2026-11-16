"""Run the VisionService as its own process.

    python -m vaultgate.vision_service --source synthetic [--host 127.0.0.1] [--port 50051]

Once listening, it prints one JSON line on stdout,
``{"event": "listening", "address": "127.0.0.1:50051"}``, so a supervisor (or a
test) can learn the bound port. Logs go to stderr as JSON lines.
"""

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence

from vaultgate.log import configure_logging
from vaultgate.vision_service.errors import LoopbackRequiredError, ServiceStartError
from vaultgate.vision_service.server import serve
from vaultgate.vision_service.source import EvidenceSource, SyntheticEvidenceSource

log = logging.getLogger("vaultgate.vision_service")

# The camera-backed pipeline source arrives with the reference pipeline.
SOURCES: dict[str, Callable[[], EvidenceSource]] = {"synthetic": SyntheticEvidenceSource}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vaultgate.vision_service", description="Run the VaultGate VisionService."
    )
    parser.add_argument(
        "--source",
        required=True,
        choices=sorted(SOURCES),
        help="evidence source; 'synthetic' is for tests and demos and can never grant access",
    )
    parser.add_argument("--host", default="127.0.0.1", help="loopback IP to listen on")
    parser.add_argument("--port", type=int, default=50051, help="TCP port; 0 picks a free one")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-format", choices=["json", "text"], default="json")
    args = parser.parse_args(argv)

    configure_logging(args.log_level, args.log_format)
    if args.source == "synthetic":
        log.warning("synthetic evidence source: for tests and demos only, never grants access")
    try:
        server = serve(SOURCES[args.source](), host=args.host, port=args.port)
    except (LoopbackRequiredError, ServiceStartError) as exc:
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
