"""The gRPC server side of VisionService."""

import logging
import uuid
from concurrent import futures
from types import TracebackType
from typing import Self

import grpc

import vaultgate
from vaultgate.errors import CaptureStoppedError, EvidenceUnavailableError
from vaultgate.identifiers import STATION_ID_RE
from vaultgate.v1 import evidence_pb2, vision_service_pb2, vision_service_pb2_grpc
from vaultgate.vision_service.addressing import endpoint, require_loopback
from vaultgate.vision_service.errors import ServiceStartError
from vaultgate.vision_service.source import ChallengeSource, EvidenceSource

CONTRACT_VERSION = evidence_pb2.DESCRIPTOR.package
MIN_NONCE_BYTES = 16
MAX_NONCE_BYTES = 64
# A challenge holds the camera, so the service bounds it whatever the caller asks.
MAX_CHALLENGE_TURNS = 5
MAX_CHALLENGE_MS = 15_000
HEAD_TURNS = frozenset({evidence_pb2.HEAD_TURN_LEFT, evidence_pb2.HEAD_TURN_RIGHT})

log = logging.getLogger(__name__)


def _request_problem(request: vision_service_pb2.AcquireRequest) -> str | None:
    """Return why the request is malformed, or ``None`` if it is acceptable."""
    if not MIN_NONCE_BYTES <= len(request.challenge_nonce) <= MAX_NONCE_BYTES:
        return f"challenge_nonce must be {MIN_NONCE_BYTES} to {MAX_NONCE_BYTES} bytes"
    if STATION_ID_RE.fullmatch(request.station_id) is None:
        return "station_id must be 1-64 characters of letters, digits, '.', '_' or '-'"
    if request.HasField("liveness_challenge"):
        return _challenge_problem(request.liveness_challenge)
    return None


def _challenge_problem(challenge: evidence_pb2.LivenessChallenge) -> str | None:
    if not 1 <= len(challenge.turns) <= MAX_CHALLENGE_TURNS:
        return f"liveness_challenge must have 1 to {MAX_CHALLENGE_TURNS} turns"
    if not HEAD_TURNS.issuperset(challenge.turns):
        return "liveness_challenge has an unspecified or unknown turn"
    if not 1 <= challenge.max_duration_ms <= MAX_CHALLENGE_MS:
        return f"liveness_challenge.max_duration_ms must be 1 to {MAX_CHALLENGE_MS}"
    return None


class VisionServicer(vision_service_pb2_grpc.VisionServiceServicer):
    """Adapts an ``EvidenceSource`` to the VisionService RPCs."""

    def __init__(self, source: EvidenceSource) -> None:
        self._source = source

    def Acquire(  # noqa: N802 - name fixed by the generated gRPC base class
        self, request: vision_service_pb2.AcquireRequest, context: grpc.ServicerContext
    ) -> vision_service_pb2.AcquireResponse:
        problem = _request_problem(request)
        if problem is not None:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, problem)
        try:
            evidence = self._capture(request, context)
        except CaptureStoppedError as exc:
            # The caller has already been told; the status only matters if it has not.
            log.info("capture stopped: %s", exc, extra={"station_id": request.station_id})
            context.abort(grpc.StatusCode.CANCELLED, "the capture was stopped")
        except EvidenceUnavailableError as exc:
            log.warning("evidence unavailable: %s", exc, extra={"station_id": request.station_id})
            context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except Exception:
            # Report the failure, but never send internal details to the caller.
            log.exception("evidence source failed", extra={"station_id": request.station_id})
            context.abort(grpc.StatusCode.INTERNAL, "internal error in the vision service")
        evidence.challenge_nonce = request.challenge_nonce
        evidence.station_id = request.station_id
        if not evidence.frame_id:
            evidence.frame_id = uuid.uuid4().hex
        if not evidence.HasField("captured_at"):
            evidence.captured_at.GetCurrentTime()
        return vision_service_pb2.AcquireResponse(evidence=evidence)

    def _capture(
        self, request: vision_service_pb2.AcquireRequest, context: grpc.ServicerContext
    ) -> evidence_pb2.VisionEvidence:
        # Without support for challenges there is no trace: liveness is not established.
        if not request.HasField("liveness_challenge") or not isinstance(
            self._source, ChallengeSource
        ):
            return self._source.acquire(request.station_id)
        # A call stops being active when it is cancelled or its deadline passes.
        return self._source.record(
            request.station_id, request.liveness_challenge, lambda: not context.is_active()
        )

    def GetInfo(  # noqa: N802 - name fixed by the generated gRPC base class
        self,
        request: vision_service_pb2.GetInfoRequest,  # noqa: ARG002 - required by the interface
        context: grpc.ServicerContext,  # noqa: ARG002 - required by the interface
    ) -> vision_service_pb2.GetInfoResponse:
        info = self._source.describe()
        return vision_service_pb2.GetInfoResponse(
            service_version=vaultgate.__version__,
            contract_version=CONTRACT_VERSION,
            detector_id=info.detector_id,
            model_id=info.model_id,
            model_version=info.model_version,
        )


class RunningServer:
    """A started VisionService; stop it explicitly or use it as a context manager."""

    def __init__(self, server: grpc.Server, host: str, port: int) -> None:
        self._server = server
        self.host = host
        self.port = port

    @property
    def address(self) -> str:
        return endpoint(require_loopback(self.host), self.port)

    def stop(self, grace: float | None = None) -> None:
        self._server.stop(grace).wait()

    def wait(self) -> None:
        self._server.wait_for_termination()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop(grace=0)


def serve(
    source: EvidenceSource, *, host: str = "127.0.0.1", port: int = 0, max_workers: int = 4
) -> RunningServer:
    """Start a VisionService for ``source`` on a loopback address.

    ``port=0`` picks a free port. The listener is plaintext, which is acceptable
    only because it never leaves the machine; see docs/threat-model.md.
    """
    address = require_loopback(host)
    # SO_REUSEPORT off: another process must not be able to share the port.
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers), options=[("grpc.so_reuseport", 0)]
    )
    vision_service_pb2_grpc.add_VisionServiceServicer_to_server(VisionServicer(source), server)
    listen_on = endpoint(address, port)
    try:
        bound_port = server.add_insecure_port(listen_on)
    except RuntimeError as exc:
        raise ServiceStartError(f"cannot listen on {listen_on}: {exc}") from exc
    if bound_port == 0:
        raise ServiceStartError(f"cannot listen on {listen_on}")
    server.start()
    log.info("vision service listening", extra={"address": endpoint(address, bound_port)})
    return RunningServer(server, str(address), bound_port)
