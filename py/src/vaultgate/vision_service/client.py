"""The client the decision core uses to request evidence."""

import hmac
import secrets
from types import TracebackType
from typing import Self

import grpc

from vaultgate.v1 import evidence_pb2, vision_service_pb2, vision_service_pb2_grpc
from vaultgate.vision_service.addressing import require_loopback_target
from vaultgate.vision_service.errors import StaleEvidenceError, VisionCallError

NONCE_BYTES = 32


def _call_error(method: str, exc: grpc.RpcError) -> VisionCallError:
    """Wrap an RPC failure; every outcome is a typed error, never an unexpected one."""
    try:
        code, details = exc.code(), exc.details()
    except AttributeError:
        # Errors raised by calls carry a status; a bare RpcError does not.
        return VisionCallError(f"{method} failed: {exc}", None)
    return VisionCallError(f"{method} failed with {code.name}: {details}", code)


class VisionClient:
    """Requests evidence from a VisionService with a fresh nonce and a deadline.

    ``timeout`` is the deadline of an ordinary call. A challenge adds its own duration,
    which leaves ``timeout`` for the last frame and the embeddings computed after it.
    """

    def __init__(self, target: str, *, timeout: float = 2.0) -> None:
        self._timeout = timeout
        self._channel = grpc.insecure_channel(require_loopback_target(target))
        self._stub = vision_service_pb2_grpc.VisionServiceStub(self._channel)

    def acquire(
        self, station_id: str, challenge: evidence_pb2.LivenessChallenge | None = None
    ) -> evidence_pb2.VisionEvidence:
        nonce = secrets.token_bytes(NONCE_BYTES)
        request = vision_service_pb2.AcquireRequest(
            challenge_nonce=nonce, station_id=station_id, liveness_challenge=challenge
        )
        duration_s = 0.0 if challenge is None else challenge.max_duration_ms / 1000
        try:
            response = self._stub.Acquire(request, timeout=self._timeout + duration_s)
        except grpc.RpcError as exc:
            raise _call_error("Acquire", exc) from exc
        evidence = response.evidence
        # The evidence must echo this request; anything else is stale or replayed.
        if not hmac.compare_digest(evidence.challenge_nonce, nonce):
            raise StaleEvidenceError("evidence does not echo the request nonce")
        if evidence.station_id != station_id:
            raise StaleEvidenceError("evidence comes from a different station")
        return evidence

    def get_info(self) -> vision_service_pb2.GetInfoResponse:
        try:
            return self._stub.GetInfo(vision_service_pb2.GetInfoRequest(), timeout=self._timeout)
        except grpc.RpcError as exc:
            raise _call_error("GetInfo", exc) from exc

    def close(self) -> None:
        self._channel.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
