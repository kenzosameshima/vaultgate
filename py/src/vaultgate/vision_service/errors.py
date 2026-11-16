"""Errors of the vision service boundary.

Every one of them ends in a denied access decision; the type only tells the
policy which reason to record.
"""

import grpc


class VisionServiceError(Exception):
    """Base class for vision service failures."""


class LoopbackRequiredError(ValueError):
    """The service and its client only accept literal loopback addresses."""


class ServiceStartError(VisionServiceError):
    """The service could not bind its listening address."""


class AcquisitionError(VisionServiceError):
    """Raised by an evidence source when the camera or a model cannot be used."""


class StaleEvidenceError(VisionServiceError):
    """The evidence does not echo this request's nonce or station."""


class VisionCallError(VisionServiceError):
    """The RPC failed: transport error, deadline, or an error status from the service."""

    def __init__(self, message: str, code: grpc.StatusCode | None) -> None:
        super().__init__(message)
        self.code = code
