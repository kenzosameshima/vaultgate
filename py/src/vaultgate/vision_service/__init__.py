"""gRPC VisionService (vision service v0) and the client the decision core uses."""

from vaultgate.vision_service.client import VisionClient
from vaultgate.vision_service.errors import (
    AcquisitionError,
    LoopbackRequiredError,
    ServiceStartError,
    StaleEvidenceError,
    VisionCallError,
    VisionServiceError,
)
from vaultgate.vision_service.server import RunningServer, serve
from vaultgate.vision_service.source import EvidenceSource, SourceInfo, SyntheticEvidenceSource

__all__ = [
    "AcquisitionError",
    "EvidenceSource",
    "LoopbackRequiredError",
    "RunningServer",
    "ServiceStartError",
    "SourceInfo",
    "StaleEvidenceError",
    "SyntheticEvidenceSource",
    "VisionCallError",
    "VisionClient",
    "VisionServiceError",
    "serve",
]
