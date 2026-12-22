"""Evidence sources: what the VisionService runs to turn a capture into evidence."""

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from vaultgate.v1 import evidence_pb2


@dataclass(frozen=True)
class SourceInfo:
    """Identifiers of the models a source uses, reported by ``GetInfo``."""

    detector_id: str
    model_id: str
    model_version: str


class EvidenceSource(Protocol):
    """Acquires a frame on a station and measures it.

    Implementations raise ``EvidenceUnavailableError`` (``AcquisitionError`` for
    the camera, ``ModelUnavailableError`` for a model) when they cannot produce
    evidence. They never set the nonce or station: the service stamps those from
    the request, and fills in the frame id and capture time if left empty.
    """

    def describe(self) -> SourceInfo: ...

    def acquire(self, station_id: str) -> evidence_pb2.VisionEvidence: ...


@runtime_checkable
class ChallengeSource(EvidenceSource, Protocol):
    """An evidence source that can also record the answer to a liveness challenge.

    ``record`` returns the evidence of the last frame with ``liveness_trace`` set. It
    polls ``stopped`` and raises ``CaptureStoppedError`` once it is true. It measures
    and never says whether the challenge was met.
    """

    def record(
        self,
        station_id: str,
        challenge: evidence_pb2.LivenessChallenge,
        stopped: Callable[[], bool],
    ) -> evidence_pb2.VisionEvidence: ...


SYNTHETIC = "synthetic"


class SyntheticEvidenceSource:
    """Deterministic fake evidence for tests and wiring demos.

    Its model id is ``"synthetic"``. The access policy keys thresholds by model
    id and has none for this one, so synthetic evidence can never grant access.
    """

    def __init__(self, *, embedding_size: int = 128, seed: int = 0) -> None:
        rng = random.Random(seed)  # noqa: S311 - test data, not cryptography
        self._embedding = [rng.uniform(-1.0, 1.0) for _ in range(embedding_size)]

    def describe(self) -> SourceInfo:
        return SourceInfo(detector_id=SYNTHETIC, model_id=SYNTHETIC, model_version="0")

    def acquire(self, station_id: str) -> evidence_pb2.VisionEvidence:  # noqa: ARG002
        info = self.describe()
        return evidence_pb2.VisionEvidence(
            face_count=1,
            bbox=evidence_pb2.BoundingBox(x=100.0, y=80.0, width=120.0, height=140.0),
            embedding=self._embedding,
            model_id=info.model_id,
            model_version=info.model_version,
            detector_id=info.detector_id,
            quality=evidence_pb2.QualityMetrics(
                sharpness=150.0, brightness=120.0, contrast=45.0, face_size_px=120.0
            ),
            liveness_method=evidence_pb2.LIVENESS_METHOD_NONE,
        )
