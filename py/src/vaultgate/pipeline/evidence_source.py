"""Serves the reference pipeline through the VisionService contract."""

import threading

from vaultgate.pipeline.acquisition import FrameSource
from vaultgate.pipeline.pipeline import FacePipeline, to_evidence
from vaultgate.v1 import evidence_pb2
from vaultgate.vision_service.source import SourceInfo


class PipelineEvidenceSource:
    """An ``EvidenceSource`` that acquires a frame and runs the five phases on it.

    gRPC serves calls from a thread pool, while cameras and OpenCV models are
    not thread-safe, so acquisitions are serialized.
    """

    def __init__(self, frames: FrameSource, pipeline: FacePipeline) -> None:
        self._frames = frames
        self._pipeline = pipeline
        self._lock = threading.Lock()

    def describe(self) -> SourceInfo:
        return SourceInfo(
            detector_id=self._pipeline.detector_id,
            model_id=self._pipeline.model_id,
            model_version=self._pipeline.model_version,
        )

    def acquire(self, station_id: str) -> evidence_pb2.VisionEvidence:  # noqa: ARG002
        with self._lock:
            frame = self._frames.read()
            return to_evidence(self._pipeline.analyze(frame))

    def close(self) -> None:
        with self._lock:
            self._frames.close()
