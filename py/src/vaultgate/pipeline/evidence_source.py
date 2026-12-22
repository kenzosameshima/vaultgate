"""Serves the reference pipeline through the VisionService contract."""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from vaultgate.errors import CaptureStoppedError, LandmarksUnavailableError
from vaultgate.pipeline.acquisition import FrameSource
from vaultgate.pipeline.challenge import Clock, Stopped, record_challenge
from vaultgate.pipeline.pipeline import FacePipeline, to_evidence
from vaultgate.v1 import evidence_pb2
from vaultgate.vision_service.source import SourceInfo

# How often a request waiting for the camera checks that its caller still waits.
LOCK_POLL_S = 0.05


class PipelineEvidenceSource:
    """An ``EvidenceSource`` that acquires a frame and runs the five phases on it.

    gRPC serves calls from a thread pool, while cameras and OpenCV models are
    not thread-safe, so acquisitions are serialized. A challenge holds the camera
    for its whole capture.
    """

    def __init__(
        self, frames: FrameSource, pipeline: FacePipeline, clock: Clock = time.monotonic
    ) -> None:
        self._frames = frames
        self._pipeline = pipeline
        self._clock = clock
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

    def record(
        self,
        station_id: str,  # noqa: ARG002
        challenge: evidence_pb2.LivenessChallenge,
        stopped: Stopped,
    ) -> evidence_pb2.VisionEvidence:
        if not self._pipeline.reports_landmarks:
            raise LandmarksUnavailableError(
                f"{self._pipeline.detector_id} reports no landmarks, so it cannot serve "
                "a liveness challenge"
            )
        with self._camera(stopped):
            return record_challenge(
                self._frames, self._pipeline, challenge, stopped=stopped, clock=self._clock
            )

    @contextmanager
    def _camera(self, stopped: Stopped) -> Iterator[None]:
        """The camera lock, given up when the caller stops waiting for it."""
        while not self._lock.acquire(timeout=LOCK_POLL_S):
            if stopped():
                raise CaptureStoppedError("the caller stopped waiting for a busy camera")
        try:
            yield
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._lock:
            self._frames.close()
