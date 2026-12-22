"""The orchestrator: runs the five phases on one frame and builds the evidence.

    frame ─► frame preprocessing ─► detection ─► (exactly one face?) ─► alignment
          ─► face preprocessing ─► embedding  +  quality, liveness ─► VisionEvidence

Only a frame with exactly one face yields an embedding. Zero or several faces
produce evidence with ``face_count`` set and no embedding, which the policy
denies. Errors inside a phase are not caught here: they propagate, and the
caller turns them into a denial.
"""

from dataclasses import dataclass
from datetime import datetime

from google.protobuf.timestamp_pb2 import Timestamp

from vaultgate.pipeline.features import Embedder
from vaultgate.pipeline.liveness import (
    LivenessChecker,
    LivenessMethod,
    LivenessResult,
    NoLivenessCheck,
)
from vaultgate.pipeline.preprocessing import FaceAligner, PreprocessingChain
from vaultgate.pipeline.quality import Quality, measure_quality
from vaultgate.pipeline.segmentation import Detector
from vaultgate.pipeline.types import Detection, Embedding, FaceCrop, Frame, Image
from vaultgate.v1 import evidence_pb2

_LIVENESS_TO_PROTO = {
    LivenessMethod.NONE: evidence_pb2.LIVENESS_METHOD_NONE,
    LivenessMethod.BLINK: evidence_pb2.LIVENESS_METHOD_BLINK,
    LivenessMethod.ACTIVE_CHALLENGE: evidence_pb2.LIVENESS_METHOD_ACTIVE_CHALLENGE,
}


@dataclass(frozen=True)
class DetectedFrame:
    """A frame after phases 2 (photometric) and 3: what a face can still be measured on."""

    frame: Frame
    prepared: Image
    detections: tuple[Detection, ...]

    @property
    def face(self) -> Detection | None:
        return self.detections[0] if len(self.detections) == 1 else None


@dataclass(frozen=True)
class FaceAnalysis:
    """Everything the pipeline measured on one frame."""

    frame_id: str
    captured_at: datetime
    detections: tuple[Detection, ...]
    embedding: Embedding | None
    quality: Quality | None
    liveness: LivenessResult
    detector_id: str
    model_id: str
    model_version: str

    @property
    def face_count(self) -> int:
        return len(self.detections)

    @property
    def face(self) -> Detection | None:
        return self.detections[0] if len(self.detections) == 1 else None


class FacePipeline:
    def __init__(
        self,
        *,
        detector: Detector,
        embedder: Embedder,
        aligner: FaceAligner | None = None,
        frame_steps: PreprocessingChain | None = None,
        face_steps: PreprocessingChain | None = None,
        liveness: LivenessChecker | None = None,
    ) -> None:
        self._detector = detector
        self._embedder = embedder
        self._aligner = aligner or FaceAligner()
        self._frame_steps = frame_steps or PreprocessingChain([])
        self._face_steps = face_steps or PreprocessingChain([])
        self._liveness = liveness or NoLivenessCheck()

    @property
    def detector_id(self) -> str:
        return self._detector.detector_id

    @property
    def reports_landmarks(self) -> bool:
        return self._detector.reports_landmarks

    @property
    def model_id(self) -> str:
        return self._embedder.model_id

    @property
    def model_version(self) -> str:
        return self._embedder.model_version

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    def analyze(self, frame: Frame) -> FaceAnalysis:
        return self.measure(self.detect(frame))

    def detect(self, frame: Frame) -> DetectedFrame:
        """Phases 2 (photometric) and 3 only."""
        prepared = self._frame_steps.apply(frame.image)
        return DetectedFrame(frame, prepared, tuple(self._detector.detect(prepared)))

    def embed(self, detected: DetectedFrame) -> Embedding | None:
        """The embedding of the frame's face; ``None`` unless there is exactly one."""
        face = detected.face
        return None if face is None else self._embed(detected.prepared, face)

    def measure(self, detected: DetectedFrame) -> FaceAnalysis:
        """The remaining phases, on a frame whose faces were already found."""
        frame, face = detected.frame, detected.face
        embedding = self.embed(detected)
        quality = None
        liveness = LivenessResult(LivenessMethod.NONE, 0.0)
        if face is not None:
            quality = measure_quality(frame.image, face)
            liveness = self._liveness.check(frame, face)
        return FaceAnalysis(
            frame_id=frame.frame_id,
            captured_at=frame.captured_at,
            detections=detected.detections,
            embedding=embedding,
            quality=quality,
            liveness=liveness,
            detector_id=self.detector_id,
            model_id=self.model_id,
            model_version=self.model_version,
        )

    def embed_subject(self, image: Image) -> tuple[Embedding, Detection] | None:
        """Embed the face at the centre of ``image``; for evaluation datasets only.

        Datasets such as LFW are cropped around one subject but often show other
        people behind them. Unlike ``analyze``, which refuses several faces, this
        picks the largest face containing the image centre, or returns ``None``.
        """
        prepared = self._frame_steps.apply(image)
        height, width = image.shape[:2]
        cx, cy = width / 2, height / 2
        central = [
            d
            for d in self._detector.detect(prepared)
            if d.box.x <= cx <= d.box.x + d.box.width and d.box.y <= cy <= d.box.y + d.box.height
        ]
        if not central:
            return None
        face = max(central, key=lambda d: d.box.width * d.box.height)
        return self._embed(prepared, face), face

    def _embed(self, prepared: Image, face: Detection) -> Embedding:
        crop = self._aligner.align(prepared, face)  # phase 2 (geometric)
        crop = FaceCrop(self._face_steps.apply(crop.image), crop.aligned)
        return self._embedder.embed(crop)  # phase 4


def to_evidence(analysis: FaceAnalysis) -> evidence_pb2.VisionEvidence:
    """Encode an analysis as the contract's ``VisionEvidence`` (nonce and station not set)."""
    captured_at = Timestamp()
    captured_at.FromDatetime(analysis.captured_at)
    evidence = evidence_pb2.VisionEvidence(
        frame_id=analysis.frame_id,
        captured_at=captured_at,
        face_count=analysis.face_count,
        model_id=analysis.model_id,
        model_version=analysis.model_version,
        detector_id=analysis.detector_id,
        liveness_method=_LIVENESS_TO_PROTO[analysis.liveness.method],
        liveness_score=analysis.liveness.score,
    )
    face = analysis.face
    if face is not None and analysis.embedding is not None and analysis.quality is not None:
        box = face.box
        evidence.bbox.CopyFrom(
            evidence_pb2.BoundingBox(x=box.x, y=box.y, width=box.width, height=box.height)
        )
        evidence.embedding.extend(analysis.embedding.tolist())
        q = analysis.quality
        evidence.quality.CopyFrom(
            evidence_pb2.QualityMetrics(
                sharpness=q.sharpness,
                brightness=q.brightness,
                contrast=q.contrast,
                face_size_px=q.face_size_px,
                yaw_deg=q.yaw_deg,
                pitch_deg=q.pitch_deg,
                roll_deg=q.roll_deg,
            )
        )
    return evidence
