"""The orchestrator runs the five phases in order and fails closed on the face count."""

from datetime import UTC, datetime

import numpy as np
import pytest

from vaultgate.pipeline.classification import Metric
from vaultgate.pipeline.liveness import LivenessMethod, LivenessResult
from vaultgate.pipeline.pipeline import FacePipeline, to_evidence
from vaultgate.pipeline.preprocessing import GammaCorrection, PreprocessingChain
from vaultgate.pipeline.types import BoundingBox, Detection, Embedding, FaceCrop, Frame, Image
from vaultgate.v1 import evidence_pb2

ONE_FACE = [Detection(BoundingBox(40, 30, 60, 70), 0.97)]
TWO_FACES = [*ONE_FACE, Detection(BoundingBox(150, 30, 60, 70), 0.95)]


class FakeDetector:
    detector_id = "fake_detector"
    reports_landmarks = True

    def __init__(self, detections: list[Detection], error: Exception | None = None) -> None:
        self.detections = detections
        self.error = error
        self.seen: list[Image] = []

    def detect(self, image: Image) -> list[Detection]:
        self.seen.append(image)
        if self.error is not None:
            raise self.error
        return list(self.detections)


class FakeEmbedder:
    model_id = "fake_model"
    model_version = "7"
    metric = Metric.COSINE_SIMILARITY

    def __init__(self) -> None:
        self.faces: list[FaceCrop] = []

    def embed(self, face: FaceCrop) -> Embedding:
        self.faces.append(face)
        return np.array([0.5, -0.25, 1.0], dtype=np.float32)


class FixedLiveness:
    def check(self, frame: Frame, face: Detection) -> LivenessResult:
        return LivenessResult(LivenessMethod.BLINK, 0.75)


def frame(value: int = 60) -> Frame:
    image = np.full((240, 320, 3), value, dtype=np.uint8)
    return Frame(image, "frame-1", datetime(2026, 11, 16, 12, 0, tzinfo=UTC), "test")


def pipeline(detector: FakeDetector, embedder: FakeEmbedder, **kwargs: object) -> FacePipeline:
    return FacePipeline(detector=detector, embedder=embedder, **kwargs)  # type: ignore[arg-type]


def test_no_face_yields_evidence_without_embedding() -> None:
    embedder = FakeEmbedder()
    analysis = pipeline(FakeDetector([]), embedder).analyze(frame())
    assert analysis.face_count == 0
    assert analysis.embedding is None
    assert embedder.faces == []
    evidence = to_evidence(analysis)
    assert evidence.face_count == 0
    assert list(evidence.embedding) == []
    assert not evidence.HasField("bbox")
    assert not evidence.HasField("quality")


def test_several_faces_yield_no_embedding() -> None:
    embedder = FakeEmbedder()
    analysis = pipeline(FakeDetector(TWO_FACES), embedder).analyze(frame())
    assert analysis.face_count == 2
    assert analysis.embedding is None
    assert embedder.faces == []
    assert to_evidence(analysis).face_count == 2


def test_one_face_yields_complete_evidence() -> None:
    analysis = pipeline(FakeDetector(ONE_FACE), FakeEmbedder()).analyze(frame())
    evidence = to_evidence(analysis)
    assert evidence.face_count == 1
    assert list(evidence.embedding) == [0.5, -0.25, 1.0]
    assert (evidence.bbox.x, evidence.bbox.width) == (40, 60)
    assert evidence.quality.face_size_px == 60
    assert evidence.frame_id == "frame-1"
    assert evidence.captured_at.ToDatetime(tzinfo=UTC) == datetime(2026, 11, 16, 12, 0, tzinfo=UTC)
    assert (evidence.model_id, evidence.model_version, evidence.detector_id) == (
        "fake_model",
        "7",
        "fake_detector",
    )
    assert evidence.liveness_method == evidence_pb2.LIVENESS_METHOD_NONE


def test_liveness_result_is_carried_into_the_evidence() -> None:
    analysis = pipeline(FakeDetector(ONE_FACE), FakeEmbedder(), liveness=FixedLiveness()).analyze(
        frame()
    )
    evidence = to_evidence(analysis)
    assert evidence.liveness_method == evidence_pb2.LIVENESS_METHOD_BLINK
    assert evidence.liveness_score == pytest.approx(0.75)


def test_frame_preprocessing_runs_before_detection() -> None:
    detector = FakeDetector([])
    pipeline(
        detector, FakeEmbedder(), frame_steps=PreprocessingChain([GammaCorrection(2.0)])
    ).analyze(frame(60))
    assert detector.seen[0].mean() > 60


def test_face_preprocessing_runs_before_the_embedder() -> None:
    embedder = FakeEmbedder()
    pipeline(
        FakeDetector(ONE_FACE), embedder, face_steps=PreprocessingChain([GammaCorrection(0.5)])
    ).analyze(frame(60))
    assert embedder.faces[0].image.mean() < 60


def test_a_failing_phase_is_not_swallowed() -> None:
    with pytest.raises(RuntimeError, match="detector crashed"):
        pipeline(FakeDetector([], error=RuntimeError("detector crashed")), FakeEmbedder()).analyze(
            frame()
        )


def test_embed_subject_picks_the_face_at_the_centre() -> None:
    edge = Detection(BoundingBox(0, 0, 50, 50), 0.99)
    central = Detection(BoundingBox(110, 70, 100, 100), 0.90)
    embedder = FakeEmbedder()
    result = pipeline(FakeDetector([edge, central]), embedder).embed_subject(frame().image)

    assert result is not None
    embedding, face = result
    assert face == central
    assert embedding.tolist() == [0.5, -0.25, 1.0]
    assert len(embedder.faces) == 1


def test_embed_subject_without_a_central_face_finds_nothing() -> None:
    edge = Detection(BoundingBox(0, 0, 50, 50), 0.99)
    assert pipeline(FakeDetector([edge]), FakeEmbedder()).embed_subject(frame().image) is None
