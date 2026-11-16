"""Phase 3: detectors return typed detections; YuNet output rows are parsed correctly."""

from pathlib import Path

import numpy as np
import pytest

from vaultgate.errors import ModelUnavailableError
from vaultgate.model_store import ModelStore
from vaultgate.pipeline.segmentation import HaarDetector, YuNetDetector, parse_yunet_rows


def blank(shape: tuple[int, ...] = (240, 320, 3)) -> np.ndarray:
    return np.full(shape, 127, dtype=np.uint8)


def test_haar_finds_no_face_in_a_blank_frame() -> None:
    detector = HaarDetector()
    assert detector.detector_id == "haar_frontalface_default"
    assert detector.detect(blank()) == []
    assert detector.detect(blank((240, 320))) == []


def test_haar_with_an_unreadable_cascade_is_unavailable(tmp_path: Path) -> None:
    broken = tmp_path / "cascade.xml"
    broken.write_text("<not a cascade/>", encoding="utf-8")
    with pytest.raises(ModelUnavailableError, match="cascade"):
        HaarDetector(cascade_path=broken)


def test_yunet_rows_are_parsed_into_boxes_landmarks_and_scores() -> None:
    # x, y, w, h, then (x, y) for right eye, left eye, nose, right and left mouth corners, score.
    row = [10, 20, 100, 120, 40, 60, 80, 61, 60, 85, 45, 105, 78, 104, 0.93]
    [detection] = parse_yunet_rows(np.array([row], dtype=np.float32))
    box = detection.box
    assert [box.x, box.y, box.width, box.height] == [10.0, 20.0, 100.0, 120.0]
    assert detection.score == pytest.approx(0.93)
    landmarks = detection.landmarks
    assert landmarks is not None
    assert [landmarks.right_eye, landmarks.left_mouth] == [(40.0, 60.0), (78.0, 104.0)]


def test_no_yunet_rows_means_no_detections() -> None:
    assert parse_yunet_rows(None) == []


@pytest.mark.models
def test_yunet_finds_no_face_in_a_blank_frame(model_store: ModelStore) -> None:
    detector = YuNetDetector(model_store.path("yunet_2023mar"), "yunet_2023mar")
    assert detector.detector_id == "yunet_2023mar"
    assert detector.detect(blank()) == []
