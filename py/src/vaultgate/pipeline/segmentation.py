"""Phase 3 (segmentation): find faces and their landmarks.

Two interchangeable detectors: the classic Haar cascade (boxes only) and the
YuNet CNN (boxes, five landmarks and a confidence score). The pipeline denies
a frame unless exactly one face is found, so detectors report every face.
"""

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import numpy.typing as npt

from vaultgate.errors import ModelUnavailableError
from vaultgate.pipeline.imaging import to_bgr, to_gray
from vaultgate.pipeline.types import BoundingBox, Detection, Image, Landmarks

HAAR_FRONTALFACE = "haarcascade_frontalface_default.xml"
# Cascades ship inside the opencv-python wheels (what `cv2.data.haarcascades` points to).
HAAR_DATA_DIR = Path(cv2.__file__).resolve().parent / "data"
YUNET_ROW_LENGTH = 15


class Detector(Protocol):
    @property
    def detector_id(self) -> str: ...

    @property
    def reports_landmarks(self) -> bool: ...

    def detect(self, image: Image) -> list[Detection]: ...


class HaarDetector:
    """Viola-Jones cascade shipped with OpenCV. No landmarks; score is the stage weight."""

    detector_id = "haar_frontalface_default"
    reports_landmarks = False

    def __init__(
        self,
        *,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_face_px: int = 60,
        cascade_path: Path | None = None,
    ) -> None:
        path = cascade_path or HAAR_DATA_DIR / HAAR_FRONTALFACE
        self._cascade = cv2.CascadeClassifier()
        try:
            loaded = self._cascade.load(str(path))
        except cv2.error as exc:
            raise ModelUnavailableError(f"cannot load the Haar cascade {path}: {exc}") from exc
        if not loaded or self._cascade.empty():
            raise ModelUnavailableError(f"cannot load the Haar cascade {path}")
        self._scale_factor = scale_factor
        self._min_neighbors = min_neighbors
        self._min_size = (min_face_px, min_face_px)

    def detect(self, image: Image) -> list[Detection]:
        boxes, _, weights = self._cascade.detectMultiScale3(
            to_gray(image),
            scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors,
            minSize=self._min_size,
            outputRejectLevels=True,
        )
        scores = np.asarray(weights, dtype=np.float64).ravel()
        return [
            Detection(BoundingBox(float(x), float(y), float(w), float(h)), float(score))
            for (x, y, w, h), score in zip(np.asarray(boxes).reshape(-1, 4), scores, strict=True)
        ]


def parse_yunet_rows(rows: npt.ArrayLike | None) -> list[Detection]:
    """Convert YuNet's output rows (box, 5 landmarks, score) into detections."""
    if rows is None:
        return []
    detections = []
    for row in np.asarray(rows, dtype=np.float64).reshape(-1, YUNET_ROW_LENGTH):
        points = [(float(row[i]), float(row[i + 1])) for i in range(4, 14, 2)]
        detections.append(
            Detection(
                box=BoundingBox(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                score=float(row[14]),
                landmarks=Landmarks(*points),
            )
        )
    return detections


class YuNetDetector:
    """YuNet (OpenCV Zoo) through OpenCV's DNN module."""

    reports_landmarks = True

    def __init__(
        self,
        model_path: Path,
        model_id: str,
        *,
        score_threshold: float = 0.8,
        nms_threshold: float = 0.3,
        top_k: int = 50,
    ) -> None:
        self.detector_id = model_id
        try:
            self._net = cv2.FaceDetectorYN.create(
                str(model_path), "", (320, 320), score_threshold, nms_threshold, top_k
            )
        except cv2.error as exc:
            raise ModelUnavailableError(f"cannot load YuNet from {model_path}: {exc}") from exc

    def detect(self, image: Image) -> list[Detection]:
        frame = to_bgr(image)
        height, width = frame.shape[:2]
        self._net.setInputSize((width, height))
        _, rows = self._net.detect(frame)
        return parse_yunet_rows(rows)
