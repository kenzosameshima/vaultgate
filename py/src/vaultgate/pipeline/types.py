"""Value types passed between the five phases of the pipeline."""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt

# 8-bit image: H x W x 3 (BGR, OpenCV's channel order) or H x W (grayscale).
type Image = npt.NDArray[np.uint8]
# Feature vector produced by an embedder.
type Embedding = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Frame:
    """One acquired image and where it came from (phase 1 output)."""

    image: Image
    frame_id: str
    captured_at: datetime
    source: str


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned box in pixel coordinates."""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class Landmarks:
    """Five facial landmarks in image coordinates.

    "Right" and "left" are the subject's: the subject's right eye appears on the
    left of the image. This is the order YuNet emits and the order of the
    alignment template.
    """

    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    right_mouth: tuple[float, float]
    left_mouth: tuple[float, float]

    def as_array(self) -> npt.NDArray[np.float32]:
        points = [self.right_eye, self.left_eye, self.nose, self.right_mouth, self.left_mouth]
        return np.array(points, dtype=np.float32)


@dataclass(frozen=True)
class Detection:
    """One face found by a detector (phase 3 output)."""

    box: BoundingBox
    score: float
    landmarks: Landmarks | None = None


@dataclass(frozen=True)
class FaceCrop:
    """The normalized face region an embedder consumes."""

    image: Image
    aligned: bool
