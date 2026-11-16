"""Quality metrics: sharpness, exposure, size and a coarse pose estimate."""

import math

import cv2
import numpy as np
import pytest

from vaultgate.pipeline.preprocessing import ALIGNMENT_TEMPLATE_112
from vaultgate.pipeline.quality import measure_quality
from vaultgate.pipeline.types import BoundingBox, Detection, Landmarks

BOX = BoundingBox(0, 0, 112, 112)


def checkerboard(size: int = 112, cell: int = 8) -> np.ndarray:
    pattern = (np.indices((size, size)) // cell).sum(axis=0) % 2
    return (pattern * 255).astype(np.uint8)


def template_landmarks(angle_deg: float = 0.0, nose_dx: float = 0.0) -> Landmarks:
    points = ALIGNMENT_TEMPLATE_112.astype(np.float64).copy()
    points[2, 0] += nose_dx
    centre = points[:2].mean(axis=0)
    a = math.radians(angle_deg)
    rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    rotated = (points - centre) @ rotation.T + centre
    p = [(float(x), float(y)) for x, y in rotated]
    return Landmarks(p[0], p[1], p[2], p[3], p[4])


def test_blur_lowers_sharpness() -> None:
    sharp = checkerboard()
    blurred = np.asarray(cv2.GaussianBlur(sharp, (9, 9), 3), dtype=np.uint8)
    detection = Detection(BOX, 1.0)
    assert (
        measure_quality(sharp, detection).sharpness > measure_quality(blurred, detection).sharpness
    )


def test_exposure_and_size_are_measured_on_the_face_region_only() -> None:
    image = np.zeros((200, 200), dtype=np.uint8)
    image[50:150, 40:120] = 180
    quality = measure_quality(image, Detection(BoundingBox(40, 50, 80, 100), 1.0))
    assert quality.brightness == pytest.approx(180)
    assert quality.contrast == pytest.approx(0)
    assert quality.face_size_px == 80


def test_frontal_template_has_zero_pose() -> None:
    quality = measure_quality(checkerboard(), Detection(BOX, 1.0, template_landmarks()))
    assert quality.roll_deg == pytest.approx(0, abs=0.5)
    assert quality.yaw_deg == pytest.approx(0, abs=1.0)
    assert quality.pitch_deg == pytest.approx(0, abs=1.0)


def test_roll_follows_the_eye_line() -> None:
    quality = measure_quality(checkerboard(), Detection(BOX, 1.0, template_landmarks(15)))
    assert quality.roll_deg == pytest.approx(15, abs=0.5)


def test_yaw_sign_follows_the_nose_offset() -> None:
    turned = measure_quality(checkerboard(), Detection(BOX, 1.0, template_landmarks(nose_dx=8)))
    assert turned.yaw_deg > 10
    other = measure_quality(checkerboard(), Detection(BOX, 1.0, template_landmarks(nose_dx=-8)))
    assert other.yaw_deg < -10


def test_pose_is_unknown_without_landmarks() -> None:
    quality = measure_quality(checkerboard(), Detection(BOX, 1.0))
    assert math.isnan(quality.yaw_deg)
    assert math.isnan(quality.pitch_deg)
    assert math.isnan(quality.roll_deg)


def test_box_outside_the_image_yields_unknown_metrics_instead_of_failing() -> None:
    quality = measure_quality(checkerboard(), Detection(BoundingBox(500, 500, 20, 20), 1.0))
    assert math.isnan(quality.sharpness)
    assert math.isnan(quality.brightness)
