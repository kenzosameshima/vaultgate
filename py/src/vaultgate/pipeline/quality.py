"""Quality metrics of a detected face, reported as evidence for the quality gate.

Measured on the face region of the raw frame, before photometric correction,
because the gate judges the capture itself. Pose comes from the five landmarks
and is a coarse geometric estimate, meant only to reject strongly turned faces;
it is NaN when the detector gives no landmarks.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from vaultgate.pipeline.imaging import to_gray
from vaultgate.pipeline.preprocessing import ALIGNMENT_TEMPLATE_112
from vaultgate.pipeline.types import Detection, Image, Landmarks

# Nose height between the eye line and the mouth line on a frontal face.
_FRONTAL_NOSE_RATIO = float(
    (ALIGNMENT_TEMPLATE_112[2, 1] - ALIGNMENT_TEMPLATE_112[:2, 1].mean())
    / (ALIGNMENT_TEMPLATE_112[3:, 1].mean() - ALIGNMENT_TEMPLATE_112[:2, 1].mean())
)


@dataclass(frozen=True)
class Quality:
    sharpness: float  # variance of the Laplacian; higher is sharper
    brightness: float  # mean luma in [0, 255]
    contrast: float  # standard deviation of the luma
    face_size_px: float  # shorter side of the face box
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


def _pose(landmarks: Landmarks) -> tuple[float, float, float]:
    points = landmarks.as_array().astype(np.float64)
    right_eye, left_eye = points[0], points[1]
    eye_vector = left_eye - right_eye
    roll = math.atan2(eye_vector[1], eye_vector[0])
    # Undo the roll so yaw and pitch are measured in the face's own frame.
    rotation = np.array([[math.cos(-roll), -math.sin(-roll)], [math.sin(-roll), math.cos(-roll)]])
    eye_centre = (right_eye + left_eye) / 2
    upright = (points - eye_centre) @ rotation.T
    eye_distance = float(np.linalg.norm(eye_vector))
    mouth_y = float(upright[3:, 1].mean())
    if eye_distance == 0 or mouth_y == 0:
        return math.nan, math.nan, math.degrees(roll)
    yaw_ratio = float(upright[2, 0]) / eye_distance
    pitch_ratio = float(upright[2, 1]) / mouth_y - _FRONTAL_NOSE_RATIO
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, 2 * yaw_ratio))))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * pitch_ratio))))
    return yaw, pitch, math.degrees(roll)


def measure_quality(image: Image, detection: Detection) -> Quality:
    box = detection.box
    height, width = image.shape[:2]
    x0, y0 = max(0, int(box.x)), max(0, int(box.y))
    x1, y1 = min(width, int(box.x + box.width)), min(height, int(box.y + box.height))
    region = to_gray(image)[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None
    if region is None or region.size == 0:
        sharpness = brightness = contrast = math.nan
    else:
        sharpness = float(cv2.Laplacian(region, cv2.CV_64F).var())
        brightness = float(region.mean())
        contrast = float(region.std())
    yaw = pitch = roll = math.nan
    if detection.landmarks is not None:
        yaw, pitch, roll = _pose(detection.landmarks)
    return Quality(
        sharpness=sharpness,
        brightness=brightness,
        contrast=contrast,
        face_size_px=float(min(box.width, box.height)),
        yaw_deg=yaw,
        pitch_deg=pitch,
        roll_deg=roll,
    )
