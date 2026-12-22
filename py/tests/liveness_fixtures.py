"""Synthetic liveness captures: a rigid head, or a flat picture, seen by a pinhole camera.

The geometry is independent of the policy: landmarks come from rotating 3D points
and projecting them, so the tests check the turn signal and its sign convention
against the physics instead of against the formula under test.

Camera axes: x to the right of the image, y down, z away from the camera, in
millimetres. The subject faces the camera, so their own left is at +x. Yaw is
positive when they turn towards their own left shoulder.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from policy_fixtures import ANA_FACE, NOW, evidence, request, unit
from vaultgate.policy.config import Level
from vaultgate.v1 import auth_pb2, evidence_pb2

LEFT = evidence_pb2.HEAD_TURN_LEFT
RIGHT = evidence_pb2.HEAD_TURN_RIGHT
STEP_MS = 100
FOCAL_PX = 900.0
DISTANCE_MM = 600.0
# Rotation axis of the neck, behind the plane of the eyes.
NECK_MM = 90.0

# right eye, left eye, nose tip, right and left mouth corners; the nose sticks out
# towards the camera.
HEAD = np.array(
    [[-32, -30, 0], [32, -30, 0], [0, 8, -28], [-25, 42, -4], [25, 42, -4]], dtype=np.float64
)
# A frontal photograph of the same head: every point in one plane.
PRINT = HEAD * [1, 1, 0]


def rotation(yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    yaw, pitch, roll = (math.radians(a) for a in (yaw_deg, pitch_deg, roll_deg))
    about_y = np.array(
        [[math.cos(yaw), 0, -math.sin(yaw)], [0, 1, 0], [math.sin(yaw), 0, math.cos(yaw)]]
    )
    about_x = np.array(
        [[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]]
    )
    about_z = np.array(
        [[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]]
    )
    turned: np.ndarray = about_z @ about_x @ about_y
    return turned


def project(points: np.ndarray, turn: np.ndarray, distance_mm: float = DISTANCE_MM) -> np.ndarray:
    """Pixels of ``points`` after turning them about the neck axis."""
    neck = np.array([0.0, 0.0, NECK_MM])
    seen = (points - neck) @ turn.T + neck
    pixels: np.ndarray = FOCAL_PX * seen[:, :2] / (seen[:, 2:] + distance_mm) + [320.0, 240.0]
    return pixels


def landmarks(pixels: np.ndarray) -> evidence_pb2.FaceLandmarks:
    points = [evidence_pb2.Point(x=float(x), y=float(y)) for x, y in pixels]
    names = ("right_eye", "left_eye", "nose", "right_mouth", "left_mouth")
    return evidence_pb2.FaceLandmarks(**dict(zip(names, points, strict=True)))


def path(turns: Sequence[int], peak_deg: float = 30.0, step_deg: float = 10.0) -> list[float]:
    """Yaw of every frame: frontal, out and back once per turn, frontal."""
    out = [n * step_deg for n in range(1, int(peak_deg / step_deg) + 1)]
    yaws = [0.0, 0.0]
    for turn in turns:
        sign = 1 if turn == LEFT else -1
        yaws += [sign * yaw for yaw in [*out, *out[-2::-1], 0.0]]
    return [*yaws, 0.0]


def key_frames(yaws: Sequence[float]) -> list[int]:
    """The first frame, the furthest frame of every turn and the last frame."""
    peaks = [
        i
        for i in range(1, len(yaws) - 1)
        if abs(yaws[i]) > abs(yaws[i - 1]) and abs(yaws[i]) >= abs(yaws[i + 1])
    ]
    return [0, *peaks, len(yaws) - 1]


@dataclass
class Capture:
    """What the subject did, and how it was captured; every field can be spoilt."""

    turns: Sequence[int] = (LEFT, RIGHT)
    # What was asked, when it differs from what was done.
    asked: Sequence[int] | None = None
    face: np.ndarray = field(default_factory=lambda: ANA_FACE)
    points: np.ndarray = field(default_factory=lambda: HEAD)
    yaws: Sequence[float] | None = None
    pose: Callable[[float], np.ndarray] = rotation
    distance_mm: float = DISTANCE_MM
    step_ms: int = STEP_MS
    max_duration_ms: int = 8000
    now: datetime = NOW

    def trace(self) -> evidence_pb2.LivenessTrace:
        yaws = path(self.turns) if self.yaws is None else self.yaws
        trace = evidence_pb2.LivenessTrace(challenge=self.challenge())
        keys = set(key_frames(yaws))
        for n, yaw in enumerate(yaws):
            pixels = project(self.points, self.pose(yaw), self.distance_mm)
            x, y = pixels.mean(axis=0)
            size = FOCAL_PX * 140.0 / self.distance_mm
            frame = trace.frames.add(offset_ms=n * self.step_ms, face_count=1)
            frame.bbox.CopyFrom(
                evidence_pb2.BoundingBox(
                    x=x - size / 2, y=y - size / 2, width=size, height=1.25 * size
                )
            )
            frame.landmarks.CopyFrom(landmarks(pixels))
            if n in keys:
                # A turned face matches the frontal one less well.
                frame.embedding.extend(turned_face(self.face, yaw).tolist())
        last = timedelta(milliseconds=trace.frames[-1].offset_ms)
        trace.started_at.FromDatetime(self.now - timedelta(seconds=1) - last)
        return trace

    def challenge(self) -> evidence_pb2.LivenessChallenge:
        return evidence_pb2.LivenessChallenge(
            turns=[
                evidence_pb2.HeadTurn.ValueType(t)
                for t in (self.turns if self.asked is None else self.asked)
            ],
            max_duration_ms=self.max_duration_ms,
        )

    def request(
        self,
        level: int = Level.DIRECTOR,
        *,
        claim: str | None = None,
        spoil: Callable[[auth_pb2.AuthRequest], object] | None = None,
        **overrides: object,
    ) -> auth_pb2.AuthRequest:
        """An attempt for which the core issued the challenge this capture answers."""
        ev = evidence(self.face, **overrides)
        ev.captured_at.FromDatetime(self.now - timedelta(seconds=1))
        ev.liveness_trace.CopyFrom(self.trace())
        message = request(level, ev, claim=claim)
        message.issued_challenge.CopyFrom(self.challenge())
        started = ev.liveness_trace.started_at.ToDatetime()
        message.challenge_issued_at.FromDatetime(started - timedelta(milliseconds=500))
        if spoil is not None:
            spoil(message)
        return message


def turned_face(face: np.ndarray, yaw_deg: float) -> np.ndarray:
    """``face`` as embedded at ``yaw_deg``; exactly ``face`` when frontal."""
    if yaw_deg == 0 or not np.any(face):
        return face
    return unit(*(face + 0.01 * abs(yaw_deg)))
