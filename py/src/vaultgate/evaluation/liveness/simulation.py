"""Simulated captures: five landmarks of a 3D head, or of a picture, seen by a pinhole camera.

Nothing here comes from people. Every spread below is an assumption, chosen to be
plausible and listed in the report; none is a measurement.

Camera axes: x to the right of the image, y down, z away from the camera, in
millimetres; the subject's own left is at +x. Yaw is positive when they turn towards
their own left shoulder.

What a detector and an embedder would return is scripted, and everything after them is
real: the recorder of the vision service (``pipeline/challenge.py``) chooses the key
frames and the end of the capture, and the policy's evaluator judges the trace. An
"embedding" only names who is in the frame: the same person always matches and another
one never does.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np
import numpy.typing as npt

from vaultgate.errors import AcquisitionError
from vaultgate.pipeline.challenge import record_challenge
from vaultgate.pipeline.classification import Metric
from vaultgate.pipeline.pipeline import FacePipeline
from vaultgate.pipeline.types import (
    BoundingBox,
    Detection,
    Embedding,
    FaceCrop,
    Frame,
    Image,
    Landmarks,
)
from vaultgate.policy.config import CheckStatus, LivenessPolicy
from vaultgate.policy.liveness import challenge_problem
from vaultgate.v1 import auth_pb2, evidence_pb2

type Array = npt.NDArray[np.float64]
type Rng = np.random.Generator

LEFT = evidence_pb2.HEAD_TURN_LEFT
RIGHT = evidence_pb2.HEAD_TURN_RIGHT

# A 640x480 camera with a horizontal field of view of 60 degrees.
WIDTH_PX, HEIGHT_PX = 640, 480
FOCAL_PX = 554.0
# Right eye, left eye, nose tip, right and left mouth corner of the mean head.
MEAN_HEAD = np.array(
    [[-32, -30, 0], [32, -30, 0], [0, 8, -28], [-25, 42, -4], [25, 42, -4]], dtype=np.float64
)
# Forehead, chin, temples and jaw: only the face box is derived from them.
OUTLINE = np.array(
    [[0, -80, 0], [0, 85, 0], [-70, -20, 60], [70, -20, 60], [-55, 55, 45], [55, 55, 45]],
    dtype=np.float64,
)
# The neck turns about an axis behind the plane of the eyes.
NECK = np.array([0.0, 0.0, 90.0])
# A detector stops finding a face whose surface is seen this edge-on.
MAX_VIEW_DEG = 80.0
# The policy's allowance for clock differences plays no part here: there is one clock.
CLOCK_SKEW_S = 1.0
EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
VICTIM, ATTACKER = 0, 1


@dataclass(frozen=True)
class Style:
    """How a challenge is performed and captured; each value varies a little per trial."""

    angle_deg: float = 30.0
    speed_deg_s: float = 60.0
    fps: float = 15.0
    # Standard deviation of the time between frames, as a fraction of it.
    jitter: float = 0.05
    # Standard deviation of each landmark coordinate, as a fraction of the eye distance.
    noise: float = 0.02
    # The same, in pixels, whatever the size of the face.
    pixel_noise: float = 0.5
    distance_mm: float = 600.0
    # Standard deviation of where the head ends after each turn, against where it began.
    return_sd_deg: float = 2.0
    # Yaw of the head at the start; it varies by START_SD_DEG around this.
    start_deg: float = 0.0


START_SD_DEG = 3.0


@dataclass(frozen=True)
class Movement:
    """Yaw over time. ``phase`` is n during turn n, -n - 1 while frontal after turn n."""

    times_ms: Array
    yaw_deg: Array
    phase: npt.NDArray[np.int64]


@dataclass(frozen=True)
class Scene:
    """What a detector would report on every frame, and who is in it."""

    times_ms: Array
    landmarks: Array  # (frames, 5, 2)
    boxes: Array  # (frames, 4): x, y, width, height
    phase: npt.NDArray[np.int64]
    visible: npt.NDArray[np.bool_]
    person: npt.NDArray[np.int64]


@dataclass(frozen=True)
class Pose:
    """Angles in degrees and position in millimetres, one entry per frame."""

    yaw: Array
    pitch: Array
    roll: Array
    offset: Array  # (frames, 3)


# --- movement -----------------------------------------------------------------------------


def random_challenge(turns: int, max_duration_ms: int, rng: Rng) -> evidence_pb2.LivenessChallenge:
    return challenge([LEFT if left else RIGHT for left in rng.random(turns) < 1 / 2],
                     max_duration_ms)  # fmt: skip


def challenge(turns: Sequence[int], max_duration_ms: int) -> evidence_pb2.LivenessChallenge:
    return evidence_pb2.LivenessChallenge(
        turns=[evidence_pb2.HeadTurn.ValueType(t) for t in turns], max_duration_ms=max_duration_ms
    )


def frame_times(fps: float, jitter: float, duration_ms: float, rng: Rng) -> Array:
    """Times of the frames, a little irregular, from 0 to just past ``duration_ms``."""
    period = 1000 / fps
    count = int(duration_ms / period * 1.2) + 10
    gaps = period * np.clip(rng.normal(1, jitter, count), 0.5, 1.5)
    return np.concatenate([[0.0], np.cumsum(gaps)])


def perform(asked: evidence_pb2.LivenessChallenge, style: Style, rng: Rng) -> Movement:
    """Turn the head as asked: out, a short hold, back, a pause, with smooth ends."""
    start = style.start_deg + rng.normal(0, START_SD_DEG)
    knots_ms, knots_deg, phases = [0.0], [start], [0]
    reaction = rng.uniform(300, 800)

    def move(duration: float, to_deg: float, phase: int) -> None:
        knots_ms.append(knots_ms[-1] + duration)
        knots_deg.append(to_deg)
        phases.append(phase)

    move(reaction, start, -1)
    for n, turn in enumerate(asked.turns, start=1):
        angle = max(0.0, style.angle_deg + rng.normal(0, 3))
        out = 1000 * angle / (style.speed_deg_s * rng.lognormal(0, 0.2))
        move(out, start + (angle if turn == LEFT else -angle), n)
        move(rng.uniform(100, 300), knots_deg[-1], n)
        move(out, start + rng.normal(0, style.return_sd_deg), n)
        move(rng.uniform(200, 500), knots_deg[-1], -n - 1)

    times = frame_times(style.fps, style.jitter, asked.max_duration_ms, rng)
    ends = np.array(knots_ms)
    segment = np.clip(np.searchsorted(ends, times, side="left"), 1, len(ends) - 1)
    began, ended = ends[segment - 1], ends[segment]
    done = np.clip((times - began) / np.maximum(ended - began, 1e-9), 0, 1)
    eased = (1 - np.cos(np.pi * done)) / 2
    degrees = np.array(knots_deg)
    yaw = degrees[segment - 1] + eased * (degrees[segment] - degrees[segment - 1])
    return Movement(times, yaw, np.array(phases)[segment])


def tremor(times_ms: Array, rng: Rng, size_mm: float = 3.0) -> Array:
    """Slow sway in x, y and z, as of a standing person or a hand; (frames, 3)."""
    rates = rng.uniform(0.2, 0.8, 3)
    phases = rng.uniform(0, 2 * np.pi, 3)
    sway: Array = size_mm * np.sin(2 * np.pi * rates * times_ms[:, None] / 1000 + phases)
    return sway


# --- what is in front of the camera -----------------------------------------------------------


def random_head(rng: Rng) -> Array:
    """A head around the mean one, slightly asymmetric."""
    head = MEAN_HEAD.copy()
    head[:, 0] *= rng.normal(1, 0.06)
    head[:, 1] *= rng.normal(1, 0.06)
    head[2] += [rng.normal(0, 1.5), rng.normal(0, 3), rng.normal(0, 3)]
    head[3:, 0] *= rng.normal(1, 0.08)
    head[3:, 1:] += [rng.normal(0, 3), rng.normal(0, 2)]
    head[3:, 0] += rng.normal(0, 1)
    return head


def flat(points: Array) -> Array:
    """A frontal photograph of ``points``, life size."""
    return points * [1, 1, 0]


def bend(points: Array, arc_deg: float) -> Array:
    """A flat picture bent about its vertical axis, its middle towards the camera.

    ``arc_deg`` is the arc over the width of the face (140 mm).
    """
    width = float(np.ptp(OUTLINE[:, 0]))
    if arc_deg == 0:
        return points
    radius = width / np.radians(arc_deg)
    bent = points.copy()
    bent[..., 0] = radius * np.sin(points[..., 0] / radius)
    bent[..., 2] = radius * (1 - np.cos(points[..., 0] / radius))
    return bent


def rotations(pose: Pose) -> Array:
    """(frames, 3, 3): yaw, then pitch, then roll."""
    (cy, sy), (cp, sp), (cr, sr) = (
        (np.cos(np.radians(a)), np.sin(np.radians(a))) for a in (pose.yaw, pose.pitch, pose.roll)
    )
    zero, one = np.zeros_like(cy), np.ones_like(cy)

    def stack(*rows: Sequence[Array]) -> Array:
        return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)

    about_y = stack([cy, zero, -sy], [zero, one, zero], [sy, zero, cy])
    about_x = stack([one, zero, zero], [zero, cp, -sp], [zero, sp, cp])
    about_z = stack([cr, -sr, zero], [sr, cr, zero], [zero, zero, one])
    turned: Array = about_z @ about_x @ about_y
    return turned


def project(points: Array, pose: Pose, pivot: Array, distance_mm: float) -> Array:
    """Pixels (frames, points, 2) of ``points``, which may differ per frame, after ``pose``."""
    seen = (points - pivot) @ np.swapaxes(rotations(pose), 1, 2) + pivot
    seen = seen + pose.offset[:, None, :]
    depth = np.maximum(seen[..., 2:] + distance_mm, 1.0)
    pixels: Array = FOCAL_PX * seen[..., :2] / depth + [WIDTH_PX / 2, HEIGHT_PX / 2]
    return pixels


@dataclass(frozen=True)
class Subject:
    """Something with a face on it: landmarks, outline and the axis it turns about."""

    points: Array
    outline: Array
    pivot: Array
    # How far the surface at the eyes already faces away from the camera, in degrees.
    eye_slant_deg: float = 0.0


def head_subject(points: Array) -> Subject:
    return Subject(points, OUTLINE, NECK)


def picture_subject(points: Array, outline: Array = OUTLINE, arc_deg: float = 0.0) -> Subject:
    """A photograph of ``points``, or a screen when they differ per frame."""
    slant = arc_deg * float(np.ptp(points[..., :2, 0], axis=-1).max()) / 2
    slant /= float(np.ptp(OUTLINE[:, 0]))
    return Subject(bend(flat(points), arc_deg), bend(flat(outline), arc_deg), np.zeros(3), slant)


def capture(subject: Subject, movement: Movement, pose: Pose, style: Style, rng: Rng) -> Scene:
    """What a detector with noisy landmarks reports of ``subject`` in ``pose``."""
    distance = style.distance_mm * max(0.5, rng.normal(1, 0.05))
    marks = project(subject.points, pose, subject.pivot, distance)
    outline = project(subject.outline, pose, subject.pivot, distance)
    eye_distance = float(np.ptp(MEAN_HEAD[:2, 0]))
    sigma = float(np.hypot(style.noise * FOCAL_PX * eye_distance / distance, style.pixel_noise))
    corner, far = outline.min(axis=1), outline.max(axis=1)
    boxes = np.concatenate([corner, far - corner], axis=1)
    inside = np.all((marks >= 0) & (marks <= [WIDTH_PX, HEIGHT_PX]), axis=(1, 2))
    if subject.pivot is NECK:
        facing = np.ones_like(inside)
    else:
        facing = np.abs(pose.yaw) + subject.eye_slant_deg <= MAX_VIEW_DEG
        facing &= np.abs(pose.pitch) <= MAX_VIEW_DEG
    return Scene(
        times_ms=movement.times_ms,
        landmarks=marks + rng.normal(0, sigma, marks.shape),
        boxes=boxes + rng.normal(0, sigma, boxes.shape),
        phase=movement.phase,
        visible=inside & facing,
        person=np.full(len(marks), VICTIM),
    )


def still_pose(times_ms: Array, rng: Rng) -> Pose:
    """Held in place, a few degrees off frontal in pitch and roll."""
    level = np.ones_like(times_ms)
    return Pose(
        yaw=0 * level,
        pitch=rng.normal(0, 4) * level,
        roll=rng.normal(0, 3) * level,
        offset=tremor(times_ms, rng),
    )


def genuine(movement: Movement, style: Style, rng: Rng) -> Scene:
    """A live person moving as told, nodding a little as they turn."""
    held = still_pose(movement.times_ms, rng)
    nod = rng.normal(0, 0.1) * np.abs(movement.yaw_deg)
    pose = Pose(movement.yaw_deg, held.pitch + nod, held.roll, held.offset)
    return capture(head_subject(random_head(rng)), movement, pose, style, rng)


def splice(before: Scene, during: Scene, inside: npt.NDArray[np.bool_]) -> Scene:
    """``during`` on the frames ``inside``, ``before`` on the others; both share their times."""
    chosen = {
        name: np.where(
            inside.reshape(-1, *[1] * (getattr(before, name).ndim - 1)),
            getattr(during, name),
            getattr(before, name),
        )
        for name in ("landmarks", "boxes", "visible", "person")
    }
    return Scene(times_ms=before.times_ms, phase=during.phase, **chosen)


# --- the real recorder and the real evaluator ---------------------------------------------------


@dataclass
class _Script:
    """Camera, clock, detector and embedder that report a scene."""

    scene: Scene
    detector_id: str = "simulated"
    model_id: str = "simulated"
    model_version: str = "0"
    metric: Metric = Metric.COSINE_SIMILARITY
    reports_landmarks: bool = True
    _next: int = field(default=0)

    def read(self) -> Frame:
        if self._next >= len(self.scene.times_ms):
            raise AcquisitionError("the simulated capture is over")
        n = self._next
        self._next += 1
        # A solid image that names who is in the frame: the crop reaches the embedder.
        image = np.full((8, 8, 3), self.scene.person[n], dtype=np.uint8)
        at = EPOCH + timedelta(milliseconds=float(self.scene.times_ms[n]))
        return Frame(image, f"frame-{n}", at, "simulation")

    def discard_buffered(self) -> None:
        """Nothing is buffered."""

    def close(self) -> None:
        """Nothing to release."""

    def clock(self) -> float:
        return float(self.scene.times_ms[self._next - 1]) / 1000

    def detect(self, image: Image) -> list[Detection]:  # noqa: ARG002 - the scene is scripted
        n = self._next - 1
        if not self.scene.visible[n]:
            return []
        points = self.scene.landmarks[n].tolist()
        return [
            Detection(
                BoundingBox(*self.scene.boxes[n].tolist()),
                1.0,
                Landmarks(*((x, y) for x, y in points)),
            )
        ]

    def embed(self, face: FaceCrop) -> Embedding:
        embedding = np.zeros(2, dtype=np.float32)
        embedding[int(face.image.flat[0])] = 1
        return embedding


def record(scene: Scene, asked: evidence_pb2.LivenessChallenge) -> evidence_pb2.VisionEvidence:
    script = _Script(scene)
    pipeline = FacePipeline(detector=script, embedder=script)
    return record_challenge(script, pipeline, asked, stopped=lambda: False, clock=script.clock)


def simulation_only_gate(shipped: LivenessPolicy) -> LivenessPolicy:
    """The shipped limits with the check switched on, which only a simulation may do."""
    values = shipped.model_dump() | {"status": CheckStatus.CALIBRATED}
    return LivenessPolicy.model_validate(values)


def verdict(
    evidence: evidence_pb2.VisionEvidence,
    asked: evidence_pb2.LivenessChallenge,
    gate: LivenessPolicy,
) -> str | None:
    """Why the policy refuses ``evidence`` as an answer to ``asked``; ``None`` if it does not."""
    request = auth_pb2.AuthRequest(evidence=evidence, issued_challenge=asked)
    request.challenge_issued_at.FromDatetime(EPOCH)
    return challenge_problem(request, gate, CLOCK_SKEW_S)
