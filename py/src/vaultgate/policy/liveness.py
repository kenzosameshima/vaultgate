"""Scoring of the head-turn liveness challenge (ADR 0013): pure and deterministic.

``challenge_problem`` decides whether the trace in the evidence meets the challenge
the core issued. The trace is untrusted: anything missing, malformed, out of order
or implausible fails, and the first failed check names the reason. The strings
before a colon are shared with the Rust core, which must fail the same check.

The turn signal is the parallax of the nose. The eyes and the mouth span a plane;
in its basis the nose is at

    nose - eye_mid = a * (left_eye - right_eye) + b * (mouth_mid - eye_mid)

``a`` does not change when a flat picture is moved, scaled, rotated or sheared, and
only slightly under perspective. On a head the nose sticks out of that plane, so
turning moves it along the eye line. Left and right are the subject's: when they
turn towards their own left shoulder the nose moves towards their left eye, so
``a`` grows, and a turn to the right makes it shrink. A camera image that was
mirrored before detection would swap the two.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from google.protobuf.timestamp_pb2 import Timestamp

from vaultgate.pipeline.classification import MATCHERS, Metric
from vaultgate.policy.config import CheckStatus, LivenessPolicy
from vaultgate.v1 import auth_pb2, evidence_pb2

LEFT = evidence_pb2.HEAD_TURN_LEFT
RIGHT = evidence_pb2.HEAD_TURN_RIGHT
LANDMARKS = ("right_eye", "left_eye", "nose", "right_mouth", "left_mouth")
# Range of a valid protobuf Timestamp: years 1 to 9999.
MIN_SECONDS, MAX_SECONDS = -62_135_596_800, 253_402_300_799
MAX_NANOS = 999_999_999

type Vector = tuple[float, float]


def challenge_problem(
    request: auth_pb2.AuthRequest, gate: LivenessPolicy, clock_skew_s: float
) -> str | None:
    """The first reason the evidence does not meet the issued challenge, or ``None``."""
    if gate.status is not CheckStatus.CALIBRATED:
        return "the liveness check is not calibrated"
    issued = request.issued_challenge
    issued_at = _micros(request.challenge_issued_at)
    if (
        not request.HasField("issued_challenge")
        or not request.HasField("challenge_issued_at")
        or issued_at is None
        or not issued.turns
        or any(turn not in (LEFT, RIGHT) for turn in issued.turns)
    ):
        return "the issued challenge is not valid"
    evidence = request.evidence
    if not evidence.HasField("liveness_trace"):
        return "no liveness trace"
    trace = evidence.liveness_trace
    if (
        not trace.HasField("challenge")
        or list(trace.challenge.turns) != list(issued.turns)
        or trace.challenge.max_duration_ms != issued.max_duration_ms
    ):
        return "the trace answers another challenge"
    return (
        _timing_problem(evidence, issued, issued_at, gate, round(clock_skew_s * 1e6))
        or _geometry_problem(trace.frames, gate)
        or _movement_problem(trace.frames, gate)
        or _performance_problem(evidence, gate)
    )


def nose_parallax(landmarks: evidence_pb2.FaceLandmarks) -> float:
    """Position of the nose along the eye line, in eye distances: ``a`` above.

    The landmarks must be usable (``_geometry_problem``).
    """
    eyes, mouth, nose = _axes(landmarks)
    return _cross(nose, mouth) / _cross(eyes, mouth)


# --- the checks, in order ---------------------------------------------------------------


def _timing_problem(
    evidence: evidence_pb2.VisionEvidence,
    issued: evidence_pb2.LivenessChallenge,
    issued_at: int,
    gate: LivenessPolicy,
    skew: int,
) -> str | None:
    trace = evidence.liveness_trace
    started_at = _micros(trace.started_at) if trace.HasField("started_at") else None
    if started_at is None or started_at < issued_at - skew:
        return "the trace starts before the challenge was issued"
    offsets = [frame.offset_ms for frame in trace.frames]
    if not offsets or any(later <= earlier for earlier, later in pairwise(offsets)):
        return "frame offsets do not increase"
    if any(later - earlier > gate.max_frame_gap_ms for earlier, later in pairwise(offsets)):
        return "the capture has a gap"
    if offsets[-1] > min(issued.max_duration_ms, gate.max_duration_ms):
        return "the capture took too long"
    # The evidence describes the last frame, so both must have been taken together.
    captured_at = _micros(evidence.captured_at)
    if captured_at is None or abs(captured_at - started_at - offsets[-1] * 1000) > skew:
        return "the trace does not end in the matched capture"
    return None


def _geometry_problem(
    frames: Sequence[evidence_pb2.LivenessFrame], gate: LivenessPolicy
) -> str | None:
    for frame in frames:
        marks = frame.landmarks
        if (
            frame.face_count != 1
            or not frame.HasField("bbox")
            or not all(marks.HasField(name) for name in LANDMARKS)  # type: ignore[arg-type]
        ):
            return "a frame does not show exactly one face with landmarks"
        points = [_xy(getattr(marks, name)) for name in LANDMARKS]
        box = frame.bbox
        numbers = [box.x, box.y, box.width, box.height, *(v for point in points for v in point)]
        if not all(math.isfinite(value) for value in numbers):
            return "a measurement is not finite"
        eyes, mouth, _ = _axes(marks)
        eyes_px, mouth_px = _norm(eyes), _norm(mouth)
        if (
            min(box.width, box.height) <= 0
            or min(eyes_px, mouth_px) < gate.min_landmark_span_px
            # Negative when left and right are swapped, which would invert the turns.
            or _cross(eyes, mouth) < gate.min_axis_sine * (eyes_px * mouth_px)
        ):
            return "the face geometry is degenerate"
    return None


def _movement_problem(
    frames: Sequence[evidence_pb2.LivenessFrame], gate: LivenessPolicy
) -> str | None:
    for before, after in pairwise(frame.bbox for frame in frames):
        moved = max(
            abs((after.x + after.width / 2) - (before.x + before.width / 2)),
            abs((after.y + after.height / 2) - (before.y + before.height / 2)),
            abs(after.width - before.width),
            abs(after.height - before.height),
        )
        if moved > gate.max_movement * min(before.width, before.height):
            return "the face moved too far between frames"
    return None


def _performance_problem(evidence: evidence_pb2.VisionEvidence, gate: LivenessPolicy) -> str | None:
    trace = evidence.liveness_trace
    parallax = [nose_parallax(frame.landmarks) for frame in trace.frames]
    shifts = [value - parallax[0] for value in parallax]
    if (
        max(abs(parallax[0]), abs(parallax[-1])) > gate.max_frontal_parallax
        or abs(shifts[-1]) > gate.max_return_shift
    ):
        return "the capture does not start and end frontal"
    turns = _turns(shifts, gate)
    if turns is None or [turn.direction for turn in turns] != list(trace.challenge.turns):
        return "the turns are not the ones of the challenge"
    if any(turn.largest_step > gate.max_step_share * turn.peak for turn in turns):
        return "a turn is not gradual"
    return _identity_problem(evidence, shifts, turns, gate)


def _identity_problem(
    evidence: evidence_pb2.VisionEvidence,
    shifts: Sequence[float],
    turns: Sequence["_Turn"],
    gate: LivenessPolicy,
) -> str | None:
    """One person performed the whole challenge, and it is the one matched."""
    embeddings = [list(frame.embedding) for frame in evidence.liveness_trace.frames]
    last = embeddings[-1]
    if not embeddings[0] or not last:
        return "a key frame has no embedding"
    for turn in turns:
        nearest = turn.peak - gate.peak_tolerance
        if not any(embeddings[n] and abs(shifts[n]) >= nearest for n in turn.frames):
            return "a key frame has no embedding"
    if last != list(evidence.embedding):
        return "the trace does not end in the matched capture"
    # Every embedding in the trace, not only the required ones.
    if not all(_same_person(e, last, gate) for e in embeddings if e):
        return "the key frames do not show one person"
    return None


@dataclass
class _Turn:
    direction: int
    # Frames in which the head was turned far enough.
    frames: list[int] = field(default_factory=list)
    # The furthest shift, and the largest change between consecutive frames from the
    # last frontal frame before the turn to the first one after it.
    peak: float = 0.0
    largest_step: float = 0.0


def _turns(shifts: Sequence[float], gate: LivenessPolicy) -> list[_Turn] | None:
    """The turns performed, or ``None`` if one follows another without a return.

    The last frame must be frontal, or the steps of the last turn are not measured.
    """
    turns: list[_Turn] = []
    turned = False
    largest_step = 0.0
    for n, shift in enumerate(shifts):
        if n > 0:
            largest_step = max(largest_step, abs(shift - shifts[n - 1]))
        if abs(shift) <= gate.max_return_shift:
            if turned:
                turns[-1].largest_step = largest_step
            turned = False
            largest_step = 0.0
        elif abs(shift) >= gate.min_turn_shift:
            direction = LEFT if shift > 0 else RIGHT
            if not turned:
                turns.append(_Turn(direction))
                turned = True
            elif turns[-1].direction != direction:
                return None
            turns[-1].frames.append(n)
            turns[-1].peak = max(turns[-1].peak, abs(shift))
    return turns


def _same_person(embedding: list[float], last: list[float], gate: LivenessPolicy) -> bool:
    a, b = np.asarray(embedding, dtype=np.float32), np.asarray(last, dtype=np.float32)
    if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return False
    score = MATCHERS[Metric.COSINE_SIMILARITY].compare(a, b).value
    # NaN for a zero vector, which compares as false.
    return score >= gate.min_key_frame_similarity


# --- helpers ----------------------------------------------------------------------------


def _micros(stamp: Timestamp) -> int | None:
    """Microseconds since the epoch, or ``None`` when out of the valid range."""
    if not (MIN_SECONDS <= stamp.seconds <= MAX_SECONDS and 0 <= stamp.nanos <= MAX_NANOS):
        return None
    return stamp.seconds * 1_000_000 + stamp.nanos // 1000


def _xy(point: evidence_pb2.Point) -> Vector:
    return (point.x, point.y)


def _axes(marks: evidence_pb2.FaceLandmarks) -> tuple[Vector, Vector, Vector]:
    """Right eye to left eye, eye midpoint to mouth midpoint, eye midpoint to nose."""
    eye_mid = _mid(_xy(marks.right_eye), _xy(marks.left_eye))
    mouth_mid = _mid(_xy(marks.right_mouth), _xy(marks.left_mouth))
    eyes = _minus(_xy(marks.left_eye), _xy(marks.right_eye))
    return eyes, _minus(mouth_mid, eye_mid), _minus(_xy(marks.nose), eye_mid)


def _mid(a: Vector, b: Vector) -> Vector:
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _minus(a: Vector, b: Vector) -> Vector:
    return (a[0] - b[0], a[1] - b[1])


def _cross(a: Vector, b: Vector) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _norm(a: Vector) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1])
