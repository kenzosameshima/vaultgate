"""Judging a stored capture with the shipped scorer.

``policy.liveness.challenge_problem`` stays the only scorer. A stored capture has every input
it uses except the embeddings, so the identity check is replayed from the similarities:
each key frame gets a vector of two numbers whose cosine to the one of the last frame is
the similarity that was stored. These stand-ins say nothing about a face; they exist only in
memory, while a capture is judged. The verdict is the one of the live capture unless a
similarity is within rounding (about 1e-7) of its limit.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from google.protobuf.timestamp_pb2 import Timestamp

from vaultgate.evaluation.calibration.store import StoredFrame, Trace
from vaultgate.pipeline.classification import MATCHERS, Metric
from vaultgate.policy.config import CheckStatus, LivenessPolicy
from vaultgate.policy.liveness import LANDMARKS, challenge_problem, nose_parallax
from vaultgate.v1 import auth_pb2, evidence_pb2

_TURNS = {"left": evidence_pb2.HEAD_TURN_LEFT, "right": evidence_pb2.HEAD_TURN_RIGHT}
_NAMES = {turn: name for name, turn in _TURNS.items()}
# Any moment will do: only times relative to the issuing are stored.
_ISSUED_AT = datetime(2000, 1, 1, tzinfo=UTC)


def measuring(shipped: LivenessPolicy) -> LivenessPolicy:
    """The shipped limits with the check switched on, in memory: it is off until calibrated."""
    return LivenessPolicy.model_validate(shipped.model_dump() | {"status": CheckStatus.CALIBRATED})


# --- storing ------------------------------------------------------------------------------


def reduce_evidence(evidence: evidence_pb2.VisionEvidence, issued_at: datetime) -> Trace:
    """What is stored of a capture: every input of the scorer but the embeddings."""
    trace = evidence.liveness_trace
    last = list(trace.frames[-1].embedding) if trace.frames else []
    return Trace.model_validate(
        {
            "turns": [_NAMES[turn] for turn in trace.challenge.turns],
            "max_duration_ms": trace.challenge.max_duration_ms,
            "started_us": _since(issued_at, trace.started_at, sent=trace.HasField("started_at")),
            "captured_us": _since(
                issued_at, evidence.captured_at, sent=evidence.HasField("captured_at")
            ),
            "ends_in_matched": last == list(evidence.embedding),
            "frames": [_reduce_frame(frame, last) for frame in trace.frames],
        }
    )


def _reduce_frame(frame: evidence_pb2.LivenessFrame, last: list[float]) -> StoredFrame:
    marks, box = frame.landmarks, frame.bbox
    complete = all(marks.HasField(name) for name in LANDMARKS)  # type: ignore[arg-type]
    points = [(getattr(marks, name).x, getattr(marks, name).y) for name in LANDMARKS]
    return StoredFrame.model_validate(
        {
            "offset_ms": frame.offset_ms,
            "face_count": frame.face_count,
            "box": (box.x, box.y, box.width, box.height) if frame.HasField("bbox") else None,
            "landmarks": tuple(points) if complete else None,
            "key_frame": bool(frame.embedding),
            "similarity": _similarity(list(frame.embedding), last),
        }
    )


def _similarity(embedding: list[float], last: list[float]) -> float | None:
    """With the matcher of the scorer; ``None`` where it finds nothing to compare."""
    a, b = np.asarray(embedding, dtype=np.float32), np.asarray(last, dtype=np.float32)
    if not embedding or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    score = float(MATCHERS[Metric.COSINE_SIMILARITY].compare(a, b).value)
    return score if math.isfinite(score) else None


def _since(issued_at: datetime, stamp: Timestamp, *, sent: bool) -> int | None:
    if not sent:
        return None
    try:
        return round((stamp.ToDatetime(tzinfo=UTC) - issued_at) / timedelta(microseconds=1))
    except (ValueError, OverflowError):  # out of the range of a valid time
        return None


# --- judging ------------------------------------------------------------------------------


def replayed_problem(trace: Trace, gate: LivenessPolicy, clock_skew_s: float) -> str | None:
    """Why the shipped scorer refuses the capture; ``None`` if it accepts it."""
    return challenge_problem(_request(trace), gate, clock_skew_s)


def _request(trace: Trace) -> auth_pb2.AuthRequest:
    challenge = evidence_pb2.LivenessChallenge(
        turns=[_TURNS[turn] for turn in trace.turns], max_duration_ms=trace.max_duration_ms
    )
    evidence = evidence_pb2.VisionEvidence(
        liveness_trace=evidence_pb2.LivenessTrace(
            challenge=challenge, frames=[_restore_frame(frame) for frame in trace.frames]
        )
    )
    if trace.started_us is not None:
        started = _ISSUED_AT + timedelta(microseconds=trace.started_us)
        evidence.liveness_trace.started_at.FromDatetime(started)
    if trace.captured_us is not None:
        captured = _ISSUED_AT + timedelta(microseconds=trace.captured_us)
        evidence.captured_at.FromDatetime(captured)
    if trace.ends_in_matched and trace.frames:
        evidence.embedding.extend(evidence.liveness_trace.frames[-1].embedding)
    request = auth_pb2.AuthRequest(evidence=evidence, issued_challenge=challenge)
    request.challenge_issued_at.FromDatetime(_ISSUED_AT)
    return request


def _restore_frame(stored: StoredFrame) -> evidence_pb2.LivenessFrame:
    frame = evidence_pb2.LivenessFrame(offset_ms=stored.offset_ms, face_count=stored.face_count)
    if stored.box is not None:
        x, y, width, height = stored.box
        frame.bbox.CopyFrom(evidence_pb2.BoundingBox(x=x, y=y, width=width, height=height))
    if stored.landmarks is not None:
        for name, (x, y) in zip(LANDMARKS, stored.landmarks, strict=True):
            getattr(frame.landmarks, name).CopyFrom(evidence_pb2.Point(x=x, y=y))
    if stored.key_frame:
        frame.embedding.extend(_stand_in(stored.similarity))
    return frame


def _stand_in(similarity: float | None) -> tuple[float, float]:
    """Not an embedding: a vector at the stored similarity to ``(1, 0)``, the last frame's.

    What could not be compared becomes a zero vector, which resembles nothing.
    """
    if similarity is None:
        return (0.0, 0.0)
    cosine = min(1.0, max(-1.0, similarity))
    return (cosine, math.sqrt(1 - cosine * cosine))


# --- the quantity behind each limit -------------------------------------------------------

_NOT_FRONTAL = "the capture does not start and end frontal"
_OTHER_TURNS = "the turns are not the ones of the challenge"
_NOT_GRADUAL = "a turn is not gradual"
_NO_EMBEDDING = "a key frame has no embedding"
_NOT_ONE_PERSON = "the key frames do not show one person"
_MOVED = "the face moved too far between frames"
_DEGENERATE = "the face geometry is degenerate"
_NOT_ONE_FACE = "a frame does not show exactly one face with landmarks"
_NOT_FINITE = "a measurement is not finite"
_TOO_LONG = "the capture took too long"
# In the order of the scorer. Being refused for a later one means the earlier were met.
_CHECKS = (
    "the capture has a gap", _TOO_LONG, _NOT_ONE_FACE, _NOT_FINITE, _DEGENERATE, _MOVED,
    _NOT_FRONTAL, _OTHER_TURNS, _NOT_GRADUAL, _NO_EMBEDDING, _NOT_ONE_PERSON,
)  # fmt: skip


@dataclass(frozen=True)
class Limit:
    # Whether the limit is the largest value allowed, or the smallest.
    upper: bool
    # The check that uses it.
    check: str
    # A value that lets everything through.
    open: float
    # Where a strictest value is looked for.
    strictest: float
    whole: bool = False
    # Judged on the turns, which ``max_return_shift`` and ``min_turn_shift`` define.
    on_turns: bool = False


LIMITS: dict[str, Limit] = {
    "max_duration_ms": Limit(True, _TOO_LONG, 1e6, 0, whole=True),
    "max_frame_gap_ms": Limit(True, _CHECKS[0], 1e6, 0, whole=True),
    "max_movement": Limit(True, _MOVED, 1e3, 0),
    "min_landmark_span_px": Limit(False, _DEGENERATE, 1e-3, 1e4),
    "min_axis_sine": Limit(False, _DEGENERATE, 1e-6, 1),
    "max_frontal_parallax": Limit(True, _NOT_FRONTAL, 1e3, 0),
    "max_return_shift": Limit(True, _OTHER_TURNS, 1e3, 0, on_turns=True),
    "min_turn_shift": Limit(False, _OTHER_TURNS, 1e-6, 1, on_turns=True),
    "max_step_share": Limit(True, _NOT_GRADUAL, 1e3, 0, on_turns=True),
    "peak_tolerance": Limit(True, _NO_EMBEDDING, 1e3, 0, on_turns=True),
    "min_key_frame_similarity": Limit(False, _NOT_ONE_PERSON, -2, 1, on_turns=True),
}
_TURN_LIMITS = ("max_return_shift", "min_turn_shift")
PRECISION = 1e-3


def quantity(trace: Trace, name: str, gate: LivenessPolicy, clock_skew_s: float) -> float | None:
    """The strictest value of the limit ``name`` that the capture still meets.

    The shipped scorer answers it, with the other limits out of the way: only what a turn is
    comes from ``gate``, where the limit depends on it. ``None`` when no value would do, for
    instance because the turns were not performed.
    """
    limit = LIMITS[name]
    others = {
        other: spec.open
        for other, spec in LIMITS.items()
        if not (limit.on_turns and other in _TURN_LIMITS)
    }
    relaxed = gate.model_copy(update=others)
    request = _request(trace)
    later = _CHECKS[_CHECKS.index(limit.check) + 1 :]

    def met(value: float) -> bool:
        tried = relaxed.model_copy(update={name: value})
        problem = challenge_problem(request, tried, clock_skew_s)
        return problem is None or problem in later

    if name in _TURN_LIMITS:
        # Without usable landmarks there is no parallax to look at.
        if quantity(trace, "min_axis_sine", gate, clock_skew_s) is None:
            return None
        return _strictest_shift(trace, name, gate, met)
    if not met(limit.open):
        return None
    if met(limit.strictest):
        return limit.strictest
    return _bisect(met, limit)


def _strictest_shift(
    trace: Trace, name: str, gate: LivenessPolicy, met: Callable[[float], bool]
) -> float | None:
    """These two decide which turns there are, so meeting them is not monotonic.

    It can only change at the shift of a frame, which leaves few values to try.
    """
    parallax = [nose_parallax(_restore_frame(frame).landmarks) for frame in trace.frames]
    shifts = sorted({abs(value - parallax[0]) for value in parallax})
    if LIMITS[name].upper:
        tried = [shift for shift in shifts if shift < gate.min_turn_shift]
    else:
        tried = [shift for shift in reversed(shifts) if shift > gate.max_return_shift]
    return next((shift for shift in tried if met(shift)), None)


def _bisect(met: Callable[[float], bool], limit: Limit) -> float:
    good: float = limit.open
    bad: float = limit.strictest
    middle: float
    if limit.whole:
        while abs(good - bad) > 1:
            middle = (int(good) + int(bad)) // 2
            good, bad = (middle, bad) if met(middle) else (good, middle)
        return good
    while abs(good - bad) > PRECISION * max(1.0, min(abs(good), abs(bad))):
        middle = (good + bad) / 2
        good, bad = (middle, bad) if met(middle) else (good, middle)
    return good
