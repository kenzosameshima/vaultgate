"""Records the sequence that answers a head-turn challenge (ADR 0013).

This side only measures: the face count, box and landmarks of every frame, and the
embeddings of a few key frames. Whether the challenge was met is the core's decision,
and nothing here claims it. The parallax of the nose serves two purposes only: to
choose which frames to embed, and to stop once the subject seems done. A wrong guess
costs a denial, never a grant.

Embedding is the slow phase, so it runs after the last frame: during the capture it
would open gaps between frames.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np
from google.protobuf.timestamp_pb2 import Timestamp

from vaultgate.errors import CaptureStoppedError
from vaultgate.pipeline.acquisition import FrameSource
from vaultgate.pipeline.pipeline import DetectedFrame, FacePipeline, to_evidence
from vaultgate.pipeline.types import Landmarks
from vaultgate.v1 import evidence_pb2

type Clock = Callable[[], float]
type Stopped = Callable[[], bool]

# Shifts are changes of parallax since the first frame. The core applies its own limits
# (`liveness` in config/policy.yaml); these are unmeasured initial values, chosen around
# them so that no turn the core can see is left without a key frame, and only a turn it
# surely sees counts towards stopping.
FRONTAL_SHIFT = 0.10  # at or above the core's max_return_shift
KEY_SHIFT = 0.12  # below the core's min_turn_shift
TURN_SHIFT = 0.18  # above the core's min_turn_shift
# The capture ends after this many frames in a row this close to the first one.
SETTLED_SHIFT = 0.05
SETTLED_FRAMES = 3
# Most excursions with a key frame, or someone who never keeps still would make the
# service embed frames until the caller gives up. The furthest are kept: an answer the
# core accepts has no more turns than the longest challenge (5), and what else moves the
# head past KEY_SHIFT, mostly noise, stays below them.
MAX_PEAKS = 10


def nose_parallax(landmarks: Landmarks) -> float | None:
    """Position of the nose along the eye line, in eye distances; ``None`` if degenerate.

    Positive towards the subject's own left eye.
    """
    right_eye, left_eye, nose, right_mouth, left_mouth = landmarks.as_array().astype(np.float64)
    eye_mid = (right_eye + left_eye) / 2
    eyes, mouth = left_eye - right_eye, (right_mouth + left_mouth) / 2 - eye_mid
    to_nose = nose - eye_mid
    area = float(eyes[0] * mouth[1] - eyes[1] * mouth[0])
    if area == 0 or not np.isfinite(area):
        return None
    parallax = float(to_nose[0] * mouth[1] - to_nose[1] * mouth[0]) / area
    return parallax if np.isfinite(parallax) else None


@dataclass
class _Sample:
    offset_ms: int
    detected: DetectedFrame


@dataclass
class _Excursion:
    """The head away from frontal, to one side."""

    to_left: bool
    peak_shift: float
    peak: _Sample


@dataclass
class _TurnWatcher:
    """Finds the furthest frame of every turn and tells when the subject seems done."""

    turns_asked: int
    _furthest: list[_Excursion] = field(default_factory=list)
    _reference: float | None = None
    _current: _Excursion | None = None
    _turns: int = 0
    _settled: int = 0

    @property
    def done(self) -> bool:
        return self._turns >= self.turns_asked and self._settled >= SETTLED_FRAMES

    @property
    def peaks(self) -> list[_Sample]:
        return [excursion.peak for excursion in self._furthest]

    def watch(self, sample: _Sample) -> None:
        face = sample.detected.face
        parallax = nose_parallax(face.landmarks) if face and face.landmarks else None
        if parallax is None:
            self._settled = 0
            return
        if self._reference is None:
            self._reference = parallax
        shift = parallax - self._reference
        self._settled = self._settled + 1 if abs(shift) <= SETTLED_SHIFT else 0
        if abs(shift) <= FRONTAL_SHIFT:
            self.close()
            return
        if self._current is not None and self._current.to_left != (shift > 0):
            self.close()
        if self._current is None:
            self._current = _Excursion(shift > 0, abs(shift), sample)
        elif abs(shift) > self._current.peak_shift:
            self._current.peak_shift, self._current.peak = abs(shift), sample

    def close(self) -> None:
        """End the current excursion, if any."""
        if self._current is not None and self._current.peak_shift >= KEY_SHIFT:
            self._turns += self._current.peak_shift >= TURN_SHIFT
            self._furthest.append(self._current)
            if len(self._furthest) > MAX_PEAKS:
                shifts = [(e.peak_shift, -n) for n, e in enumerate(self._furthest)]
                del self._furthest[-min(shifts)[1]]  # of those just as far, the latest
        self._current = None


def record_challenge(
    frames: FrameSource,
    pipeline: FacePipeline,
    challenge: evidence_pb2.LivenessChallenge,
    *,
    stopped: Stopped,
    clock: Clock,
) -> evidence_pb2.VisionEvidence:
    """Capture the answer to ``challenge``: evidence of the last frame, with the trace.

    ``clock`` is monotonic, in seconds. Raises ``CaptureStoppedError`` as soon as
    ``stopped`` is seen to be true, and whatever the camera or a model raises.
    """
    _go_on(stopped)
    # A frame from before the request does not show the answer to it.
    frames.discard_buffered()
    watcher = _TurnWatcher(len(challenge.turns))
    trace = evidence_pb2.LivenessTrace(challenge=challenge)
    first: _Sample | None = None
    last: _Sample | None = None
    started = 0.0
    while not watcher.done:
        _go_on(stopped)
        frame = frames.read()
        now = clock()
        if first is None:
            started = now
        offset_ms = int((now - started) * 1000 + 0.5)
        if offset_ms > challenge.max_duration_ms:
            break
        if last is not None and offset_ms <= last.offset_ms:
            continue  # offsets must increase; too soon to be told apart from the last frame
        last = _Sample(offset_ms, pipeline.detect(frame))
        first = first or last
        trace.frames.append(_measured(last))
        watcher.watch(last)
    watcher.close()
    if first is None or last is None:  # the first offset is 0, so there is always one
        raise AssertionError("a capture has at least one frame")

    _go_on(stopped)
    trace.started_at.CopyFrom(_timestamp(first))
    evidence = to_evidence(pipeline.measure(last.detected))
    # Whatever checker the pipeline has, a challenge is only measured here.
    evidence.liveness_method = evidence_pb2.LIVENESS_METHOD_NONE
    evidence.liveness_score = 0.0
    by_offset = {frame.offset_ms: frame for frame in trace.frames}
    by_offset[last.offset_ms].embedding.extend(evidence.embedding)
    for sample in _unique([first, *watcher.peaks], but=last):
        _go_on(stopped)
        embedding = pipeline.embed(sample.detected)
        if embedding is not None:
            by_offset[sample.offset_ms].embedding.extend(embedding.tolist())
    evidence.liveness_trace.CopyFrom(trace)
    return evidence


def _go_on(stopped: Stopped) -> None:
    if stopped():
        raise CaptureStoppedError("the caller no longer waits for the capture")


def _unique(samples: Iterable[_Sample], *, but: _Sample) -> list[_Sample]:
    chosen = {sample.offset_ms: sample for sample in samples}
    chosen.pop(but.offset_ms, None)
    return list(chosen.values())


def _timestamp(sample: _Sample) -> Timestamp:
    stamp = Timestamp()
    stamp.FromDatetime(sample.detected.frame.captured_at)
    return stamp


def _measured(sample: _Sample) -> evidence_pb2.LivenessFrame:
    message = evidence_pb2.LivenessFrame(
        offset_ms=sample.offset_ms, face_count=len(sample.detected.detections)
    )
    face = sample.detected.face
    if face is None:
        return message
    box = face.box
    message.bbox.CopyFrom(
        evidence_pb2.BoundingBox(x=box.x, y=box.y, width=box.width, height=box.height)
    )
    if face.landmarks is not None:
        marks = face.landmarks
        message.landmarks.CopyFrom(
            evidence_pb2.FaceLandmarks(
                right_eye=_point(marks.right_eye),
                left_eye=_point(marks.left_eye),
                nose=_point(marks.nose),
                right_mouth=_point(marks.right_mouth),
                left_mouth=_point(marks.left_mouth),
            )
        )
    return message


def _point(xy: tuple[float, float]) -> evidence_pb2.Point:
    return evidence_pb2.Point(x=xy[0], y=xy[1])
