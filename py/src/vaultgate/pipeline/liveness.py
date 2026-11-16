"""Liveness: evidence that the face belongs to a live person, not a photo or screen.

Only the interface and a stub exist so far. The stub reports method ``NONE``,
which the access policy treats as liveness *not* established: levels that
require liveness deny until a real checker (blink detection, active
challenge) replaces it.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from vaultgate.pipeline.types import Detection, Frame


class LivenessMethod(StrEnum):
    NONE = "none"
    BLINK = "blink"
    ACTIVE_CHALLENGE = "active_challenge"


@dataclass(frozen=True)
class LivenessResult:
    method: LivenessMethod
    # In [0, 1]; meaningless when the method is NONE.
    score: float


class LivenessChecker(Protocol):
    def check(self, frame: Frame, face: Detection) -> LivenessResult: ...


class NoLivenessCheck:
    """Stub: never claims liveness."""

    def check(self, frame: Frame, face: Detection) -> LivenessResult:  # noqa: ARG002
        return LivenessResult(LivenessMethod.NONE, 0.0)
