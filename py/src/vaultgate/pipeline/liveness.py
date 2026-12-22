"""Liveness: evidence that the face belongs to a live person, not a photo or screen.

This is the interface of single-frame checkers, of which only a stub exists: it
reports method ``NONE``. The access policy never relies on a score reported here;
it scores the trace of a challenge, which ``challenge.py`` records.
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
