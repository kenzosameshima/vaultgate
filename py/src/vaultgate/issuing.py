"""Issuing the head-turn liveness challenge (ADR 0013): drawing it and telling the person.

The policy decides whether an attempt is asked for one (``PolicyEngine.challenge_due``).
The words are the same in the Rust core, held equal by `proto/testdata/challenge_issue.json`.
"""

import secrets
from dataclasses import dataclass
from datetime import datetime

from vaultgate.v1 import evidence_pb2

_WORDS = {
    evidence_pb2.HEAD_TURN_LEFT: "to your own left",
    evidence_pb2.HEAD_TURN_RIGHT: "to your own right",
}


@dataclass(frozen=True)
class ChallengeOrder:
    """What the policy wants asked; the turns themselves are drawn by ``draw``."""

    turns: int
    max_duration_ms: int
    issued_at: datetime


def draw(order: ChallengeOrder) -> evidence_pb2.LivenessChallenge:
    """Draw every turn from the operating system's cryptographic generator."""
    sides = tuple(_WORDS)
    return evidence_pb2.LivenessChallenge(
        turns=[secrets.choice(sides) for _ in range(order.turns)],
        max_duration_ms=order.max_duration_ms,
    )


def prompt(challenge: evidence_pb2.LivenessChallenge) -> str:
    """What to tell the person before the capture starts."""
    return "\n".join(
        [
            "Liveness check: face the camera.",
            "Turn your head slowly, in this order, and face the camera again after each turn:",
            *(f"  {n}. {_WORDS[turn]}" for n, turn in enumerate(challenge.turns, start=1)),
            f"You have up to {challenge.max_duration_ms / 1000:g} s. "
            "Then keep facing the camera until the answer appears.",
        ]
    )
