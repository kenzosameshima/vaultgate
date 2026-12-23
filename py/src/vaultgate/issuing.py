"""Issuing the head-turn liveness challenge (ADR 0013): drawing it and telling the person.

The policy decides whether an attempt is asked for one (``PolicyEngine.challenge_due``).
The words are the same in the Rust core, held equal by `proto/testdata/challenge_issue.json`.
A calibration holds for the words people were shown (docs/liveness-calibration.md).
"""

import secrets
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from vaultgate.v1 import evidence_pb2

type Language = Literal["en", "pt"]

_SIDES = (evidence_pb2.HEAD_TURN_LEFT, evidence_pb2.HEAD_TURN_RIGHT)


@dataclass(frozen=True)
class _Words:
    before: str
    left: str
    right: str
    # Takes the time allowed, in seconds.
    after: str
    decimal_mark: str


_WORDS: dict[Language, _Words] = {
    "en": _Words(
        before="Liveness check: face the camera.\n"
        "Turn your head slowly, in this order, and face the camera again after each turn:",
        left="to your own left",
        right="to your own right",
        after="You have up to {} s. Then keep facing the camera until the answer appears.",
        decimal_mark=".",
    ),
    "pt": _Words(
        before="Verificação de vivacidade: olhe para a câmera.\n"
        "Vire a cabeça devagar, nesta ordem, e volte a olhar para a câmera depois de cada giro:",
        left="para a sua esquerda",
        right="para a sua direita",
        after="Você tem até {} s. Depois, continue olhando para a câmera até aparecer a resposta.",
        decimal_mark=",",
    ),
}
LANGUAGES: tuple[Language, ...] = tuple(_WORDS)


@dataclass(frozen=True)
class ChallengeOrder:
    """What the policy wants asked; the turns themselves are drawn by ``draw``."""

    turns: int
    max_duration_ms: int
    issued_at: datetime


def draw(order: ChallengeOrder) -> evidence_pb2.LivenessChallenge:
    """Draw every turn from the operating system's cryptographic generator."""
    return evidence_pb2.LivenessChallenge(
        turns=[secrets.choice(_SIDES) for _ in range(order.turns)],
        max_duration_ms=order.max_duration_ms,
    )


def prompt(challenge: evidence_pb2.LivenessChallenge, language: Language = "en") -> str:
    """What to tell the person before the capture starts."""
    words = _WORDS[language]
    sides = {evidence_pb2.HEAD_TURN_LEFT: words.left, evidence_pb2.HEAD_TURN_RIGHT: words.right}
    seconds = f"{challenge.max_duration_ms / 1000:g}".replace(".", words.decimal_mark)
    return "\n".join(
        [
            words.before,
            *(f"  {n}. {sides[turn]}" for n, turn in enumerate(challenge.turns, start=1)),
            words.after.format(seconds),
        ]
    )
