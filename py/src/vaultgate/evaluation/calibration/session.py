"""One recording session: consent first, then one capture at a time.

Consent and labels are checked before the camera is asked for anything. The embeddings stay
in the answer of the service, in memory, and are gone once ``reduce_evidence`` returns.
"""

from collections.abc import Callable
from datetime import UTC, datetime

from vaultgate.evaluation.calibration.camera_check import STATION, Client
from vaultgate.evaluation.calibration.consent import (
    CAPTURES,
    PHOTOS,
    YES,
    Topic,
    text,
    version,
)
from vaultgate.evaluation.calibration.replay import reduce_evidence
from vaultgate.evaluation.calibration.store import (
    Capture,
    Consent,
    Label,
    Participant,
    Quality,
    Setup,
    Store,
    StoreError,
)
from vaultgate.issuing import ChallengeOrder, Language, draw, prompt
from vaultgate.policy.config import PolicyConfig
from vaultgate.v1 import evidence_pb2

type Ask = Callable[[str], str]
type Say = Callable[[str], object]
type Clock = Callable[[], datetime]

_QUESTIONS: dict[Language, str] = {
    "en": "If you agree, type yes in full. Anything else means no: ",
    "pt": "Se você concorda, digite sim por extenso. Qualquer outra resposta significa não: ",
}


_ENTER: dict[Language, str] = {
    "en": "Capture {n} of {total}. Face the camera and press Enter: ",
    "pt": "Captura {n} de {total}. Olhe para a câmera e aperte Enter: ",
}


def ready(n: int, total: int, language: Language) -> str:
    """What to ask before each capture."""
    return _ENTER[language].format(n=n, total=total)


def _now() -> datetime:
    return datetime.now(UTC)


def enrol(
    store: Store, language: Language, ask: Ask, say: Say, clock: Clock = _now
) -> Participant | None:
    """Show the text; file the person under a new code only if they say yes."""
    consent = _request(CAPTURES, language, ask, say, clock)
    return None if consent is None else store.add_participant([consent])


def request_photos(
    store: Store, code: str, language: Language, ask: Ask, say: Say, *, clock: Clock = _now
) -> bool:
    """Ask a participant, separately, for photos to attack with."""
    store.participant(code)
    consent = _request(PHOTOS, language, ask, say, clock)
    if consent is None:
        return False
    store.add_consent(code, consent)
    return True


def _request(topic: Topic, language: Language, ask: Ask, say: Say, clock: Clock) -> Consent | None:
    say(text(topic, language))
    try:
        typed = ask(_QUESTIONS[language])
    except EOFError:
        return None
    if typed.strip().lower() != YES[language]:
        return None
    return Consent(text=version(topic, language), at=clock())


def record(
    client: Client,
    store: Store,
    policy: PolicyConfig,
    label: Label,
    setup: Setup,
    *,
    say: Say,
    clock: Clock = _now,
    language: Language = "en",
) -> int:
    """Ask for a challenge as the core does, record it and store what was measured."""
    store.require_consent(label)
    if all(check.setup != setup for check in store.checks()):
        raise StoreError("run the camera check first, with this camera and this service")
    limits = policy.liveness
    order = ChallengeOrder(limits.challenge_turns, limits.max_duration_ms, issued_at=clock())
    challenge = draw(order)
    say(prompt(challenge, language))
    evidence = client.acquire(STATION, challenge)
    _require_answer(evidence, challenge, setup)
    trace = reduce_evidence(evidence, order.issued_at)
    number = store.add_capture(
        Capture(
            **label.model_dump(),
            setup=setup,
            policy_version=policy.version,
            trace=trace,
            quality=_quality(evidence),
        )
    )
    # Not the verdict: captures must not be repeated until one passes.
    seen = sum(frame.landmarks is not None for frame in trace.frames)
    say(f"Capture {number} stored: {len(trace.frames)} frames, one face found in {seen}.")
    return number


def _require_answer(
    evidence: evidence_pb2.VisionEvidence, challenge: evidence_pb2.LivenessChallenge, setup: Setup
) -> None:
    if not evidence.liveness_trace.frames or evidence.liveness_trace.challenge != challenge:
        raise StoreError("the service did not record the challenge; nothing was stored")
    # The model is named only when there was a face to describe.
    named = (evidence.model_id, evidence.model_version)
    if any(named) and named != (setup.model_id, setup.model_version):
        raise StoreError("the service changed its model; run the camera check again")


def _quality(evidence: evidence_pb2.VisionEvidence) -> Quality | None:
    if not evidence.HasField("quality"):
        return None
    return Quality.model_validate(
        {name: getattr(evidence.quality, name) for name in Quality.model_fields}
    )
