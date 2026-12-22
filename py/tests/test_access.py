"""Access control: every attempt ends in an audited decision; no audit record, no access."""

import contextlib
import json
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from liveness_fixtures import LEFT, RIGHT, Capture
from policy_fixtures import (
    ANA_FACE,
    BRUNO_FACE,
    MINISTER_FACE,
    NOW,
    POLICY,
    STRANGER_FACE,
    TOY,
    engine,
    evidence,
)
from vaultgate.access import AccessController, Acquire, capture_templates, load_lockouts
from vaultgate.audit import AuditLog
from vaultgate.database import connect
from vaultgate.errors import AcquisitionError
from vaultgate.pipeline.classification import Metric
from vaultgate.pipeline.pipeline import FacePipeline
from vaultgate.pipeline.preprocessing import ALIGNMENT_TEMPLATE_112
from vaultgate.pipeline.types import BoundingBox, Detection, Embedding, FaceCrop, Frame, Landmarks
from vaultgate.policy.config import Level
from vaultgate.policy.lockout import ANONYMOUS
from vaultgate.v1 import auth_pb2, evidence_pb2
from vaultgate.vault import TemplateVault
from vaultgate.vision_service import StaleEvidenceError, VisionCallError

KEY = bytes(range(32))
Open = Callable[[], AccessController]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "vaultgate.db"


@pytest.fixture
def controller(db_path: Path) -> Iterator[Open]:
    """Opens a fresh controller (and connection) on the same database each call."""
    connections: list[sqlite3.Connection] = []

    def open_controller() -> AccessController:
        connections.append(connect(db_path))
        db = connections[-1]
        return AccessController(db, engine(), TemplateVault(db, KEY))

    yield open_controller
    for db in connections:
        db.close()


@pytest.fixture
def enrolled(controller: Open) -> Open:
    access = controller()
    access.enrol("ana", Level.GENERAL, TOY, [ANA_FACE], now=NOW)
    access.enrol("minister", Level.MINISTER, TOY, [MINISTER_FACE], now=NOW)
    return controller


def showing(face: np.ndarray) -> Acquire:
    return lambda station, _: evidence(face, station_id=station)


def failing(error: BaseException) -> Acquire:
    def acquire(
        station: str, challenge: evidence_pb2.LivenessChallenge | None
    ) -> evidence_pb2.VisionEvidence:
        raise error

    return acquire


def audit_events(db_path: Path) -> list[dict[str, object]]:
    db = connect(db_path)
    try:
        rows = db.execute("SELECT record FROM audit ORDER BY seq").fetchall()
    finally:
        db.close()
    return [json.loads(text)["event"] for (text,) in rows]


def test_a_grant_is_audited_before_it_is_returned(enrolled: Open, db_path: Path) -> None:
    decision = enrolled().attempt("door-1", Level.GENERAL, None, showing(ANA_FACE))

    assert decision.granted
    assert decision.reason == auth_pb2.DECISION_REASON_GRANTED
    assert decision.matched_user_id == "ana"
    assert decision.audit_id == "3"
    record = audit_events(db_path)[-1]
    assert record["kind"] == "decision"
    assert record["granted"] is True
    assert record["reason"] == "GRANTED"
    assert record["matched_user_id"] == "ana"
    assert record["request_id"] == decision.request_id
    assert record["station_id"] == "door-1"


def test_a_denial_is_audited_too(enrolled: Open, db_path: Path) -> None:
    decision = enrolled().attempt("door-1", Level.GENERAL, None, showing(STRANGER_FACE))

    assert not decision.granted
    assert decision.reason == auth_pb2.DECISION_REASON_NO_MATCH
    assert audit_events(db_path)[-1]["reason"] == "NO_MATCH"


def test_without_an_audit_record_a_grant_becomes_a_denial(enrolled: Open, db_path: Path) -> None:
    access = enrolled()
    access.db.execute(
        "CREATE TRIGGER audit_full BEFORE INSERT ON audit "
        "BEGIN SELECT RAISE(ABORT, 'disk full'); END"
    )
    decision = access.attempt("door-1", Level.GENERAL, None, showing(ANA_FACE))

    assert not decision.granted
    assert decision.reason == auth_pb2.DECISION_REASON_INTERNAL_ERROR
    assert decision.audit_id == ""
    assert len(audit_events(db_path)) == 2  # only the enrolments


def test_failures_lock_out_across_processes(enrolled: Open) -> None:
    for _ in range(3):
        denied = enrolled().attempt("door-1", Level.GENERAL, "ana", showing(STRANGER_FACE))
        assert denied.reason == auth_pb2.DECISION_REASON_NO_MATCH

    locked = enrolled().attempt("door-1", Level.GENERAL, "ana", showing(ANA_FACE))
    assert locked.reason == auth_pb2.DECISION_REASON_LOCKED_OUT
    elsewhere = enrolled().attempt("door-2", Level.GENERAL, "ana", showing(ANA_FACE))
    assert elsewhere.granted


def test_an_unreachable_vision_service_is_audited_as_unavailable(
    enrolled: Open, db_path: Path
) -> None:
    error = VisionCallError("Acquire failed with UNAVAILABLE: camera 0 could not be opened", None)
    decision = enrolled().attempt("door-1", Level.GENERAL, None, failing(error))

    assert decision.reason == auth_pb2.DECISION_REASON_VISION_UNAVAILABLE
    record = audit_events(db_path)[-1]
    assert record["reason"] == "VISION_UNAVAILABLE"
    assert "camera 0" in str(record["detail"])


def test_evidence_that_does_not_echo_the_nonce_counts_towards_a_lockout(enrolled: Open) -> None:
    stale = failing(StaleEvidenceError("evidence does not echo the request nonce"))
    for _ in range(3):
        decision = enrolled().attempt("door-1", Level.MINISTER, "minister", stale)
        assert decision.reason == auth_pb2.DECISION_REASON_STALE_EVIDENCE

    locked = enrolled().attempt("door-1", Level.MINISTER, "minister", showing(MINISTER_FACE))
    assert locked.reason == auth_pb2.DECISION_REASON_LOCKED_OUT


def test_an_unexpected_capture_error_is_an_internal_error(enrolled: Open) -> None:
    decision = enrolled().attempt("door-1", Level.GENERAL, None, failing(RuntimeError("bug")))
    assert decision.reason == auth_pb2.DECISION_REASON_INTERNAL_ERROR
    assert not decision.granted


def test_enrolment_is_audited_without_the_templates(controller: Open, db_path: Path) -> None:
    template = np.array([0.123456, 0.654321], dtype=np.float32)
    seq = controller().enrol("ana", Level.DIRECTOR, TOY, [template, template], now=NOW)

    assert seq == 1
    (record,) = audit_events(db_path)
    assert record == {
        "kind": "enrolment",
        "user_id": "ana",
        "clearance": 2,
        "model_id": TOY[0],
        "detector_id": TOY[1],
        "templates": 2,
        "at": NOW.isoformat(),
    }
    assert AuditLog(controller().db).verify().intact


def test_a_refused_enrolment_writes_nothing(controller: Open, db_path: Path) -> None:
    access = controller()
    access.enrol("ana", Level.GENERAL, TOY, [ANA_FACE], now=NOW)
    with pytest.raises(ValueError, match="template"):
        access.enrol("bruno", Level.GENERAL, TOY, [], now=NOW)

    assert [user.user_id for user in TemplateVault(access.db, KEY).users()] == ["ana"]
    assert len(audit_events(db_path)) == 1


# --- issuing the liveness challenge ------------------------------------------------------


class Door:
    """A camera and a person who does what they are asked, or what ``instead`` says.

    The clock moves on while they do it, as the evidence must follow the challenge.
    """

    def __init__(
        self,
        instead: Callable[[Sequence[int]], Sequence[int]] = lambda turns: turns,
        takes: timedelta = timedelta(seconds=10),
    ) -> None:
        self.now = NOW
        self._takes = takes
        self.asked: list[evidence_pb2.LivenessChallenge | None] = []
        self._instead = instead

    def __call__(
        self, station: str, challenge: evidence_pb2.LivenessChallenge | None
    ) -> evidence_pb2.VisionEvidence:
        self.asked.append(challenge)
        self.now += self._takes
        turns = list(challenge.turns) if challenge else []
        capture = Capture(
            self._instead(turns),
            asked=turns,
            face=BRUNO_FACE,
            max_duration_ms=challenge.max_duration_ms if challenge else 1,
            now=self.now,
        )
        ev = capture.request().evidence
        ev.station_id = station
        return ev


@pytest.fixture
def bruno(db_path: Path) -> Iterator[Callable[[Door], AccessController]]:
    """A controller on the door's clock; bruno may enter level 2, which asks for liveness."""
    db = connect(db_path)

    def open_controller(door: Door) -> AccessController:
        return AccessController(db, engine(clock=lambda: door.now), TemplateVault(db, KEY))

    open_controller(Door()).enrol("bruno", Level.DIRECTOR, TOY, [BRUNO_FACE], now=NOW)
    yield open_controller
    db.close()


Bruno = Callable[[Door], AccessController]


def other_way(turns: Sequence[int]) -> list[int]:
    return [LEFT if turn == RIGHT else RIGHT for turn in turns]


def test_the_challenge_sent_is_the_one_scored_and_audited(bruno: Bruno, db_path: Path) -> None:
    door = Door()
    decision = bruno(door).attempt("door-1", Level.DIRECTOR, "bruno", door)

    assert decision.granted
    (challenge,) = door.asked
    assert challenge is not None
    _, issued, decided = audit_events(db_path)
    names = {LEFT: "LEFT", RIGHT: "RIGHT"}
    assert issued == {
        "kind": "challenge",
        "request_id": decision.request_id,
        "station_id": "door-1",
        "requested_level": 2,
        "claimed_user_id": "bruno",
        "turns": [names[turn] for turn in challenge.turns],
        "max_duration_ms": 6000,
        "issued_at": NOW.isoformat(),
        "policy_version": "policy p.1; thresholds t.1",
    }
    assert (decided["kind"], decided["request_id"]) == ("decision", decision.request_id)
    assert decision.audit_id == "3"


def test_a_level_without_liveness_is_not_asked(bruno: Bruno, db_path: Path) -> None:
    door = Door()
    assert bruno(door).attempt("door-1", Level.GENERAL, "bruno", door).granted
    assert door.asked == [None]
    assert [event["kind"] for event in audit_events(db_path)] == ["enrolment", "decision"]


def test_failing_the_challenge_locks_and_a_locked_person_is_not_asked(
    bruno: Bruno, db_path: Path
) -> None:
    door = Door(instead=other_way)
    reasons = [
        bruno(door).attempt("door-1", Level.DIRECTOR, "bruno", door).reason for _ in range(4)
    ]
    assert reasons == [auth_pb2.DECISION_REASON_LIVENESS_FAILED] * 3 + [
        auth_pb2.DECISION_REASON_LOCKED_OUT
    ]
    assert [challenge is not None for challenge in door.asked] == [True, True, True, False]
    kinds = [event["kind"] for event in audit_events(db_path)]
    assert kinds == ["enrolment", *["challenge", "decision"] * 3, "decision"]


def test_the_service_cannot_choose_the_challenge(bruno: Bruno) -> None:
    """It answers a challenge of its own perfectly, and says so in the trace."""
    door = Door()

    def acquire(
        station: str, challenge: evidence_pb2.LivenessChallenge | None
    ) -> evidence_pb2.VisionEvidence:
        assert challenge is not None
        return door(
            station,
            evidence_pb2.LivenessChallenge(
                turns=[*challenge.turns, LEFT], max_duration_ms=challenge.max_duration_ms
            ),
        )

    decision = bruno(door).attempt("door-1", Level.DIRECTOR, "bruno", acquire)
    assert decision.reason == auth_pb2.DECISION_REASON_LIVENESS_FAILED


def test_an_answer_filmed_before_the_challenge_was_issued_is_refused(
    bruno: Bruno, db_path: Path
) -> None:
    door = Door(takes=timedelta(0))
    decision = bruno(door).attempt("door-1", Level.DIRECTOR, "bruno", door)
    assert decision.reason == auth_pb2.DECISION_REASON_LIVENESS_FAILED
    detail = audit_events(db_path)[-1]["detail"]
    assert detail == "the trace starts before the challenge was issued"


def test_an_unavailable_service_does_not_count_but_leaves_the_challenge_in_the_audit(
    bruno: Bruno, db_path: Path
) -> None:
    door = Door()
    decision = bruno(door).attempt("door-1", Level.DIRECTOR, "bruno", GONE)
    assert decision.reason == auth_pb2.DECISION_REASON_VISION_UNAVAILABLE
    assert [e["kind"] for e in audit_events(db_path)] == ["enrolment", "challenge", "decision"]
    assert unanswered(db_path) == {"bruno": 1}
    # The next attempt is asked again, and a grant clears what is recorded.
    assert bruno(door).attempt("door-1", Level.DIRECTOR, "bruno", door).granted
    assert unanswered(db_path) == {}


GONE = failing(VisionCallError("Acquire failed with DEADLINE_EXCEEDED", None))


def unanswered(db_path: Path) -> dict[str, int]:
    """Challenges without an answer per user at the door, as committed to the database."""
    with closing(connect(db_path)) as db:
        entries = load_lockouts(db).entries
    return {key.user_id: len(entry.unanswered) for key, entry in entries.items()}


@pytest.mark.parametrize("end", [GONE, failing(KeyboardInterrupt()), failing(OSError())])
def test_challenges_given_up_are_limited_until_they_expire(
    bruno: Bruno, db_path: Path, end: Acquire
) -> None:
    door = Door()
    for count in (1, 2):  # the limit of the toy policy

        def leave(
            station: str,
            challenge: evidence_pb2.LivenessChallenge | None,
            count: int = count,
        ) -> evidence_pb2.VisionEvidence:
            # Counted before the person is told anything.
            assert unanswered(db_path) == {"bruno": count}
            return end(station, challenge)

        with contextlib.suppress(KeyboardInterrupt):
            bruno(door).attempt("door-1", Level.DIRECTOR, "bruno", leave)

    decision = bruno(door).attempt("door-1", Level.DIRECTOR, "bruno", door)
    assert decision.reason == auth_pb2.DECISION_REASON_LOCKED_OUT
    assert door.asked == []  # neither asked nor filmed
    refusal = audit_events(db_path)[-1]
    assert (refusal["kind"], refusal["reason"]) == ("decision", "LOCKED_OUT")
    until = (NOW + timedelta(seconds=300)).isoformat()
    assert refusal["detail"] == (
        f"2 challenges unanswered by bruno at door-1; the next one at {until}"
    )
    door.now = NOW + timedelta(seconds=300)
    assert bruno(door).attempt("door-1", Level.DIRECTOR, "bruno", door).granted


def test_attempts_at_the_same_time_share_the_limit(bruno: Bruno, db_path: Path) -> None:
    """Each starts after the one before was asked and before it answers."""
    door = Door()
    reasons: list[int] = []

    def attempt() -> None:
        decision = bruno(door).attempt("door-1", Level.DIRECTOR, "bruno", crowded)
        reasons.append(decision.reason)

    def crowded(
        station: str, challenge: evidence_pb2.LivenessChallenge | None
    ) -> evidence_pb2.VisionEvidence:
        attempt()
        return door(station, challenge)

    attempt()
    granted, locked = auth_pb2.DECISION_REASON_GRANTED, auth_pb2.DECISION_REASON_LOCKED_OUT
    assert reasons == [locked, granted, granted]
    assert [e["kind"] for e in audit_events(db_path)].count("challenge") == 2


def test_a_grant_without_a_claim_clears_only_its_own_challenge(bruno: Bruno, db_path: Path) -> None:
    door = Door()
    bruno(door).attempt("door-1", Level.DIRECTOR, None, GONE)
    assert bruno(door).attempt("door-1", Level.DIRECTOR, None, door).granted
    assert unanswered(db_path) == {ANONYMOUS: 1}


def test_a_challenge_that_cannot_be_audited_is_not_shown(bruno: Bruno, db_path: Path) -> None:
    door = Door()
    access = bruno(door)
    access.db.execute(
        "CREATE TRIGGER audit_full BEFORE INSERT ON audit "
        "BEGIN SELECT RAISE(ABORT, 'disk full'); END"
    )
    decision = access.attempt("door-1", Level.DIRECTOR, "bruno", door)
    assert decision.reason == auth_pb2.DECISION_REASON_INTERNAL_ERROR
    assert door.asked == []
    assert load_lockouts(access.db).entries == {}


# --- capturing enrolment templates ------------------------------------------------------

FACE_BOX = BoundingBox(60, 40, 120, 140)


def frontal_landmarks(box: BoundingBox) -> Landmarks:
    scale = box.width / 112
    points = [(box.x + x * scale, box.y + y * scale) for x, y in ALIGNMENT_TEMPLATE_112]
    return Landmarks(*points)


ONE_FACE = [Detection(FACE_BOX, 0.99, frontal_landmarks(FACE_BOX))]
TWO_FACES = [*ONE_FACE, Detection(BoundingBox(200, 40, 100, 120), 0.9)]


class ScriptedDetector:
    """Returns the next scripted detection list on each call."""

    detector_id = TOY[1]
    reports_landmarks = True

    def __init__(self, script: list[list[Detection]]) -> None:
        self._script = iter(script)

    def detect(self, image: np.ndarray) -> list[Detection]:
        return next(self._script)


class CountingEmbedder:
    model_id = TOY[0]
    model_version = "1"
    metric = Metric.COSINE_SIMILARITY

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, face: FaceCrop) -> Embedding:
        self.calls += 1
        return np.array([1.0, float(self.calls)], dtype=np.float32)


class Frames:
    def __init__(self, images: list[np.ndarray]) -> None:
        self._images = iter(images)

    def read(self) -> Frame:
        image = next(self._images, None)
        if image is None:
            raise AcquisitionError("no more images in the test directory")
        return Frame(image, "f", datetime(2026, 11, 16, tzinfo=UTC), "test")

    def discard_buffered(self) -> None:
        """Nothing is buffered."""

    def close(self) -> None:
        """Nothing to release."""


def textured() -> np.ndarray:
    return np.random.default_rng(7).integers(0, 256, (240, 320, 3), dtype=np.uint8)


def flat() -> np.ndarray:
    return np.full((240, 320, 3), 128, dtype=np.uint8)


def test_capture_keeps_only_single_sharp_faces() -> None:
    pipeline = FacePipeline(
        detector=ScriptedDetector([[], TWO_FACES, ONE_FACE, ONE_FACE, ONE_FACE]),
        embedder=CountingEmbedder(),
    )
    images = [textured(), textured(), flat(), textured(), textured()]

    capture = capture_templates(Frames(images), pipeline, POLICY.quality, samples=2, max_frames=10)

    assert [t.tolist() for t in capture.templates] == [[1.0, 2.0], [1.0, 3.0]]
    assert len(capture.rejected) == 3
    assert "no face" in capture.rejected[0]
    assert "2 faces" in capture.rejected[1]
    assert "blurred" in capture.rejected[2]


def test_capture_stops_when_the_source_runs_out() -> None:
    pipeline = FacePipeline(detector=ScriptedDetector([ONE_FACE]), embedder=CountingEmbedder())

    capture = capture_templates(
        Frames([textured()]), pipeline, POLICY.quality, samples=3, max_frames=10
    )

    assert len(capture.templates) == 1
    assert "no more images" in capture.rejected[-1]
