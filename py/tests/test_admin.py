"""Administrative operations: erasing a user and lifting one lockout, each with its audit record."""

import json
import sqlite3
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from policy_fixtures import ANA_FACE, MINISTER_FACE, NOW, STRANGER_FACE, TOY, engine, evidence
from vaultgate.access import AccessController
from vaultgate.admin import remove_user, unlock
from vaultgate.audit import AuditLog
from vaultgate.database import connect, transaction
from vaultgate.errors import VaultError
from vaultgate.policy.config import Level
from vaultgate.v1 import auth_pb2, evidence_pb2
from vaultgate.vault import TemplateVault

KEY = bytes(range(32))
LATER = NOW + timedelta(hours=1)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "vaultgate.db"


@pytest.fixture
def db(db_path: Path) -> Iterator[sqlite3.Connection]:
    """A database with ana and the minister enrolled."""
    connection = connect(db_path)
    access = controller(connection)
    access.enrol("ana", Level.GENERAL, TOY, [ANA_FACE, ANA_FACE], now=NOW)
    access.enrol("minister", Level.MINISTER, TOY, [MINISTER_FACE], now=NOW)
    yield connection
    connection.close()


def controller(db: sqlite3.Connection) -> AccessController:
    return AccessController(db, engine(), TemplateVault(db, KEY))


def attempt(
    db: sqlite3.Connection, claim: str | None, face: np.ndarray, station: str = "door-1"
) -> str:
    """The reason of one level-1 attempt at ``station``."""
    decision = controller(db).attempt(
        station, Level.GENERAL, claim, lambda s, _c: evidence(face, station_id=s)
    )
    return auth_pb2.DecisionReason.Name(decision.reason).removeprefix("DECISION_REASON_")


def events(db: sqlite3.Connection) -> list[dict[str, object]]:
    rows = db.execute("SELECT record FROM audit ORDER BY seq").fetchall()
    return [json.loads(text)["event"] for (text,) in rows]


# --- removing a user ----------------------------------------------------------------------


def test_a_removed_user_is_erased_and_the_removal_audited(db: sqlite3.Connection) -> None:
    removal = remove_user(db, "ana", now=LATER)

    assert (removal.templates, removal.audit_id) == (2, 3)
    assert [user.user_id for user in TemplateVault(db, KEY).users()] == ["minister"]
    assert db.execute("SELECT DISTINCT user_id FROM templates").fetchall() == [("minister",)]
    assert events(db)[-1] == {
        "kind": "removal",
        "user_id": "ana",
        "clearance": 1,
        "templates": 2,
        "at": "2026-11-16T13:00:00+00:00",
    }
    assert AuditLog(db).verify().intact
    assert attempt(db, "ana", ANA_FACE) == "NO_MATCH"
    assert attempt(db, None, ANA_FACE) == "NO_MATCH"


def test_removing_an_unknown_user_is_an_error_and_writes_nothing(db: sqlite3.Connection) -> None:
    with pytest.raises(VaultError, match="bruno is not enrolled"):
        remove_user(db, "bruno", now=LATER)
    assert len(events(db)) == 2


def refuse_audit_writes(db: sqlite3.Connection) -> None:
    db.execute(
        "CREATE TRIGGER audit_full BEFORE INSERT ON audit "
        "BEGIN SELECT RAISE(ABORT, 'disk full'); END"
    )


def test_a_removal_that_cannot_be_audited_removes_nothing(db: sqlite3.Connection) -> None:
    refuse_audit_writes(db)
    with pytest.raises(sqlite3.Error, match="disk full"):
        remove_user(db, "ana", now=LATER)
    assert both_templates_decrypt(db, "ana")


def both_templates_decrypt(db: sqlite3.Connection, user_id: str) -> bool:
    user = TemplateVault(db, KEY).find(user_id)
    return user is not None and len(user.templates_for(TOY)) == 2


def lock_out(db: sqlite3.Connection, claim: str | None, station: str = "door-1") -> None:
    for _ in range(3 if claim else 5):  # the limits of the toy policy
        assert attempt(db, claim, STRANGER_FACE, station) == "NO_MATCH"
    assert attempt(db, claim, ANA_FACE, station) == "LOCKED_OUT"


def test_removal_and_enrolment_again_do_not_lift_a_lockout(db: sqlite3.Connection) -> None:
    lock_out(db, "ana")

    remove_user(db, "ana", now=LATER)
    assert attempt(db, "ana", ANA_FACE) == "LOCKED_OUT"
    controller(db).enrol("ana", Level.GENERAL, TOY, [ANA_FACE], now=LATER)
    assert attempt(db, "ana", ANA_FACE) == "LOCKED_OUT"


# --- what stays in the file ---------------------------------------------------------------


@pytest.mark.parametrize("secure_from_the_start", [True, False])
def test_no_ciphertext_of_a_removed_user_stays_in_the_database_file(
    tmp_path: Path, secure_from_the_start: bool
) -> None:
    """Also for a database filled before ``secure_delete`` was on, whose page splits left copies."""
    path = tmp_path / "vaultgate.db"
    db = connect(path)
    try:
        if not secure_from_the_start:
            db.execute("PRAGMA secure_delete = OFF")
        rng = np.random.default_rng(3)
        vault = TemplateVault(db, KEY)
        with transaction(db):
            for n in range(100):
                for user in ("ana", f"user-{n}", f"other-{n}"):
                    face = rng.normal(size=128).astype(np.float32)
                    vault.enrol(user, Level.GENERAL, TOY, [face])
        stored = [
            blob for (blob,) in db.execute("SELECT ciphertext FROM templates WHERE user_id = 'ana'")
        ]
        assert copies(stored, path) == 100
    finally:
        db.close()

    db = connect(path)
    try:
        remove_user(db, "ana", now=LATER)
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
    finally:
        db.close()

    assert copies(stored, path) == 0
    assert [entry.name for entry in tmp_path.iterdir()] == ["vaultgate.db"]  # no journal or WAL


def copies(ciphertexts: list[bytes], path: Path) -> int:
    """How many of ``ciphertexts`` have any 16-byte block in the file."""
    data = path.read_bytes()
    return sum(any(c[k : k + 16] in data for k in range(0, len(c) - 15, 16)) for c in ciphertexts)


# --- lifting a lockout --------------------------------------------------------------------


def test_unlock_clears_one_user_at_one_station_and_is_audited(db: sqlite3.Connection) -> None:
    lock_out(db, "ana")
    lock_out(db, "ana", "door-2")
    lock_out(db, "minister")
    lock_out(db, None)

    audit_id = unlock(db, "door-1", "ana", now=LATER)

    assert audit_id == len(events(db))
    assert events(db)[-1] == {
        "kind": "unlock",
        "station_id": "door-1",
        "claimed_user_id": "ana",
        "failures": 0,
        "strikes": 1,
        "unanswered": 0,
        "locked_until": "2026-11-16T12:00:30+00:00",
        "at": "2026-11-16T13:00:00+00:00",
    }
    assert attempt(db, "ana", ANA_FACE) == "GRANTED"
    assert attempt(db, "ana", ANA_FACE, "door-2") == "LOCKED_OUT"
    assert attempt(db, "minister", MINISTER_FACE) == "LOCKED_OUT"
    assert attempt(db, None, ANA_FACE) == "LOCKED_OUT"
    assert AuditLog(db).verify().intact


def test_unlock_clears_the_anonymous_key_of_one_station(db: sqlite3.Connection) -> None:
    lock_out(db, None)
    lock_out(db, None, "door-2")
    lock_out(db, "minister")  # not ana: a match in 1:N respects that user's own lockout

    unlock(db, "door-1", None, now=LATER)

    assert events(db)[-1]["claimed_user_id"] is None
    assert attempt(db, None, ANA_FACE) == "GRANTED"
    assert attempt(db, None, ANA_FACE, "door-2") == "LOCKED_OUT"
    assert attempt(db, "minister", MINISTER_FACE) == "LOCKED_OUT"


def test_unlock_clears_the_challenges_left_unanswered(db: sqlite3.Connection) -> None:
    def broken(station: str, challenge: object) -> evidence_pb2.VisionEvidence:
        raise OSError("no camera")

    def reason() -> str:
        decision = controller(db).attempt("door-1", Level.MINISTER, "minister", broken)
        return auth_pb2.DecisionReason.Name(decision.reason).removeprefix("DECISION_REASON_")

    assert [reason() for _ in range(3)] == ["INTERNAL_ERROR", "INTERNAL_ERROR", "LOCKED_OUT"]
    unlock(db, "door-1", "minister", now=LATER)
    record = events(db)[-1]
    assert (record["kind"], record["failures"], record["unanswered"]) == ("unlock", 0, 2)
    assert reason() == "INTERNAL_ERROR"
    assert AuditLog(db).verify().intact


def test_unlock_without_recorded_failures_is_an_error_and_writes_nothing(
    db: sqlite3.Connection,
) -> None:
    lock_out(db, "ana")
    before = len(events(db))
    with pytest.raises(VaultError, match="no failures recorded for ana at door-2"):
        unlock(db, "door-2", "ana", now=LATER)
    with pytest.raises(VaultError, match="no failures recorded for unclaimed attempts at door-1"):
        unlock(db, "door-1", None, now=LATER)
    assert len(events(db)) == before


def test_an_unlock_that_cannot_be_audited_unlocks_nothing(db: sqlite3.Connection) -> None:
    lock_out(db, "ana")
    refuse_audit_writes(db)
    with pytest.raises(sqlite3.Error, match="disk full"):
        unlock(db, "door-1", "ana", now=LATER)
    db.execute("DROP TRIGGER audit_full")
    assert attempt(db, "ana", ANA_FACE) == "LOCKED_OUT"
