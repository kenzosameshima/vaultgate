"""The audit log is a hash chain: verification finds the first record that was tampered with."""

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from vaultgate.audit import AuditLog
from vaultgate.canonical import canonical_json, sha256_hex
from vaultgate.database import connect


@pytest.fixture
def db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = connect(tmp_path / "vaultgate.db")
    yield connection
    connection.close()


def filled(db: sqlite3.Connection, count: int = 4) -> AuditLog:
    log = AuditLog(db)
    for n in range(1, count + 1):
        assert log.append({"kind": "decision", "granted": False, "n": n}) == n
    return log


def rewrite(db: sqlite3.Connection, seq: int, change: str, *, rehash: bool = False) -> None:
    (text,) = db.execute("SELECT record FROM audit WHERE seq = ?", (seq,)).fetchone()
    record = json.loads(text)
    record["event"][change] = True
    new_text = canonical_json(record)
    if rehash:
        db.execute(
            "UPDATE audit SET record = ?, hash = ? WHERE seq = ?",
            (new_text.decode(), sha256_hex(new_text), seq),
        )
    else:
        db.execute("UPDATE audit SET record = ? WHERE seq = ?", (new_text.decode(), seq))


def test_an_empty_log_is_intact(db: sqlite3.Connection) -> None:
    result = AuditLog(db).verify()
    assert result.intact
    assert result.records == 0


def test_appended_records_form_an_intact_chain(db: sqlite3.Connection) -> None:
    result = filled(db).verify()
    assert result.intact
    assert (result.records, result.broken_at) == (4, None)


def test_records_are_canonical_json_linked_to_their_predecessor(db: sqlite3.Connection) -> None:
    filled(db, 2)
    (first, first_hash), (second, _) = db.execute(
        "SELECT record, hash FROM audit ORDER BY seq"
    ).fetchall()
    assert json.loads(second)["prev"] == first_hash == sha256_hex(first.encode())
    assert json.loads(first) == {
        "seq": 1,
        "prev": "0" * 64,
        "event": {"kind": "decision", "granted": False, "n": 1},
    }
    assert canonical_json(json.loads(first)).decode() == first


def test_an_edited_record_is_reported(db: sqlite3.Connection) -> None:
    log = filled(db)
    rewrite(db, 2, "granted")
    result = log.verify()
    assert not result.intact
    assert result.broken_at == 2
    assert "hash" in result.problem


def test_an_edited_and_rehashed_record_breaks_the_next_link(db: sqlite3.Connection) -> None:
    log = filled(db)
    rewrite(db, 2, "granted", rehash=True)
    result = log.verify()
    assert result.broken_at == 3
    assert "previous" in result.problem


def test_a_deleted_record_is_reported(db: sqlite3.Connection) -> None:
    log = filled(db)
    db.execute("DELETE FROM audit WHERE seq = 2")
    assert log.verify().broken_at == 2


def test_reordered_records_are_reported(db: sqlite3.Connection) -> None:
    log = filled(db)
    db.execute("UPDATE audit SET seq = 99 WHERE seq = 2")
    db.execute("UPDATE audit SET seq = 2 WHERE seq = 3")
    db.execute("UPDATE audit SET seq = 3 WHERE seq = 99")
    assert log.verify().broken_at == 2


def test_a_malformed_record_is_reported(db: sqlite3.Connection) -> None:
    log = filled(db)
    db.execute("UPDATE audit SET record = 'not json' WHERE seq = 3")
    result = log.verify()
    assert result.broken_at == 3


def test_appending_continues_the_chain_after_reopening(tmp_path: Path) -> None:
    path = tmp_path / "vaultgate.db"
    first = connect(path)
    filled(first, 2)
    first.close()
    second = connect(path)
    try:
        log = AuditLog(second)
        assert log.append({"kind": "decision"}) == 3
        assert log.verify().intact
    finally:
        second.close()


def test_truncating_the_tail_is_not_detected(db: sqlite3.Connection) -> None:
    """Known limit (T16): the chain proves edits, not completeness of the tail."""
    log = filled(db)
    db.execute("DELETE FROM audit WHERE seq = 4")
    assert log.verify().intact
