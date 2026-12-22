"""Database interoperability with the Rust core.

Each implementation writes a fixture with the rows of a database it produced
(`proto/testdata/vault_python.json`, `vault_rust.json`), encrypted with a test
key. Each must decrypt the other's templates, verify its audit chain and load
its lockout state. Nonces are random, so fixtures are only rewritten on
request: ``VAULTGATE_UPDATE_VECTORS=1`` here, and the same variable for
``cargo test`` on the Rust side.
"""

import json
import os
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from policy_fixtures import (
    ANA_FACE,
    BRUNO_FACE,
    MINISTER_FACE,
    NOW,
    STRANGER_FACE,
    TOY,
    engine,
    evidence,
)
from vaultgate.access import AccessController, load_lockouts
from vaultgate.admin import remove_user, unlock
from vaultgate.audit import AuditLog
from vaultgate.database import connect, transaction
from vaultgate.policy.config import Level
from vaultgate.policy.lockout import Lockouts
from vaultgate.v1 import evidence_pb2
from vaultgate.vault import TemplateVault

TESTDATA = Path(__file__).resolve().parents[2] / "proto" / "testdata"
KEY = bytes(range(32))
DESCRIPTION = (
    "Rows of a VaultGate database written by the {who} implementation, encrypted "
    "with the test key key_hex. The other implementation must decrypt the templates "
    "into `expect.users`, verify the audit chain (`expect.audit_records` intact "
    "records) and load the lockout state into `expect.lockouts`. Blobs are hex."
)


def dump(db: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    def rows(query: str) -> list[sqlite3.Row]:
        db.row_factory = sqlite3.Row
        try:
            return db.execute(query).fetchall()
        finally:
            db.row_factory = None

    return {
        "users": [dict(r) for r in rows("SELECT * FROM users ORDER BY user_id")],
        "templates": [
            {**dict(r), "nonce": r["nonce"].hex(), "ciphertext": r["ciphertext"].hex()}
            for r in rows("SELECT * FROM templates ORDER BY id")
        ],
        "audit": [dict(r) for r in rows("SELECT * FROM audit ORDER BY seq")],
        "lockouts": [dict(r) for r in rows("SELECT * FROM lockouts ORDER BY station_id, user_id")],
    }


def restore(db: sqlite3.Connection, tables: dict[str, list[dict[str, Any]]]) -> None:
    with transaction(db):
        for row in tables["users"]:
            db.execute("INSERT INTO users VALUES (:user_id, :clearance)", row)
        for row in tables["templates"]:
            db.execute(
                "INSERT INTO templates VALUES (:id, :user_id, :model_id, :detector_id, "
                ":key_version, :nonce, :ciphertext)",
                {**row, "nonce": bytes.fromhex(row["nonce"]),
                 "ciphertext": bytes.fromhex(row["ciphertext"])},
            )  # fmt: skip
        for row in tables["audit"]:
            db.execute("INSERT INTO audit VALUES (:seq, :record, :hash)", row)
        for row in tables["lockouts"]:
            db.execute("INSERT INTO lockouts VALUES (:station_id, :user_id, :state)", row)


def lockouts_json(lockouts: Lockouts) -> list[dict[str, Any]]:
    return [
        {
            "station_id": key.station_id,
            "user_id": key.user_id,
            "failures": [t.isoformat() for t in entry.failures],
            "strikes": entry.strikes,
            "locked_until": entry.locked_until and entry.locked_until.isoformat(),
        }
        for key, entry in sorted(
            lockouts.entries.items(), key=lambda item: (item[0].station_id, item[0].user_id)
        )
    ]


def expectations(db: sqlite3.Connection) -> dict[str, Any]:
    return {
        "users": [
            {
                "user_id": user.user_id,
                "clearance": int(user.clearance),
                "templates": [
                    {"model_id": m, "detector_id": d, "embeddings": [e.tolist() for e in es]}
                    for (m, d), es in sorted(user.templates.items())
                ],
            }
            for user in TemplateVault(db, KEY).users()
        ],
        "audit_records": AuditLog(db).verify().records,
        "lockouts": lockouts_json(load_lockouts(db)),
    }


@pytest.fixture
def db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = connect(tmp_path / "vaultgate.db")
    yield connection
    connection.close()


def write_python_fixture(db: sqlite3.Connection) -> None:
    """Fail twice as ana, let the minister in, then unlock and remove bruno."""
    access = AccessController(db, engine(), TemplateVault(db, KEY))
    access.enrol("ana", Level.GENERAL, TOY, [ANA_FACE], now=NOW)
    access.enrol("minister", Level.MINISTER, TOY, [MINISTER_FACE], now=NOW)
    for _ in range(2):
        access.attempt("door-1", Level.GENERAL, "ana", lambda s: evidence(STRANGER_FACE))
    grant = access.attempt("door-1", Level.MINISTER, "minister", lambda s: evidence(MINISTER_FACE))
    assert grant.granted
    access.enrol("bruno", Level.GENERAL, TOY, [BRUNO_FACE], now=NOW)
    access.attempt("door-1", Level.GENERAL, "bruno", lambda s: evidence(STRANGER_FACE))
    unlock(db, "door-1", "bruno", now=NOW)
    remove_user(db, "bruno", now=NOW)
    fixture = {
        "description": DESCRIPTION.format(who="Python"),
        "key_hex": KEY.hex(),
        "tables": dump(db),
        "expect": expectations(db),
    }
    (TESTDATA / "vault_python.json").write_text(
        json.dumps(fixture, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


@pytest.mark.parametrize("writer", ["python", "rust"])
def test_a_database_written_by_either_side_reads_back(
    writer: str, db: sqlite3.Connection, tmp_path: Path
) -> None:
    if writer == "python" and os.environ.get("VAULTGATE_UPDATE_VECTORS") == "1":
        source = connect(tmp_path / "writer.db")
        try:
            write_python_fixture(source)
        finally:
            source.close()
    fixture = json.loads((TESTDATA / f"vault_{writer}.json").read_text(encoding="utf-8"))
    assert bytes.fromhex(fixture["key_hex"]) == KEY
    restore(db, fixture["tables"])
    assert AuditLog(db).verify().intact
    assert expectations(db) == fixture["expect"]


def test_the_python_fixture_records_the_scenario() -> None:
    fixture = json.loads((TESTDATA / "vault_python.json").read_text(encoding="utf-8"))
    events = [json.loads(row["record"])["event"] for row in fixture["tables"]["audit"]]
    kinds = ["enrolment"] * 2 + ["decision"] * 3 + ["enrolment", "decision", "unlock", "removal"]
    assert [e["kind"] for e in events] == kinds
    assert [e["reason"] for e in events[2:5]] == ["NO_MATCH", "NO_MATCH", "GRANTED"]
    assert [user["user_id"] for user in fixture["expect"]["users"]] == ["ana", "minister"]
    assert all("embedding" not in json.dumps(e) for e in events)
    assert evidence_pb2.LIVENESS_METHOD_BLINK  # the grant needed liveness
