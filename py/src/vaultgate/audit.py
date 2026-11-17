"""Tamper-evident audit log: a SHA-256 hash chain over canonical JSON records.

Record ``n`` is the canonical JSON of ``{"seq": n, "prev": <hash of record
n-1>, "event": {...}}`` and is stored next to its own SHA-256. Changing,
removing or reordering a record breaks the chain at that point, and
``verify`` reports the first broken record.

Known limit (T16 in docs/threat-model.md): whoever can write the database can
drop the newest records, or rewrite the whole chain and recompute every hash.
The chain proves edits, not completeness; signed checkpoints or an external
anchor are future work.
"""

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass

from vaultgate.canonical import canonical_json, sha256_hex

# "prev" of the first record.
GENESIS = "0" * 64


@dataclass(frozen=True)
class AuditVerification:
    # Records checked and found intact, from the first one up to the break.
    records: int
    broken_at: int | None = None
    problem: str = ""

    @property
    def intact(self) -> bool:
        return self.broken_at is None


class AuditLog:
    """Appends to and verifies the chain; appends commit with the caller's transaction."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db

    def append(self, event: Mapping[str, object]) -> int:
        """Add ``event`` (JSON values only, no NaN) and return its sequence number."""
        last = self._db.execute("SELECT seq, hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
        seq, prev = (last[0] + 1, last[1]) if last else (1, GENESIS)
        record = canonical_json({"seq": seq, "prev": prev, "event": dict(event)})
        self._db.execute(
            "INSERT INTO audit (seq, record, hash) VALUES (?, ?, ?)",
            (seq, record.decode("utf-8"), sha256_hex(record)),
        )
        return seq

    def verify(self) -> AuditVerification:
        prev, checked = GENESIS, 0
        rows = self._db.execute("SELECT seq, record, hash FROM audit ORDER BY seq")
        for seq, text, digest in rows:
            problem = _problem(checked + 1, seq, text, digest, prev)
            if problem is not None:
                return AuditVerification(checked, checked + 1, problem)
            prev, checked = digest, checked + 1
        return AuditVerification(checked)


def _problem(expected: int, seq: int, text: str, digest: str, prev: str) -> str | None:
    if seq != expected:
        return f"record {expected} is missing"
    if sha256_hex(text.encode("utf-8")) != digest:
        return "the stored hash does not match the record"
    try:
        record = json.loads(text)
    except ValueError:
        return "the record is not valid JSON"
    if not isinstance(record, dict) or record.get("seq") != expected:
        return f"the record does not carry sequence number {expected}"
    if record.get("prev") != prev:
        return f"the previous hash does not match record {expected - 1}"
    return None
