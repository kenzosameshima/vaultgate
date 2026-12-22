"""The local SQLite database: enrolled users, encrypted templates, the audit chain, lockouts.

Statements autocommit unless they run inside ``transaction``, which takes the
write lock up front (``BEGIN IMMEDIATE``): an access attempt reads the lockout
state, decides, and writes the audit record and the new lockout state as one
unit, serialized against any other process using the same file.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    clearance INTEGER NOT NULL CHECK (clearance IN (1, 2, 3))
) STRICT;

-- One AES-256-GCM record per template; see vaultgate.vault.
CREATE TABLE IF NOT EXISTS templates (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users (user_id),
    model_id TEXT NOT NULL,
    detector_id TEXT NOT NULL,
    key_version INTEGER NOT NULL,
    nonce BLOB NOT NULL,
    ciphertext BLOB NOT NULL
) STRICT;

-- Hash chain of canonical JSON records; see vaultgate.audit.
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY,
    record TEXT NOT NULL,
    hash TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS lockouts (
    station_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    state TEXT NOT NULL,
    PRIMARY KEY (station_id, user_id)
) STRICT;
"""


def connect(path: Path) -> sqlite3.Connection:
    """Open the database at ``path``, creating the file and its tables if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, autocommit=True)
    db.execute("PRAGMA foreign_keys = ON")
    # Overwrite deleted content with zeros instead of leaving it in free space.
    db.execute("PRAGMA secure_delete = ON")
    db.executescript(SCHEMA)
    return db


def scrub(db: sqlite3.Connection) -> None:
    """Rewrite the file without free pages or stale copies left by past page splits.

    ``secure_delete`` clears what this connection deletes, but not copies left
    while a database was filled without it. Cannot run inside a transaction.
    """
    db.execute("PRAGMA temp_store = MEMORY")  # no copy of the database in a temporary folder
    db.execute("VACUUM")


@contextmanager
def transaction(db: sqlite3.Connection) -> Iterator[None]:
    """Run the block as one write transaction; any exception rolls it back."""
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        db.execute("ROLLBACK")
        raise
    db.execute("COMMIT")
