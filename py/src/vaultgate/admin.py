"""Administrative operations: erase a user, or lift one lockout, with an audit record.

Each operation and its record commit in one transaction: if the record cannot
be written, nothing changes. Records name the user and count the templates;
they never contain template data.

There is no administrator authentication: whoever can open the database file
can run these (T24 in docs/threat-model.md). The records say what was done and
when, not by whom.
"""

import sqlite3
from dataclasses import dataclass
from datetime import datetime

from vaultgate.access import load_lockouts
from vaultgate.audit import AuditLog
from vaultgate.database import scrub, transaction
from vaultgate.errors import VaultError
from vaultgate.policy.lockout import ANONYMOUS, LockoutKey
from vaultgate.vault import erase_user


@dataclass(frozen=True)
class Removal:
    templates: int
    audit_id: int


def remove_user(db: sqlite3.Connection, user_id: str, *, now: datetime) -> Removal:
    """Erase ``user_id`` and every template; audit it.

    The file is scrubbed first, not after: if that fails, nothing was removed and
    the operator can try again. The deletion itself then overwrites the only
    remaining copy of each template (``secure_delete``).

    The user's lockouts stay, so removing and enrolling again does not lift one;
    only ``unlock`` does, and it is audited as such.
    """
    scrub(db)
    with transaction(db):
        clearance, templates = erase_user(db, user_id)
        audit_id = AuditLog(db).append(
            {
                "kind": "removal",
                "user_id": user_id,
                "clearance": int(clearance),
                "templates": templates,
                "at": now.isoformat(),
            }
        )
    return Removal(templates, audit_id)


def unlock(db: sqlite3.Connection, station_id: str, user_id: str | None, *, now: datetime) -> int:
    """Forget the failures of one claimed user, or of unclaimed attempts, at one station.

    ``user_id=None`` names the station's anonymous key. Like a successful attempt,
    this clears the recorded failures, the unanswered challenges and the backoff
    too. The user need not be enrolled: failed claims of an unknown id are counted
    as well. Returns the audit sequence number, whose record holds the state that
    was cleared.
    """
    key = LockoutKey(station_id, ANONYMOUS if user_id is None else user_id)
    with transaction(db):
        entry = load_lockouts(db).entries.get(key)
        if entry is None:
            who = user_id or "unclaimed attempts"
            raise VaultError(f"no failures recorded for {who} at {station_id}")
        db.execute(
            "DELETE FROM lockouts WHERE station_id = ? AND user_id = ?",
            (key.station_id, key.user_id),
        )
        return AuditLog(db).append(
            {
                "kind": "unlock",
                "station_id": station_id,
                "claimed_user_id": user_id,
                "failures": len(entry.failures),
                "strikes": entry.strikes,
                "unanswered": len(entry.unanswered),
                "locked_until": entry.locked_until and entry.locked_until.isoformat(),
                "at": now.isoformat(),
            }
        )
