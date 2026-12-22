"""Administrative operations: erase a user, with an audit record.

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

from vaultgate.audit import AuditLog
from vaultgate.database import scrub, transaction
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

    The user's lockouts stay, so removing and enrolling again does not lift one.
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
