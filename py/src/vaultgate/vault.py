"""Encrypted template vault: enrolled users and their face templates, at rest.

Each template is a separate AES-256-GCM record under a fresh random 96-bit
nonce. The associated data binds the ciphertext to its user, its technique
(model and detector) and the key version, so a record moved to another user or
model fails authentication instead of matching someone else. Templates are
decrypted only into memory, when the policy asks for them.

The key is a file of 32 random bytes, created once by ``vaultgate init`` and
never overwritten. It lives on the same disk as the database, which protects
against a stolen database file but not against a full-disk reader; see T14 in
docs/threat-model.md.
"""

import os
import secrets
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from vaultgate.canonical import canonical_json
from vaultgate.errors import VaultError
from vaultgate.pipeline.types import Embedding
from vaultgate.policy.config import Level
from vaultgate.policy.gallery import EnrolledUser, TechniqueKey

KEY_BYTES = 32
NONCE_BYTES = 12
# Version of the key the records are encrypted with; rotation would add more.
KEY_VERSION = 1
# Templates are stored as little-endian float32, whatever the host.
_WIRE_DTYPE = np.dtype("<f4")


def create_key(path: Path) -> None:
    """Write a new random key to ``path``; raise ``FileExistsError`` if one is there.

    An existing key is never replaced: every stored template depends on it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    # Owner read/write only on POSIX; Windows keeps the directory's ACL.
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(secrets.token_bytes(KEY_BYTES))


def load_key(path: Path) -> bytes:
    try:
        key = path.read_bytes()
    except FileNotFoundError as exc:
        raise VaultError(f"no template key at {path}; run `vaultgate init`") from exc
    except OSError as exc:
        raise VaultError(f"cannot read the template key {path}: {exc.strerror or exc}") from exc
    if len(key) != KEY_BYTES:
        raise VaultError(f"the template key {path} must be {KEY_BYTES} bytes, not {len(key)}")
    return key


def _associated_data(user_id: str, technique: TechniqueKey, key_version: int) -> bytes:
    model_id, detector_id = technique
    return canonical_json(
        {
            "user_id": user_id,
            "model_id": model_id,
            "detector_id": detector_id,
            "key_version": key_version,
        }
    )


class TemplateVault:
    """Users and encrypted templates in the database; a ``Gallery`` for the policy.

    Writes are not committed here: callers group them with their audit record
    in one ``vaultgate.database.transaction``.
    """

    def __init__(self, db: sqlite3.Connection, key: bytes) -> None:
        self.db = db
        self._aead = AESGCM(key)

    def enrol(
        self,
        user_id: str,
        clearance: Level,
        technique: TechniqueKey,
        templates: Sequence[Embedding],
    ) -> None:
        """Add ``templates`` for ``technique`` to the user, creating the user if needed."""
        EnrolledUser(user_id, clearance)  # validates the id and the level
        if not templates:
            raise ValueError("no template to enrol")
        for template in templates:
            if template.size == 0 or not np.all(np.isfinite(template)):
                raise ValueError("every template must be a non-empty, finite vector")
        enrolled = self._clearance(user_id)
        if enrolled is None:
            self.db.execute(
                "INSERT INTO users (user_id, clearance) VALUES (?, ?)", (user_id, int(clearance))
            )
        elif enrolled != clearance:
            raise VaultError(
                f"{user_id} is already enrolled with clearance {enrolled.key}, "
                f"not {Level(clearance).key}"
            )
        aad = _associated_data(user_id, technique, KEY_VERSION)
        for template in templates:
            nonce = secrets.token_bytes(NONCE_BYTES)
            plaintext = np.asarray(template, dtype=_WIRE_DTYPE).tobytes()
            ciphertext = self._aead.encrypt(nonce, plaintext, aad)
            self.db.execute(
                "INSERT INTO templates (user_id, model_id, detector_id, key_version, nonce, "
                "ciphertext) VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, *technique, KEY_VERSION, nonce, ciphertext),
            )

    def find(self, user_id: str) -> EnrolledUser | None:
        clearance = self._clearance(user_id)
        return None if clearance is None else self._decrypt_user(user_id, clearance)

    def users(self) -> tuple[EnrolledUser, ...]:
        rows = self.db.execute("SELECT user_id, clearance FROM users ORDER BY user_id").fetchall()
        return tuple(self._decrypt_user(user_id, Level(clearance)) for user_id, clearance in rows)

    def _clearance(self, user_id: str) -> Level | None:
        query = "SELECT clearance FROM users WHERE user_id = ?"
        row = self.db.execute(query, (user_id,)).fetchone()
        return None if row is None else Level(row[0])

    def _decrypt_user(self, user_id: str, clearance: Level) -> EnrolledUser:
        templates: dict[TechniqueKey, list[Embedding]] = {}
        rows = self.db.execute(
            "SELECT model_id, detector_id, key_version, nonce, ciphertext FROM templates "
            "WHERE user_id = ? ORDER BY id",
            (user_id,),
        )
        for model_id, detector_id, key_version, nonce, ciphertext in rows:
            technique = (model_id, detector_id)
            if key_version != KEY_VERSION:
                raise VaultError(f"a template of {user_id} uses key version {key_version}")
            try:
                plaintext = self._aead.decrypt(
                    nonce, ciphertext, _associated_data(user_id, technique, key_version)
                )
            except InvalidTag as exc:
                raise VaultError(f"a template of {user_id} fails authentication") from exc
            embedding = np.frombuffer(plaintext, dtype=_WIRE_DTYPE).astype(np.float32)
            templates.setdefault(technique, []).append(embedding)
        frozen = {technique: tuple(items) for technique, items in templates.items()}
        return EnrolledUser(user_id, clearance, frozen)


def erase_user(db: sqlite3.Connection, user_id: str) -> tuple[Level, int]:
    """Delete the user and every template; return their clearance and the template count.

    Needs no key: a user can be erased even when the key is lost. Not committed
    here, like the vault's other writes.
    """
    row = db.execute("SELECT clearance FROM users WHERE user_id = ?", (user_id,)).fetchone()
    if row is None:
        raise VaultError(f"{user_id} is not enrolled")
    templates = db.execute("DELETE FROM templates WHERE user_id = ?", (user_id,)).rowcount
    db.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
    return Level(row[0]), templates
