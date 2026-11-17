"""The template vault keeps embeddings encrypted at rest and bound to their owner."""

import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from vaultgate.database import connect, transaction
from vaultgate.errors import VaultError
from vaultgate.policy.config import Level
from vaultgate.vault import KEY_BYTES, TemplateVault, create_key, load_key

SFACE = ("sface_2021dec", "yunet_2023mar")
LBPH = ("lbph_r1_n8_g8x8_s96", "haar_frontalface_default")
ANA = np.array([0.25, -0.5, 0.75, 1.0], dtype=np.float32)
ANA_2 = np.array([0.3, -0.4, 0.7, 0.9], dtype=np.float32)
BRUNO = np.array([-1.0, 0.5, 0.0, 0.125], dtype=np.float32)


@pytest.fixture
def key(tmp_path: Path) -> bytes:
    path = tmp_path / "keys" / "templates.key"
    create_key(path)
    return load_key(path)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "db" / "vaultgate.db"


@pytest.fixture
def opened() -> Iterator[list[sqlite3.Connection]]:
    connections: list[sqlite3.Connection] = []
    yield connections
    for db in connections:
        db.close()


@pytest.fixture
def vault(opened: list[sqlite3.Connection]) -> Callable[[Path, bytes], TemplateVault]:
    def open_vault(db_path: Path, key: bytes) -> TemplateVault:
        opened.append(connect(db_path))
        return TemplateVault(opened[-1], key)

    return open_vault


Vault = Callable[[Path, bytes], TemplateVault]


def test_enrolled_templates_come_back_decrypted(vault: Vault, db_path: Path, key: bytes) -> None:
    store = vault(db_path, key)
    store.enrol("ana", Level.GENERAL, SFACE, [ANA, ANA_2])
    store.enrol("ana", Level.GENERAL, LBPH, [BRUNO])
    store.enrol("bruno", Level.DIRECTOR, SFACE, [BRUNO])

    ana = vault(db_path, key).find("ana")
    assert ana is not None
    assert ana.clearance is Level.GENERAL
    assert [t.tolist() for t in ana.templates_for(SFACE)] == [ANA.tolist(), ANA_2.tolist()]
    assert [t.tolist() for t in ana.templates_for(LBPH)] == [BRUNO.tolist()]
    assert [u.user_id for u in store.users()] == ["ana", "bruno"]


def test_unknown_user_is_absent_not_an_error(vault: Vault, db_path: Path, key: bytes) -> None:
    assert vault(db_path, key).find("nobody") is None


def test_templates_are_not_stored_in_plaintext(vault: Vault, db_path: Path, key: bytes) -> None:
    store = vault(db_path, key)
    with transaction(store.db):
        store.enrol("ana", Level.GENERAL, SFACE, [ANA])
    store.db.close()
    assert ANA.astype("<f4").tobytes() not in db_path.read_bytes()


def test_a_template_moved_to_another_user_fails_authentication(
    vault: Vault, db_path: Path, key: bytes
) -> None:
    store = vault(db_path, key)
    store.enrol("ana", Level.GENERAL, SFACE, [ANA])
    store.enrol("bruno", Level.DIRECTOR, SFACE, [BRUNO])
    store.db.execute("UPDATE templates SET user_id = 'bruno' WHERE user_id = 'ana'")

    with pytest.raises(VaultError, match="authentication"):
        store.find("bruno")


def test_a_template_moved_to_another_technique_fails_authentication(
    vault: Vault, db_path: Path, key: bytes
) -> None:
    store = vault(db_path, key)
    store.enrol("ana", Level.GENERAL, SFACE, [ANA])
    store.db.execute("UPDATE templates SET model_id = 'lbph_r1_n8_g8x8_s96'")

    with pytest.raises(VaultError, match="authentication"):
        store.find("ana")


def test_a_modified_ciphertext_fails_authentication(
    vault: Vault, db_path: Path, key: bytes
) -> None:
    store = vault(db_path, key)
    store.enrol("ana", Level.GENERAL, SFACE, [ANA])
    (ciphertext,) = store.db.execute("SELECT ciphertext FROM templates").fetchone()
    flipped = bytes([ciphertext[0] ^ 1]) + ciphertext[1:]
    store.db.execute("UPDATE templates SET ciphertext = ?", (flipped,))

    with pytest.raises(VaultError, match="authentication"):
        store.find("ana")


def test_another_key_cannot_read_the_templates(
    vault: Vault, db_path: Path, key: bytes, tmp_path: Path
) -> None:
    vault(db_path, key).enrol("ana", Level.GENERAL, SFACE, [ANA])
    other = tmp_path / "other.key"
    create_key(other)

    with pytest.raises(VaultError, match="authentication"):
        vault(db_path, load_key(other)).find("ana")


def test_an_unknown_key_version_is_refused(vault: Vault, db_path: Path, key: bytes) -> None:
    store = vault(db_path, key)
    store.enrol("ana", Level.GENERAL, SFACE, [ANA])
    store.db.execute("UPDATE templates SET key_version = 2")

    with pytest.raises(VaultError, match="key version 2"):
        store.find("ana")


def test_re_enrolling_with_another_clearance_is_refused(
    vault: Vault, db_path: Path, key: bytes
) -> None:
    store = vault(db_path, key)
    store.enrol("ana", Level.GENERAL, SFACE, [ANA])

    with pytest.raises(VaultError, match="already enrolled"):
        store.enrol("ana", Level.MINISTER, SFACE, [ANA_2])
    found = store.find("ana")
    assert found is not None
    assert found.clearance is Level.GENERAL


@pytest.mark.parametrize(
    ("user_id", "embeddings"),
    [
        ("Ana Maria", [ANA]),  # not a valid user id
        ("ana", []),  # nothing to enrol
        ("ana", [np.array([], dtype=np.float32)]),
        ("ana", [np.array([0.1, np.nan], dtype=np.float32)]),
    ],
)
def test_invalid_enrolments_are_refused(
    vault: Vault, db_path: Path, key: bytes, user_id: str, embeddings: list[np.ndarray]
) -> None:
    store = vault(db_path, key)
    with pytest.raises(ValueError, match=r"user id|template"):
        store.enrol(user_id, Level.GENERAL, SFACE, embeddings)
    assert list(store.users()) == []


def test_an_existing_key_is_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "templates.key"
    create_key(path)
    original = path.read_bytes()

    with pytest.raises(FileExistsError):
        create_key(path)
    assert path.read_bytes() == original
    assert len(original) == KEY_BYTES


def test_a_missing_or_malformed_key_is_refused(tmp_path: Path) -> None:
    with pytest.raises(VaultError, match="vaultgate init"):
        load_key(tmp_path / "missing.key")
    short = tmp_path / "short.key"
    short.write_bytes(b"\x00" * 16)
    with pytest.raises(VaultError, match="32 bytes"):
        load_key(short)
