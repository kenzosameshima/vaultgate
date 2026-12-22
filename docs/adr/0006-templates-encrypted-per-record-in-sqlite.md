# Templates are encrypted per record in SQLite, with the key on local disk

Only embeddings are stored, never face images. Each embedding is its own
AES-256-GCM record with a fresh random nonce and the user, technique and key
version as associated data, in a local SQLite database. The 32-byte key is a
file under `data/keys/`, created once and never overwritten.

**Why.** Per-record AEAD with bound associated data detects a template moved to
another user or model, which whole-file encryption does not. SQLite is in the
standard library, transactional, and lets templates, lockouts and the audit log
commit together. Biometric data is personal data under the LGPD and cannot be
revoked like a password, so it never leaves the machine in clear.

**Considered options.** SQLCipher (whole-database encryption) adds a native
dependency and still needs per-record binding for the swap case. The OS keyring
or DPAPI would keep the key off the data disk but differ per platform; until
then, a full-disk reader gets both key and ciphertext (T14), which the threat
model states plainly.

**Consequences.** Deleting a row does not erase it: SQLite leaves the content in
free pages, and past page splits leave stale copies inside live pages. Python
connections therefore set `secure_delete`, and removing a user first rewrites the
file with `VACUUM`, which also cleans databases filled before that setting. The
rewrite comes before the removal transaction, so if it fails nothing was removed.
Its cost grows with the file, which is acceptable for a rare operation. One key for
all users means a removal cannot be completed by destroying a key; blocks kept by
the file system and backups are out of reach (T14).
