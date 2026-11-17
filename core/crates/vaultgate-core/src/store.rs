//! The local SQLite database, the encrypted template vault and the audit
//! chain: the same file format as the Python reference (`vaultgate.database`,
//! `vaultgate.vault`, `vaultgate.audit`), so either implementation can read
//! what the other wrote. ADRs 0006 and 0007 explain the design.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use aes_gcm::Aes256Gcm;
use aes_gcm::aead::{Aead, Generate, KeyInit, Nonce, Payload};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};

use crate::canonical::{canonical_json, sha256_hex};
use crate::config::Level;
use crate::engine::{EnrolledUser, Gallery, GalleryError, TechniqueKey};

/// Length of the template key.
pub const KEY_BYTES: usize = 32;
/// Version of the key the records are encrypted with.
pub const KEY_VERSION: i64 = 1;
/// `prev` of the first audit record.
pub const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// The schema, identical to `vaultgate.database.SCHEMA`.
const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    clearance INTEGER NOT NULL CHECK (clearance IN (1, 2, 3))
) STRICT;
CREATE TABLE IF NOT EXISTS templates (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users (user_id),
    model_id TEXT NOT NULL,
    detector_id TEXT NOT NULL,
    key_version INTEGER NOT NULL,
    nonce BLOB NOT NULL,
    ciphertext BLOB NOT NULL
) STRICT;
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
";

/// A storage, key or integrity failure; every one of them denies access.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreError(pub String);

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StoreError {}

impl From<rusqlite::Error> for StoreError {
    fn from(error: rusqlite::Error) -> Self {
        StoreError(format!("database: {error}"))
    }
}

impl From<StoreError> for GalleryError {
    fn from(error: StoreError) -> Self {
        GalleryError(error.0)
    }
}

/// Opens the database at `path`, creating the file and its tables if needed.
///
/// # Errors
/// The file cannot be opened or the schema cannot be created.
pub fn connect(path: &Path) -> Result<Connection, StoreError> {
    let db = Connection::open(path)?;
    prepare(&db)?;
    Ok(db)
}

/// Turns on foreign keys and creates the tables on an open connection.
///
/// # Errors
/// The schema cannot be created.
pub fn prepare(db: &Connection) -> Result<(), StoreError> {
    db.execute_batch("PRAGMA foreign_keys = ON;")?;
    db.execute_batch(SCHEMA)?;
    Ok(())
}

/// Reads the 32-byte template key; never creates one (`vaultgate init` does).
///
/// # Errors
/// The key is missing, unreadable or not 32 bytes.
pub fn load_key(path: &Path) -> Result<[u8; KEY_BYTES], StoreError> {
    let bytes = std::fs::read(path).map_err(|e| {
        StoreError(format!(
            "cannot read the template key {}: {e}",
            path.display()
        ))
    })?;
    bytes.try_into().map_err(|bytes: Vec<u8>| {
        StoreError(format!(
            "the template key {} must be {KEY_BYTES} bytes, not {}",
            path.display(),
            bytes.len()
        ))
    })
}

fn associated_data(user_id: &str, technique: &TechniqueKey, key_version: i64) -> Vec<u8> {
    canonical_json(&json!({
        "user_id": user_id,
        "model_id": technique.0,
        "detector_id": technique.1,
        "key_version": key_version,
    }))
}

/// Users and AES-256-GCM templates in the database; a [`Gallery`] for the policy.
pub struct TemplateVault<'db> {
    db: &'db Connection,
    aead: Aes256Gcm,
}

impl<'db> TemplateVault<'db> {
    /// A vault over `db` with `key`.
    #[must_use]
    pub fn new(db: &'db Connection, key: &[u8; KEY_BYTES]) -> Self {
        Self {
            db,
            aead: Aes256Gcm::new(key.into()),
        }
    }

    /// Adds `templates` of `technique` to the user, creating the user if needed.
    /// Not committed here: callers group it with its audit record.
    ///
    /// # Errors
    /// No or malformed templates, another clearance on record, or storage.
    pub fn enrol(
        &self,
        user_id: &str,
        clearance: Level,
        technique: &TechniqueKey,
        templates: &[Vec<f32>],
    ) -> Result<(), StoreError> {
        if templates.is_empty()
            || templates
                .iter()
                .any(|t| t.is_empty() || !t.iter().all(|v| v.is_finite()))
        {
            return Err(StoreError(
                "every template must be a non-empty, finite vector".into(),
            ));
        }
        match self.clearance(user_id)? {
            None => {
                self.db.execute(
                    "INSERT INTO users (user_id, clearance) VALUES (?1, ?2)",
                    params![user_id, clearance as i64],
                )?;
            }
            Some(enrolled) if enrolled != clearance => {
                return Err(StoreError(format!(
                    "{user_id} is already enrolled with clearance {}, not {}",
                    enrolled.key(),
                    clearance.key()
                )));
            }
            Some(_) => {}
        }
        let aad = associated_data(user_id, technique, KEY_VERSION);
        for template in templates {
            let plaintext: Vec<u8> = template.iter().flat_map(|v| v.to_le_bytes()).collect();
            let nonce = Nonce::<Aes256Gcm>::try_generate()
                .map_err(|e| StoreError(format!("no randomness for a nonce: {e}")))?;
            let ciphertext = self
                .aead
                .encrypt(
                    &nonce,
                    Payload {
                        msg: &plaintext,
                        aad: &aad,
                    },
                )
                .map_err(|_| StoreError("encryption failed".into()))?;
            self.db.execute(
                "INSERT INTO templates (user_id, model_id, detector_id, key_version, nonce, \
                 ciphertext) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    user_id,
                    technique.0,
                    technique.1,
                    KEY_VERSION,
                    nonce.as_slice(),
                    ciphertext
                ],
            )?;
        }
        Ok(())
    }

    fn clearance(&self, user_id: &str) -> Result<Option<Level>, StoreError> {
        let value: Option<i64> = self
            .db
            .query_row(
                "SELECT clearance FROM users WHERE user_id = ?1",
                [user_id],
                |row| row.get(0),
            )
            .optional()?;
        value
            .map(|v| {
                i32::try_from(v)
                    .ok()
                    .and_then(Level::from_value)
                    .ok_or_else(|| StoreError(format!("{user_id} has an invalid clearance")))
            })
            .transpose()
    }

    fn decrypt_user(&self, user_id: &str, clearance: Level) -> Result<EnrolledUser, StoreError> {
        let mut statement = self.db.prepare(
            "SELECT model_id, detector_id, key_version, nonce, ciphertext FROM templates \
             WHERE user_id = ?1 ORDER BY id",
        )?;
        let rows = statement.query_map([user_id], |row| {
            Ok((
                (row.get::<_, String>(0)?, row.get::<_, String>(1)?),
                row.get::<_, i64>(2)?,
                row.get::<_, Vec<u8>>(3)?,
                row.get::<_, Vec<u8>>(4)?,
            ))
        })?;
        let mut templates: BTreeMap<TechniqueKey, Vec<Vec<f32>>> = BTreeMap::new();
        for row in rows {
            let (technique, key_version, nonce, ciphertext) = row?;
            if key_version != KEY_VERSION {
                return Err(StoreError(format!(
                    "a template of {user_id} uses key version {key_version}"
                )));
            }
            let nonce = Nonce::<Aes256Gcm>::try_from(nonce.as_slice()).map_err(|_| {
                StoreError(format!("a template of {user_id} has a malformed nonce"))
            })?;
            let aad = associated_data(user_id, &technique, key_version);
            let plaintext = self
                .aead
                .decrypt(
                    &nonce,
                    Payload {
                        msg: &ciphertext,
                        aad: &aad,
                    },
                )
                .map_err(|_| StoreError(format!("a template of {user_id} fails authentication")))?;
            let (words, rest) = plaintext.as_chunks::<4>();
            if !rest.is_empty() {
                return Err(StoreError(format!("a template of {user_id} is malformed")));
            }
            let embedding = words.iter().map(|&b| f32::from_le_bytes(b)).collect();
            templates.entry(technique).or_default().push(embedding);
        }
        Ok(EnrolledUser {
            user_id: user_id.to_owned(),
            clearance,
            templates,
        })
    }
}

impl Gallery for TemplateVault<'_> {
    fn find(&self, user_id: &str) -> Result<Option<EnrolledUser>, GalleryError> {
        match self.clearance(user_id)? {
            Some(clearance) => Ok(Some(self.decrypt_user(user_id, clearance)?)),
            None => Ok(None),
        }
    }

    fn users(&self) -> Result<Vec<EnrolledUser>, GalleryError> {
        let mut statement = self
            .db
            .prepare("SELECT user_id FROM users ORDER BY user_id")
            .map_err(StoreError::from)?;
        let ids = statement
            .query_map([], |row| row.get::<_, String>(0))
            .and_then(Iterator::collect::<Result<Vec<_>, _>>)
            .map_err(StoreError::from)?;
        ids.iter()
            .map(|id| match self.clearance(id)? {
                Some(clearance) => Ok(self.decrypt_user(id, clearance)?),
                None => Err(GalleryError(format!("{id} vanished while reading"))),
            })
            .collect()
    }
}

/// Result of checking the audit chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditVerification {
    /// Records checked and found intact, up to the break.
    pub records: u64,
    /// First broken record, if any.
    pub broken_at: Option<u64>,
    /// Why it is broken.
    pub problem: String,
}

/// Appends `event` to the hash chain and returns its sequence number. Not
/// committed here: callers group it with what it records.
///
/// # Errors
/// Storage.
pub fn append_audit(db: &Connection, event: &Value) -> Result<i64, StoreError> {
    let last: Option<(i64, String)> = db
        .query_row(
            "SELECT seq, hash FROM audit ORDER BY seq DESC LIMIT 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let (seq, prev) = last.map_or((1, GENESIS.to_owned()), |(seq, hash)| (seq + 1, hash));
    let record = canonical_json(&json!({"seq": seq, "prev": prev, "event": event}));
    let text = String::from_utf8(record).map_err(|_| StoreError("record is not UTF-8".into()))?;
    db.execute(
        "INSERT INTO audit (seq, record, hash) VALUES (?1, ?2, ?3)",
        params![seq, text, sha256_hex(text.as_bytes())],
    )?;
    Ok(seq)
}

/// Checks the hash chain and reports the first edited, missing or reordered record.
///
/// # Errors
/// Storage.
pub fn verify_audit(db: &Connection) -> Result<AuditVerification, StoreError> {
    let mut statement = db.prepare("SELECT seq, record, hash FROM audit ORDER BY seq")?;
    let rows = statement.query_map([], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
        ))
    })?;
    let (mut prev, mut checked) = (GENESIS.to_owned(), 0_u64);
    for row in rows {
        let (seq, text, digest) = row?;
        let expected = checked + 1;
        if let Some(problem) = audit_problem(expected, seq, &text, &digest, &prev) {
            return Ok(AuditVerification {
                records: checked,
                broken_at: Some(expected),
                problem,
            });
        }
        prev = digest;
        checked = expected;
    }
    Ok(AuditVerification {
        records: checked,
        broken_at: None,
        problem: String::new(),
    })
}

fn audit_problem(expected: u64, seq: i64, text: &str, digest: &str, prev: &str) -> Option<String> {
    if u64::try_from(seq).ok() != Some(expected) {
        return Some(format!("record {expected} is missing"));
    }
    if sha256_hex(text.as_bytes()) != digest {
        return Some("the stored hash does not match the record".into());
    }
    let Ok(record) = serde_json::from_str::<Value>(text) else {
        return Some("the record is not valid JSON".into());
    };
    if record.get("seq").and_then(Value::as_u64) != Some(expected) {
        return Some(format!(
            "the record does not carry sequence number {expected}"
        ));
    }
    if record.get("prev").and_then(Value::as_str) != Some(prev) {
        return Some(format!(
            "the previous hash does not match record {}",
            expected - 1
        ));
    }
    None
}
