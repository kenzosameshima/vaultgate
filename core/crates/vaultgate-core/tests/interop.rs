//! Database interoperability with the Python reference; see
//! `py/tests/test_interop.py` for the fixture format. This test reads the
//! Python-written fixture and its own, and rewrites `vault_rust.json` when
//! `VAULTGATE_UPDATE_VECTORS=1`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests fail on unexpected errors"
)]

mod common;

use std::path::{Path, PathBuf};

use common::{KEY, engine, face, technique, vector_request};
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use vaultgate_core::access::{AccessController, Capture, load_lockouts};
use vaultgate_core::canonical::hex;
use vaultgate_core::config::Level;
use vaultgate_core::engine::Gallery;
use vaultgate_core::lockout::to_iso;
use vaultgate_core::store::{TemplateVault, connect, prepare, verify_audit};
use vaultgate_proto::v1::DecisionReason;

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../proto/testdata")
        .join(name)
}

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn restore(db: &Connection, tables: &Value) {
    for row in tables["users"].as_array().unwrap() {
        db.execute(
            "INSERT INTO users VALUES (?1, ?2)",
            params![row["user_id"].as_str(), row["clearance"].as_i64()],
        )
        .unwrap();
    }
    for row in tables["templates"].as_array().unwrap() {
        db.execute(
            "INSERT INTO templates VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                row["id"].as_i64(),
                row["user_id"].as_str(),
                row["model_id"].as_str(),
                row["detector_id"].as_str(),
                row["key_version"].as_i64(),
                unhex(row["nonce"].as_str().unwrap()),
                unhex(row["ciphertext"].as_str().unwrap()),
            ],
        )
        .unwrap();
    }
    for row in tables["audit"].as_array().unwrap() {
        db.execute(
            "INSERT INTO audit VALUES (?1, ?2, ?3)",
            params![
                row["seq"].as_i64(),
                row["record"].as_str(),
                row["hash"].as_str()
            ],
        )
        .unwrap();
    }
    for row in tables["lockouts"].as_array().unwrap() {
        db.execute(
            "INSERT INTO lockouts VALUES (?1, ?2, ?3)",
            params![
                row["station_id"].as_str(),
                row["user_id"].as_str(),
                row["state"].as_str()
            ],
        )
        .unwrap();
    }
}

fn dump(db: &Connection) -> Value {
    let rows = |sql: &str, f: &dyn Fn(&rusqlite::Row<'_>) -> rusqlite::Result<Value>| -> Value {
        let mut statement = db.prepare(sql).unwrap();
        let out: Vec<Value> = statement
            .query_map([], |row| f(row))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        Value::Array(out)
    };
    json!({
        "users": rows("SELECT user_id, clearance FROM users ORDER BY user_id", &|r| {
            Ok(json!({"user_id": r.get::<_, String>(0)?, "clearance": r.get::<_, i64>(1)?}))
        }),
        "templates": rows("SELECT * FROM templates ORDER BY id", &|r| {
            Ok(json!({
                "id": r.get::<_, i64>(0)?,
                "user_id": r.get::<_, String>(1)?,
                "model_id": r.get::<_, String>(2)?,
                "detector_id": r.get::<_, String>(3)?,
                "key_version": r.get::<_, i64>(4)?,
                "nonce": hex(&r.get::<_, Vec<u8>>(5)?),
                "ciphertext": hex(&r.get::<_, Vec<u8>>(6)?),
            }))
        }),
        "audit": rows("SELECT seq, record, hash FROM audit ORDER BY seq", &|r| {
            Ok(json!({"seq": r.get::<_, i64>(0)?, "record": r.get::<_, String>(1)?,
                      "hash": r.get::<_, String>(2)?}))
        }),
        "lockouts": rows("SELECT * FROM lockouts ORDER BY station_id, user_id", &|r| {
            Ok(json!({"station_id": r.get::<_, String>(0)?, "user_id": r.get::<_, String>(1)?,
                      "state": r.get::<_, String>(2)?}))
        }),
    })
}

/// What a reader must find, in the same form as the Python test writes it.
fn expectations(db: &Connection) -> Value {
    let vault = TemplateVault::new(db, &KEY);
    let users: Vec<Value> = vault
        .users()
        .unwrap()
        .iter()
        .map(|user| {
            let templates: Vec<Value> = user
                .templates
                .iter()
                .map(|((model, detector), embeddings)| {
                    let wide: Vec<Vec<f64>> = embeddings
                        .iter()
                        .map(|e| e.iter().map(|&v| f64::from(v)).collect())
                        .collect();
                    json!({"model_id": model, "detector_id": detector, "embeddings": wide})
                })
                .collect();
            json!({"user_id": user.user_id, "clearance": user.clearance as i32,
                   "templates": templates})
        })
        .collect();
    let lockouts: Vec<Value> = load_lockouts(db)
        .unwrap()
        .entries
        .iter()
        .map(|(key, entry)| {
            json!({
                "station_id": key.station_id,
                "user_id": key.user_id,
                "failures": entry.failures.iter().map(|&t| to_iso(t)).collect::<Vec<_>>(),
                "strikes": entry.strikes,
                "locked_until": entry.locked_until.map(to_iso),
            })
        })
        .collect();
    json!({
        "users": users,
        "audit_records": verify_audit(db).unwrap().records,
        "lockouts": lockouts,
    })
}

/// Enrol two users, fail twice with a claim, then let another user in.
fn write_rust_fixture() {
    let path = std::env::temp_dir().join(format!("vaultgate-writer-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut access = AccessController::new(connect(&path).unwrap(), engine(), KEY);
    access
        .enrol("ana", Level::General, &technique(), &[face("ana")], 0)
        .unwrap();
    access
        .enrol(
            "minister",
            Level::Minister,
            &technique(),
            &[face("minister")],
            0,
        )
        .unwrap();
    for name in [
        "level-3-wrong-face",
        "level-3-wrong-face",
        "granted-level-1-identification",
    ] {
        let (mut request, now) = vector_request(name);
        let evidence = request.evidence.take().unwrap();
        let _ = access.attempt(
            request,
            |_, _| Capture::Evidence(Box::new(evidence)),
            || now,
        );
    }
    let fixture = json!({
        "description": "Rows of a VaultGate database written by the Rust implementation, \
            encrypted with the test key key_hex. The other implementation must decrypt the \
            templates into `expect.users`, verify the audit chain (`expect.audit_records` \
            intact records) and load the lockout state into `expect.lockouts`. Blobs are hex.",
        "key_hex": hex(&KEY),
        "tables": dump(access.db()),
        "expect": expectations(access.db()),
    });
    let text = serde_json::to_string_pretty(&fixture).unwrap() + "\n";
    std::fs::write(testdata("vault_rust.json"), text).unwrap();
}

fn read_back(name: &str) {
    let fixture: Value =
        serde_json::from_str(&std::fs::read_to_string(testdata(name)).unwrap()).unwrap();
    assert_eq!(fixture["key_hex"], hex(&KEY));
    let db = Connection::open_in_memory().unwrap();
    prepare(&db).unwrap();
    restore(&db, &fixture["tables"]);
    assert!(
        verify_audit(&db).unwrap().broken_at.is_none(),
        "{name}: broken chain"
    );
    assert_eq!(expectations(&db), fixture["expect"], "{name}");
}

#[test]
fn reads_the_database_written_by_python() {
    read_back("vault_python.json");
}

#[test]
fn reads_its_own_fixture() {
    if std::env::var("VAULTGATE_UPDATE_VECTORS").as_deref() == Ok("1") {
        write_rust_fixture();
    }
    read_back("vault_rust.json");
}

/// Python removed bruno from this database (audit kinds `unlock` and `removal`).
#[test]
fn denies_a_user_removed_by_python() {
    let fixture: Value =
        serde_json::from_str(&std::fs::read_to_string(testdata("vault_python.json")).unwrap())
            .unwrap();
    let db = Connection::open_in_memory().unwrap();
    prepare(&db).unwrap();
    restore(&db, &fixture["tables"]);
    let mut access = AccessController::new(db, engine(), KEY);
    let claim_bruno = || {
        let (mut request, now) = vector_request("granted-level-1-identification");
        request.claimed_user_id = Some("bruno".into());
        let mut evidence = request.evidence.take().unwrap();
        evidence.embedding = face("bruno");
        (request, Capture::Evidence(Box::new(evidence)), now)
    };

    let (request, capture, now) = claim_bruno();
    let denied = access.attempt(request, |_, _| capture, || now);
    assert!(!denied.granted);
    assert_eq!(denied.reason, DecisionReason::NoMatch as i32);
    assert!(verify_audit(access.db()).unwrap().broken_at.is_none());

    // The same attempt passes once bruno is enrolled again: only the removal denied it.
    access
        .enrol("bruno", Level::General, &technique(), &[face("bruno")], now)
        .unwrap();
    let (request, capture, now) = claim_bruno();
    assert!(access.attempt(request, |_, _| capture, || now).granted);
}
