//! The vault, the audit chain and the access controller on a real SQLite file.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests fail on unexpected errors"
)]

mod common;

use std::path::{Path, PathBuf};

use common::{KEY, engine, face, technique, vector_request};
use rusqlite::Connection;
use vaultgate_core::access::{AccessController, Capture};
use vaultgate_core::config::Level;
use vaultgate_core::engine::Gallery;
use vaultgate_core::store::{TemplateVault, append_audit, connect, verify_audit};
use vaultgate_proto::v1::{AuthRequest, DecisionReason};

fn temp_db(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("vaultgate-{name}-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
}

fn controller(path: &Path) -> AccessController {
    AccessController::new(connect(path).unwrap(), engine(), KEY)
}

/// An attempt of a decision vector, moved to level 1: these tests are about storage, and
/// there no challenge is drawn, which a recorded capture could not answer.
fn split(name: &str) -> (AuthRequest, Capture, i64) {
    let (mut request, now) = vector_request(name);
    request.requested_level = Level::General as i32;
    let evidence = request.evidence.take().unwrap();
    (request, Capture::Evidence(Box::new(evidence)), now)
}

#[test]
fn templates_round_trip_and_are_bound_to_their_owner() {
    let db = Connection::open_in_memory().unwrap();
    vaultgate_core::store::prepare(&db).unwrap();
    let vault = TemplateVault::new(&db, &KEY);
    vault
        .enrol("ana", Level::General, &technique(), &[face("ana")])
        .unwrap();
    vault
        .enrol("bruno", Level::Director, &technique(), &[face("bruno")])
        .unwrap();

    let ana = vault.find("ana").unwrap().unwrap();
    assert_eq!(ana.templates[&technique()], vec![face("ana")]);
    assert!(vault.find("nobody").unwrap().is_none());

    db.execute(
        "UPDATE templates SET user_id = 'bruno' WHERE user_id = 'ana'",
        [],
    )
    .unwrap();
    assert!(
        vault.find("bruno").is_err(),
        "a moved template must fail authentication"
    );
}

#[test]
fn another_clearance_and_bad_templates_are_refused() {
    let db = Connection::open_in_memory().unwrap();
    vaultgate_core::store::prepare(&db).unwrap();
    let vault = TemplateVault::new(&db, &KEY);
    vault
        .enrol("ana", Level::General, &technique(), &[face("ana")])
        .unwrap();
    assert!(
        vault
            .enrol("ana", Level::Minister, &technique(), &[face("ana")])
            .is_err()
    );
    assert!(
        vault
            .enrol("eva", Level::General, &technique(), &[vec![f32::NAN]])
            .is_err()
    );
    assert!(
        vault
            .enrol("eva", Level::General, &technique(), &[])
            .is_err()
    );
}

#[test]
fn the_audit_chain_reports_the_first_edited_record() {
    let db = Connection::open_in_memory().unwrap();
    vaultgate_core::store::prepare(&db).unwrap();
    for n in 1..=3 {
        assert_eq!(append_audit(&db, &serde_json::json!({"n": n})).unwrap(), n);
    }
    assert_eq!(verify_audit(&db).unwrap().records, 3);
    db.execute(
        "UPDATE audit SET record = replace(record, '2', '9') WHERE seq = 2",
        [],
    )
    .unwrap();
    assert_eq!(verify_audit(&db).unwrap().broken_at, Some(2));
}

#[test]
fn a_grant_is_audited_and_failures_lock_out_across_processes() {
    let path = temp_db("lockout");
    controller(&path)
        .enrol(
            "minister",
            Level::Minister,
            &technique(),
            &[face("minister")],
            0,
        )
        .unwrap();

    for _ in 0..3 {
        let (request, capture, now) = split("level-3-wrong-face");
        let denied = controller(&path).attempt(request, |_, _| capture, || now);
        assert_eq!(denied.reason(), DecisionReason::NoMatch);
    }
    let (request, capture, now) = split("level-3-verified");
    let locked = controller(&path).attempt(request, |_, _| capture, || now);
    assert_eq!(locked.reason(), DecisionReason::LockedOut);
    assert_eq!(locked.audit_id, "5");
    assert!(
        verify_audit(&connect(&path).unwrap())
            .unwrap()
            .broken_at
            .is_none()
    );
}

#[test]
fn without_an_audit_record_a_grant_becomes_a_denial() {
    let path = temp_db("audit-full");
    let mut access = controller(&path);
    access
        .enrol(
            "minister",
            Level::Minister,
            &technique(),
            &[face("minister")],
            0,
        )
        .unwrap();
    access
        .db()
        .execute_batch(
            "CREATE TRIGGER audit_full BEFORE INSERT ON audit \
             BEGIN SELECT RAISE(ABORT, 'disk full'); END;",
        )
        .unwrap();
    let (request, capture, now) = split("level-3-verified");
    let decision = access.attempt(request, |_, _| capture, || now);
    assert!(!decision.granted);
    assert_eq!(decision.reason(), DecisionReason::InternalError);
    assert_eq!(decision.audit_id, "");
}

#[test]
fn capture_failures_are_audited_with_their_reason() {
    let path = temp_db("capture");
    let mut access = controller(&path);
    let (request, _, now) = split("level-3-verified");
    let stale = access.attempt(
        request.clone(),
        |_, _| Capture::Stale("nonce".into()),
        || now,
    );
    assert_eq!(stale.reason(), DecisionReason::StaleEvidence);
    let gone = access.attempt(
        request,
        |_, _| Capture::Unavailable("timeout".into()),
        || now,
    );
    assert_eq!(gone.reason(), DecisionReason::VisionUnavailable);
    assert_eq!(gone.audit_id, "2");
}
