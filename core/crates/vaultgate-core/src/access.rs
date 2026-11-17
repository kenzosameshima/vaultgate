//! Access control around the pure policy, mirroring `vaultgate.access`:
//!
//! ```text
//! evidence ─► BEGIN IMMEDIATE ─► load lockouts ─► decide ─► append audit record
//!          ─► save lockouts ─► COMMIT ─► decision
//! ```
//!
//! The decision, its audit record and the new lockout state commit together
//! before the decision is returned. If that transaction fails the attempt is
//! denied with `INTERNAL_ERROR`: a grant without an audit record is never
//! returned (T17, ADR 0007).

use rusqlite::{Connection, TransactionBehavior, params};
use serde_json::{Value, json};
use vaultgate_proto::v1::{AuthDecision, AuthRequest, DecisionReason, VisionEvidence};

use crate::canonical::canonical_json;
use crate::config::Level;
use crate::engine::{PolicyEngine, Reason, TechniqueKey};
use crate::lockout::{LockoutEntry, LockoutKey, Lockouts, Micros, from_iso, to_iso};
use crate::store::{KEY_BYTES, StoreError, TemplateVault, append_audit};

/// What capturing evidence for an attempt produced.
#[derive(Debug, Clone)]
pub enum Capture {
    /// Evidence that echoed the request's nonce and station.
    Evidence(Box<VisionEvidence>),
    /// Evidence that did not belong to the request (nonce or station).
    Stale(String),
    /// The vision service failed or did not answer in time.
    Unavailable(String),
    /// Any other failure while capturing.
    Failed(String),
}

/// Runs enrolments and attempts against one database.
pub struct AccessController {
    db: Connection,
    engine: PolicyEngine,
    key: [u8; KEY_BYTES],
}

impl AccessController {
    /// A controller over an open, prepared database.
    #[must_use]
    pub fn new(db: Connection, engine: PolicyEngine, key: [u8; KEY_BYTES]) -> Self {
        Self { db, engine, key }
    }

    /// The database, for inspection.
    #[must_use]
    pub fn db(&self) -> &Connection {
        &self.db
    }

    /// Stores the templates and audits the enrolment in one transaction;
    /// returns the audit sequence number. Audit records never hold templates.
    ///
    /// # Errors
    /// Invalid templates, another clearance on record, or storage.
    pub fn enrol(
        &mut self,
        user_id: &str,
        clearance: Level,
        technique: &TechniqueKey,
        templates: &[Vec<f32>],
        now: Micros,
    ) -> Result<i64, StoreError> {
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        TemplateVault::new(&tx, &self.key).enrol(user_id, clearance, technique, templates)?;
        let seq = append_audit(
            &tx,
            &json!({
                "kind": "enrolment",
                "user_id": user_id,
                "clearance": clearance as i32,
                "model_id": technique.0,
                "detector_id": technique.1,
                "templates": templates.len(),
                "at": to_iso(now),
            }),
        )?;
        tx.commit()?;
        Ok(seq)
    }

    /// Runs one attempt: the decision is always audited, or the attempt denied.
    #[must_use]
    pub fn attempt(
        &mut self,
        mut request: AuthRequest,
        capture: Capture,
        now: Micros,
    ) -> AuthDecision {
        let refusal = match capture {
            Capture::Evidence(evidence) => {
                request.evidence = Some(*evidence);
                None
            }
            Capture::Stale(detail) => Some((Reason::StaleEvidence, detail)),
            Capture::Unavailable(detail) => Some((Reason::VisionUnavailable, detail)),
            Capture::Failed(detail) => Some((Reason::InternalError, detail)),
        };
        match self.record(&request, refusal, now) {
            Ok(decision) => decision,
            Err(_) => AuthDecision {
                granted: false,
                reason: DecisionReason::InternalError as i32,
                request_id: request.request_id,
                ..AuthDecision::default()
            },
        }
    }

    fn record(
        &mut self,
        request: &AuthRequest,
        refusal: Option<(Reason, String)>,
        now: Micros,
    ) -> Result<AuthDecision, StoreError> {
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let lockouts = load_lockouts(&tx)?;
        let (decision, lockouts) = match refusal {
            None => {
                let vault = TemplateVault::new(&tx, &self.key);
                self.engine.decide(request, &vault, &lockouts, now)
            }
            Some((reason, detail)) => self.engine.refuse(request, &lockouts, reason, &detail, now),
        };
        let mut event = decision.to_record(&self.engine.config_digest);
        if let Value::Object(fields) = &mut event {
            fields.insert("kind".into(), json!("decision"));
        }
        let seq = append_audit(&tx, &event)?;
        save_lockouts(&tx, &lockouts)?;
        tx.commit()?;
        Ok(decision.to_proto(&seq.to_string()))
    }
}

/// Reads the lockout table (the JSON state format of the Python reference).
///
/// # Errors
/// Storage, or a malformed state, which denies like any storage failure.
pub fn load_lockouts(db: &Connection) -> Result<Lockouts, StoreError> {
    let mut statement = db.prepare("SELECT station_id, user_id, state FROM lockouts")?;
    let rows = statement.query_map([], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
        ))
    })?;
    let mut lockouts = Lockouts::default();
    for row in rows {
        let (station_id, user_id, state) = row?;
        let bad = || {
            StoreError(format!(
                "malformed lockout state for {user_id} at {station_id}"
            ))
        };
        let state: Value = serde_json::from_str(&state).map_err(|_| bad())?;
        let failures = state["failures"]
            .as_array()
            .ok_or_else(bad)?
            .iter()
            .map(|t| t.as_str().and_then(from_iso).ok_or_else(bad))
            .collect::<Result<Vec<_>, _>>()?;
        let strikes = state["strikes"]
            .as_u64()
            .and_then(|s| u32::try_from(s).ok())
            .ok_or_else(bad)?;
        let locked_until = match &state["locked_until"] {
            Value::Null => None,
            value => Some(value.as_str().and_then(from_iso).ok_or_else(bad)?),
        };
        lockouts.entries.insert(
            LockoutKey {
                station_id,
                user_id,
            },
            LockoutEntry {
                failures,
                strikes,
                locked_until,
            },
        );
    }
    Ok(lockouts)
}

/// Replaces the lockout table with `lockouts`.
///
/// # Errors
/// Storage.
pub fn save_lockouts(db: &Connection, lockouts: &Lockouts) -> Result<(), StoreError> {
    db.execute("DELETE FROM lockouts", [])?;
    for (key, entry) in &lockouts.entries {
        let state = canonical_json(&json!({
            "failures": entry.failures.iter().map(|&t| to_iso(t)).collect::<Vec<_>>(),
            "strikes": entry.strikes,
            "locked_until": entry.locked_until.map(to_iso),
        }));
        db.execute(
            "INSERT INTO lockouts (station_id, user_id, state) VALUES (?1, ?2, ?3)",
            params![key.station_id, key.user_id, String::from_utf8_lossy(&state)],
        )?;
    }
    Ok(())
}
