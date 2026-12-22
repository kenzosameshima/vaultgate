//! Replays the decision vectors of the Python reference policy
//! (`proto/testdata/decisions.json`) and requires the same decision and the
//! same lockout state at every step.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test on malformed fixtures"
)]

use std::collections::BTreeMap;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use chrono::{DateTime, TimeZone, Utc};
use prost::Message;
use serde_json::{Value, json};
use vaultgate_core::config::{Level, PolicyConfig, ThresholdsConfig};
use vaultgate_core::engine::{Decision, EnrolledUser, InMemoryGallery, PolicyEngine, Reason};
use vaultgate_core::lockout::{LockoutEntry, LockoutKey, Lockouts, Micros};
use vaultgate_proto::v1::AuthRequest;

const VECTORS: &str = include_str!("../../../../proto/testdata/decisions.json");
const SCORE_TOLERANCE: f64 = 1e-9;

fn micros(iso: &str) -> Micros {
    DateTime::parse_from_rfc3339(iso)
        .unwrap_or_else(|e| panic!("bad time {iso}: {e}"))
        .timestamp_micros()
}

/// Formats like Python's `datetime.isoformat()` for UTC times.
fn iso(time: Micros) -> String {
    let at = Utc.timestamp_micros(time).unwrap();
    if time % 1_000_000 == 0 {
        at.format("%Y-%m-%dT%H:%M:%S+00:00").to_string()
    } else {
        at.format("%Y-%m-%dT%H:%M:%S%.6f+00:00").to_string()
    }
}

fn reason(name: &str) -> Reason {
    let all = [
        Reason::Granted,
        Reason::NoFace,
        Reason::MultipleFaces,
        Reason::LowQuality,
        Reason::LivenessFailed,
        Reason::NoMatch,
        Reason::LevelDenied,
        Reason::LockedOut,
        Reason::ClaimRequired,
        Reason::StaleEvidence,
        Reason::VisionUnavailable,
        Reason::InternalError,
        Reason::UnsupportedModel,
    ];
    *all.iter().find(|r| r.name() == name).expect("known reason")
}

fn gallery(document: &Value) -> InMemoryGallery {
    let users = document["gallery"]
        .as_array()
        .unwrap()
        .iter()
        .map(|user| {
            let mut templates = BTreeMap::new();
            for technique in user["templates"].as_array().unwrap() {
                let key = (
                    technique["model_id"].as_str().unwrap().to_owned(),
                    technique["detector_id"].as_str().unwrap().to_owned(),
                );
                let embeddings: Vec<Vec<f32>> =
                    serde_json::from_value(technique["embeddings"].clone()).unwrap();
                templates.insert(key, embeddings);
            }
            EnrolledUser {
                user_id: user["user_id"].as_str().unwrap().to_owned(),
                clearance: Level::from_value(
                    i32::try_from(user["clearance"].as_i64().unwrap()).unwrap(),
                )
                .unwrap(),
                templates,
            }
        })
        .collect();
    InMemoryGallery { users }
}

fn lockouts_json(lockouts: &Lockouts) -> Value {
    Value::Array(
        lockouts
            .entries
            .iter()
            .map(|(key, entry): (&LockoutKey, &LockoutEntry)| {
                json!({
                    "station_id": key.station_id,
                    "user_id": key.user_id,
                    "failures": entry.failures.iter().map(|&t| iso(t)).collect::<Vec<_>>(),
                    "strikes": entry.strikes,
                    "locked_until": entry.locked_until.map(iso),
                })
            })
            .collect(),
    )
}

fn decision_json(decision: &Decision) -> Value {
    json!({
        "granted": decision.granted,
        "reason": decision.reason.name(),
        "request_id": decision.request_id,
        "station_id": decision.station_id,
        "requested_level": decision.requested_level,
        "claimed_user_id": decision.claimed_user_id,
        "matched_user_id": decision.matched_user_id,
        "effective_level": decision.effective_level.map(|l| l as i32),
        "threshold": decision.threshold,
        "metric": decision.metric.map(vaultgate_core::matching::Metric::name),
        "decided_at": iso(decision.decided_at),
        "policy_version": decision.policy_version,
        "model_id": decision.model_id,
        "model_version": decision.model_version,
        "detector_id": decision.detector_id,
    })
}

fn same_score(expected: &Value, actual: Option<f64>) -> bool {
    match (expected.as_f64(), actual) {
        (None, None) => true,
        (Some(e), Some(a)) => (e - a).abs() <= SCORE_TOLERANCE,
        _ => false,
    }
}

/// The failed liveness check: the detail up to a colon.
fn check(detail: &str) -> Option<&str> {
    detail.split(':').next()
}

#[test]
fn rust_policy_reproduces_every_python_decision() {
    let document: Value = serde_json::from_str(VECTORS).unwrap();
    let thresholds: ThresholdsConfig =
        serde_json::from_value(document["thresholds"].clone()).unwrap();
    let engine_with = |policy: &Value| {
        let policy: PolicyConfig = serde_json::from_value(policy.clone()).unwrap();
        PolicyEngine::new(policy, thresholds.clone()).unwrap()
    };
    let shared = engine_with(&document["policy"]);
    let gallery = gallery(&document);
    let mut failures = Vec::new();
    let mut steps = 0;
    for vector in document["vectors"].as_array().unwrap() {
        let name = vector["name"].as_str().unwrap();
        let own = vector.get("policy").map(engine_with);
        let engine = own.as_ref().unwrap_or(&shared);
        let mut lockouts = Lockouts::default();
        for (n, step) in vector["steps"].as_array().unwrap().iter().enumerate() {
            steps += 1;
            let wire = STANDARD
                .decode(step["request_base64"].as_str().unwrap())
                .unwrap();
            let request = AuthRequest::decode(wire.as_slice()).unwrap();
            let now = micros(step["now"].as_str().unwrap());
            let (decision, next) = match step.get("refuse") {
                Some(refuse) => engine.refuse(
                    &request,
                    &lockouts,
                    reason(refuse["reason"].as_str().unwrap()),
                    refuse["detail"].as_str().unwrap(),
                    now,
                ),
                None => engine.decide(&request, &gallery, &lockouts, now),
            };
            let mut expected = step["decision"].clone();
            let expected_score = expected["score"].clone();
            let record = expected.as_object_mut().unwrap();
            record.remove("score");
            let expected_detail = record.remove("detail").unwrap();
            if decision.reason == Reason::LivenessFailed
                && check(expected_detail.as_str().unwrap()) != check(&decision.detail)
            {
                failures.push(format!(
                    "{name} step {n}: expected the check {expected_detail}, got {:?}",
                    decision.detail
                ));
            }
            let actual = decision_json(&decision);
            if actual != expected || !same_score(&expected_score, decision.score) {
                failures.push(format!(
                    "{name} step {n}: expected {expected} score {expected_score}, got {actual} \
                     score {:?} ({})",
                    decision.score, decision.detail
                ));
            }
            if lockouts_json(&next) != step["lockouts"] {
                failures.push(format!(
                    "{name} step {n}: lockouts {} != {}",
                    lockouts_json(&next),
                    step["lockouts"]
                ));
            }
            lockouts = next;
        }
    }
    assert!(steps > 200, "only {steps} steps replayed");
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
