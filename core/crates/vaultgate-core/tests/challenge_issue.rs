//! Issuing the liveness challenge: the cases shared with the Python reference
//! (`proto/testdata/challenge_issue.json`).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests fail on unexpected errors"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};
use vaultgate_core::config::{PolicyConfig, ThresholdsConfig};
use vaultgate_core::engine::PolicyEngine;
use vaultgate_core::issuing::{ChallengeOrder, draw, prompt};
use vaultgate_core::lockout::{LockoutEntry, LockoutKey, Lockouts, Micros, from_iso};
use vaultgate_proto::v1::{AuthRequest, LivenessChallenge};

const CASES: &str = include_str!("../../../../proto/testdata/challenge_issue.json");
const NOW: Micros = 1_800_000_000_000_000;

fn text(value: &Value) -> String {
    value.as_str().unwrap().to_owned()
}

fn lockouts(locked: &Value) -> Lockouts {
    let entries = locked.as_array().unwrap().iter().map(|row| {
        let key = LockoutKey {
            station_id: text(&row["station_id"]),
            user_id: text(&row["user_id"]),
        };
        let entry = LockoutEntry {
            strikes: 1,
            locked_until: from_iso(row["until"].as_str().unwrap()),
            ..LockoutEntry::default()
        };
        (key, entry)
    });
    Lockouts {
        entries: entries.collect(),
    }
}

#[test]
fn a_challenge_is_issued_in_the_same_cases_as_in_python() {
    let document: Value = serde_json::from_str(CASES).unwrap();
    let thresholds: ThresholdsConfig =
        serde_json::from_value(document["thresholds"].clone()).unwrap();
    let engines: BTreeMap<String, PolicyEngine> = document["policies"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, policy)| {
            let policy: PolicyConfig = serde_json::from_value(policy.clone()).unwrap();
            let engine = PolicyEngine::new(policy, thresholds.clone()).unwrap();
            (name.clone(), engine)
        })
        .collect();
    let now = from_iso(document["now"].as_str().unwrap()).unwrap();
    let mut issued = 0;
    for case in document["cases"].as_array().unwrap() {
        let request = AuthRequest {
            station_id: text(&case["station"]),
            requested_level: i32::try_from(case["level"].as_i64().unwrap()).unwrap(),
            claimed_user_id: case["claim"].as_str().map(str::to_owned),
            ..AuthRequest::default()
        };
        let engine = &engines[case["policy"].as_str().unwrap()];
        let order = engine.challenge_due(&request, &lockouts(&case["locked"]), now);
        let found = order.as_ref().map_or(
            Value::Null,
            |order| json!({"turns": order.turns, "max_duration_ms": order.max_duration_ms}),
        );
        assert_eq!(found, case["issued"], "{}", case["name"]);
        assert!(order.is_none_or(|order| order.issued_at == now));
        issued += usize::from(!found.is_null());
    }
    assert!(issued >= 5, "only {issued} cases issue a challenge");
}

#[test]
fn the_prompt_has_the_words_of_the_python_one() {
    let document: Value = serde_json::from_str(CASES).unwrap();
    let prompts = document["prompts"].as_array().unwrap();
    assert!(prompts.len() >= 2);
    for case in prompts {
        let challenge = LivenessChallenge {
            turns: serde_json::from_value(case["turns"].clone()).unwrap(),
            max_duration_ms: serde_json::from_value(case["max_duration_ms"].clone()).unwrap(),
        };
        assert_eq!(prompt(&challenge), case["text"].as_str().unwrap());
    }
}

#[test]
fn every_turn_is_drawn_and_no_sequence_is_favoured() {
    let order = ChallengeOrder {
        turns: 3,
        max_duration_ms: 8000,
        issued_at: NOW,
    };
    let mut counts: BTreeMap<Vec<i32>, i32> = BTreeMap::new();
    for _ in 0..4000 {
        let challenge = draw(&order).unwrap();
        assert_eq!(challenge.max_duration_ms, 8000);
        assert!(challenge.turns.iter().all(|t| *t == 1 || *t == 2));
        *counts.entry(challenge.turns).or_default() += 1;
    }
    assert_eq!(counts.len(), 8);
    // 500 expected each, standard deviation 21.
    assert!(counts.values().all(|n| (n - 500).abs() < 126), "{counts:?}");
}
