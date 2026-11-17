//! Shared helpers: the toy configuration and requests of the decision vectors.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    dead_code,
    reason = "test helpers fail the test on malformed fixtures"
)]

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use prost::Message;
use serde_json::Value;
use vaultgate_core::config::{PolicyConfig, ThresholdsConfig};
use vaultgate_core::engine::PolicyEngine;
use vaultgate_core::lockout::{Micros, from_iso};
use vaultgate_proto::v1::AuthRequest;

pub const DECISIONS: &str = include_str!("../../../../../proto/testdata/decisions.json");
pub const KEY: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];
pub const TOY: (&str, &str) = ("toy_model", "toy_det");

pub fn decisions() -> Value {
    serde_json::from_str(DECISIONS).unwrap()
}

pub fn engine() -> PolicyEngine {
    let document = decisions();
    let policy: PolicyConfig = serde_json::from_value(document["policy"].clone()).unwrap();
    let thresholds: ThresholdsConfig =
        serde_json::from_value(document["thresholds"].clone()).unwrap();
    PolicyEngine::new(policy, thresholds).unwrap()
}

pub fn technique() -> (String, String) {
    (TOY.0.to_owned(), TOY.1.to_owned())
}

/// Embedding of a gallery user in the decision vectors.
pub fn face(user_id: &str) -> Vec<f32> {
    let document = decisions();
    let user = document["gallery"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["user_id"] == user_id)
        .unwrap();
    serde_json::from_value(user["templates"][0]["embeddings"][0].clone()).unwrap()
}

/// The first step of a named single-step vector: its request and clock.
pub fn vector_request(name: &str) -> (AuthRequest, Micros) {
    let document = decisions();
    let vector = document["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == name)
        .unwrap_or_else(|| panic!("no vector {name}"));
    let step = &vector["steps"][0];
    let wire = STANDARD
        .decode(step["request_base64"].as_str().unwrap())
        .unwrap();
    (
        AuthRequest::decode(wire.as_slice()).unwrap(),
        from_iso(step["now"].as_str().unwrap()).unwrap(),
    )
}
