//! Decodes the wire vectors shared with the Python tests (`proto/testdata/`)
//! and checks that the Rust bindings read the same fields and re-encode the
//! same bytes.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test on malformed fixtures"
)]

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use prost::Message;
use serde_json::Value;
use vaultgate_proto::v1::{
    AccessLevel, AuthDecision, AuthRequest, DecisionReason, HeadTurn, LivenessMethod,
    VisionEvidence,
};

const VECTORS: &str = include_str!("../../../../proto/testdata/vectors.json");

fn vectors() -> Vec<Value> {
    let document: Value = serde_json::from_str(VECTORS).expect("vectors.json is valid JSON");
    document["vectors"]
        .as_array()
        .expect("vectors.json has a vectors array")
        .clone()
}

fn vector(name: &str) -> (Vec<u8>, Value) {
    let found = vectors()
        .into_iter()
        .find(|v| v["name"] == name)
        .unwrap_or_else(|| panic!("vector {name} is missing"));
    let wire = STANDARD
        .decode(
            found["wire_base64"]
                .as_str()
                .expect("wire_base64 is a string"),
        )
        .expect("wire_base64 is valid base64");
    (wire, found["expected"].clone())
}

fn reencode(message_type: &str, wire: &[u8]) -> Vec<u8> {
    match message_type {
        "vaultgate.v1.VisionEvidence" => VisionEvidence::decode(wire).unwrap().encode_to_vec(),
        "vaultgate.v1.AuthRequest" => AuthRequest::decode(wire).unwrap().encode_to_vec(),
        "vaultgate.v1.AuthDecision" => AuthDecision::decode(wire).unwrap().encode_to_vec(),
        other => panic!("no Rust type mapped for {other}"),
    }
}

#[test]
fn every_vector_reencodes_to_the_same_bytes() {
    let all = vectors();
    assert_ne!(all.len(), 0, "vectors.json has no vectors");
    for v in all {
        let wire = STANDARD.decode(v["wire_base64"].as_str().unwrap()).unwrap();
        let message_type = v["message"].as_str().unwrap();
        assert_eq!(reencode(message_type, &wire), wire, "vector {}", v["name"]);
    }
}

#[test]
fn vision_evidence_fields_match_the_python_encoding() {
    let (wire, expected) = vector("vision_evidence_single_face");
    let evidence = VisionEvidence::decode(wire.as_slice()).unwrap();

    assert_eq!(evidence.frame_id, expected["frame_id"]);
    assert_eq!(evidence.station_id, expected["station_id"]);
    assert_eq!(evidence.face_count, 1);
    assert_eq!(evidence.challenge_nonce, (0u8..16).collect::<Vec<_>>());
    let expected_embedding: Vec<f64> = expected["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    let embedding: Vec<f64> = evidence.embedding.iter().copied().map(f64::from).collect();
    assert_eq!(embedding, expected_embedding);
    assert_eq!(evidence.liveness_method(), LivenessMethod::None);
    let captured_at = evidence.captured_at.unwrap();
    assert_eq!(captured_at.nanos, 250_000_000);
    let bbox = evidence.bbox.unwrap();
    assert!((bbox.width - 96.0).abs() < f32::EPSILON);
}

#[test]
fn level_three_request_carries_the_claimed_identity() {
    let (wire, _) = vector("auth_request_level3_with_claim");
    let request = AuthRequest::decode(wire.as_slice()).unwrap();
    assert_eq!(request.requested_level(), AccessLevel::Minister);
    assert_eq!(request.claimed_user_id.as_deref(), Some("minister"));
    let evidence = request.evidence.unwrap();
    assert_eq!(evidence.liveness_method(), LivenessMethod::Blink);
}

#[test]
fn liveness_trace_answers_the_issued_challenge() {
    let (wire, _) = vector("auth_request_with_liveness_trace");
    let request = AuthRequest::decode(wire.as_slice()).unwrap();
    let issued = request.issued_challenge.unwrap();
    assert_eq!(
        issued.turns().collect::<Vec<_>>(),
        [HeadTurn::Left, HeadTurn::Right]
    );
    assert!(request.challenge_issued_at.is_some());
    let trace = request.evidence.unwrap().liveness_trace.unwrap();
    assert_eq!(trace.challenge, Some(issued));
    assert_eq!(trace.frames.len(), 3);
    assert!(trace.frames[1].landmarks.is_none());
    let nose = trace.frames[2].landmarks.unwrap().nose.unwrap();
    assert!((nose.x - 182.5).abs() < f32::EPSILON);
    assert_eq!(trace.frames[2].offset_ms, 900);
}

#[test]
fn denied_decision_keeps_its_reason_and_scores() {
    let (wire, _) = vector("auth_decision_level_denied");
    let decision = AuthDecision::decode(wire.as_slice()).unwrap();
    assert!(!decision.granted);
    assert_eq!(decision.reason(), DecisionReason::LevelDenied);
    assert_eq!(decision.effective_level(), AccessLevel::General);
    assert!((decision.score - 0.5625).abs() < f32::EPSILON);
}

#[test]
fn empty_bytes_decode_to_a_denial() {
    let (wire, _) = vector("empty_auth_decision_is_a_denial");
    assert_eq!(wire.len(), 0);
    let decision = AuthDecision::decode(wire.as_slice()).unwrap();
    assert!(!decision.granted);
    assert_eq!(decision.reason(), DecisionReason::Unspecified);
}
