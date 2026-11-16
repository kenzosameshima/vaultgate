//! Rust bindings for the VaultGate protobuf contract (`proto/`).
//!
//! The code is generated at build time from the same `.proto` files as the
//! Python bindings, so both sides agree on the wire format by construction.
//! The shared vectors in `proto/testdata/` check that claim in tests.

/// Messages, enums and the `VisionService` client and server of `vaultgate.v1`.
#[allow(
    missing_docs,
    clippy::all,
    clippy::pedantic,
    reason = "generated code; documentation lives in the .proto files"
)]
pub mod v1 {
    tonic::include_proto!("vaultgate.v1");
}

#[cfg(test)]
mod tests {
    use super::v1::{AccessLevel, AuthDecision, DecisionReason, LivenessMethod};

    #[test]
    fn default_decision_is_a_denial() {
        let decision = AuthDecision::default();
        assert!(!decision.granted);
        assert_eq!(decision.reason(), DecisionReason::Unspecified);
        assert_eq!(decision.effective_level(), AccessLevel::Unspecified);
    }

    #[test]
    fn unknown_enum_values_fall_back_to_unspecified() {
        let decision = AuthDecision {
            reason: 999,
            ..AuthDecision::default()
        };
        assert_eq!(decision.reason(), DecisionReason::Unspecified);
        assert_eq!(LivenessMethod::try_from(42).ok(), None);
    }
}
