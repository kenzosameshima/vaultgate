//! Trusted decision core for VaultGate.
//!
//! The core receives untrusted evidence from the vision service and owns every
//! access decision. Phase 2 ports the Python reference here step by step; the
//! access policy comes first and must reproduce every vector in
//! `proto/testdata/decisions.json`. The template vault, the audit log and the
//! service follow.

pub mod access;
pub mod canonical;
pub mod config;
pub mod engine;
pub mod lockout;
pub mod matching;
pub mod store;

/// Version of the decision core, taken from the crate manifest.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_semantic() {
        let parts: Vec<&str> = VERSION.split('.').collect();
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().all(|part| part.parse::<u32>().is_ok()));
    }
}
