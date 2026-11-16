//! Trusted decision core for VaultGate.
//!
//! The core receives untrusted evidence from the vision service and owns every
//! access decision: per-level policy and thresholds, lockout, the encrypted
//! template vault and the hash-chained audit log. Only this scaffold exists in
//! Phase 1; the implementation lands in Phase 2 and is validated against the
//! Python reference implementation.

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
