//! Trusted decision core for VaultGate.
//!
//! The core receives untrusted evidence from the vision service and owns every
//! access decision: the policy ([`engine`]), the encrypted template vault and
//! the audit chain ([`store`]), the transactional access controller
//! ([`access`]) and the vision client ([`vision`]). It is a port of the Python
//! reference and is held equivalent to it by the decision vectors, the shared
//! database fixtures and a differential test of the two command lines
//! (docs/adr/0010).

pub mod access;
pub mod canonical;
pub mod config;
pub mod engine;
pub mod issuing;
pub mod liveness;
pub mod lockout;
pub mod matching;
pub mod store;
pub mod vision;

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
