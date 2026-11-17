//! Canonical JSON and SHA-256, matching `vaultgate.canonical` in Python.
//!
//! Object keys are sorted (`serde_json`'s map is ordered), separators carry no
//! whitespace and text is UTF-8. Float formatting may differ from Python's in
//! the last digits; hashes are always taken over the stored bytes, never
//! recomputed from parsed values, so records stay verifiable across languages.

use sha2::{Digest, Sha256};

/// Lowercase hex SHA-256 of `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    hex(&Sha256::digest(data))
}

/// Lowercase hex of `bytes`.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

/// Canonical JSON bytes of `value`.
#[must_use]
pub fn canonical_json(value: &serde_json::Value) -> Vec<u8> {
    // Serializing a Value cannot fail; an empty vector would only fail closed.
    serde_json::to_vec(value).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::{canonical_json, sha256_hex};

    #[test]
    fn keys_are_sorted_and_compact_like_python() {
        let value = serde_json::json!({"user_id": "ana", "key_version": 1, "detector_id": "d"});
        assert_eq!(
            canonical_json(&value),
            br#"{"detector_id":"d","key_version":1,"user_id":"ana"}"#
        );
    }

    #[test]
    fn sha256_matches_a_known_digest() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
