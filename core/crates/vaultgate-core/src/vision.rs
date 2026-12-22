//! The client the core uses to request evidence, mirroring
//! `vaultgate.vision_service.VisionClient`: loopback only, a fresh 32-byte
//! nonce per request, a deadline, and evidence that does not echo the nonce
//! and station is stale. Every failure becomes a [`Capture`] the policy denies.

use std::net::SocketAddr;
use std::time::Duration;

use tonic::transport::Endpoint;
use vaultgate_proto::v1::AcquireRequest;
use vaultgate_proto::v1::vision_service_client::VisionServiceClient;

use crate::access::Capture;

/// Nonce length; the service accepts 16 to 64 bytes.
pub const NONCE_BYTES: usize = 32;

/// Parses `target` as a literal loopback `ip:port`; anything else is refused.
///
/// # Errors
/// The target is not a literal loopback socket address.
pub fn loopback_target(target: &str) -> Result<SocketAddr, String> {
    match target.parse::<SocketAddr>() {
        Ok(address) if address.ip().is_loopback() => Ok(address),
        _ => Err(format!(
            "the vision service address must be a literal loopback ip:port, not {target:?}"
        )),
    }
}

fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    // Constant time over equal lengths, like hmac.compare_digest.
    a.len() == b.len() && a.iter().zip(b).fold(0_u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Asks the vision service at `address` for evidence on `station_id`.
pub async fn acquire(address: SocketAddr, station_id: &str, timeout: Duration) -> Capture {
    let mut nonce = [0_u8; NONCE_BYTES];
    if let Err(error) = getrandom::fill(&mut nonce) {
        return Capture::Failed(format!("no randomness for a nonce: {error}"));
    }
    let endpoint = match Endpoint::from_shared(format!("http://{address}")) {
        Ok(endpoint) => endpoint.timeout(timeout).connect_timeout(timeout),
        Err(error) => return Capture::Failed(format!("invalid endpoint: {error}")),
    };
    let channel = match endpoint.connect().await {
        Ok(channel) => channel,
        Err(error) => return Capture::Unavailable(format!("Acquire failed: {error}")),
    };
    let request = AcquireRequest {
        challenge_nonce: nonce.to_vec(),
        station_id: station_id.to_owned(),
        liveness_challenge: None,
    };
    let response = match VisionServiceClient::new(channel).acquire(request).await {
        Ok(response) => response.into_inner(),
        Err(status) => {
            return Capture::Unavailable(format!(
                "Acquire failed with {:?}: {}",
                status.code(),
                status.message()
            ));
        }
    };
    let evidence = response.evidence.unwrap_or_default();
    if !same_bytes(&evidence.challenge_nonce, &nonce) {
        return Capture::Stale("evidence does not echo the request nonce".into());
    }
    if evidence.station_id != station_id {
        return Capture::Stale("evidence comes from a different station".into());
    }
    Capture::Evidence(Box::new(evidence))
}

#[cfg(test)]
mod tests {
    use super::{loopback_target, same_bytes};

    #[test]
    fn only_literal_loopback_targets_are_accepted() {
        assert!(loopback_target("127.0.0.1:50051").is_ok());
        assert!(loopback_target("[::1]:50051").is_ok());
        assert!(loopback_target("localhost:50051").is_err());
        assert!(loopback_target("10.0.0.5:50051").is_err());
    }

    #[test]
    fn nonces_must_match_exactly() {
        assert!(same_bytes(b"abc", b"abc"));
        assert!(!same_bytes(b"abc", b"abd"));
        assert!(!same_bytes(b"abc", b"ab"));
    }
}
