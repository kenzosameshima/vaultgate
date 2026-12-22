//! The client the core uses to request evidence, mirroring
//! `vaultgate.vision_service.VisionClient`: loopback only, a fresh 32-byte
//! nonce per request, a deadline, and evidence that does not echo the nonce
//! and station is stale. Every failure becomes a [`Capture`] the policy denies.

use std::net::SocketAddr;
use std::time::Duration;

use tonic::transport::Endpoint;
use vaultgate_proto::v1::vision_service_client::VisionServiceClient;
use vaultgate_proto::v1::{AcquireRequest, LivenessChallenge};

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

/// The deadline of a call. A challenge adds its own duration to the `timeout` of an
/// ordinary call, which is left for the last frame and the embeddings computed after it.
fn deadline(timeout: Duration, challenge: Option<&LivenessChallenge>) -> Duration {
    let duration = challenge.map_or(0, |c| u64::from(c.max_duration_ms));
    timeout.saturating_add(Duration::from_millis(duration))
}

/// Asks the vision service at `address` for evidence on `station_id`, recording the
/// answer to `challenge` if there is one.
pub async fn acquire(
    address: SocketAddr,
    station_id: &str,
    challenge: Option<&LivenessChallenge>,
    timeout: Duration,
) -> Capture {
    let mut nonce = [0_u8; NONCE_BYTES];
    if let Err(error) = getrandom::fill(&mut nonce) {
        return Capture::Failed(format!("no randomness for a nonce: {error}"));
    }
    let endpoint = match Endpoint::from_shared(format!("http://{address}")) {
        Ok(endpoint) => endpoint
            .timeout(deadline(timeout, challenge))
            .connect_timeout(timeout),
        Err(error) => return Capture::Failed(format!("invalid endpoint: {error}")),
    };
    let channel = match endpoint.connect().await {
        Ok(channel) => channel,
        Err(error) => return Capture::Unavailable(format!("Acquire failed: {error}")),
    };
    let request = AcquireRequest {
        challenge_nonce: nonce.to_vec(),
        station_id: station_id.to_owned(),
        liveness_challenge: challenge.cloned(),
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
    use std::time::Duration;

    use vaultgate_proto::v1::LivenessChallenge;

    use super::{deadline, loopback_target, same_bytes};

    #[test]
    fn a_challenge_extends_the_deadline_by_its_duration() {
        let challenge = LivenessChallenge {
            turns: vec![1],
            max_duration_ms: 1500,
        };
        let timeout = Duration::from_secs(2);
        assert_eq!(deadline(timeout, None), timeout);
        assert_eq!(
            deadline(timeout, Some(&challenge)),
            Duration::from_millis(3500)
        );
    }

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
