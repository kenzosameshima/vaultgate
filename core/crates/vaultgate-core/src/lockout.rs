//! Lockout after repeated failures, keyed by (station, user), with exponential
//! backoff; mirrors `policy/lockout.py`.
//!
//! The same key limits the liveness challenges that go unanswered: each is recorded when
//! it is issued and forgotten when its attempt is decided, and too many inside the window
//! end the issuing of others until the oldest leaves it. There is no backoff: whoever
//! stays just under a limit never meets one, so it would only prolong the harm to the
//! person at the door.
//!
//! The state is a value: every operation returns a new `Lockouts`, so the
//! engine stays a pure function. Times are microseconds since the Unix epoch,
//! the resolution of the Python reference.

use std::collections::BTreeMap;

use crate::config::LockoutPolicy;

/// Microseconds since the Unix epoch (UTC).
pub type Micros = i64;

/// User id of unclaimed 1:N attempts; not a valid user id.
pub const ANONYMOUS: &str = "*";

/// Converts a duration in seconds to microseconds, like `timedelta(seconds=..)`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "configured durations are far below i64::MAX microseconds"
)]
pub fn seconds(value: f64) -> Micros {
    (value * 1e6).round() as Micros
}

/// Who a lockout applies to.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LockoutKey {
    /// Station (door terminal).
    pub station_id: String,
    /// Claimed or matched user, or [`ANONYMOUS`].
    pub user_id: String,
}

/// Failures and lockout of one key.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LockoutEntry {
    /// Failure times still inside the counting window.
    pub failures: Vec<Micros>,
    /// Lockouts served since the last success; drives the backoff.
    pub strikes: u32,
    /// End of the active lockout.
    pub locked_until: Option<Micros>,
    /// Issue times of the liveness challenges with no decision on an answer to them.
    pub unanswered: Vec<Micros>,
}

/// The whole lockout state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Lockouts {
    /// Entries by key.
    pub entries: BTreeMap<LockoutKey, LockoutEntry>,
}

impl Lockouts {
    /// End of the active lockout of `key`, or `None` if it may try now.
    #[must_use]
    pub fn locked_until(&self, key: &LockoutKey, now: Micros) -> Option<Micros> {
        self.entries
            .get(key)
            .and_then(|entry| entry.locked_until)
            .filter(|&until| now < until)
    }

    /// The state after a counted failure of `key` at `now`.
    #[must_use]
    pub fn record_failure(&self, key: &LockoutKey, now: Micros, policy: &LockoutPolicy) -> Self {
        let entry = self.entries.get(key).cloned().unwrap_or_default();
        if entry.locked_until.is_some_and(|until| now < until) {
            return self.clone(); // attempts during a lockout neither count nor extend it
        }
        let window = seconds(policy.window_s);
        let mut failures: Vec<Micros> = entry
            .failures
            .iter()
            .copied()
            .filter(|&t| now - t < window)
            .collect();
        failures.push(now);
        let limit = if key.user_id == ANONYMOUS {
            policy.anonymous_max_failures
        } else {
            policy.max_failures
        };
        let next = if failures.len() < limit as usize {
            LockoutEntry {
                failures,
                locked_until: None,
                ..entry
            }
        } else {
            let backoff = policy.backoff_factor.powf(f64::from(entry.strikes));
            let duration = (policy.base_lockout_s * backoff).min(policy.max_lockout_s);
            LockoutEntry {
                failures: Vec::new(),
                strikes: entry.strikes + 1,
                locked_until: Some(now + seconds(duration)),
                ..entry
            }
        };
        let mut entries = self.entries.clone();
        entries.insert(key.clone(), next);
        Lockouts { entries }
    }

    /// When `key` may be issued a challenge again, or `None` if it may be now.
    #[must_use]
    pub fn issuing_resumes(
        &self,
        key: &LockoutKey,
        now: Micros,
        policy: &LockoutPolicy,
    ) -> Option<Micros> {
        let pending = self.unanswered(key, now, policy);
        let excess = pending
            .len()
            .checked_sub(policy.max_unanswered_challenges as usize)?;
        Some(pending[excess] + seconds(policy.window_s))
    }

    /// The state after a challenge was issued to `key`: it counts as unanswered from now on.
    #[must_use]
    pub fn record_challenge(&self, key: &LockoutKey, now: Micros, policy: &LockoutPolicy) -> Self {
        let mut unanswered = self.unanswered(key, now, policy);
        unanswered.push(now);
        let mut entries = self.entries.clone();
        entries.entry(key.clone()).or_default().unanswered = unanswered;
        Lockouts { entries }
    }

    /// The state after the attempt with the challenge issued at `issued_at` was decided.
    #[must_use]
    pub fn answer_challenge(&self, key: &LockoutKey, issued_at: Micros) -> Self {
        let mut entries = self.entries.clone();
        if let Some(entry) = entries.get_mut(key)
            && let Some(at) = entry.unanswered.iter().position(|&t| t == issued_at)
        {
            entry.unanswered.remove(at);
            if *entry == LockoutEntry::default() {
                entries.remove(key);
            }
        }
        Lockouts { entries }
    }

    /// Issue times inside the window, oldest first.
    fn unanswered(&self, key: &LockoutKey, now: Micros, policy: &LockoutPolicy) -> Vec<Micros> {
        let window = seconds(policy.window_s);
        let times = self.entries.get(key).map_or(&[][..], |e| &e.unanswered);
        let mut recent: Vec<Micros> = times
            .iter()
            .copied()
            .filter(|&t| now - t < window)
            .collect();
        recent.sort_unstable();
        recent
    }

    /// The state after a success of `key`: its entry is cleared.
    #[must_use]
    pub fn record_success(&self, key: &LockoutKey) -> Self {
        let mut entries = self.entries.clone();
        entries.remove(key);
        Lockouts { entries }
    }
}

/// Converts to a contract timestamp.
#[must_use]
pub fn to_proto(at: Micros) -> prost_types::Timestamp {
    prost_types::Timestamp {
        seconds: at.div_euclid(1_000_000),
        #[allow(clippy::cast_possible_truncation, reason = "below one second")]
        nanos: (at.rem_euclid(1_000_000) * 1000) as i32,
    }
}

/// Converts a contract timestamp, truncated to microseconds like the reference.
///
/// `None` outside the range protobuf allows (years 1 to 9999, nanoseconds below one
/// second), which the reference refuses too: such a value is not a time, and could
/// overflow or wrap around to a plausible one.
#[must_use]
pub fn from_proto(stamp: &prost_types::Timestamp) -> Option<Micros> {
    const SECONDS: std::ops::RangeInclusive<i64> = -62_135_596_800..=253_402_300_799;
    (SECONDS.contains(&stamp.seconds) && (0..1_000_000_000).contains(&stamp.nanos))
        .then(|| stamp.seconds * 1_000_000 + i64::from(stamp.nanos) / 1000)
}

/// Formats a time like Python's `datetime.isoformat()` in UTC, the form the
/// audit log and the lockout table store.
#[must_use]
pub fn to_iso(time: Micros) -> String {
    use chrono::{TimeZone, Utc};
    match Utc.timestamp_micros(time).single() {
        Some(at) if time % 1_000_000 == 0 => at.format("%Y-%m-%dT%H:%M:%S+00:00").to_string(),
        Some(at) => at.format("%Y-%m-%dT%H:%M:%S%.6f+00:00").to_string(),
        None => String::new(),
    }
}

/// Parses an RFC 3339 time (as written by [`to_iso`] or Python) to microseconds.
#[must_use]
pub fn from_iso(text: &str) -> Option<Micros> {
    chrono::DateTime::parse_from_rfc3339(text)
        .ok()
        .map(|at| at.timestamp_micros())
}
