//! The access policy: a pure, deterministic function from inputs to a decision,
//! ported from the Python reference (`policy/engine.py`, ADR 0003).
//!
//! `decide(request, gallery, lockouts, now) -> (decision, lockouts)`: no I/O,
//! the clock is a parameter, the lockout state goes in and comes out as a
//! value. Requests pass the gates in the reference's order and the first one
//! that is not positively passed denies. Any error while evaluating becomes an
//! `INTERNAL_ERROR` denial that leaves the lockout state unchanged.

use std::collections::BTreeMap;

use vaultgate_proto::v1::{AuthRequest, QualityMetrics, VisionEvidence};

use crate::config::{
    CalibrationStatus, CheckStatus, ConfigError, Level, LevelPolicy, LivenessRequirement,
    PolicyConfig, QualityPolicy, ThresholdsConfig, check_level_coherence,
};
use crate::issuing::ChallengeOrder;
use crate::liveness::challenge_problem;
use crate::lockout::{ANONYMOUS, LockoutKey, Lockouts, Micros, from_proto, to_iso, to_proto};
use crate::matching::{Direction, Metric, accepts, rank, verify};

/// Why access was granted or denied; values match `vaultgate.v1.DecisionReason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs, reason = "documented in proto/vaultgate/v1/auth.proto")]
pub enum Reason {
    Granted = 1,
    NoFace = 2,
    MultipleFaces = 3,
    LowQuality = 4,
    LivenessFailed = 5,
    NoMatch = 6,
    LevelDenied = 7,
    LockedOut = 8,
    ClaimRequired = 9,
    StaleEvidence = 10,
    VisionUnavailable = 11,
    InternalError = 12,
    UnsupportedModel = 13,
}

impl Reason {
    /// The name the audit log records, as in the Python reference.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Reason::Granted => "GRANTED",
            Reason::NoFace => "NO_FACE",
            Reason::MultipleFaces => "MULTIPLE_FACES",
            Reason::LowQuality => "LOW_QUALITY",
            Reason::LivenessFailed => "LIVENESS_FAILED",
            Reason::NoMatch => "NO_MATCH",
            Reason::LevelDenied => "LEVEL_DENIED",
            Reason::LockedOut => "LOCKED_OUT",
            Reason::ClaimRequired => "CLAIM_REQUIRED",
            Reason::StaleEvidence => "STALE_EVIDENCE",
            Reason::VisionUnavailable => "VISION_UNAVAILABLE",
            Reason::InternalError => "INTERNAL_ERROR",
            Reason::UnsupportedModel => "UNSUPPORTED_MODEL",
        }
    }

    /// Denials that count towards a lockout: attempts against a credential.
    fn counts(self) -> bool {
        matches!(
            self,
            Reason::NoMatch | Reason::LivenessFailed | Reason::LevelDenied | Reason::StaleEvidence
        )
    }

    /// Capture problems, which do not count, unless a liveness challenge was issued:
    /// then they are a failure to meet it, or the challenge could be retried freely.
    fn is_capture_problem(self) -> bool {
        matches!(
            self,
            Reason::NoFace | Reason::MultipleFaces | Reason::LowQuality
        )
    }

    /// Whether the decision is about the answer to a challenge; the others leave it
    /// unanswered.
    fn is_about_the_answer(self) -> bool {
        !matches!(self, Reason::VisionUnavailable | Reason::InternalError)
    }
}

/// Templates are keyed by technique: `(model_id, detector_id)`.
pub type TechniqueKey = (String, String);

/// An enrolled identity with its decrypted templates.
#[derive(Debug, Clone)]
pub struct EnrolledUser {
    /// Enrolled user id.
    pub user_id: String,
    /// Highest level the user may enter.
    pub clearance: Level,
    /// Templates per technique.
    pub templates: BTreeMap<TechniqueKey, Vec<Vec<f32>>>,
}

impl EnrolledUser {
    fn templates_for(&self, key: &TechniqueKey) -> &[Vec<f32>] {
        self.templates.get(key).map_or(&[], Vec::as_slice)
    }
}

/// A storage failure while reading the gallery; it denies as an internal error.
#[derive(Debug, Clone)]
pub struct GalleryError(pub String);

/// Enrolled identities as the policy sees them. Absence is `Ok(None)`, never
/// an error, so a storage failure cannot pass for an unknown user.
pub trait Gallery {
    /// The enrolled user, or `None` if there is none.
    ///
    /// # Errors
    /// A storage failure.
    fn find(&self, user_id: &str) -> Result<Option<EnrolledUser>, GalleryError>;

    /// Every enrolled user, in a stable order.
    ///
    /// # Errors
    /// A storage failure.
    fn users(&self) -> Result<Vec<EnrolledUser>, GalleryError>;
}

/// A gallery already in memory.
#[derive(Debug, Clone, Default)]
pub struct InMemoryGallery {
    /// Users in gallery order.
    pub users: Vec<EnrolledUser>,
}

impl Gallery for InMemoryGallery {
    fn find(&self, user_id: &str) -> Result<Option<EnrolledUser>, GalleryError> {
        Ok(self.users.iter().find(|u| u.user_id == user_id).cloned())
    }

    fn users(&self) -> Result<Vec<EnrolledUser>, GalleryError> {
        Ok(self.users.clone())
    }
}

/// The policy's output: everything the audit log records.
#[derive(Debug, Clone, PartialEq)]
#[allow(
    missing_docs,
    reason = "fields mirror the Python Decision and its audit record"
)]
pub struct Decision {
    pub granted: bool,
    pub reason: Reason,
    pub request_id: String,
    pub station_id: String,
    pub requested_level: i32,
    pub claimed_user_id: Option<String>,
    pub matched_user_id: String,
    /// Clearance of the matched identity; `None` when nothing matched.
    pub effective_level: Option<Level>,
    /// Best score; `None` when there is none or it is not finite.
    pub score: Option<f64>,
    pub threshold: Option<f64>,
    pub metric: Option<Metric>,
    pub decided_at: Micros,
    pub policy_version: String,
    pub model_id: String,
    pub model_version: String,
    pub detector_id: String,
    /// Free-text explanation for the audit log only.
    pub detail: String,
}

impl Decision {
    /// The audit record of this decision, with the same keys as the Python
    /// reference's `Decision.to_record()`.
    #[must_use]
    pub fn to_record(&self, config_digest: &str) -> serde_json::Value {
        serde_json::json!({
            "granted": self.granted,
            "reason": self.reason.name(),
            "request_id": self.request_id,
            "station_id": self.station_id,
            "requested_level": self.requested_level,
            "claimed_user_id": self.claimed_user_id,
            "matched_user_id": self.matched_user_id,
            "effective_level": self.effective_level.map(|level| level as i32),
            "score": self.score,
            "threshold": self.threshold,
            "metric": self.metric.map(Metric::name),
            "decided_at": crate::lockout::to_iso(self.decided_at),
            "policy_version": self.policy_version,
            "config_digest": config_digest,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "detector_id": self.detector_id,
            "detail": self.detail,
        })
    }

    /// The contract's `AuthDecision`, with the audit record that holds it.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the contract carries float scores"
    )]
    pub fn to_proto(&self, audit_id: &str) -> vaultgate_proto::v1::AuthDecision {
        vaultgate_proto::v1::AuthDecision {
            granted: self.granted,
            reason: self.reason as i32,
            matched_user_id: self.matched_user_id.clone(),
            effective_level: self.effective_level.map_or(0, |level| level as i32),
            score: self.score.unwrap_or(0.0) as f32,
            threshold: self.threshold.unwrap_or(0.0) as f32,
            audit_id: audit_id.to_owned(),
            decided_at: Some(to_proto(self.decided_at)),
            policy_version: self.policy_version.clone(),
            request_id: self.request_id.clone(),
        }
    }
}

#[derive(Debug, Clone, Default)]
struct Outcome {
    reason: Option<Reason>,
    detail: String,
    matched_user_id: String,
    effective_level: Option<Level>,
    score: Option<(f64, Metric)>,
    threshold: Option<f64>,
}

fn outcome(reason: Reason, detail: impl Into<String>) -> Outcome {
    Outcome {
        reason: Some(reason),
        detail: detail.into(),
        ..Outcome::default()
    }
}

/// Ends an evaluation: a gate's denial, or an error that becomes `INTERNAL_ERROR`
/// with the lockout state unchanged.
enum Stop {
    Deny(Outcome),
    Internal(String),
}

fn deny<T>(reason: Reason, detail: impl Into<String>) -> Result<T, Stop> {
    Err(Stop::Deny(outcome(reason, detail)))
}

fn internal(error: &GalleryError) -> Stop {
    Stop::Internal(format!("internal error: {}", error.0))
}

/// True when `value` is unknown (non-finite) or below `minimum`.
fn below(value: f32, minimum: f64) -> bool {
    !value.is_finite() || f64::from(value) < minimum
}

/// Station ids: letters, digits, `.`, `_`, `-`, starting with a letter or digit.
fn valid_station(id: &str) -> bool {
    let mut chars = id.chars();
    id.len() <= 64
        && chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// The first reason `q` fails the quality gate, or `None` if it passes.
#[must_use]
pub fn quality_problem(q: &QualityMetrics, gate: &QualityPolicy) -> Option<String> {
    let brightness = f64::from(q.brightness);
    let exposed = gate.min_brightness <= brightness && brightness <= gate.max_brightness;
    let checks = [
        (below(q.sharpness, gate.min_sharpness), "blurred"),
        (!exposed, "badly exposed"),
        (below(q.contrast, gate.min_contrast), "low contrast"),
        (below(q.face_size_px, gate.min_face_px), "face too small"),
    ];
    if let Some((_, problem)) = checks.iter().find(|(failed, _)| *failed) {
        return Some((*problem).to_owned());
    }
    for (name, angle, limit) in [
        ("yaw", q.yaw_deg, gate.max_abs_yaw_deg),
        ("pitch", q.pitch_deg, gate.max_abs_pitch_deg),
        ("roll", q.roll_deg, gate.max_abs_roll_deg),
    ] {
        if !angle.is_finite() {
            if gate.require_pose {
                return Some(format!("{name} unknown"));
            }
        } else if f64::from(angle).abs() > limit {
            return Some(format!("{name} {angle:.1} deg exceeds {limit}"));
        }
    }
    None
}

/// The access policy over a validated configuration.
#[derive(Debug, Clone)]
pub struct PolicyEngine {
    policy: PolicyConfig,
    thresholds: ThresholdsConfig,
    /// `policy <version>; thresholds <version>`, recorded with every decision.
    pub policy_version: String,
    /// SHA-256 of the canonical JSON of both configurations, recorded with
    /// every decision. It identifies a configuration within this
    /// implementation; the Python reference computes its own.
    pub config_digest: String,
}

impl PolicyEngine {
    /// Validates both files and their coherence across levels.
    ///
    /// # Errors
    /// The first rule the configuration breaks; the engine must not start.
    pub fn new(policy: PolicyConfig, thresholds: ThresholdsConfig) -> Result<Self, ConfigError> {
        policy.validate()?;
        thresholds.validate()?;
        check_level_coherence(&policy, &thresholds)?;
        let policy_version = format!(
            "policy {}; thresholds {}",
            policy.version, thresholds.version
        );
        let canonical = serde_json::to_vec(&serde_json::json!({
            "policy": policy, "thresholds": thresholds,
        }))
        .map_err(|e| ConfigError(format!("cannot serialize the configuration: {e}")))?;
        Ok(Self {
            policy,
            thresholds,
            policy_version,
            config_digest: crate::canonical::sha256_hex(&canonical),
        })
    }

    /// The liveness challenge to ask for before capturing, or `None` for none.
    ///
    /// One is due only if the level asks for the challenge alone, the check can pass at
    /// all and no gate already refuses the attempt: nobody performs it for nothing. The
    /// gallery is not consulted, or being asked would tell which users exist.
    ///
    /// The new lockout state counts it as unanswered; commit it before showing the
    /// challenge.
    ///
    /// # Errors
    /// Too many challenges went unanswered: the reason to refuse the attempt with, as
    /// `LOCKED_OUT`.
    pub fn challenge_due(
        &self,
        request: &AuthRequest,
        lockouts: &Lockouts,
        now: Micros,
    ) -> Result<Option<(ChallengeOrder, Lockouts)>, String> {
        let Ok((level, station, claim)) = admitted(request, lockouts, now) else {
            return Ok(None);
        };
        let gate = &self.policy.liveness;
        if self.policy.levels.for_level(level).liveness != LivenessRequirement::Required
            || gate.status != CheckStatus::Calibrated
        {
            return Ok(None);
        }
        let key = LockoutKey {
            station_id: station.to_owned(),
            user_id: claim.unwrap_or(ANONYMOUS).to_owned(),
        };
        let limits = &self.policy.lockout;
        if let Some(resumes) = lockouts.issuing_resumes(&key, now, limits) {
            return Err(format!(
                "{} challenges unanswered by {} at {}; the next one at {}",
                limits.max_unanswered_challenges,
                key.user_id,
                key.station_id,
                to_iso(resumes)
            ));
        }
        let order = ChallengeOrder {
            turns: gate.challenge_turns,
            max_duration_ms: gate.max_duration_ms,
            issued_at: now,
        };
        Ok(Some((order, lockouts.record_challenge(&key, now, limits))))
    }

    /// Decides `request` at `now`.
    #[must_use]
    pub fn decide(
        &self,
        request: &AuthRequest,
        gallery: &dyn Gallery,
        lockouts: &Lockouts,
        now: Micros,
    ) -> (Decision, Lockouts) {
        match self.evaluate(request, gallery, lockouts, now) {
            Ok(found) | Err(Stop::Deny(found)) => self.conclude(request, lockouts, now, found),
            Err(Stop::Internal(detail)) => (
                self.build(request, now, outcome(Reason::InternalError, detail)),
                lockouts.clone(),
            ),
        }
    }

    /// Denies `request` for a failure the caller found before the policy ran
    /// (vision service unreachable, nonce not echoed); it counts like any other.
    /// `GRANTED` is never honoured: it becomes `INTERNAL_ERROR`.
    #[must_use]
    pub fn refuse(
        &self,
        request: &AuthRequest,
        lockouts: &Lockouts,
        reason: Reason,
        detail: &str,
        now: Micros,
    ) -> (Decision, Lockouts) {
        let reason = if reason == Reason::Granted {
            Reason::InternalError
        } else {
            reason
        };
        self.conclude(request, lockouts, now, outcome(reason, detail))
    }

    fn conclude(
        &self,
        request: &AuthRequest,
        lockouts: &Lockouts,
        now: Micros,
        mut found: Outcome,
    ) -> (Decision, Lockouts) {
        if let Some(reason) = found.reason.filter(|r| r.is_capture_problem())
            && request.issued_challenge.is_some()
        {
            let detail = format!("{} after the challenge: {}", reason.name(), found.detail);
            found = outcome(Reason::LivenessFailed, detail);
        }
        let decision = self.build(request, now, found);
        let issued_at = request
            .issued_challenge
            .as_ref()
            .and(request.challenge_issued_at.as_ref())
            .and_then(from_proto);
        let next = self.next_lockouts(&decision, lockouts, issued_at, now);
        (decision, next)
    }

    // --- the gates, in order --------------------------------------------------------

    fn evaluate(
        &self,
        request: &AuthRequest,
        gallery: &dyn Gallery,
        lockouts: &Lockouts,
        now: Micros,
    ) -> Result<Outcome, Stop> {
        let (level, station, claim) = admitted(request, lockouts, now)?;
        let evidence = self.fresh_evidence(request, station, now)?;
        let probe = single_face_embedding(evidence)?;
        self.quality_gate(evidence)?;
        let level_policy = self.policy.levels.for_level(level);
        self.liveness_gate(request, level_policy)?;
        let (metric, threshold) = self.calibration(evidence, level_policy)?;
        let key = (evidence.model_id.clone(), evidence.detector_id.clone());

        // 1:1 verification when there is a claim (mandatory at level 3), else 1:N.
        let (user, score) = if let Some(claimed) = claim {
            verify_claim(gallery, claimed, &key, metric, &probe, threshold)?
        } else {
            let found = identify(gallery, &key, metric, &probe, threshold, level_policy)?;
            not_locked(lockouts, station, &found.0.user_id, now)?;
            found
        };
        let reason = if user.clearance < level {
            Reason::LevelDenied
        } else {
            Reason::Granted
        };
        Ok(Outcome {
            reason: Some(reason),
            detail: String::new(),
            matched_user_id: user.user_id,
            effective_level: Some(user.clearance),
            score: Some((score, metric)),
            threshold: Some(threshold),
        })
    }

    fn fresh_evidence<'a>(
        &self,
        request: &'a AuthRequest,
        station: &str,
        now: Micros,
    ) -> Result<&'a VisionEvidence, Stop> {
        let Some(evidence) = request.evidence.as_ref() else {
            return deny(Reason::VisionUnavailable, "no evidence in the request");
        };
        if evidence.station_id != station {
            return deny(Reason::StaleEvidence, "evidence comes from another station");
        }
        let Some(captured) = evidence.captured_at.as_ref() else {
            return deny(Reason::StaleEvidence, "evidence has no capture time");
        };
        let Some(captured_at) = from_proto(captured) else {
            let detail = "internal error: the capture time is not a valid timestamp";
            return Err(Stop::Internal(detail.to_owned()));
        };
        #[allow(clippy::cast_precision_loss, reason = "ages are small")]
        let age = (now - captured_at) as f64 / 1e6;
        if age > self.policy.evidence.max_age_s {
            return deny(Reason::StaleEvidence, "capture is too old");
        }
        if age < -self.policy.evidence.max_future_skew_s {
            return deny(Reason::StaleEvidence, "capture time is in the future");
        }
        Ok(evidence)
    }

    fn quality_gate(&self, evidence: &VisionEvidence) -> Result<(), Stop> {
        let Some(quality) = evidence.quality.as_ref() else {
            return deny(Reason::LowQuality, "no quality metrics");
        };
        match quality_problem(quality, &self.policy.quality) {
            Some(problem) => deny(Reason::LowQuality, problem),
            None => Ok(()),
        }
    }

    /// Liveness comes only from a trace scored here, never from a reported score.
    fn liveness_gate(&self, request: &AuthRequest, level: &LevelPolicy) -> Result<(), Stop> {
        if request.issued_challenge.is_some() {
            // Once issued it must be met, at any level.
            let skew = self.policy.evidence.max_future_skew_s;
            if let Some(problem) = challenge_problem(request, &self.policy.liveness, skew) {
                return deny(Reason::LivenessFailed, problem);
            }
        } else if level.liveness != LivenessRequirement::Optional {
            return deny(Reason::LivenessFailed, "no liveness challenge was issued");
        }
        if level.liveness == LivenessRequirement::RequiredWithSecondFactor {
            return deny(Reason::LivenessFailed, "the level needs a second factor");
        }
        Ok(())
    }

    fn calibration(
        &self,
        evidence: &VisionEvidence,
        level: &LevelPolicy,
    ) -> Result<(Metric, f64), Stop> {
        let Some(technique) = self
            .thresholds
            .technique(&evidence.model_id, &evidence.detector_id)
        else {
            return deny(
                Reason::UnsupportedModel,
                "no calibration for this technique",
            );
        };
        if technique.status == CalibrationStatus::Uncalibrated {
            return deny(Reason::UnsupportedModel, "technique is not calibrated");
        }
        match technique.operating_points.get(&level.operating_point) {
            Some(point) => Ok((technique.metric, point.threshold)),
            None => deny(Reason::UnsupportedModel, "no such operating point"),
        }
    }

    // --- results --------------------------------------------------------------------

    fn build(&self, request: &AuthRequest, now: Micros, found: Outcome) -> Decision {
        let evidence = request.evidence.clone().unwrap_or_default();
        let reason = found.reason.unwrap_or(Reason::InternalError);
        Decision {
            granted: reason == Reason::Granted,
            reason,
            request_id: request.request_id.clone(),
            station_id: request.station_id.clone(),
            requested_level: request.requested_level,
            claimed_user_id: claim(request).map(str::to_owned),
            matched_user_id: found.matched_user_id,
            effective_level: found.effective_level,
            // A non-finite score (zero-norm embedding) is reported as absent.
            score: found.score.map(|s| s.0).filter(|s| s.is_finite()),
            threshold: found.threshold,
            metric: found.score.map(|s| s.1),
            decided_at: now,
            policy_version: self.policy_version.clone(),
            model_id: evidence.model_id,
            model_version: evidence.model_version,
            detector_id: evidence.detector_id,
            detail: found.detail,
        }
    }

    fn next_lockouts(
        &self,
        decision: &Decision,
        lockouts: &Lockouts,
        issued_at: Option<Micros>,
        now: Micros,
    ) -> Lockouts {
        let key = |user: &str| LockoutKey {
            station_id: decision.station_id.clone(),
            user_id: user.to_owned(),
        };
        let mut lockouts = lockouts.clone();
        if let Some(at) = issued_at.filter(|_| decision.reason.is_about_the_answer()) {
            let user = decision.claimed_user_id.as_deref().unwrap_or(ANONYMOUS);
            lockouts = lockouts.answer_challenge(&key(user), at);
        }
        if decision.reason == Reason::Granted {
            return lockouts.record_success(&key(&decision.matched_user_id));
        }
        if !decision.reason.counts() {
            return lockouts;
        }
        let user = match (&decision.claimed_user_id, decision.reason) {
            (Some(claimed), _) => claimed.as_str(),
            (None, Reason::LevelDenied) => decision.matched_user_id.as_str(),
            (None, _) => ANONYMOUS,
        };
        lockouts.record_failure(&key(user), now, &self.policy.lockout)
    }
}

// --- stateless gates ------------------------------------------------------------------

/// The gates that need no evidence: the level, the station and the claim, if any.
fn admitted<'a>(
    request: &'a AuthRequest,
    lockouts: &Lockouts,
    now: Micros,
) -> Result<(Level, &'a str, Option<&'a str>), Stop> {
    let Some(level) = Level::from_value(request.requested_level) else {
        return deny(Reason::InternalError, "invalid requested level");
    };
    if !valid_station(&request.station_id) {
        return deny(Reason::InternalError, "invalid station id");
    }
    let station = request.station_id.as_str();
    let claim = claim(request);
    not_locked(lockouts, station, claim.unwrap_or(ANONYMOUS), now)?;
    if level == Level::Minister && claim.is_none() {
        return deny(Reason::ClaimRequired, "level 3 requires a claimed identity");
    }
    Ok((level, station, claim))
}

fn claim(request: &AuthRequest) -> Option<&str> {
    request.claimed_user_id.as_deref().filter(|c| !c.is_empty())
}

fn not_locked(lockouts: &Lockouts, station: &str, user: &str, now: Micros) -> Result<(), Stop> {
    let key = LockoutKey {
        station_id: station.to_owned(),
        user_id: user.to_owned(),
    };
    match lockouts.locked_until(&key, now) {
        Some(_) => deny(Reason::LockedOut, format!("{user} at {station} locked out")),
        None => Ok(()),
    }
}

fn single_face_embedding(evidence: &VisionEvidence) -> Result<Vec<f32>, Stop> {
    match evidence.face_count {
        0 => return deny(Reason::NoFace, ""),
        1 => {}
        n => return deny(Reason::MultipleFaces, format!("{n} faces in the frame")),
    }
    if evidence.embedding.is_empty() || !evidence.embedding.iter().all(|v| v.is_finite()) {
        return deny(
            Reason::InternalError,
            "malformed evidence: unusable embedding",
        );
    }
    Ok(evidence.embedding.clone())
}

fn no_match(detail: &str, score: Option<(f64, Metric)>, threshold: f64) -> Stop {
    Stop::Deny(Outcome {
        score,
        threshold: Some(threshold),
        ..outcome(Reason::NoMatch, detail)
    })
}

fn verify_claim(
    gallery: &dyn Gallery,
    claim: &str,
    key: &TechniqueKey,
    metric: Metric,
    probe: &[f32],
    threshold: f64,
) -> Result<(EnrolledUser, f64), Stop> {
    let user = gallery.find(claim).map_err(|e| internal(&e))?;
    let Some(user) = user.filter(|u| !u.templates_for(key).is_empty()) else {
        // Same reason as a wrong face, so claims cannot enumerate users.
        return deny(Reason::NoMatch, "no templates for the claimed identity");
    };
    let Some(score) = verify(metric, probe, user.templates_for(key)) else {
        return Err(Stop::Internal("embeddings are not comparable".to_owned()));
    };
    if !accepts(metric, threshold, score) {
        return Err(no_match(
            "below threshold",
            Some((score, metric)),
            threshold,
        ));
    }
    Ok((user, score))
}

fn identify(
    gallery: &dyn Gallery,
    key: &TechniqueKey,
    metric: Metric,
    probe: &[f32],
    threshold: f64,
    level: &LevelPolicy,
) -> Result<(EnrolledUser, f64), Stop> {
    let users = gallery.users().map_err(|e| internal(&e))?;
    let Some(candidates) = rank(
        metric,
        probe,
        users
            .iter()
            .map(|u| (u.user_id.as_str(), u.templates_for(key))),
    ) else {
        return Err(Stop::Internal("embeddings are not comparable".to_owned()));
    };
    let best = candidates.first().map(|c| c.1);
    let Some(best_score) = best.filter(|&s| accepts(metric, threshold, s)) else {
        let score = best.map(|s| (s, metric));
        return Err(no_match("no identity above threshold", score, threshold));
    };
    if let Some(second) = candidates.get(1) {
        let margin = if !second.1.is_finite() {
            f64::INFINITY
        } else if metric.direction() == Direction::HigherIsMoreSimilar {
            best_score - second.1
        } else {
            second.1 - best_score
        };
        if margin < level.min_margin {
            let detail = "ambiguous: top-2 margin below the minimum";
            return Err(no_match(detail, Some((best_score, metric)), threshold));
        }
    }
    let winner = candidates[0].0.to_owned();
    drop(candidates);
    match users.into_iter().find(|u| u.user_id == winner) {
        Some(user) => Ok((user, best_score)),
        None => Err(Stop::Internal("ranked user vanished".to_owned())),
    }
}
