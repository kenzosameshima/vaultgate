//! Policy and threshold configuration, mirroring `config/policy.yaml` and
//! `config/thresholds.yaml` and the Python reference's validation.
//!
//! Unknown keys are refused. Structural rules are checked on load: a score
//! direction must match its metric, thresholds lie in the metric's range,
//! uncalibrated techniques declare no operating point, and a higher level is
//! never more permissive than a lower one (threshold, margin, liveness).

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::matching::{Direction, Metric};

/// Most head turns the vision service accepts in one challenge; a policy that asks for
/// more would be refused at every attempt.
pub const MAX_CHALLENGE_TURNS: u32 = 5;
/// Longest challenge the vision service accepts, in milliseconds.
pub const MAX_CHALLENGE_MS: u32 = 15_000;

/// A configuration that cannot be used; the engine refuses to start with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

fn invalid(message: impl Into<String>) -> ConfigError {
    ConfigError(message.into())
}

/// Vault clearance levels; values match `vaultgate.v1.AccessLevel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// Level 1.
    General = 1,
    /// Level 2.
    Director = 2,
    /// Level 3.
    Minister = 3,
}

impl Level {
    /// All levels, lowest first.
    pub const ALL: [Level; 3] = [Level::General, Level::Director, Level::Minister];

    /// The level with this contract value, if it is one.
    #[must_use]
    pub fn from_value(value: i32) -> Option<Level> {
        match value {
            1 => Some(Level::General),
            2 => Some(Level::Director),
            3 => Some(Level::Minister),
            _ => None,
        }
    }

    /// The configuration key of the level.
    #[must_use]
    pub fn key(self) -> &'static str {
        match self {
            Level::General => "general",
            Level::Director => "director",
            Level::Minister => "minister",
        }
    }
}

/// What a level asks of liveness, ordered from the weakest to the strongest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LivenessRequirement {
    /// Liveness is not checked.
    Optional,
    /// The head-turn challenge, scored by the core.
    Required,
    /// The challenge and a second factor. No method provides one yet, so it always
    /// denies.
    RequiredWithSecondFactor,
}

/// Policy of one access level.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LevelPolicy {
    /// Operating point (thresholds file) used at this level.
    pub operating_point: String,
    /// Minimum top-1/top-2 gap in 1:N, in the metric's units.
    #[serde(default)]
    pub min_margin: f64,
    /// Liveness requirement.
    pub liveness: LivenessRequirement,
}

/// Policies of the three levels.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LevelsPolicy {
    /// Level 1.
    pub general: LevelPolicy,
    /// Level 2.
    pub director: LevelPolicy,
    /// Level 3.
    pub minister: LevelPolicy,
}

impl LevelsPolicy {
    /// The policy of `level`.
    #[must_use]
    pub fn for_level(&self, level: Level) -> &LevelPolicy {
        match level {
            Level::General => &self.general,
            Level::Director => &self.director,
            Level::Minister => &self.minister,
        }
    }
}

/// Freshness of evidence.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EvidencePolicy {
    /// Oldest acceptable capture, in seconds.
    pub max_age_s: f64,
    /// Tolerated capture time in the future, in seconds.
    pub max_future_skew_s: f64,
}

/// Quality gate.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(
    missing_docs,
    reason = "fields mirror config/policy.yaml, documented there"
)]
pub struct QualityPolicy {
    pub min_sharpness: f64,
    pub min_brightness: f64,
    pub max_brightness: f64,
    pub min_contrast: f64,
    pub min_face_px: f64,
    pub max_abs_yaw_deg: f64,
    pub max_abs_pitch_deg: f64,
    pub max_abs_roll_deg: f64,
    #[serde(default = "yes")]
    pub require_pose: bool,
}

fn yes() -> bool {
    true
}

/// Whether a check was measured well enough to be relied on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    /// Measured on real captures and attacks.
    Calibrated,
    /// Never measured: the check denies whatever it is shown.
    Uncalibrated,
}

/// Limits of the head-turn challenge (ADR 0013).
///
/// Parallax is the position of the nose along the eye line, in eye distances; a
/// shift is its change since the first frame.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LivenessPolicy {
    /// `uncalibrated` denies whatever the trace shows.
    pub status: CheckStatus,
    /// Head turns the core asks for; each is drawn, so n turns are guessed once in 2^n.
    pub challenge_turns: u32,
    /// Time the core gives for them, and the longest capture it accepts, also when the
    /// issued challenge allows more.
    pub max_duration_ms: u32,
    /// Longest time between consecutive frames.
    pub max_frame_gap_ms: u32,
    /// Largest change of the face box (centre or size) between consecutive frames,
    /// as a fraction of its shorter side.
    pub max_movement: f64,
    /// Shortest usable distance between the eyes, and from the eyes to the mouth.
    pub min_landmark_span_px: f64,
    /// Sine of the angle between those two axes; near 0 the face is degenerate.
    pub min_axis_sine: f64,
    /// Largest parallax of the first and the last frame.
    pub max_frontal_parallax: f64,
    /// A turn is over at this shift.
    pub max_return_shift: f64,
    /// A turn starts at this shift.
    pub min_turn_shift: f64,
    /// Largest change of parallax between consecutive frames of a turn, out or back, as
    /// a share of its largest shift.
    pub max_step_share: f64,
    /// How far below the furthest frame of a turn its key frame may be.
    pub peak_tolerance: f64,
    /// Cosine similarity between every key frame and the last one.
    pub min_key_frame_similarity: f64,
}

impl LivenessPolicy {
    fn validate(&self) -> Result<(), ConfigError> {
        if !(1..=MAX_CHALLENGE_TURNS).contains(&self.challenge_turns) {
            return Err(invalid(format!(
                "liveness: challenge_turns must be in 1..={MAX_CHALLENGE_TURNS}"
            )));
        }
        if !(1..=MAX_CHALLENGE_MS).contains(&self.max_duration_ms) {
            return Err(invalid(format!(
                "liveness: max_duration_ms must be in 1..={MAX_CHALLENGE_MS}"
            )));
        }
        if !(1..=self.max_duration_ms).contains(&self.max_frame_gap_ms) {
            return Err(invalid(
                "liveness: max_frame_gap_ms must be positive and not exceed max_duration_ms",
            ));
        }
        if !(self.min_landmark_span_px.is_finite() && self.min_landmark_span_px > 0.0) {
            return Err(invalid("liveness: min_landmark_span_px must be positive"));
        }
        for (name, value) in [
            ("max_movement", self.max_movement),
            ("min_axis_sine", self.min_axis_sine),
            ("max_frontal_parallax", self.max_frontal_parallax),
            ("max_return_shift", self.max_return_shift),
            ("min_turn_shift", self.min_turn_shift),
            ("max_step_share", self.max_step_share),
            ("min_key_frame_similarity", self.min_key_frame_similarity),
        ] {
            if !(value > 0.0 && value <= 1.0) {
                return Err(invalid(format!("liveness: {name} must be in (0, 1]")));
            }
        }
        if !(0.0..=1.0).contains(&self.peak_tolerance) {
            return Err(invalid("liveness: peak_tolerance must be in [0, 1]"));
        }
        if self.max_return_shift >= self.min_turn_shift {
            return Err(invalid(
                "liveness: max_return_shift must be below min_turn_shift",
            ));
        }
        Ok(())
    }
}

/// Lockout after repeated failures.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(
    missing_docs,
    reason = "fields mirror config/policy.yaml, documented there"
)]
pub struct LockoutPolicy {
    pub max_failures: u32,
    pub window_s: f64,
    pub base_lockout_s: f64,
    pub backoff_factor: f64,
    pub max_lockout_s: f64,
    pub anonymous_max_failures: u32,
    pub max_unanswered_challenges: u32,
}

/// `config/policy.yaml`.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(
    missing_docs,
    reason = "fields mirror config/policy.yaml, documented there"
)]
pub struct PolicyConfig {
    pub schema_version: u32,
    pub version: String,
    pub evidence: EvidencePolicy,
    pub quality: QualityPolicy,
    pub liveness: LivenessPolicy,
    pub levels: LevelsPolicy,
    pub lockout: LockoutPolicy,
}

impl PolicyConfig {
    /// Structural rules that do not depend on the thresholds.
    ///
    /// # Errors
    /// The first rule the configuration breaks.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.schema_version != 1 {
            return Err(invalid("policy: unsupported schema_version"));
        }
        if self.version.is_empty() {
            return Err(invalid("policy: version is empty"));
        }
        if self.quality.min_brightness >= self.quality.max_brightness {
            return Err(invalid("min_brightness must be below max_brightness"));
        }
        if self.lockout.base_lockout_s > self.lockout.max_lockout_s {
            return Err(invalid("base_lockout_s must not exceed max_lockout_s"));
        }
        // Not 1: a broken capture is not an attack.
        if !(2..=20).contains(&self.lockout.max_unanswered_challenges) {
            return Err(invalid(
                "lockout: max_unanswered_challenges must be in 2..=20",
            ));
        }
        self.liveness.validate()?;
        for pair in Level::ALL.windows(2) {
            let (low, high) = (pair[0], pair[1]);
            let (lp, hp) = (self.levels.for_level(low), self.levels.for_level(high));
            if hp.min_margin < lp.min_margin {
                return Err(invalid(format!(
                    "{} min_margin is smaller than {} min_margin",
                    high.key(),
                    low.key()
                )));
            }
            if hp.liveness < lp.liveness {
                return Err(invalid(format!(
                    "{} liveness is weaker than {} liveness",
                    high.key(),
                    low.key()
                )));
            }
        }
        Ok(())
    }
}

/// How far a technique's thresholds can be trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationStatus {
    /// Measured by the evaluation harness.
    Calibrated,
    /// External reference value.
    Provisional,
    /// No usable threshold: cannot grant access.
    Uncalibrated,
}

/// One threshold and, when measured, its error rates.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(
    missing_docs,
    reason = "fields mirror config/thresholds.yaml, documented there"
)]
pub struct OperatingPoint {
    pub threshold: f64,
    pub far: Option<f64>,
    pub far_upper_95: Option<f64>,
    pub frr: Option<f64>,
    pub impostor_pairs: Option<u64>,
    pub genuine_pairs: Option<u64>,
}

/// Calibration of one technique (embedding model behind a detector).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(
    missing_docs,
    reason = "fields mirror config/thresholds.yaml, documented there"
)]
pub struct TechniqueCalibration {
    pub model_id: String,
    pub detector_id: String,
    pub metric: Metric,
    pub direction: Direction,
    pub status: CalibrationStatus,
    pub source: String,
    #[serde(default)]
    pub operating_points: BTreeMap<String, OperatingPoint>,
}

impl TechniqueCalibration {
    /// `model with detector`, for messages.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{} with {}", self.model_id, self.detector_id)
    }

    fn validate(&self) -> Result<(), ConfigError> {
        if self.direction != self.metric.direction() {
            return Err(invalid(format!(
                "{}: direction does not match {:?}",
                self.label(),
                self.metric
            )));
        }
        let (low, high) = self.metric.valid_range();
        for (name, point) in &self.operating_points {
            if !(low..=high).contains(&point.threshold) {
                return Err(invalid(format!(
                    "{}: operating point {name} is outside the metric's range",
                    self.label()
                )));
            }
            if self.status == CalibrationStatus::Calibrated
                && (point.far.is_none() || point.impostor_pairs.is_none())
            {
                return Err(invalid(format!(
                    "{}: calibrated point {name} must report far and impostor_pairs",
                    self.label()
                )));
            }
        }
        match (self.status, self.operating_points.is_empty()) {
            (CalibrationStatus::Uncalibrated, false) => Err(invalid(format!(
                "{}: uncalibrated techniques cannot declare operating points",
                self.label()
            ))),
            (CalibrationStatus::Calibrated | CalibrationStatus::Provisional, true) => Err(invalid(
                format!("{}: needs at least one operating point", self.label()),
            )),
            _ => Ok(()),
        }
    }
}

/// `config/thresholds.yaml`.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(
    missing_docs,
    reason = "fields mirror config/thresholds.yaml, documented there"
)]
pub struct ThresholdsConfig {
    pub schema_version: u32,
    pub version: String,
    pub techniques: Vec<TechniqueCalibration>,
}

impl ThresholdsConfig {
    /// The calibration of `(model_id, detector_id)`, if any.
    #[must_use]
    pub fn technique(&self, model_id: &str, detector_id: &str) -> Option<&TechniqueCalibration> {
        self.techniques
            .iter()
            .find(|t| t.model_id == model_id && t.detector_id == detector_id)
    }

    /// Structural rules of every technique.
    ///
    /// # Errors
    /// The first rule the configuration breaks.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.schema_version != 1 {
            return Err(invalid("thresholds: unsupported schema_version"));
        }
        for (n, technique) in self.techniques.iter().enumerate() {
            technique.validate()?;
            if self.techniques[..n]
                .iter()
                .any(|t| t.model_id == technique.model_id && t.detector_id == technique.detector_id)
            {
                return Err(invalid(format!(
                    "duplicate calibration for {}",
                    technique.label()
                )));
            }
        }
        Ok(())
    }
}

fn load<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> Result<T, ConfigError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| invalid(format!("cannot read {}: {e}", path.display())))?;
    serde_yaml_ng::from_str(&text).map_err(|e| invalid(format!("{}: {e}", path.display())))
}

/// Reads and validates `config/policy.yaml`; unknown keys are errors.
///
/// # Errors
/// The file is unreadable, malformed or breaks a rule.
pub fn load_policy(path: &std::path::Path) -> Result<PolicyConfig, ConfigError> {
    let policy: PolicyConfig = load(path)?;
    policy.validate()?;
    Ok(policy)
}

/// Reads and validates `config/thresholds.yaml`; unknown keys are errors.
///
/// # Errors
/// The file is unreadable, malformed or breaks a rule.
pub fn load_thresholds(path: &std::path::Path) -> Result<ThresholdsConfig, ConfigError> {
    let thresholds: ThresholdsConfig = load(path)?;
    thresholds.validate()?;
    Ok(thresholds)
}

/// Refuses thresholds that make a higher level more permissive than a lower one.
///
/// Levels whose operating point a technique lacks are skipped; the engine
/// denies them at runtime.
///
/// # Errors
/// The first technique and pair of levels that break the rule.
pub fn check_level_coherence(
    policy: &PolicyConfig,
    thresholds: &ThresholdsConfig,
) -> Result<(), ConfigError> {
    for technique in &thresholds.techniques {
        if technique.status == CalibrationStatus::Uncalibrated {
            continue;
        }
        let resolved: Vec<(Level, f64)> = Level::ALL
            .iter()
            .filter_map(|&level| {
                let name = &policy.levels.for_level(level).operating_point;
                technique
                    .operating_points
                    .get(name)
                    .map(|p| (level, p.threshold))
            })
            .collect();
        let higher_is_stricter = technique.direction == Direction::HigherIsMoreSimilar;
        for pair in resolved.windows(2) {
            let ((low, low_value), (high, high_value)) = (pair[0], pair[1]);
            let looser = if higher_is_stricter {
                high_value < low_value
            } else {
                high_value > low_value
            };
            if looser {
                return Err(invalid(format!(
                    "{}: {} threshold {high_value} is more permissive than {} threshold {low_value}",
                    technique.label(),
                    high.key(),
                    low.key()
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test fixtures")]

    use serde_json::{Value, json};

    use super::{
        CheckStatus, LivenessRequirement, PolicyConfig, ThresholdsConfig, check_level_coherence,
    };

    fn policy(director_point: &str, director_liveness: &str) -> Value {
        let level = |point: &str, liveness: &str| json!({"operating_point": point, "min_margin": 0.05, "liveness": liveness});
        json!({
            "schema_version": 1, "version": "p",
            "evidence": {"max_age_s": 5, "max_future_skew_s": 1},
            "quality": {"min_sharpness": 30, "min_brightness": 40, "max_brightness": 220,
                        "min_contrast": 10, "min_face_px": 80, "max_abs_yaw_deg": 30,
                        "max_abs_pitch_deg": 25, "max_abs_roll_deg": 20},
            "liveness": {"status": "calibrated", "challenge_turns": 2,
                         "max_duration_ms": 6000, "max_frame_gap_ms": 250,
                         "max_movement": 0.35, "min_landmark_span_px": 10, "min_axis_sine": 0.5,
                         "max_frontal_parallax": 0.12, "max_return_shift": 0.08,
                         "min_turn_shift": 0.15, "max_step_share": 0.75, "peak_tolerance": 0.03,
                         "min_key_frame_similarity": 0.363},
            "levels": {"general": level("low", "required"),
                       "director": level(director_point, director_liveness),
                       "minister": level("high", "required")},
            "lockout": {"max_failures": 3, "window_s": 300, "base_lockout_s": 30,
                        "backoff_factor": 2, "max_lockout_s": 3600, "anonymous_max_failures": 5,
                        "max_unanswered_challenges": 2}
        })
    }

    fn thresholds(direction: &str) -> ThresholdsConfig {
        serde_json::from_value(json!({
            "schema_version": 1, "version": "t",
            "techniques": [{
                "model_id": "m", "detector_id": "d", "metric": "cosine_similarity",
                "direction": direction, "status": "provisional", "source": "test",
                "operating_points": {"low": {"threshold": 0.3}, "mid": {"threshold": 0.4},
                                     "high": {"threshold": 0.5}}
            }]
        }))
        .unwrap()
    }

    #[test]
    fn coherent_configuration_is_accepted() {
        let policy: PolicyConfig = serde_json::from_value(policy("mid", "required")).unwrap();
        policy.validate().unwrap();
        check_level_coherence(&policy, &thresholds("higher_is_more_similar")).unwrap();
    }

    #[test]
    fn a_looser_threshold_at_a_higher_level_is_refused() {
        let policy: PolicyConfig = serde_json::from_value(policy("high", "required")).unwrap();
        let mut thresholds = thresholds("higher_is_more_similar");
        let points = &mut thresholds.techniques[0].operating_points;
        points.get_mut("high").unwrap().threshold = 0.2;
        assert!(check_level_coherence(&policy, &thresholds).is_err());
    }

    #[test]
    fn weaker_liveness_at_a_higher_level_is_refused() {
        // General and minister are `required`: weaker than them, then stronger than minister.
        for director in ["optional", "required_with_second_factor"] {
            let policy: PolicyConfig = serde_json::from_value(policy("mid", director)).unwrap();
            assert!(policy.validate().is_err(), "{director}");
        }
        let mut stronger = policy("mid", "required");
        stronger["levels"]["minister"]["liveness"] = json!("required_with_second_factor");
        let policy: PolicyConfig = serde_json::from_value(stronger).unwrap();
        policy.validate().unwrap();
    }

    #[test]
    fn liveness_limits_out_of_range_are_refused() {
        for (key, value) in [
            ("challenge_turns", json!(0)),
            ("challenge_turns", json!(6)),
            ("max_duration_ms", json!(0)),
            ("max_duration_ms", json!(15_001)),
            ("max_duration_ms", json!(200)),
            ("max_frame_gap_ms", json!(0)),
            ("max_movement", json!(0)),
            ("min_landmark_span_px", json!(0)),
            ("min_axis_sine", json!(0)),
            ("max_frontal_parallax", json!(-1)),
            ("min_turn_shift", json!(1.5)),
            ("min_turn_shift", json!(0.08)),
            ("max_step_share", json!(0)),
            ("max_step_share", json!(1.1)),
            ("peak_tolerance", json!(1.5)),
            ("min_key_frame_similarity", json!(0)),
        ] {
            let mut value_with = policy("mid", "required");
            value_with["liveness"][key] = value.clone();
            let policy: PolicyConfig = serde_json::from_value(value_with).unwrap();
            assert!(policy.validate().is_err(), "{key} = {value}");
        }
        let mut nan: PolicyConfig = serde_json::from_value(policy("mid", "required")).unwrap();
        nan.liveness.max_movement = f64::NAN;
        assert!(nan.validate().is_err());
    }

    /// The same requests both vision services are tested with, as policy limits.
    #[test]
    fn a_policy_only_asks_what_the_vision_service_accepts() {
        let captures: Value = serde_json::from_str(include_str!(
            "../../../../proto/testdata/liveness_capture.json"
        ))
        .unwrap();
        let mut seen = [0, 0];
        for asked in captures["requests"].as_array().unwrap() {
            let turns = asked["turns"].as_array().unwrap();
            if !turns.iter().all(|t| *t == json!(1) || *t == json!(2)) {
                continue; // the core never draws an unknown turn
            }
            let accepted = asked["accepted"].as_bool().unwrap();
            let mut value = policy("mid", "required");
            value["liveness"]["challenge_turns"] = json!(turns.len());
            value["liveness"]["max_duration_ms"] = asked["max_duration_ms"].clone();
            let policy: PolicyConfig = serde_json::from_value(value).unwrap();
            assert_eq!(policy.validate().is_ok(), accepted, "{asked}");
            seen[usize::from(accepted)] += 1;
        }
        assert!(seen.iter().all(|&n| n > 0), "{seen:?}");
    }

    #[test]
    fn a_direction_that_contradicts_the_metric_is_refused() {
        assert!(thresholds("lower_is_more_similar").validate().is_err());
    }

    #[test]
    fn the_shipped_files_load_and_are_coherent() {
        let config = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../config");
        let policy = super::load_policy(&config.join("policy.yaml")).unwrap();
        let thresholds = super::load_thresholds(&config.join("thresholds.yaml")).unwrap();
        check_level_coherence(&policy, &thresholds).unwrap();
        assert_eq!(policy.levels.minister.operating_point, "reference");
        assert_eq!(policy.liveness.status, CheckStatus::Uncalibrated);
        assert_eq!(
            policy.levels.minister.liveness,
            LivenessRequirement::RequiredWithSecondFactor
        );
    }

    #[test]
    fn unknown_keys_are_refused() {
        let mut value = policy("mid", "required");
        value["surprise"] = json!(1);
        assert!(serde_json::from_value::<PolicyConfig>(value).is_err());
    }
}
