"""Policy configuration: strict schema and coherence across the three levels."""

from pathlib import Path

import pytest

from vaultgate.errors import ConfigError
from vaultgate.pipeline.thresholds import load_thresholds
from vaultgate.policy.config import Level, check_level_coherence, load_policy

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"

POLICY = """
schema_version: 1
version: "test.1"
evidence: {max_age_s: 5, max_future_skew_s: 1}
quality:
  min_sharpness: 30
  min_brightness: 40
  max_brightness: 220
  min_contrast: 10
  min_face_px: 80
  max_abs_yaw_deg: 30
  max_abs_pitch_deg: 25
  max_abs_roll_deg: 20
  require_pose: true
liveness: {min_score: 0.8}
levels:
  general: {operating_point: low, min_margin: 0.02, liveness: optional}
  director: {operating_point: mid, min_margin: 0.05, liveness: required}
  minister: {operating_point: high, min_margin: 0.05, liveness: required}
lockout:
  max_failures: 3
  window_s: 300
  base_lockout_s: 30
  backoff_factor: 2
  max_lockout_s: 3600
  anonymous_max_failures: 10
"""

THRESHOLDS = """
schema_version: 1
version: "test.1"
techniques:
  - model_id: cnn
    detector_id: det
    metric: cosine_similarity
    direction: higher_is_more_similar
    status: provisional
    source: test
    operating_points:
      low: {threshold: LOW_SIM}
      mid: {threshold: MID_SIM}
      high: {threshold: HIGH_SIM}
  - model_id: texture
    detector_id: det
    metric: chi_square_distance
    direction: lower_is_more_similar
    status: provisional
    source: test
    operating_points:
      low: {threshold: LOW_DIST}
      mid: {threshold: MID_DIST}
      high: {threshold: HIGH_DIST}
"""

COHERENT = {
    "LOW_SIM": "0.80",
    "MID_SIM": "0.90",
    "HIGH_SIM": "0.95",
    "LOW_DIST": "0.50",
    "MID_DIST": "0.30",
    "HIGH_DIST": "0.20",
}


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def thresholds_text(**overrides: str) -> str:
    text = THRESHOLDS
    for key, value in {**COHERENT, **overrides}.items():
        text = text.replace(key, value)
    return text


def test_valid_policy_exposes_each_level(tmp_path: Path) -> None:
    policy = load_policy(write(tmp_path, "policy.yaml", POLICY))
    assert policy.levels.for_level(Level.MINISTER).operating_point == "high"
    assert policy.levels.for_level(Level.GENERAL).min_margin == pytest.approx(0.02)


def test_coherent_thresholds_pass(tmp_path: Path) -> None:
    policy = load_policy(write(tmp_path, "policy.yaml", POLICY))
    check_level_coherence(policy, load_thresholds(write(tmp_path, "t.yaml", thresholds_text())))


def test_equal_thresholds_across_levels_are_coherent(tmp_path: Path) -> None:
    policy = load_policy(write(tmp_path, "policy.yaml", POLICY))
    text = thresholds_text(MID_SIM="0.80", HIGH_SIM="0.80", MID_DIST="0.5", HIGH_DIST="0.5")
    check_level_coherence(policy, load_thresholds(write(tmp_path, "t.yaml", text)))


def test_a_more_permissive_similarity_threshold_at_a_higher_level_is_rejected(
    tmp_path: Path,
) -> None:
    policy = load_policy(write(tmp_path, "policy.yaml", POLICY))
    text = thresholds_text(MID_SIM="0.70")
    with pytest.raises(ConfigError, match=r"director .* more permissive than general"):
        check_level_coherence(policy, load_thresholds(write(tmp_path, "t.yaml", text)))


def test_a_more_permissive_distance_threshold_at_a_higher_level_is_rejected(
    tmp_path: Path,
) -> None:
    policy = load_policy(write(tmp_path, "policy.yaml", POLICY))
    text = thresholds_text(HIGH_DIST="0.40")
    with pytest.raises(ConfigError, match=r"minister .* more permissive than director"):
        check_level_coherence(policy, load_thresholds(write(tmp_path, "t.yaml", text)))


def test_margin_may_not_shrink_at_a_higher_level(tmp_path: Path) -> None:
    text = POLICY.replace(
        "minister: {operating_point: high, min_margin: 0.05",
        "minister: {operating_point: high, min_margin: 0.01",
    )
    with pytest.raises(ConfigError, match="margin"):
        load_policy(write(tmp_path, "policy.yaml", text))


def test_liveness_may_not_be_relaxed_at_a_higher_level(tmp_path: Path) -> None:
    text = POLICY.replace(
        "min_margin: 0.02, liveness: optional", "min_margin: 0.02, liveness: required"
    )
    text = text.replace("min_margin: 0.05, liveness: required}\n  minister",
                        "min_margin: 0.05, liveness: optional}\n  minister")  # fmt: skip
    with pytest.raises(ConfigError, match="liveness"):
        load_policy(write(tmp_path, "policy.yaml", text))


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        ("min_brightness: 40", "min_brightness: 230", "brightness"),
        ("base_lockout_s: 30", "base_lockout_s: 7200", "lockout"),
        ("max_failures: 3", "max_failures: 0", "max_failures"),
        ("max_age_s: 5", "max_age_s: 0", "max_age_s"),
    ],
)
def test_out_of_range_values_are_rejected(
    tmp_path: Path, original: str, replacement: str, message: str
) -> None:
    assert original in POLICY
    with pytest.raises(ConfigError, match=message):
        load_policy(write(tmp_path, "policy.yaml", POLICY.replace(original, replacement)))


def test_every_level_must_be_configured(tmp_path: Path) -> None:
    text = POLICY.replace(
        "  minister: {operating_point: high, min_margin: 0.05, liveness: required}\n", ""
    )
    with pytest.raises(ConfigError, match="minister"):
        load_policy(write(tmp_path, "policy.yaml", text))


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown key"):
        load_policy(write(tmp_path, "policy.yaml", POLICY + "allow_everyone: true\n"))


def test_committed_policy_is_coherent_with_committed_thresholds() -> None:
    policy = load_policy(REPO_CONFIG / "policy.yaml")
    check_level_coherence(policy, load_thresholds(REPO_CONFIG / "thresholds.yaml"))
