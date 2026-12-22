"""Policy configuration: strict schema and coherence across the three levels."""

import json
import re
from pathlib import Path

import pytest

from vaultgate.errors import ConfigError
from vaultgate.pipeline.thresholds import load_thresholds
from vaultgate.policy.config import (
    CheckStatus,
    Level,
    LivenessRequirement,
    check_level_coherence,
    load_policy,
)

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"
CAPTURES = REPO_CONFIG.parent / "proto" / "testdata" / "liveness_capture.json"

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
liveness:
  status: calibrated
  challenge_turns: 2
  max_duration_ms: 6000
  max_frame_gap_ms: 250
  max_movement: 0.35
  min_landmark_span_px: 10
  min_axis_sine: 0.5
  max_frontal_parallax: 0.12
  max_return_shift: 0.08
  min_turn_shift: 0.15
  max_step_share: 0.75
  peak_tolerance: 0.03
  min_key_frame_similarity: 0.363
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
  max_unanswered_challenges: 3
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


@pytest.mark.parametrize(
    ("general", "director", "minister", "coherent"),
    [
        ("optional", "required", "required_with_second_factor", True),
        ("required", "required", "required", True),
        ("required", "optional", "required", False),
        ("optional", "required_with_second_factor", "required", False),
        ("optional", "required_with_second_factor", "optional", False),
    ],
)
def test_liveness_may_not_be_relaxed_at_a_higher_level(
    tmp_path: Path, general: str, director: str, minister: str, coherent: bool
) -> None:
    text = POLICY
    for level, liveness in (("general", general), ("director", director), ("minister", minister)):
        text = re.sub(rf"({level}: .*liveness: )\w+", rf"\g<1>{liveness}", text)
    path = write(tmp_path, "policy.yaml", text)
    if coherent:
        assert load_policy(path).levels.minister.liveness == minister
    else:
        with pytest.raises(ConfigError, match="liveness"):
            load_policy(path)


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        ("min_brightness: 40", "min_brightness: 230", "brightness"),
        ("base_lockout_s: 30", "base_lockout_s: 7200", "lockout"),
        # One broken capture must not lock anybody out.
        ("max_unanswered_challenges: 3", "max_unanswered_challenges: 1", "max_unanswered"),
        ("max_unanswered_challenges: 3", "max_unanswered_challenges: 21", "max_unanswered"),
        ("max_failures: 3", "max_failures: 0", "max_failures"),
        ("max_age_s: 5", "max_age_s: 0", "max_age_s"),
        ("status: calibrated", "status: provisional", "status"),
        ("status: calibrated", "status: calibrated\n  min_score: 0.8", "min_score"),
        ("challenge_turns: 2", "challenge_turns: 0", "challenge_turns"),
        ("challenge_turns: 2", "challenge_turns: 6", "challenge_turns"),
        ("max_duration_ms: 6000", "max_duration_ms: 0", "max_duration_ms"),
        ("max_duration_ms: 6000", "max_duration_ms: 15001", "max_duration_ms"),
        ("max_duration_ms: 6000", "max_duration_ms: 200", "max_frame_gap_ms"),
        ("max_frame_gap_ms: 250", "max_frame_gap_ms: 0", "max_frame_gap_ms"),
        ("max_movement: 0.35", "max_movement: 0", "max_movement"),
        ("max_movement: 0.35", "max_movement: .nan", "max_movement"),
        ("min_landmark_span_px: 10", "min_landmark_span_px: 0", "min_landmark_span_px"),
        ("min_axis_sine: 0.5", "min_axis_sine: 0", "min_axis_sine"),
        ("max_frontal_parallax: 0.12", "max_frontal_parallax: -1", "max_frontal_parallax"),
        ("min_turn_shift: 0.15", "min_turn_shift: .inf", "min_turn_shift"),
        ("min_turn_shift: 0.15", "min_turn_shift: 0.08", "max_return_shift"),
        ("max_step_share: 0.75", "max_step_share: 0", "max_step_share"),
        ("max_step_share: 0.75", "max_step_share: 1.1", "max_step_share"),
        ("peak_tolerance: 0.03", "peak_tolerance: 1.5", "peak_tolerance"),
        ("min_key_frame_similarity: 0.363", "min_key_frame_similarity: 0", "similarity"),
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


def test_the_shipped_challenge_is_uncalibrated_and_levels_two_and_three_stay_closed() -> None:
    policy = load_policy(REPO_CONFIG / "policy.yaml")
    assert policy.liveness.status is CheckStatus.UNCALIBRATED
    assert policy.levels.general.liveness is LivenessRequirement.OPTIONAL
    closed = LivenessRequirement.REQUIRED_WITH_SECOND_FACTOR
    assert policy.levels.director.liveness is closed
    assert policy.levels.minister.liveness is closed


def test_a_policy_only_asks_what_the_vision_service_accepts(tmp_path: Path) -> None:
    """The same requests both vision services are tested with, as policy limits."""
    path = tmp_path / "policy.yaml"
    known = {1, 2}
    requests = [
        r
        for r in json.loads(CAPTURES.read_text(encoding="utf-8"))["requests"]
        if known.issuperset(r["turns"])
    ]
    assert {r["accepted"] for r in requests} == {True, False}
    for asked in requests:
        text = POLICY.replace("challenge_turns: 2", f"challenge_turns: {len(asked['turns'])}")
        text = text.replace("max_duration_ms: 6000", f"max_duration_ms: {asked['max_duration_ms']}")
        path.write_text(text, encoding="utf-8")
        if asked["accepted"]:
            assert load_policy(path).liveness.challenge_turns == len(asked["turns"])
        else:
            with pytest.raises(ConfigError):
                load_policy(path)
