"""Policy configuration (``config/policy.yaml``) and its coherence rules.

Higher levels may never be more permissive than lower ones: thresholds must be
at least as strict (in the direction of each technique's metric), the 1:N
margin may not shrink, and the liveness requirement may not get weaker.
"""

from enum import IntEnum, StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from vaultgate.configfile import StrictModel, load_model
from vaultgate.errors import ConfigError
from vaultgate.pipeline.classification import Direction
from vaultgate.pipeline.thresholds import CalibrationStatus, ThresholdsConfig

# What the vision service accepts in one challenge; a policy that asks for more would be
# refused at every attempt.
MAX_CHALLENGE_TURNS = 5
MAX_CHALLENGE_MS = 15_000


class Level(IntEnum):
    """Vault clearance levels; values match ``vaultgate.v1.AccessLevel``."""

    GENERAL = 1
    DIRECTOR = 2
    MINISTER = 3

    @property
    def key(self) -> str:
        return self.name.lower()


class LivenessRequirement(StrEnum):
    """What a level asks of liveness, declared from the weakest to the strongest."""

    OPTIONAL = "optional"
    # The head-turn challenge, scored by the core.
    REQUIRED = "required"
    # The challenge and a second factor. No method provides one yet, so it always denies.
    REQUIRED_WITH_SECOND_FACTOR = "required_with_second_factor"

    @property
    def strength(self) -> int:
        return list(LivenessRequirement).index(self)


class LevelPolicy(StrictModel):
    # Name of the operating point (config/thresholds.yaml) used at this level.
    operating_point: str = Field(min_length=1)
    # Minimum gap between the best and second-best identity in 1:N, in the
    # units of the technique's metric. Level 3 is always 1:1 and ignores it.
    min_margin: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    liveness: LivenessRequirement


class LevelsPolicy(StrictModel):
    general: LevelPolicy
    director: LevelPolicy
    minister: LevelPolicy

    def for_level(self, level: Level) -> LevelPolicy:
        policy: LevelPolicy = getattr(self, level.key)
        return policy

    @model_validator(mode="after")
    def _check_monotonic(self) -> Self:
        ordered = [(level, self.for_level(level)) for level in Level]
        for (low, low_policy), (high, high_policy) in pairwise(ordered):
            if high_policy.min_margin < low_policy.min_margin:
                raise ValueError(f"{high.key} min_margin is smaller than {low.key} min_margin")
            if high_policy.liveness.strength < low_policy.liveness.strength:
                raise ValueError(
                    f"{high.key} liveness {high_policy.liveness} is weaker than "
                    f"{low.key} liveness {low_policy.liveness}"
                )
        return self


class EvidencePolicy(StrictModel):
    # Oldest acceptable capture, relative to the decision time.
    max_age_s: float = Field(gt=0, le=60)
    # Tolerated clock difference for captures stamped slightly in the future.
    max_future_skew_s: float = Field(ge=0, le=5)


class QualityPolicy(StrictModel):
    min_sharpness: float = Field(ge=0)
    min_brightness: float = Field(ge=0, le=255)
    max_brightness: float = Field(ge=0, le=255)
    min_contrast: float = Field(ge=0)
    min_face_px: float = Field(ge=0)
    max_abs_yaw_deg: float = Field(gt=0, le=90)
    max_abs_pitch_deg: float = Field(gt=0, le=90)
    max_abs_roll_deg: float = Field(gt=0, le=180)
    # When true, an unknown pose (detector without landmarks) fails the gate.
    require_pose: bool = True

    @model_validator(mode="after")
    def _check_brightness(self) -> Self:
        if self.min_brightness >= self.max_brightness:
            raise ValueError("min_brightness must be below max_brightness")
        return self


class CheckStatus(StrEnum):
    CALIBRATED = "calibrated"
    # Never measured: the check denies whatever it is shown.
    UNCALIBRATED = "uncalibrated"


class LivenessPolicy(StrictModel):
    """Limits of the head-turn challenge (ADR 0013).

    Parallax is the position of the nose along the eye line, in eye distances:
    about 0 on a frontal face, positive towards the subject's own left eye. A
    shift is its change since the first frame.
    """

    status: CheckStatus
    # Head turns the core asks for; each is drawn, so n turns are guessed once in 2**n.
    challenge_turns: int = Field(ge=1, le=MAX_CHALLENGE_TURNS)
    # Time the core gives for them, and the longest capture it accepts, also when the
    # issued challenge allows more.
    max_duration_ms: int = Field(gt=0, le=MAX_CHALLENGE_MS)
    max_frame_gap_ms: int = Field(gt=0)
    # Largest change of the face box (centre or size) between consecutive frames,
    # as a fraction of its shorter side.
    max_movement: float = Field(gt=0, le=1)
    # Shortest usable distance between the eyes, and from the eyes to the mouth.
    min_landmark_span_px: float = Field(gt=0, allow_inf_nan=False)
    # Sine of the angle between those two axes; near 0 the face is degenerate.
    min_axis_sine: float = Field(gt=0, le=1)
    # Largest parallax of the first and the last frame.
    max_frontal_parallax: float = Field(gt=0, le=1)
    # A turn starts at min_turn_shift and is over at max_return_shift.
    max_return_shift: float = Field(gt=0, le=1)
    min_turn_shift: float = Field(gt=0, le=1)
    # Largest change of parallax between consecutive frames of a turn, out or back, as a
    # share of its largest shift: a cut between two pictures covers all of it at once.
    max_step_share: float = Field(gt=0, le=1)
    # How far below the furthest frame of a turn its key frame may be.
    peak_tolerance: float = Field(ge=0, le=1)
    # Cosine similarity between every key frame and the last one.
    min_key_frame_similarity: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _check_limits(self) -> Self:
        if self.max_frame_gap_ms > self.max_duration_ms:
            raise ValueError("max_frame_gap_ms must not exceed max_duration_ms")
        if self.max_return_shift >= self.min_turn_shift:
            raise ValueError("max_return_shift must be below min_turn_shift")
        return self


class LockoutPolicy(StrictModel):
    # Failures within the window that trigger a lockout of (station, user).
    max_failures: int = Field(ge=1, le=20)
    window_s: float = Field(gt=0)
    base_lockout_s: float = Field(gt=0)
    backoff_factor: float = Field(ge=1, le=10)
    max_lockout_s: float = Field(gt=0)
    # Limit for unclaimed 1:N attempts, counted per station.
    anonymous_max_failures: int = Field(ge=1, le=100)
    # Liveness challenges that may go unanswered within the window, per (station, user) and
    # for unclaimed attempts alike. Not 1: a broken capture is not an attack.
    max_unanswered_challenges: int = Field(ge=2, le=20)

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.base_lockout_s > self.max_lockout_s:
            raise ValueError("base_lockout_s must not exceed max_lockout_s")
        return self


class PolicyConfig(StrictModel):
    schema_version: Literal[1]
    version: str = Field(min_length=1)
    evidence: EvidencePolicy
    quality: QualityPolicy
    liveness: LivenessPolicy
    levels: LevelsPolicy
    lockout: LockoutPolicy


def load_policy(path: Path) -> PolicyConfig:
    return load_model(path, PolicyConfig)


def check_level_coherence(policy: PolicyConfig, thresholds: ThresholdsConfig) -> None:
    """Refuse thresholds that make a higher level more permissive than a lower one.

    Levels whose operating point a technique does not define are skipped here;
    the engine denies them at runtime.
    """
    for technique in thresholds.techniques:
        if technique.status is CalibrationStatus.UNCALIBRATED:
            continue
        resolved = [
            (level, technique.operating_points[point].threshold)
            for level in Level
            if (point := policy.levels.for_level(level).operating_point)
            in technique.operating_points
        ]
        higher_is_stricter = technique.direction is Direction.HIGHER_IS_MORE_SIMILAR
        for (low, low_value), (high, high_value) in pairwise(resolved):
            looser = high_value < low_value if higher_is_stricter else high_value > low_value
            if looser:
                raise ConfigError(
                    f"{technique.label}: {high.key} threshold {high_value} is more permissive "
                    f"than {low.key} threshold {low_value} for {technique.metric}"
                )
