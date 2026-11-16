"""Policy configuration (``config/policy.yaml``) and its coherence rules.

Higher levels may never be more permissive than lower ones: thresholds must be
at least as strict (in the direction of each technique's metric), the 1:N
margin may not shrink, and liveness may not go from required to optional.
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


class Level(IntEnum):
    """Vault clearance levels; values match ``vaultgate.v1.AccessLevel``."""

    GENERAL = 1
    DIRECTOR = 2
    MINISTER = 3

    @property
    def key(self) -> str:
        return self.name.lower()


class LivenessRequirement(StrEnum):
    OPTIONAL = "optional"
    REQUIRED = "required"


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
            if (
                low_policy.liveness is LivenessRequirement.REQUIRED
                and high_policy.liveness is LivenessRequirement.OPTIONAL
            ):
                raise ValueError(
                    f"{high.key} makes liveness optional although {low.key} requires it"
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


class LivenessPolicy(StrictModel):
    min_score: float = Field(gt=0, le=1)


class LockoutPolicy(StrictModel):
    # Failures within the window that trigger a lockout of (station, user).
    max_failures: int = Field(ge=1, le=20)
    window_s: float = Field(gt=0)
    base_lockout_s: float = Field(gt=0)
    backoff_factor: float = Field(ge=1, le=10)
    max_lockout_s: float = Field(gt=0)
    # Limit for unclaimed 1:N attempts, counted per station.
    anonymous_max_failures: int = Field(ge=1, le=100)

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
