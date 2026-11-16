"""Per-technique calibration (``config/thresholds.yaml``).

A technique is an embedding model measured with a given detector, because
detection and alignment change the score distributions. Each technique
declares its metric *and* the metric's direction; a mismatch is a load error,
so a misread distance can never be thresholded as a similarity.

Thresholds are named operating points (for example ``far_1e-3``). The access
policy maps each level to one of them; the evaluation harness measures them.
"""

from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from vaultgate.configfile import StrictModel, load_model
from vaultgate.errors import ConfigError
from vaultgate.pipeline.classification import Direction, Metric, Threshold


class CalibrationStatus(StrEnum):
    """How much a technique's thresholds can be trusted."""

    # Measured by this project's evaluation harness; every point reports its FAR.
    CALIBRATED = "calibrated"
    # Taken from an external reference and not yet measured here.
    PROVISIONAL = "provisional"
    # No usable threshold: the technique cannot be used for decisions.
    UNCALIBRATED = "uncalibrated"


class OperatingPoint(StrictModel):
    """One threshold and, when measured, the error rates observed at it."""

    threshold: float = Field(allow_inf_nan=False)
    far: float | None = Field(default=None, ge=0, le=1)
    far_upper_95: float | None = Field(default=None, ge=0, le=1)
    frr: float | None = Field(default=None, ge=0, le=1)
    impostor_pairs: int | None = Field(default=None, ge=1)
    genuine_pairs: int | None = Field(default=None, ge=1)


class TechniqueCalibration(StrictModel):
    model_id: str = Field(min_length=1)
    detector_id: str = Field(min_length=1)
    metric: Metric
    direction: Direction
    status: CalibrationStatus
    source: str = Field(min_length=1)
    operating_points: dict[str, OperatingPoint] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_coherence(self) -> Self:
        if self.direction is not self.metric.direction:
            raise ValueError(
                f"direction is {self.direction}, but {self.metric} is {self.metric.direction}"
            )
        low, high = self.metric.valid_range
        for name, point in self.operating_points.items():
            if not low <= point.threshold <= high:
                raise ValueError(
                    f"operating point {name!r}: threshold {point.threshold} is outside "
                    f"the {self.metric} range [{low}, {high}]"
                )
        if self.status is CalibrationStatus.UNCALIBRATED:
            if self.operating_points:
                raise ValueError("uncalibrated techniques cannot declare operating points")
        elif not self.operating_points:
            raise ValueError(f"{self.status} techniques need at least one operating point")
        if self.status is CalibrationStatus.CALIBRATED:
            for name, point in self.operating_points.items():
                if point.far is None or point.impostor_pairs is None:
                    raise ValueError(
                        f"calibrated operating point {name!r} must report its measured "
                        "far and impostor_pairs"
                    )
        return self

    @property
    def label(self) -> str:
        return f"{self.model_id} with {self.detector_id}"

    def require_metric(self, metric: Metric) -> None:
        """Refuse an embedder whose scores are not in this technique's metric."""
        if metric is not self.metric:
            raise ConfigError(f"{self.label} is calibrated for {self.metric}, not {metric}")

    def threshold(self, operating_point: str) -> Threshold:
        if self.status is CalibrationStatus.UNCALIBRATED:
            raise ConfigError(f"{self.label} is not calibrated")
        point = self.operating_points.get(operating_point)
        if point is None:
            known = ", ".join(sorted(self.operating_points))
            raise ConfigError(
                f"{self.label} has no operating point {operating_point!r} (known: {known})"
            )
        return Threshold(point.threshold, self.metric)


class ThresholdsConfig(StrictModel):
    schema_version: Literal[1]
    # Bumped on every change; recorded with each decision.
    version: str = Field(min_length=1)
    techniques: list[TechniqueCalibration]

    @model_validator(mode="after")
    def _check_unique(self) -> Self:
        seen: set[tuple[str, str]] = set()
        for technique in self.techniques:
            key = (technique.model_id, technique.detector_id)
            if key in seen:
                raise ValueError(f"duplicate calibration for {technique.label}")
            seen.add(key)
        return self

    def technique(self, model_id: str, detector_id: str) -> TechniqueCalibration:
        for technique in self.techniques:
            if technique.model_id == model_id and technique.detector_id == detector_id:
                return technique
        raise ConfigError(f"no calibration for {model_id} with {detector_id}")


def load_thresholds(path: Path) -> ThresholdsConfig:
    return load_model(path, ThresholdsConfig)
