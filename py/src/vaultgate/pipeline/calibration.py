"""Deriving a threshold from impostor scores for a target false accept rate.

The threshold is chosen so that at most ``floor(far_target * n)`` impostor
scores are accepted; scores tied with the boundary are rejected, so the
measured FAR never exceeds the target. Claims are only as good as the sample:
without at least ``3 / far_target`` impostor pairs (the rule of three) a
target cannot be supported and calibration refuses to produce a threshold.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from vaultgate.errors import CalibrationError
from vaultgate.pipeline.classification import Direction, Metric, Score, Threshold

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class CalibrationResult:
    threshold: Threshold
    far: float
    far_upper_95: float
    frr: float | None
    impostor_pairs: int
    genuine_pairs: int


def wilson_upper_bound(errors: int, trials: int, z: float = Z_95) -> float:
    """Upper end of the Wilson score interval for a binomial proportion."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    p = errors / trials
    denominator = 1 + z * z / trials
    centre = p + z * z / (2 * trials)
    spread = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
    return min(1.0, (centre + spread) / denominator)


def calibrate_threshold(
    impostor: Sequence[float],
    *,
    far_target: float,
    metric: Metric,
    genuine: Sequence[float] | None = None,
) -> CalibrationResult:
    if not 0 < far_target < 1:
        raise ValueError("far_target must be in (0, 1)")
    trials = len(impostor)
    needed = math.ceil(3 / far_target)
    if trials < needed:
        raise CalibrationError(
            f"{trials} impostor pairs cannot support FAR {far_target:g}; "
            f"at least {needed} are needed"
        )
    higher_wins = metric.direction is Direction.HIGHER_IS_MORE_SIMILAR
    finite = sorted((s for s in impostor if math.isfinite(s)), reverse=higher_wins)
    allowed = math.floor(far_target * trials)
    if allowed >= len(finite):
        value = finite[-1] if finite else metric.valid_range[0 if higher_wins else 1]
    else:
        boundary = finite[allowed]
        value = math.nextafter(boundary, math.inf if higher_wins else -math.inf)
    low, high = metric.valid_range
    if not low <= value <= high:
        raise CalibrationError(
            f"impostor scores saturate {metric}; FAR {far_target:g} is unreachable"
        )
    threshold = Threshold(value, metric)
    accepted = sum(threshold.accepts(Score(s, metric)) for s in impostor)
    frr = None
    genuine_pairs = 0
    if genuine:
        genuine_pairs = len(genuine)
        rejected = sum(not threshold.accepts(Score(s, metric)) for s in genuine)
        frr = rejected / genuine_pairs
    return CalibrationResult(
        threshold=threshold,
        far=accepted / trials,
        far_upper_95=wilson_upper_bound(accepted, trials),
        frr=frr,
        impostor_pairs=trials,
        genuine_pairs=genuine_pairs,
    )
